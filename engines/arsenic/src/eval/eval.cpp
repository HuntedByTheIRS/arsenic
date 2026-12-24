#include "arsenic/eval.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>

#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

namespace {

std::string trim(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end &&
         (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\n' ||
          text[begin] == '\r')) {
    ++begin;
  }
  while (end > begin &&
         (text[end - 1] == ' ' || text[end - 1] == '\t' ||
          text[end - 1] == '\n' || text[end - 1] == '\r')) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

std::unique_ptr<trioxide::nnue::Network> load_embedded() {
  auto network = trioxide::nnue::load_embedded();
  if (!network.has_value()) {
    return nullptr;
  }
  return std::make_unique<trioxide::nnue::Network>(std::move(*network));
}

std::unique_ptr<trioxide::nnue::Network> active_nnue = load_embedded();
std::atomic<std::uint64_t> active_nnue_generation{1};
std::unique_ptr<scent::Network> active_scent;
std::atomic<std::uint64_t> active_scent_generation{0};
std::atomic<std::uint32_t> active_concept_mask{0};
std::string concept_mask_names;

void scale_tapered(TaperedValue& value, int numerator, int denominator) noexcept {
  value.middlegame = value.middlegame * numerator / denominator;
  value.endgame = value.endgame * numerator / denominator;
}

// Arsenic plays long positional games, so it raises placement weights and
// values structure, mobility, and king safety above the shared default.
Parameters make_parameters() noexcept {
  Parameters parameters = trioxide::evaluation::default_parameters();
  parameters.piece_values = {100, 325, 335, 500, 975, 0};
  for (auto& table : parameters.piece_square) {
    for (auto& value : table) {
      value = value * 5 / 4;
    }
  }
  for (auto& value : parameters.king_endgame) {
    value = value * 5 / 4;
  }

  scale_tapered(parameters.bishop_pair_bonus, 5, 2);
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_tapered(bonus, 3, 2);
  }
  for (auto& weight : parameters.mobility) {
    scale_tapered(weight, 5, 4);
  }
  parameters.safe_mobility = parameters.mobility;
  parameters.mobility = {};
  scale_tapered(parameters.pawn_shield_bonus, 5, 4);
  for (auto& weight : parameters.king_attack_weight) {
    scale_tapered(weight, 5, 4);
  }
  scale_tapered(parameters.rook_open_file_bonus, 3, 2);
  scale_tapered(parameters.rook_semi_open_file_bonus, 3, 2);
  scale_tapered(parameters.king_attack_stack_bonus, 5, 4);
  parameters.rook_seventh_rank_bonus = {};
  parameters.tempo_bonus = 12;
  parameters.pawn_threat_penalty = {};
  parameters.connected_pawn_bonus = {};
  parameters.king_open_file_penalty = {};
  using trioxide::types::PieceType;
  parameters.safe_mobility[static_cast<int>(PieceType::Rook)] = {3, 4};
  parameters.safe_mobility[static_cast<int>(PieceType::Queen)] = {2, 3};
  parameters.passed_pawn_enemy_king_penalty = {0, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Knight)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Bishop)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Rook)] = {12, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Queen)] = {15, 15};
  parameters.trapped_mobility_threshold = 2;
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Knight)] = {30, 30};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Bishop)] = {25, 25};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Rook)] = {0, 0};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Queen)] = {0, 0};
  parameters.king_attack_missing_shield_scale = 0;
  parameters.king_attack_queen_scale = 0;
  parameters.king_attack_off_back_rank_scale = 0;
  parameters.king_attack_exposure_min_attackers = 0;
  static constexpr Score kCountMg[9] = {0, 0, 3, 8, 16, 28, 44, 64, 88};
  static constexpr Score kCountEg[9] = {0, 0, 1, 2, 4, 6, 9, 12, 16};
  for (int count = 0; count < 9; ++count) {
    parameters.king_attacker_count_penalty[count] = {
        static_cast<Score>(kCountMg[count] * 50 / 100),
        static_cast<Score>(kCountEg[count] * 50 / 100)};
  }
  parameters.pawn_cache_tag =
      trioxide::evaluation::parameter_cache_tag(parameters);
  return parameters;
}

const Parameters& parameters() noexcept {
  static const Parameters kParameters = make_parameters();
  return kParameters;
}

struct ThreadEvaluator {
  trioxide::nnue::IncrementalEvaluator evaluator;
  std::uint64_t seen_generation = 0;
  scent::IncrementalEvaluator scent_evaluator;
  std::uint64_t seen_scent_generation = 0;
};

ThreadEvaluator& thread_evaluator() noexcept {
  thread_local ThreadEvaluator state;
  return state;
}

void ensure_bound(ThreadEvaluator& state) noexcept {
  const std::uint64_t generation =
      active_nnue_generation.load(std::memory_order_acquire);
  if (active_nnue && state.seen_generation != generation) {
    state.evaluator.bind(*active_nnue);
    state.seen_generation = generation;
  }
  const std::uint64_t scent_generation =
      active_scent_generation.load(std::memory_order_acquire);
  if (active_scent && state.seen_scent_generation != scent_generation) {
    state.scent_evaluator.bind(*active_scent);
    state.seen_scent_generation = scent_generation;
  }
}

bool has_scent_magic(std::string_view path) {
  std::ifstream input{std::string(path), std::ios::binary};
  if (!input) {
    return false;
  }
  std::array<char, scent::kMagicSize> bytes{};
  input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!input) {
    return false;
  }
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    if (static_cast<std::uint8_t>(bytes[index]) != scent::kMagic[index]) {
      return false;
    }
  }
  return true;
}

bool parse_concept_mask(const scent::Network& network, std::string_view names,
                        std::uint32_t& mask) {
  mask = 0;
  const std::string text = trim(names);
  if (text.empty() || text == "<empty>") {
    return true;
  }
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = start;
    while (end < text.size() && text[end] != ',' && text[end] != ' ' &&
           text[end] != '\t') {
      ++end;
    }
    const std::string_view name(text.data() + start, end - start);
    if (!name.empty() && name != "<empty>") {
      bool found = false;
      for (std::size_t index = 0; index < network.concepts.size(); ++index) {
        if (network.concepts[index].name_view() == name) {
          mask |= 1u << index;
          found = true;
          break;
        }
      }
      if (!found) {
        return false;
      }
    }
    start = end;
    while (start < text.size() && (text[start] == ',' || text[start] == ' ' ||
                                   text[start] == '\t')) {
      ++start;
    }
  }
  return true;
}

std::string handcrafted_trace(const trioxide::position::Position& position) {
  const trioxide::evaluation::ConceptBreakdown breakdown =
      trioxide::evaluation::evaluate_breakdown(position, parameters());
  std::ostringstream out;
  out << "SCENT trace: handcrafted anchors (no SCENT network loaded)\n"
      << "concept      anchor\n";
  Score total = 0;
  for (int index = 0; index < trioxide::evaluation::kConceptCount; ++index) {
    const Score value = breakdown.values[static_cast<std::size_t>(index)];
    total += value;
    char line[64];
    std::snprintf(line, sizeof(line), "%-12s %7d\n",
                  trioxide::evaluation::kConceptNames
                      [static_cast<std::size_t>(index)],
                  value);
    out << line;
  }
  out << "pre_scale_total " << total << '\n'
      << "score " << evaluate(position) << '\n';
  return out.str();
}

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  if (active_scent) {
    ThreadEvaluator& state = thread_evaluator();
    ensure_bound(state);
    const std::uint32_t mask =
        active_concept_mask.load(std::memory_order_relaxed);
    return static_cast<Score>(
        state.scent_evaluator.evaluate(*active_scent, position, mask));
  }
  if (active_nnue) {
    ThreadEvaluator& state = thread_evaluator();
    ensure_bound(state);
    return state.evaluator.evaluate(*active_nnue, position);
  }
  return trioxide::evaluation::evaluate(position, parameters());
}

void push_node(const trioxide::position::Position& position) noexcept {
  if (active_scent) {
    ThreadEvaluator& state = thread_evaluator();
    ensure_bound(state);
    state.scent_evaluator.push_child(*active_scent, position);
    return;
  }
  if (!active_nnue) {
    return;
  }
  ThreadEvaluator& state = thread_evaluator();
  ensure_bound(state);
  state.evaluator.push_child(*active_nnue, position);
}

void pop_node() noexcept {
  if (active_scent) {
    thread_evaluator().scent_evaluator.pop();
    return;
  }
  if (!active_nnue) {
    return;
  }
  thread_evaluator().evaluator.pop();
}

Score evaluate_skeleton(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate_skeleton(position, parameters());
}

bool load_nnue(std::string_view path) {
  if (path.empty() || path == "<empty>") {
    active_nnue.reset();
    active_scent.reset();
    active_nnue_generation.fetch_add(1, std::memory_order_release);
    active_scent_generation.fetch_add(1, std::memory_order_release);
    active_concept_mask.store(0, std::memory_order_relaxed);
    return true;
  }
  if (path == trioxide::nnue::kEmbeddedNetwork) {
    auto embedded = trioxide::nnue::load_embedded();
    if (!embedded.has_value()) {
      return false;
    }
    active_nnue =
        std::make_unique<trioxide::nnue::Network>(std::move(*embedded));
    active_scent.reset();
    active_nnue_generation.fetch_add(1, std::memory_order_release);
    active_scent_generation.fetch_add(1, std::memory_order_release);
    active_concept_mask.store(0, std::memory_order_relaxed);
    return true;
  }
  if (has_scent_magic(path)) {
    std::string error;
    auto network = scent::load(path, &error);
    if (!network.has_value()) {
      return false;
    }
    std::uint32_t parsed_mask = 0;
    if (!parse_concept_mask(*network, concept_mask_names, parsed_mask)) {
      return false;
    }
    active_scent = std::make_unique<scent::Network>(std::move(*network));
    active_nnue.reset();
    active_nnue_generation.fetch_add(1, std::memory_order_release);
    active_scent_generation.fetch_add(1, std::memory_order_release);
    active_concept_mask.store(parsed_mask, std::memory_order_relaxed);
    return true;
  }
  auto network = trioxide::nnue::load(path);
  if (!network.has_value()) {
    return false;
  }
  active_nnue =
      std::make_unique<trioxide::nnue::Network>(std::move(*network));
  active_scent.reset();
  active_nnue_generation.fetch_add(1, std::memory_order_release);
  active_scent_generation.fetch_add(1, std::memory_order_release);
  active_concept_mask.store(0, std::memory_order_relaxed);
  return true;
}

void clear_nnue() noexcept {
  active_nnue.reset();
  active_scent.reset();
  active_nnue_generation.fetch_add(1, std::memory_order_release);
  active_scent_generation.fetch_add(1, std::memory_order_release);
  active_concept_mask.store(0, std::memory_order_relaxed);
}

bool has_nnue() noexcept {
  return active_nnue != nullptr || active_scent != nullptr;
}

void set_concept_mask(std::string_view names) {
  concept_mask_names = trim(names);
  if (concept_mask_names == "<empty>") {
    concept_mask_names.clear();
  }
  if (active_scent) {
    std::uint32_t parsed_mask = 0;
    if (parse_concept_mask(*active_scent, concept_mask_names, parsed_mask)) {
      active_concept_mask.store(parsed_mask, std::memory_order_relaxed);
    } else {
      std::fprintf(stderr, "EvalConceptMask: unknown concept name in '%s'\n",
                   concept_mask_names.c_str());
    }
  }
}

std::string eval_trace(const trioxide::position::Position& position) {
  if (active_scent) {
    ThreadEvaluator& state = thread_evaluator();
    ensure_bound(state);
    const std::uint32_t mask =
        active_concept_mask.load(std::memory_order_relaxed);
    const scent::EvaluationTrace trace =
        state.scent_evaluator.trace(*active_scent, position, mask);
    return scent::format_trace(*active_scent, trace);
  }
  return handcrafted_trace(position);
}

}  // namespace arsenic::eval
