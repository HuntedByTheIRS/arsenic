#include "ratsbane/eval.hpp"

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
#include "trioxide/types.hpp"

namespace ratsbane::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

Parameters make_tuned_profile() noexcept;

namespace {

void scale_tapered(TaperedValue& value, int numerator, int denominator) noexcept {
  value.middlegame = value.middlegame * numerator / denominator;
  value.endgame = value.endgame * numerator / denominator;
}

constexpr trioxide::evaluation::PieceSquareTable kPawnEgView = {
    0, 0, 0, 0, 0, 0, 0, 0,
    120, 120, 120, 120, 120, 120, 120, 120,
    60, 60, 60, 60, 60, 60, 60, 60,
    30, 30, 35, 40, 40, 35, 30, 30,
    15, 15, 20, 25, 25, 20, 15, 15,
    8, 8, 10, 15, 15, 10, 8, 8,
    5, 5, 5, 5, 5, 5, 5, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
};

constexpr trioxide::evaluation::PieceSquareTable kKnightEgView = {
    -40, -30, -20, -20, -20, -20, -30, -40,
    -30, -15, 0, 0, 0, 0, -15, -30,
    -20, 0, 15, 20, 20, 15, 0, -20,
    -20, 5, 20, 28, 28, 20, 5, -20,
    -20, 5, 20, 28, 28, 20, 5, -20,
    -20, 0, 15, 20, 20, 15, 0, -20,
    -30, -15, 0, 0, 0, 0, -15, -30,
    -40, -30, -20, -20, -20, -20, -30, -40,
};

constexpr trioxide::evaluation::PieceSquareTable kBishopEgView = {
    -15, -10, -10, -10, -10, -10, -10, -15,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 10, 12, 12, 10, 0, -10,
    -10, 5, 12, 15, 15, 12, 5, -10,
    -10, 5, 12, 15, 15, 12, 5, -10,
    -10, 0, 10, 12, 12, 10, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -15, -10, -10, -10, -10, -10, -10, -15,
};

constexpr trioxide::evaluation::PieceSquareTable kRookEgView = {
    5, 5, 5, 5, 5, 5, 5, 5,
    10, 10, 10, 10, 10, 10, 10, 10,
    5, 5, 5, 5, 5, 5, 5, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 5, 5, 0, 0, 0,
};

constexpr trioxide::evaluation::PieceSquareTable kQueenEgView = {
    -10, -5, -5, 0, 0, -5, -5, -10,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 10, 10, 5, 0, 0,
    0, 0, 5, 10, 10, 5, 0, 0,
    -5, 0, 5, 5, 5, 5, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -10, -5, -5, 0, 0, -5, -5, -10,
};

void scale_percent(TaperedValue& value, int percent) noexcept {
  value.middlegame = value.middlegame * percent / 100;
  value.endgame = value.endgame * percent / 100;
}

struct ExperimentSettings {
  int king_attack_percent = 150;
  int king_stack_percent = 200;
  int mobility_percent = 125;
  int passed_pawn_percent = 150;
  int hanging_piece_percent = 150;
  int tempo_bonus = 14;
  int overload_penalty = 0;
  int eval_profile = 0;
  int king_count_scale = 50;
  int king_escape_scale = 0;
  int tapered_pst = 0;
};

ExperimentSettings settings;

std::string lower_copy(std::string_view text) {
  std::string result(text);
  for (char& character : result) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character - 'A' + 'a');
    }
  }
  return result;
}

// Ratsbane starts from Arsenic's position values and applies stronger
// experimental scales on top. Each scale can be changed at runtime through a
// UCI spin option, so SPSA runs and A/B matches can sweep ideas without a
// rebuild. Shared terms outside the Arsenic profile stay at zero unless an
// experiment turns them on.
Parameters build_parameters(const ExperimentSettings& current) noexcept {
  if (current.eval_profile != 0) {
    Parameters parameters = make_tuned_profile();
    parameters.pawn_cache_tag =
        trioxide::evaluation::parameter_cache_tag(parameters);
    return parameters;
  }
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

  // Experimental multipliers. These are the current candidate values for
  // testing before promotion to Arsenic.
  for (auto& weight : parameters.king_attack_weight) {
    scale_percent(weight, current.king_attack_percent);
  }
  scale_percent(parameters.king_attack_stack_bonus, current.king_stack_percent);
  for (auto& weight : parameters.safe_mobility) {
    scale_percent(weight, current.mobility_percent);
  }
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_percent(bonus, current.passed_pawn_percent);
  }
  for (auto& penalty : parameters.hanging_piece_penalty) {
    scale_percent(penalty, current.hanging_piece_percent);
  }
  parameters.tempo_bonus = current.tempo_bonus;
  parameters.overloaded_defender_penalty = {
      static_cast<Score>(current.overload_penalty),
      static_cast<Score>(current.overload_penalty)};
  static constexpr Score kCountMg[9] = {0, 0, 3, 8, 16, 28, 44, 64, 88};
  static constexpr Score kCountEg[9] = {0, 0, 1, 2, 4, 6, 9, 12, 16};
  for (int count = 0; count < 9; ++count) {
    parameters.king_attacker_count_penalty[count] = {
        static_cast<Score>(kCountMg[count] * current.king_count_scale / 100),
        static_cast<Score>(kCountEg[count] * current.king_count_scale / 100)};
  }
  parameters.king_escape_bonus = {
      static_cast<Score>(4 * current.king_escape_scale / 100),
      static_cast<Score>(2 * current.king_escape_scale / 100)};
  parameters.piece_square_endgame_weight = current.tapered_pst != 0 ? 1 : 0;
  if (current.tapered_pst != 0) {
    const trioxide::evaluation::PieceSquareTable* eg_tables[5] = {
        &kPawnEgView, &kKnightEgView, &kBishopEgView, &kRookEgView,
        &kQueenEgView};
    for (int piece = 0; piece < 5; ++piece) {
      parameters.piece_square_endgame[piece] =
          trioxide::evaluation::make_table_from_view(*eg_tables[piece]);
      for (auto& value : parameters.piece_square_endgame[piece]) {
        value = value * 5 / 4;
      }
    }
  }
  parameters.pawn_cache_tag =
      trioxide::evaluation::parameter_cache_tag(parameters);
  return parameters;
}

Parameters active_parameters = build_parameters(settings);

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

std::unique_ptr<scent::Network> active_scent;
std::atomic<std::uint64_t> active_scent_generation{0};
std::atomic<std::uint32_t> active_concept_mask{0};
std::string concept_mask_names;

struct ScentThreadState {
  scent::IncrementalEvaluator evaluator;
  std::uint64_t seen_generation = 0;
};

ScentThreadState& scent_thread_state() noexcept {
  thread_local ScentThreadState state;
  return state;
}

void bind_scent(ScentThreadState& state) noexcept {
  const std::uint64_t generation =
      active_scent_generation.load(std::memory_order_acquire);
  if (active_scent && state.seen_generation != generation) {
    state.evaluator.bind(*active_scent);
    state.seen_generation = generation;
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

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  if (active_scent) {
    ScentThreadState& state = scent_thread_state();
    bind_scent(state);
    const std::uint32_t mask =
        active_concept_mask.load(std::memory_order_relaxed);
    return static_cast<Score>(
        state.evaluator.evaluate(*active_scent, position, mask));
  }
  return trioxide::evaluation::evaluate(position, active_parameters);
}

Score evaluate_skeleton(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate_skeleton(position, active_parameters);
}

void push_node(const trioxide::position::Position& position) noexcept {
  if (!active_scent) {
    return;
  }
  ScentThreadState& state = scent_thread_state();
  bind_scent(state);
  state.evaluator.push_child(*active_scent, position);
}

void pop_node() noexcept {
  if (!active_scent) {
    return;
  }
  scent_thread_state().evaluator.pop();
}

bool load_network(std::string_view path) {
  if (path.empty() || path == "<empty>") {
    clear_network();
    return true;
  }
  if (!has_scent_magic(path)) {
    return false;
  }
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
  active_scent_generation.fetch_add(1, std::memory_order_release);
  active_concept_mask.store(parsed_mask, std::memory_order_relaxed);
  return true;
}

void clear_network() noexcept {
  active_scent.reset();
  active_concept_mask.store(0, std::memory_order_relaxed);
  active_scent_generation.fetch_add(1, std::memory_order_release);
}

bool has_network() noexcept { return active_scent != nullptr; }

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
    ScentThreadState& state = scent_thread_state();
    bind_scent(state);
    const std::uint32_t mask =
        active_concept_mask.load(std::memory_order_relaxed);
    const scent::EvaluationTrace trace =
        state.evaluator.trace(*active_scent, position, mask);
    return scent::format_trace(*active_scent, trace);
  }
  const trioxide::evaluation::ConceptBreakdown breakdown =
      trioxide::evaluation::evaluate_breakdown(position, active_parameters);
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

void set_experiment_option(std::string_view name, int value) {
  const std::string lowered = lower_copy(name);
  if (lowered == "king attack scale") {
    settings.king_attack_percent = value;
  } else if (lowered == "king attack stack scale") {
    settings.king_stack_percent = value;
  } else if (lowered == "mobility scale") {
    settings.mobility_percent = value;
  } else if (lowered == "passed pawn scale") {
    settings.passed_pawn_percent = value;
  } else if (lowered == "hanging piece scale") {
    settings.hanging_piece_percent = value;
  } else if (lowered == "tempo bonus") {
    settings.tempo_bonus = value;
  } else if (lowered == "overload penalty") {
    settings.overload_penalty = value;
  } else if (lowered == "eval profile") {
    settings.eval_profile = value != 0 ? 1 : 0;
  } else if (lowered == "king count scale") {
    settings.king_count_scale = value;
  } else if (lowered == "king escape scale") {
    settings.king_escape_scale = value;
  } else if (lowered == "tapered pst") {
    settings.tapered_pst = value != 0 ? 1 : 0;
  } else {
    return;
  }
  active_parameters = build_parameters(settings);
  trioxide::evaluation::clear_caches();
}

void reset_experiments() noexcept {
  settings = ExperimentSettings{};
  active_parameters = build_parameters(settings);
  trioxide::evaluation::clear_caches();
}

}  // namespace ratsbane::eval
