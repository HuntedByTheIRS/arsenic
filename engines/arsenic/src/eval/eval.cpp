#include "arsenic/eval.hpp"

#include <atomic>
#include <memory>
#include <string_view>

#include "trioxide/evaluation.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

namespace {

std::unique_ptr<trioxide::nnue::Network> load_embedded() {
  auto network = trioxide::nnue::load_embedded();
  if (!network.has_value()) {
    return nullptr;
  }
  return std::make_unique<trioxide::nnue::Network>(std::move(*network));
}

std::unique_ptr<trioxide::nnue::Network> active_nnue = load_embedded();
std::atomic<std::uint64_t> active_nnue_generation{1};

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

  // A/B matches at fixed depth favored a larger bishop pair bonus and the
  // unscaled doubled and isolated pawn penalties.
  scale_tapered(parameters.bishop_pair_bonus, 5, 2);
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_tapered(bonus, 3, 2);
  }
  for (auto& weight : parameters.mobility) {
    scale_tapered(weight, 5, 4);
  }
  // Pawn-safe mobility with the same scaled weights scored better than raw
  // mobility on both random and standard opening sets; a lighter pawn shield
  // bonus helped as well.
  parameters.safe_mobility = parameters.mobility;
  parameters.mobility = {};
  scale_tapered(parameters.pawn_shield_bonus, 5, 4);
  for (auto& weight : parameters.king_attack_weight) {
    scale_tapered(weight, 5, 4);
  }
  scale_tapered(parameters.rook_open_file_bonus, 3, 2);
  scale_tapered(parameters.rook_semi_open_file_bonus, 3, 2);
  scale_tapered(parameters.king_attack_stack_bonus, 5, 4);
  // Long games scored better without the seventh-rank bonus, so Arsenic leaves
  // it off and rewards open files instead.
  parameters.rook_seventh_rank_bonus = {};
  parameters.tempo_bonus = 12;
  // A/B matches at fixed depth favored the tempo bonus and rook-behind-passed-pawn
  // term; the other new terms were left off for Arsenic.
  parameters.pawn_threat_penalty = {};
  parameters.connected_pawn_bonus = {};
  parameters.king_open_file_penalty = {};
  // A/B matches favored safer slider mobility, an enemy king proximity
  // penalty for passed pawns, and a threat penalty for undefended pieces.
  using trioxide::types::PieceType;
  parameters.safe_mobility[static_cast<int>(PieceType::Rook)] = {3, 4};
  parameters.safe_mobility[static_cast<int>(PieceType::Queen)] = {2, 3};
  parameters.passed_pawn_enemy_king_penalty = {0, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Knight)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Bishop)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Rook)] = {12, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Queen)] = {15, 15};
  // Fixed-depth and clock A/B screening favored a nonlinear penalty for
  // knights and bishops with almost no safe moves. Rook and queen weights and
  // the king exposure scales were left off after screening.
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
}

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  if (active_nnue) {
    ThreadEvaluator& state = thread_evaluator();
    ensure_bound(state);
    return state.evaluator.evaluate(*active_nnue, position);
  }
  return trioxide::evaluation::evaluate(position, parameters());
}

void push_node(const trioxide::position::Position& position) noexcept {
  if (!active_nnue) {
    return;
  }
  ThreadEvaluator& state = thread_evaluator();
  ensure_bound(state);
  state.evaluator.push_child(*active_nnue, position);
}

void pop_node() noexcept {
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
    active_nnue_generation.fetch_add(1, std::memory_order_release);
    return true;
  }
  if (path == trioxide::nnue::kEmbeddedNetwork) {
    auto embedded = trioxide::nnue::load_embedded();
    if (!embedded.has_value()) {
      return false;
    }
    active_nnue =
        std::make_unique<trioxide::nnue::Network>(std::move(*embedded));
    active_nnue_generation.fetch_add(1, std::memory_order_release);
    return true;
  }
  auto network = trioxide::nnue::load(path);
  if (!network.has_value()) {
    return false;
  }
  active_nnue =
      std::make_unique<trioxide::nnue::Network>(std::move(*network));
  active_nnue_generation.fetch_add(1, std::memory_order_release);
  return true;
}

void clear_nnue() noexcept {
  active_nnue.reset();
  active_nnue_generation.fetch_add(1, std::memory_order_release);
}

bool has_nnue() noexcept {
  return active_nnue != nullptr;
}

}  // namespace arsenic::eval
