#include "arsenic/eval.hpp"

#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

namespace {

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

  scale_tapered(parameters.bishop_pair_bonus, 5, 4);
  scale_tapered(parameters.doubled_pawn_penalty, 3, 2);
  scale_tapered(parameters.isolated_pawn_penalty, 3, 2);
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_tapered(bonus, 3, 2);
  }
  for (auto& weight : parameters.mobility) {
    scale_tapered(weight, 5, 4);
  }
  // Pawn-safe mobility matched the raw mobility weights in 1200-game A/B
  // samples and scored better than raw mobility; central pawn space adds a
  // small further gain.
  parameters.safe_mobility = parameters.mobility;
  parameters.mobility = {};
  parameters.central_pawn_bonus = {20, 10};
  scale_tapered(parameters.pawn_shield_bonus, 3, 2);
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
  return parameters;
}

const Parameters& parameters() noexcept {
  static const Parameters kParameters = make_parameters();
  return kParameters;
}

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate(position, parameters());
}

}  // namespace arsenic::eval
