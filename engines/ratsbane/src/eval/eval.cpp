#include "ratsbane/eval.hpp"

#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

namespace {

void scale_tapered(TaperedValue& value, int numerator, int denominator) noexcept {
  value.middlegame = value.middlegame * numerator / denominator;
  value.endgame = value.endgame * numerator / denominator;
}

// Ratsbane favors quick tactical decisions, so it flattens the placement
// weights, uses leaner piece values, and weights passed pawns and attacks on
// the king more heavily than slow positional terms.
Parameters make_parameters() noexcept {
  Parameters parameters = trioxide::evaluation::default_parameters();
  parameters.piece_values = {100, 300, 320, 500, 900, 0};
  for (auto& table : parameters.piece_square) {
    for (auto& value : table) {
      value = value / 2;
    }
  }
  for (auto& value : parameters.king_endgame) {
    value = value / 2;
  }

  scale_tapered(parameters.doubled_pawn_penalty, 3, 4);
  scale_tapered(parameters.isolated_pawn_penalty, 3, 4);
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_tapered(bonus, 3, 2);
  }
  scale_tapered(parameters.bishop_pair_bonus, 1, 2);
  for (auto& weight : parameters.mobility) {
    scale_tapered(weight, 1, 2);
  }
  // Pawn-safe mobility scored better than raw mobility in A/B matches.
  parameters.safe_mobility = parameters.mobility;
  parameters.mobility = {};
  scale_tapered(parameters.pawn_shield_bonus, 1, 2);
  for (auto& weight : parameters.king_attack_weight) {
    scale_tapered(weight, 3, 2);
  }
  // Keep the positional terms light to match the flattened placement weights.
  scale_tapered(parameters.rook_open_file_bonus, 1, 4);
  scale_tapered(parameters.rook_semi_open_file_bonus, 1, 4);
  scale_tapered(parameters.rook_seventh_rank_bonus, 1, 4);
  scale_tapered(parameters.knight_outpost_bonus, 1, 4);
  scale_tapered(parameters.king_attack_stack_bonus, 1, 4);
  scale_tapered(parameters.passed_pawn_king_bonus, 1, 4);
  parameters.tempo_bonus = 10;
  // A/B matches at fixed depth favored tempo and rook-behind-passed-pawn for
  // Ratsbane too; the other new terms were left off.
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

}  // namespace ratsbane::eval
