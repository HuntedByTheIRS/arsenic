#pragma once

#include <array>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

using PieceSquareTable = std::array<types::Score, 64>;

// A term with separate middlegame and endgame values. The evaluator blends
// them by game phase, where 24 is a full set of non-pawn material.
struct TaperedValue {
  types::Score middlegame{};
  types::Score endgame{};
};

struct Parameters {
  std::array<types::Score, 6> piece_values{};
  std::array<PieceSquareTable, 6> piece_square{};

  // Blends the middlegame king table toward king_endgame as material leaves
  // the board. Zero leaves piece_square untouched, so partially filled
  // parameters keep material and piece-square behavior only.
  types::Score king_endgame_weight{};
  PieceSquareTable king_endgame{};

  // Optional endgame tables for non-king pieces. When the weight is nonzero
  // they blend with piece_square by the same phase as other tapered terms.
  types::Score piece_square_endgame_weight{};
  std::array<PieceSquareTable, 6> piece_square_endgame{};

  types::Score tempo_bonus{};

  TaperedValue bishop_pair_bonus{};
  TaperedValue doubled_pawn_penalty{};
  TaperedValue isolated_pawn_penalty{};
  std::array<TaperedValue, 8> passed_pawn_bonus{};

  std::array<TaperedValue, 6> mobility{};
  // Mobility counted only on squares not attacked by an enemy pawn.
  std::array<TaperedValue, 6> safe_mobility{};
  TaperedValue pawn_shield_bonus{};
  std::array<TaperedValue, 6> king_attack_weight{};

  // Rook placement on open and semi-open files and on the seventh rank.
  TaperedValue rook_open_file_bonus{};
  TaperedValue rook_semi_open_file_bonus{};
  TaperedValue rook_seventh_rank_bonus{};

  // Knight on relative rank 4 to 6, defended by an own pawn, and not
  // attacked by an enemy pawn.
  TaperedValue knight_outpost_bonus{};

  // Extra penalty per attacker beyond the first that reaches the king zone.
  TaperedValue king_attack_stack_bonus{};
  // Extra penalty indexed by total attackers in the king zone (0 to 8).
  std::array<TaperedValue, 9> king_attacker_count_penalty{};
  // Bonus per adjacent king square that is empty and not attacked by the enemy.
  TaperedValue king_escape_bonus{};

  // Penalty per missing safe move below trapped_mobility_threshold for a
  // non-pawn piece, indexed by piece type. Safe moves are destinations not
  // attacked by an enemy pawn, matching safe_mobility. A zero threshold or
  // zero weight disables the term.
  std::array<TaperedValue, 6> trapped_piece_penalty{};
  int trapped_mobility_threshold{};

  // Permille addends that scale the king attack and stack penalties when the
  // king has no own pawn on the three shield files ahead, at least
  // king_attack_exposure_min_attackers enemy pieces attack the king zone.
  // The multiplier starts at 1000 and adds the unavailable shield files times
  // king_attack_missing_shield_scale, king_attack_queen_scale when the enemy
  // has a queen, and king_attack_off_back_rank_scale when the king is off its
  // back rank. Zero scales or a zero minimum leave existing scoring unchanged.
  types::Score king_attack_missing_shield_scale{};
  types::Score king_attack_queen_scale{};
  types::Score king_attack_off_back_rank_scale{};
  int king_attack_exposure_min_attackers{};

  // Bonus per passed pawn scaled by the own king's closeness, from 4 times
  // the weight when adjacent down to zero at distance 5 or more.
  TaperedValue passed_pawn_king_bonus{};

  // Penalty per own piece attacked by an enemy pawn, indexed by the attacked
  // piece type. Kings are excluded.
  std::array<TaperedValue, 6> pawn_threat_penalty{};

  // Bonus per pawn with an own pawn on an adjacent file within one rank.
  TaperedValue connected_pawn_bonus{};

  // Bonus per rook on the same file behind an own passed pawn.
  TaperedValue rook_behind_passed_pawn_bonus{};

  // Penalty per file beside or under the king that has no own pawn.
  TaperedValue king_open_file_penalty{};

  // Bishop on relative rank 4 to 6, defended by an own pawn, and not attacked
  // by an enemy pawn.
  TaperedValue bishop_outpost_bonus{};

  // Penalty per own pawn with no friendly pawn on an adjacent file on the
  // same rank or behind, and whose advance square an enemy pawn attacks.
  TaperedValue backward_pawn_penalty{};

  // Penalty per own passed pawn scaled by the enemy king's closeness, from 4
  // times the weight when adjacent down to zero at distance 5 or more.
  TaperedValue passed_pawn_enemy_king_penalty{};

  // Bonus per own pawn on the central four files from relative rank 4 up.
  TaperedValue central_pawn_bonus{};

  // Bonus per own pawn in the enemy half on a file next to or on the enemy
  // king's file.
  TaperedValue pawn_storm_bonus{};

  // Penalty per own passed pawn whose advance square holds an enemy piece.
  TaperedValue passed_pawn_blockade_penalty{};

  // Penalty per own non-pawn piece attacked by an enemy piece and not
  // defended by an own piece, indexed by the attacked piece type. Pawns and
  // kings are ignored.
  std::array<TaperedValue, 6> hanging_piece_penalty{};

  // Penalty per own piece that is the only defender of two or more friendly
  // pieces under enemy attack. Zero disables the term.
  TaperedValue overloaded_defender_penalty{};

  // Penalty per additional pawn island beyond the first.
  TaperedValue pawn_island_penalty{};

  // Bonus per own pawn directly in front of the king within two ranks.
  TaperedValue king_front_pawn_bonus{};

  // Tempo bonus blended by game phase, added to the side to move.
  TaperedValue tapered_tempo_bonus{};

  // Scales the final side-to-move score by this value over 1000 when nonzero.
  types::Score eval_scale_permille{};

  // Enables the exact king-and-pawn endgame lookup. Off for partially filled
  // parameter sets so callers keep material-only behavior.
  bool enable_kpk_bitbase{};

  // Cached hash of the pawn-related parameters; zero makes the evaluator
  // compute it on demand for partially filled parameter sets.
  std::uint64_t pawn_cache_tag{};
};

// Tables are written with rank 8 first. This flips them into square order,
// where A1 is index 0 and H8 is index 63.
constexpr PieceSquareTable make_table_from_view(PieceSquareTable view) noexcept {
  PieceSquareTable table{};
  for (int index = 0; index < 64; ++index) {
    table[index] = view[index ^ 56];
  }
  return table;
}

const Parameters& default_parameters() noexcept;

types::Score evaluate(const position::Position& position,
                      const Parameters& parameters) noexcept;
types::Score evaluate(const position::Position& position) noexcept;

// SCENT concept buckets. Every handcrafted term belongs to one concept, and
// the eight values sum to the pre-scale handcrafted score from the
// side-to-move perspective. Resolved KPK positions set endgame_override and
// place the lookup value in Endgame with every other concept at zero.
enum class Concept : int {
  Material = 0,
  Pawns,
  Minors,
  Heavies,
  King,
  Activity,
  Tempo,
  Endgame,
  Count,
};
inline constexpr int kConceptCount = static_cast<int>(Concept::Count);
inline constexpr std::array<const char*, kConceptCount> kConceptNames = {
    "material", "pawns", "minors", "heavies",
    "king", "activity", "tempo", "endgame"};

struct ConceptBreakdown {
  std::array<types::Score, kConceptCount> values{};
  bool endgame_override = false;
};

ConceptBreakdown evaluate_breakdown(const position::Position& position,
                                    const Parameters& parameters) noexcept;
ConceptBreakdown evaluate_breakdown(const position::Position& position) noexcept;

// Material plus piece-square tables only, from the side-to-move perspective.
// Used to measure how much positional machinery drives the full evaluation.
types::Score evaluate_skeleton(const position::Position& position,
                               const Parameters& parameters) noexcept;
types::Score evaluate_skeleton(const position::Position& position) noexcept;

// Clears per-thread evaluation caches. Call after changing Parameters.
void clear_caches() noexcept;

// Hashes the evaluation parameters into a cache tag.
std::uint64_t parameter_cache_tag(const Parameters& parameters) noexcept;

// Exact king and pawn versus king lookup. Returns true when the position has
// only kings and one pawn, and fills score from the side-to-move perspective.
bool probe_kpk(const position::Position& position, types::Score& score) noexcept;

}  // namespace trioxide::evaluation
