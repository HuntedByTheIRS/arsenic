#include "trioxide/evaluation.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

namespace {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Score;
using types::Square;

constexpr int kMaxPhase = 24;

constexpr PieceSquareTable kPawnView = {
    0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
    5,   5,   10,  25,  25,  10,  5,   5,
    0,   0,   0,   20,  20,  0,   0,   0,
    5,   -5,  -10, 0,   0,   -10, -5,  5,
    5,   10,  10,  -20, -20, 10,  10,  5,
    0,   0,   0,   0,   0,   0,   0,   0,
};

constexpr PieceSquareTable kKnightView = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0,   0,   0,   0,   -20, -40,
    -30, 0,   10,  15,  15,  10,  0,   -30,
    -30, 5,   15,  20,  20,  15,  5,   -30,
    -30, 0,   15,  20,  20,  15,  0,   -30,
    -30, 5,   10,  15,  15,  10,  5,   -30,
    -40, -20, 0,   5,   5,   0,   -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
};

constexpr PieceSquareTable kBishopView = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0,   0,   0,   0,   0,   0,   -10,
    -10, 0,   5,   10,  10,  5,   0,   -10,
    -10, 5,   5,   10,  10,  5,   5,   -10,
    -10, 0,   10,  10,  10,  10,  0,   -10,
    -10, 10,  10,  10,  10,  10,  10,  -10,
    -10, 5,   0,   0,   0,   0,   5,   -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
};

constexpr PieceSquareTable kRookView = {
    0,  0,  0,  0,  0,  0,  0,  0,
    5,  10, 10, 10, 10, 10, 10, 5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    0,  0,  0,  5,  5,  0,  0,  0,
};

constexpr PieceSquareTable kQueenView = {
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0,   0,   0,  0,  0,   0,   -10,
    -10, 0,   5,   5,  5,  5,   0,   -10,
    -5,  0,   5,   5,  5,  5,   0,   -5,
    0,   0,   5,   5,  5,  5,   0,   -5,
    -10, 5,   5,   5,  5,  5,   0,   -10,
    -10, 0,   5,   0,  0,  0,   0,   -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
};

constexpr PieceSquareTable kKingView = {
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,  0,   0,   0,   0,   20,  20,
    20,  30,  10,  0,   0,   10,  30,  20,
};

constexpr PieceSquareTable kKingEndgameView = {
    -30, -20, -10, -5,  -5,  -10, -20, -30,
    -20, -10, 0,   10,  10,  0,   -10, -20,
    -10, 0,   20,  30,  30,  20,  0,   -10,
    -5,  10,  30,  40,  40,  30,  10,  -5,
    -5,  10,  30,  40,  40,  30,  10,  -5,
    -10, 0,   20,  30,  30,  20,  0,   -10,
    -20, -10, 0,   10,  10,  0,   -10, -20,
    -30, -20, -10, -5,  -5,  -10, -20, -30,
};

constexpr std::array<std::array<Bitboard, 64>, 2> make_passed_masks() noexcept {
  std::array<std::array<Bitboard, 64>, 2> masks{};
  for (int color_index = 0; color_index < 2; ++color_index) {
    const int direction = color_index == 0 ? 1 : -1;
    for (int square = 0; square < 64; ++square) {
      const int file = square & 7;
      const int rank = square >> 3;
      Bitboard mask = 0;
      for (int offset = -1; offset <= 1; ++offset) {
        const int file_index = file + offset;
        if (file_index < 0 || file_index > 7) {
          continue;
        }
        for (int rank_index = rank + direction;
             rank_index >= 0 && rank_index < 8;
             rank_index += direction) {
          mask |= Bitboard{1} << (rank_index * 8 + file_index);
        }
      }
      masks[color_index][square] = mask;
    }
  }
  return masks;
}

constexpr auto kPassedMasks = make_passed_masks();

constexpr std::array<Bitboard, 8> make_adjacent_files() noexcept {
  std::array<Bitboard, 8> masks{};
  for (int file = 0; file < 8; ++file) {
    Bitboard mask = 0;
    if (file > 0) {
      mask |= bitboard::file_bb(file - 1);
    }
    if (file < 7) {
      mask |= bitboard::file_bb(file + 1);
    }
    masks[static_cast<std::size_t>(file)] = mask;
  }
  return masks;
}

constexpr auto kAdjacentFiles = make_adjacent_files();

constexpr std::array<std::array<std::uint8_t, 64>, 64>
make_king_distances() noexcept {
  std::array<std::array<std::uint8_t, 64>, 64> table{};
  for (int a = 0; a < 64; ++a) {
    for (int b = 0; b < 64; ++b) {
      const int file_distance = (a & 7) - (b & 7);
      const int rank_distance = (a >> 3) - (b >> 3);
      const int file_abs = file_distance < 0 ? -file_distance : file_distance;
      const int rank_abs = rank_distance < 0 ? -rank_distance : rank_distance;
      table[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] =
          static_cast<std::uint8_t>(file_abs > rank_abs ? file_abs : rank_abs);
    }
  }
  return table;
}

constexpr auto kKingDistances = make_king_distances();

Parameters make_default_parameters() noexcept {
  Parameters parameters;
  parameters.enable_kpk_bitbase = true;
  parameters.piece_values = {100, 320, 330, 500, 900, 0};
  const int pawn = static_cast<int>(PieceType::Pawn);
  const int knight = static_cast<int>(PieceType::Knight);
  const int bishop = static_cast<int>(PieceType::Bishop);
  const int rook = static_cast<int>(PieceType::Rook);
  const int queen = static_cast<int>(PieceType::Queen);
  const int king = static_cast<int>(PieceType::King);
  parameters.piece_square[pawn] = make_table_from_view(kPawnView);
  parameters.piece_square[knight] = make_table_from_view(kKnightView);
  parameters.piece_square[bishop] = make_table_from_view(kBishopView);
  parameters.piece_square[rook] = make_table_from_view(kRookView);
  parameters.piece_square[queen] = make_table_from_view(kQueenView);
  parameters.piece_square[king] = make_table_from_view(kKingView);

  parameters.king_endgame_weight = 1;
  parameters.king_endgame = make_table_from_view(kKingEndgameView);

  // Keep tempo zero by default so the start position stays exactly even.
  parameters.tempo_bonus = 0;
  parameters.bishop_pair_bonus = {25, 40};
  parameters.doubled_pawn_penalty = {12, 24};
  parameters.isolated_pawn_penalty = {14, 20};
  parameters.passed_pawn_bonus = {{
      {0, 0},     {5, 10},    {10, 20},   {20, 35},
      {35, 60},   {60, 100},  {100, 150}, {0, 0},
  }};

  parameters.mobility[pawn] = {0, 0};
  parameters.mobility[knight] = {4, 4};
  parameters.mobility[bishop] = {3, 4};
  parameters.mobility[rook] = {2, 3};
  parameters.mobility[queen] = {1, 2};
  parameters.mobility[king] = {0, 0};

  parameters.pawn_shield_bonus = {12, 0};
  parameters.king_attack_weight[pawn] = {2, 0};
  parameters.king_attack_weight[knight] = {12, 2};
  parameters.king_attack_weight[bishop] = {8, 2};
  parameters.king_attack_weight[rook] = {14, 3};
  parameters.king_attack_weight[queen] = {20, 5};
  parameters.king_attack_weight[king] = {0, 0};

  parameters.rook_open_file_bonus = {20, 12};
  parameters.rook_semi_open_file_bonus = {10, 6};
  parameters.rook_seventh_rank_bonus = {18, 22};
  parameters.knight_outpost_bonus = {18, 14};
  parameters.king_attack_stack_bonus = {12, 3};
  parameters.passed_pawn_king_bonus = {0, 8};

  parameters.pawn_threat_penalty[pawn] = {0, 0};
  parameters.pawn_threat_penalty[knight] = {18, 10};
  parameters.pawn_threat_penalty[bishop] = {18, 10};
  parameters.pawn_threat_penalty[rook] = {22, 12};
  parameters.pawn_threat_penalty[queen] = {28, 14};
  parameters.pawn_threat_penalty[king] = {0, 0};

  parameters.connected_pawn_bonus = {8, 12};
  parameters.rook_behind_passed_pawn_bonus = {8, 16};
  parameters.king_open_file_penalty = {14, 4};
  return parameters;
}

int game_phase(const position::Position& position) noexcept {
  int phase = 0;
  for (const Color color : {Color::White, Color::Black}) {
    phase += bitboard::popcount(position.pieces(color, PieceType::Knight));
    phase += bitboard::popcount(position.pieces(color, PieceType::Bishop));
    phase += 2 * bitboard::popcount(position.pieces(color, PieceType::Rook));
    phase += 4 * bitboard::popcount(position.pieces(color, PieceType::Queen));
  }
  return phase > kMaxPhase ? kMaxPhase : phase;
}

Score blend(const TaperedValue& value, int phase) noexcept {
  return (value.middlegame * phase + value.endgame * (kMaxPhase - phase)) /
         kMaxPhase;
}

// Phase-blended parameters. Building this once per phase avoids repeating the
// tapered blend arithmetic for every evaluated position.
struct BlendedTerms {
  Score doubled_pawn_penalty;
  Score isolated_pawn_penalty;
  Score passed_pawn_king_bonus;
  Score passed_pawn_enemy_king_penalty;
  Score passed_pawn_blockade_penalty;
  std::array<Score, 8> passed_pawn_bonus;
  Score pawn_island_penalty;
  Score backward_pawn_penalty;
  Score central_pawn_bonus;
  Score pawn_storm_bonus;
  Score connected_pawn_bonus;
  std::array<Score, 6> hanging_piece_penalty;
  Score rook_open_file_bonus;
  Score rook_semi_open_file_bonus;
  Score rook_seventh_rank_bonus;
  Score knight_outpost_bonus;
  Score bishop_outpost_bonus;
  std::array<Score, 6> pawn_threat_penalty;
  std::array<Score, 6> mobility;
  std::array<Score, 6> safe_mobility;
  std::array<Score, 6> trapped_piece_penalty;
  Score rook_behind_passed_pawn_bonus;
  Score pawn_shield_bonus;
  Score king_front_pawn_bonus;
  Score king_open_file_penalty;
  Score king_attack_stack_bonus;
  std::array<Score, 6> king_attack_weight;
  std::array<Score, 9> king_attacker_count_penalty;
  Score king_escape_bonus;
  Score overloaded_defender_penalty;
  Score bishop_pair_bonus;
  Score tapered_tempo_bonus;
};

BlendedTerms make_blended_terms(const Parameters& parameters,
                                int phase) noexcept {
  BlendedTerms terms;
  terms.doubled_pawn_penalty =
      blend(parameters.doubled_pawn_penalty, phase);
  terms.isolated_pawn_penalty =
      blend(parameters.isolated_pawn_penalty, phase);
  terms.passed_pawn_king_bonus =
      blend(parameters.passed_pawn_king_bonus, phase);
  terms.passed_pawn_enemy_king_penalty =
      blend(parameters.passed_pawn_enemy_king_penalty, phase);
  terms.passed_pawn_blockade_penalty =
      blend(parameters.passed_pawn_blockade_penalty, phase);
  for (int rank = 0; rank < 8; ++rank) {
    terms.passed_pawn_bonus[rank] =
        blend(parameters.passed_pawn_bonus[rank], phase);
  }
  terms.pawn_island_penalty = blend(parameters.pawn_island_penalty, phase);
  terms.backward_pawn_penalty = blend(parameters.backward_pawn_penalty, phase);
  terms.central_pawn_bonus = blend(parameters.central_pawn_bonus, phase);
  terms.pawn_storm_bonus = blend(parameters.pawn_storm_bonus, phase);
  terms.connected_pawn_bonus = blend(parameters.connected_pawn_bonus, phase);
  for (int index = 0; index < 6; ++index) {
    terms.hanging_piece_penalty[index] =
        blend(parameters.hanging_piece_penalty[index], phase);
    terms.pawn_threat_penalty[index] =
        blend(parameters.pawn_threat_penalty[index], phase);
    terms.mobility[index] = blend(parameters.mobility[index], phase);
    terms.safe_mobility[index] = blend(parameters.safe_mobility[index], phase);
    terms.trapped_piece_penalty[index] =
        blend(parameters.trapped_piece_penalty[index], phase);
    terms.king_attack_weight[index] =
        blend(parameters.king_attack_weight[index], phase);
  }
  terms.rook_open_file_bonus =
      blend(parameters.rook_open_file_bonus, phase);
  terms.rook_semi_open_file_bonus =
      blend(parameters.rook_semi_open_file_bonus, phase);
  terms.rook_seventh_rank_bonus =
      blend(parameters.rook_seventh_rank_bonus, phase);
  terms.knight_outpost_bonus = blend(parameters.knight_outpost_bonus, phase);
  terms.bishop_outpost_bonus = blend(parameters.bishop_outpost_bonus, phase);
  terms.rook_behind_passed_pawn_bonus =
      blend(parameters.rook_behind_passed_pawn_bonus, phase);
  terms.pawn_shield_bonus = blend(parameters.pawn_shield_bonus, phase);
  terms.king_front_pawn_bonus = blend(parameters.king_front_pawn_bonus, phase);
  terms.king_open_file_penalty =
      blend(parameters.king_open_file_penalty, phase);
  terms.king_attack_stack_bonus =
      blend(parameters.king_attack_stack_bonus, phase);
  for (int count = 0; count < 9; ++count) {
    terms.king_attacker_count_penalty[count] =
        blend(parameters.king_attacker_count_penalty[count], phase);
  }
  terms.king_escape_bonus = blend(parameters.king_escape_bonus, phase);
  terms.overloaded_defender_penalty =
      blend(parameters.overloaded_defender_penalty, phase);
  terms.bishop_pair_bonus = blend(parameters.bishop_pair_bonus, phase);
  terms.tapered_tempo_bonus = blend(parameters.tapered_tempo_bonus, phase);
  return terms;
}

struct BlendCacheEntry {
  std::uint64_t tag = 0;
  BlendedTerms terms{};
};

thread_local std::array<BlendCacheEntry, kMaxPhase + 1> blend_cache{};

int table_index(Color color, Square square) noexcept {
  const int index = static_cast<int>(square);
  return color == Color::White ? index : (index ^ 56);
}

int relative_rank(Color color, Square square) noexcept {
  const int rank = types::rank_of(square);
  return color == Color::White ? rank : 7 - rank;
}

Score pawn_structure_score(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  Score total = 0;
  const Bitboard pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);

  const Score doubled = blended.doubled_pawn_penalty;
  const Score isolated = blended.isolated_pawn_penalty;
  const Score king_support = blended.passed_pawn_king_bonus;
  const Score enemy_king_block = blended.passed_pawn_enemy_king_penalty;
  const Score blockade = blended.passed_pawn_blockade_penalty;
  if (pawns != 0) {
    if (doubled != 0) {
      Bitboard files = pawns;
      files |= files >> 32;
      files |= files >> 16;
      files |= files >> 8;
      const int occupied_files =
          bitboard::popcount(files & Bitboard{0xFF});
      const int doubled_count =
          bitboard::popcount(pawns) - occupied_files;
      total -= doubled * doubled_count;
    }

    const Bitboard enemy_occupied =
        blockade != 0 ? position.occupancy(types::opposite(color)) : 0;
    const int direction = color == Color::White ? 1 : -1;
    const Square king = position.king_square(color);
    const Square enemy_king =
        enemy_king_block != 0
            ? position.king_square(types::opposite(color))
            : Square::None;
    const int color_index = color == Color::White ? 0 : 1;
    Bitboard remaining = pawns;
    while (remaining != 0) {
      const Square square = bitboard::pop_lsb(remaining);
      if (isolated != 0 &&
          (pawns & kAdjacentFiles[static_cast<std::size_t>(
                        types::file_of(square))]) == 0) {
        total -= isolated;
      }
      if ((enemy_pawns & kPassedMasks[color_index][static_cast<int>(square)]) ==
          0) {
        total += blended.passed_pawn_bonus[relative_rank(color, square)];
        if (king != Square::None && king_support != 0) {
          const int distance =
              kKingDistances[static_cast<std::size_t>(king)]
                            [static_cast<std::size_t>(square)];
          if (distance < 5) {
            total += king_support * (5 - distance);
          }
        }
        if (blockade != 0) {
          const int advance_rank = types::rank_of(square) + direction;
          if (advance_rank >= 0 && advance_rank < 8) {
            const Square advance =
                types::make_square(types::file_of(square), advance_rank);
            if ((enemy_occupied & bitboard::square_bb(advance)) != 0) {
              total -= blockade;
            }
          }
        }
        if (enemy_king != Square::None && enemy_king_block != 0) {
          const int distance =
              kKingDistances[static_cast<std::size_t>(enemy_king)]
                            [static_cast<std::size_t>(square)];
          if (distance < 5) {
            total -= enemy_king_block * (5 - distance);
          }
        }
      }
    }
  }
  return total;
}

Score pawn_island_score(const position::Position& position, Color color,
                        const BlendedTerms& blended) noexcept {
  const Score penalty = blended.pawn_island_penalty;
  if (penalty == 0) {
    return 0;
  }
  const Bitboard pawns = position.pieces(color, PieceType::Pawn);
  int islands = 0;
  bool previous = false;
  for (int file = 0; file < 8; ++file) {
    const bool present = (pawns & bitboard::file_bb(file)) != 0;
    if (present && !previous) {
      ++islands;
    }
    previous = present;
  }
  if (islands <= 1) {
    return 0;
  }
  return -penalty * static_cast<Score>(islands - 1);
}

struct EvalContext {
  Bitboard occupied = 0;
  std::array<Bitboard, 2> pawn_attacks{};
  std::array<Bitboard, 2> attacks{};
  // Attack bitboard of the piece standing on each occupied square. Filled
  // once per evaluation so mobility, king safety, and defender terms do not
  // recompute slider attacks.
  std::array<Bitboard, 64> piece_attacks;
};

EvalContext make_eval_context(const position::Position& position) noexcept {
  EvalContext context;
  context.occupied = position.occupancy();
  for (int color_index = 0; color_index < 2; ++color_index) {
    const Color color =
        color_index == 0 ? Color::White : Color::Black;
    Bitboard attacks = 0;
    Bitboard pawns = position.pieces(color, PieceType::Pawn);
    while (pawns != 0) {
      const Square square = bitboard::pop_lsb(pawns);
      const Bitboard piece_attack = attack::pawn_attacks(color, square);
      context.piece_attacks[static_cast<std::size_t>(square)] = piece_attack;
      attacks |= piece_attack;
    }
    context.pawn_attacks[static_cast<std::size_t>(color_index)] = attacks;
    Bitboard knights = position.pieces(color, PieceType::Knight);
    while (knights != 0) {
      const Square square = bitboard::pop_lsb(knights);
      const Bitboard piece_attack = attack::knight_attacks(square);
      context.piece_attacks[static_cast<std::size_t>(square)] = piece_attack;
      attacks |= piece_attack;
    }
    Bitboard bishops = position.pieces(color, PieceType::Bishop);
    while (bishops != 0) {
      const Square square = bitboard::pop_lsb(bishops);
      const Bitboard piece_attack =
          attack::bishop_attacks(square, context.occupied);
      context.piece_attacks[static_cast<std::size_t>(square)] = piece_attack;
      attacks |= piece_attack;
    }
    Bitboard rooks = position.pieces(color, PieceType::Rook);
    while (rooks != 0) {
      const Square square = bitboard::pop_lsb(rooks);
      const Bitboard piece_attack =
          attack::rook_attacks(square, context.occupied);
      context.piece_attacks[static_cast<std::size_t>(square)] = piece_attack;
      attacks |= piece_attack;
    }
    Bitboard queens = position.pieces(color, PieceType::Queen);
    while (queens != 0) {
      const Square square = bitboard::pop_lsb(queens);
      const Bitboard piece_attack =
          attack::queen_attacks(square, context.occupied);
      context.piece_attacks[static_cast<std::size_t>(square)] = piece_attack;
      attacks |= piece_attack;
    }
    const Square king = position.king_square(color);
    if (king != Square::None) {
      const Bitboard piece_attack = attack::king_attacks(king);
      context.piece_attacks[static_cast<std::size_t>(king)] = piece_attack;
      attacks |= piece_attack;
    }
    context.attacks[static_cast<std::size_t>(color_index)] = attacks;
  }
  return context;
}

struct HangingScores {
  Score minors = 0;
  Score heavies = 0;
};

HangingScores hanging_piece_score(const position::Position& position,
                                  Color color, const BlendedTerms& blended,
                                  const EvalContext& context) noexcept {
  Score penalties[5] = {};
  bool any = false;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    penalties[index] = blended.hanging_piece_penalty[index];
    if (penalties[index] != 0) {
      any = true;
    }
  }
  if (!any) {
    return {};
  }
  const Bitboard enemy_attacks =
      context.attacks[static_cast<std::size_t>(types::opposite(color))];
  const Bitboard own_attacks =
      context.attacks[static_cast<std::size_t>(color)];
  HangingScores scores;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    if (penalties[index] == 0) {
      continue;
    }
    const auto type = static_cast<PieceType>(index);
    Bitboard pieces = position.pieces(color, type);
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const Bitboard square_mask = bitboard::square_bb(square);
      if ((enemy_attacks & square_mask) != 0 &&
          (own_attacks & square_mask) == 0) {
        if (index <= static_cast<int>(PieceType::Bishop)) {
          scores.minors -= penalties[index];
        } else {
          scores.heavies -= penalties[index];
        }
      }
    }
  }
  return scores;
}

Score rook_placement_score(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  const Score open = blended.rook_open_file_bonus;
  const Score semi = blended.rook_semi_open_file_bonus;
  const Score seventh = blended.rook_seventh_rank_bonus;
  if (open == 0 && semi == 0 && seventh == 0) {
    return 0;
  }
  Score total = 0;
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);
  Bitboard rooks = position.pieces(color, PieceType::Rook);
  while (rooks != 0) {
    const Square square = bitboard::pop_lsb(rooks);
    if (open != 0 || semi != 0) {
      const Bitboard file_mask = bitboard::file_bb(types::file_of(square));
      if ((own_pawns & file_mask) == 0) {
        total += (enemy_pawns & file_mask) == 0 ? open : semi;
      }
    }
    if (seventh != 0 && relative_rank(color, square) == 6) {
      total += seventh;
    }
  }
  return total;
}

Score knight_outpost_score(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  const Score bonus = blended.knight_outpost_bonus;
  if (bonus == 0) {
    return 0;
  }
  Score total = 0;
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);
  Bitboard knights = position.pieces(color, PieceType::Knight);
  while (knights != 0) {
    const Square square = bitboard::pop_lsb(knights);
    const int rank = relative_rank(color, square);
    if (rank < 3 || rank > 5) {
      continue;
    }
    const Bitboard defenders =
        attack::pawn_attacks(types::opposite(color), square) & own_pawns;
    if (defenders == 0) {
      continue;
    }
    const Bitboard attackers =
        attack::pawn_attacks(color, square) & enemy_pawns;
    if (attackers != 0) {
      continue;
    }
    total += bonus;
  }
  return total;
}

Score bishop_outpost_score(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  const Score bonus = blended.bishop_outpost_bonus;
  if (bonus == 0) {
    return 0;
  }
  Score total = 0;
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);
  Bitboard bishops = position.pieces(color, PieceType::Bishop);
  while (bishops != 0) {
    const Square square = bitboard::pop_lsb(bishops);
    const int rank = relative_rank(color, square);
    if (rank < 3 || rank > 5) {
      continue;
    }
    const Bitboard defenders =
        attack::pawn_attacks(types::opposite(color), square) & own_pawns;
    if (defenders == 0) {
      continue;
    }
    const Bitboard attackers =
        attack::pawn_attacks(color, square) & enemy_pawns;
    if (attackers != 0) {
      continue;
    }
    total += bonus;
  }
  return total;
}

Score backward_pawn_score(const position::Position& position, Color color,
                          const BlendedTerms& blended) noexcept {
  const Score penalty = blended.backward_pawn_penalty;
  if (penalty == 0) {
    return 0;
  }
  Score total = 0;
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);
  const int direction = color == Color::White ? 1 : -1;
  Bitboard remaining = own_pawns;
  while (remaining != 0) {
    const Square square = bitboard::pop_lsb(remaining);
    const int file = types::file_of(square);
    const int rank = types::rank_of(square);
    const int advance_rank = rank + direction;
    if (advance_rank < 0 || advance_rank > 7) {
      continue;
    }
    Bitboard adjacent_files = 0;
    if (file > 0) {
      adjacent_files |= bitboard::file_bb(file - 1);
    }
    if (file < 7) {
      adjacent_files |= bitboard::file_bb(file + 1);
    }
    const Bitboard neighbors = own_pawns & adjacent_files;
    if (neighbors == 0) {
      continue;
    }
    const Square advance = types::make_square(file, advance_rank);
    const Bitboard pawn_attackers =
        attack::pawn_attacks(color, advance) & enemy_pawns;
    if (pawn_attackers == 0) {
      continue;
    }
    const int relative = relative_rank(color, square);
    bool has_defender = false;
    Bitboard other = neighbors;
    while (other != 0) {
      const Square neighbor = bitboard::pop_lsb(other);
      if (relative_rank(color, neighbor) <= relative) {
        has_defender = true;
        break;
      }
    }
    if (!has_defender) {
      total -= penalty;
    }
  }
  return total;
}

Score central_pawn_score(const position::Position& position, Color color,
                         const BlendedTerms& blended) noexcept {
  const Score bonus = blended.central_pawn_bonus;
  if (bonus == 0) {
    return 0;
  }
  Score total = 0;
  Bitboard pawns = position.pieces(color, PieceType::Pawn);
  while (pawns != 0) {
    const Square square = bitboard::pop_lsb(pawns);
    const int file = types::file_of(square);
    if (file < 2 || file > 5) {
      continue;
    }
    if (relative_rank(color, square) >= 3) {
      total += bonus;
    }
  }
  return total;
}

Score pawn_storm_score(const position::Position& position, Color color,
                       const BlendedTerms& blended) noexcept {
  const Score bonus = blended.pawn_storm_bonus;
  if (bonus == 0) {
    return 0;
  }
  const Square enemy_king = position.king_square(types::opposite(color));
  if (enemy_king == Square::None) {
    return 0;
  }
  const int enemy_king_file = types::file_of(enemy_king);
  Score total = 0;
  Bitboard pawns = position.pieces(color, PieceType::Pawn);
  while (pawns != 0) {
    const Square square = bitboard::pop_lsb(pawns);
    if (relative_rank(color, square) < 4) {
      continue;
    }
    if (std::abs(types::file_of(square) - enemy_king_file) <= 1) {
      total += bonus;
    }
  }
  return total;
}

Score pawn_threat_score(const position::Position& position, Color color,
                        const BlendedTerms& blended,
                        const EvalContext& context) noexcept {
  Score penalties[5] = {};
  bool any = false;
  for (int index = static_cast<int>(PieceType::Pawn);
       index < static_cast<int>(PieceType::King); ++index) {
    penalties[index] = blended.pawn_threat_penalty[index];
    if (penalties[index] != 0) {
      any = true;
    }
  }
  if (!any) {
    return 0;
  }
  const Bitboard attacked_squares =
      context.pawn_attacks[static_cast<std::size_t>(types::opposite(color))];
  if (attacked_squares == 0) {
    return 0;
  }
  Score total = 0;
  for (int index = static_cast<int>(PieceType::Pawn);
       index < static_cast<int>(PieceType::King); ++index) {
    if (penalties[index] == 0) {
      continue;
    }
    const auto type = static_cast<PieceType>(index);
    total -= penalties[index] *
             static_cast<Score>(
                 bitboard::popcount(position.pieces(color, type) &
                                    attacked_squares));
  }
  return total;
}

Score connected_pawn_score(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  const Score bonus = blended.connected_pawn_bonus;
  if (bonus == 0) {
    return 0;
  }
  const Bitboard pawns = position.pieces(color, PieceType::Pawn);
  Bitboard remaining = pawns;
  Score total = 0;
  while (remaining != 0) {
    const Square square = bitboard::pop_lsb(remaining);
    const int file = types::file_of(square);
    const int rank = types::rank_of(square);
    Bitboard adjacent = 0;
    if (file > 0) {
      adjacent |= bitboard::file_bb(file - 1);
    }
    if (file < 7) {
      adjacent |= bitboard::file_bb(file + 1);
    }
    const Bitboard neighbors = pawns & adjacent;
    if (neighbors == 0) {
      continue;
    }
    Bitboard nearby_ranks = bitboard::rank_bb(rank);
    if (rank > 0) {
      nearby_ranks |= bitboard::rank_bb(rank - 1);
    }
    if (rank < 7) {
      nearby_ranks |= bitboard::rank_bb(rank + 1);
    }
    if ((neighbors & nearby_ranks) != 0) {
      total += bonus;
    }
  }
  return total;
}

Score rook_behind_passed_pawn_score(const position::Position& position,
                                    Color color,
                                    const BlendedTerms& blended) noexcept {
  const Score bonus = blended.rook_behind_passed_pawn_bonus;
  if (bonus == 0) {
    return 0;
  }
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);
  const int color_index = color == Color::White ? 0 : 1;
  Score total = 0;
  Bitboard rooks = position.pieces(color, PieceType::Rook);
  while (rooks != 0) {
    const Square rook = bitboard::pop_lsb(rooks);
    const int rook_rank = relative_rank(color, rook);
    Bitboard pawns = own_pawns & bitboard::file_bb(types::file_of(rook));
    while (pawns != 0) {
      const Square pawn = bitboard::pop_lsb(pawns);
      if (relative_rank(color, pawn) <= rook_rank) {
        continue;
      }
      if ((enemy_pawns & kPassedMasks[color_index][static_cast<int>(pawn)]) ==
          0) {
        total += bonus;
        break;
      }
    }
  }
  return total;
}

struct MobilityScores {
  Score activity = 0;
  Score minors = 0;
  Score heavies = 0;
};

MobilityScores mobility_score(const position::Position& position,
                              Color color, const Parameters& parameters,
                              const BlendedTerms& blended,
                              const EvalContext& context) noexcept {
  MobilityScores scores;
  const Bitboard own_occupied = position.occupancy(color);
  const int trapped_threshold = parameters.trapped_mobility_threshold;
  bool need_safe = false;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    if (blended.safe_mobility[index] != 0 ||
        (trapped_threshold > 0 &&
         blended.trapped_piece_penalty[index] != 0)) {
      need_safe = true;
      break;
    }
  }
  if (!need_safe) {
    for (int index = static_cast<int>(PieceType::Knight);
         index <= static_cast<int>(PieceType::Queen); ++index) {
      const Score weight = blended.mobility[index];
      if (weight == 0) {
        continue;
      }
      Bitboard pieces = position.pieces(color, static_cast<PieceType>(index));
      while (pieces != 0) {
        const Square square = bitboard::pop_lsb(pieces);
        const Bitboard moves =
            context.piece_attacks[static_cast<std::size_t>(square)] &
            ~own_occupied;
        scores.activity += weight * static_cast<Score>(bitboard::popcount(moves));
      }
    }
    return scores;
  }
  const Bitboard enemy_pawn_attacks =
      context.pawn_attacks[static_cast<std::size_t>(types::opposite(color))];
  const auto accumulate = [&](PieceType type) noexcept {
    const int index = static_cast<int>(type);
    const Score weight = blended.mobility[index];
    const Score safe_weight = blended.safe_mobility[index];
    const Score trapped_weight =
        trapped_threshold > 0 ? blended.trapped_piece_penalty[index] : 0;
    if (weight == 0 && safe_weight == 0 && trapped_weight == 0) {
      return;
    }
    Score& trapped_sink =
        index <= static_cast<int>(PieceType::Bishop) ? scores.minors
                                                     : scores.heavies;
    Bitboard pieces = position.pieces(color, type);
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const Bitboard attacks =
          context.piece_attacks[static_cast<std::size_t>(square)];
      const Bitboard moves = attacks & ~own_occupied;
      if (weight != 0 || trapped_weight != 0) {
        const Score moves_count =
            static_cast<Score>(bitboard::popcount(moves));
        if (weight != 0) {
          scores.activity += weight * moves_count;
        }
        if (trapped_weight != 0 && moves_count <= 3) {
          const Bitboard safe_moves = moves & ~enemy_pawn_attacks;
          const Score safe_count =
              static_cast<Score>(bitboard::popcount(safe_moves));
          if (safe_weight != 0) {
            scores.activity += safe_weight * safe_count;
          }
          if (safe_count < trapped_threshold) {
            trapped_sink -= trapped_weight * (trapped_threshold - safe_count);
          }
        } else if (safe_weight != 0) {
          scores.activity += safe_weight * static_cast<Score>(
              bitboard::popcount(moves & ~enemy_pawn_attacks));
        }
      } else if (safe_weight != 0) {
        scores.activity += safe_weight * static_cast<Score>(
            bitboard::popcount(moves & ~enemy_pawn_attacks));
      }
    }
  };
  accumulate(PieceType::Knight);
  accumulate(PieceType::Bishop);
  accumulate(PieceType::Rook);
  accumulate(PieceType::Queen);
  return scores;
}

Score king_safety_score(const position::Position& position, Color color,
                        const Parameters& parameters,
                        const BlendedTerms& blended,
                        const EvalContext& context) noexcept {
  const Square king = position.king_square(color);
  if (king == Square::None) {
    return 0;
  }
  Score total = 0;

  const Score shield = blended.pawn_shield_bonus;
  const bool exposure_scales =
      parameters.king_attack_missing_shield_scale != 0 ||
      parameters.king_attack_queen_scale != 0 ||
      parameters.king_attack_off_back_rank_scale != 0;
  const bool need_shield_files = shield != 0 || exposure_scales;
  int shield_files = 0;
  int available_shield_files = 0;
  if (need_shield_files) {
    const Bitboard pawns = position.pieces(color, PieceType::Pawn);
    const int direction = color == Color::White ? 1 : -1;
    const int king_file = types::file_of(king);
    const int king_rank = types::rank_of(king);
    for (int offset = -1; offset <= 1; ++offset) {
      const int file = king_file + offset;
      if (file < 0 || file > 7) {
        continue;
      }
      ++available_shield_files;
      bool has_shield = false;
      for (int step = 1; step <= 2; ++step) {
        const int rank = king_rank + direction * step;
        if (rank < 0 || rank > 7) {
          continue;
        }
        if ((pawns & bitboard::square_bb(types::make_square(file, rank))) != 0) {
          has_shield = true;
          break;
        }
      }
      if (has_shield) {
        ++shield_files;
        total += shield;
      }
    }
  }

  const Score front_pawn = blended.king_front_pawn_bonus;
  if (front_pawn != 0) {
    const Bitboard pawns = position.pieces(color, PieceType::Pawn);
    const int direction = color == Color::White ? 1 : -1;
    const int file = types::file_of(king);
    const int king_rank = types::rank_of(king);
    for (int step = 1; step <= 2; ++step) {
      const int rank = king_rank + direction * step;
      if (rank < 0 || rank > 7) {
        continue;
      }
      if ((pawns & bitboard::square_bb(types::make_square(file, rank))) != 0) {
        total += front_pawn;
        break;
      }
    }
  }

  const Score open_file = blended.king_open_file_penalty;
  if (open_file != 0) {
    const Bitboard pawns = position.pieces(color, PieceType::Pawn);
    const int king_file = types::file_of(king);
    for (int offset = -1; offset <= 1; ++offset) {
      const int file = king_file + offset;
      if (file < 0 || file > 7) {
        continue;
      }
      if ((pawns & bitboard::file_bb(file)) == 0) {
        total -= open_file;
      }
    }
  }

  const Bitboard king_zone =
      attack::king_attacks(king) | bitboard::square_bb(king);
  const Color enemy = types::opposite(color);
  const Score stack = blended.king_attack_stack_bonus;
  Score attack_penalty = 0;
  int attackers = 0;
  for (int index = static_cast<int>(PieceType::Pawn);
       index < static_cast<int>(PieceType::King); ++index) {
    const Score weight = blended.king_attack_weight[index];
    if (weight == 0 && stack == 0) {
      continue;
    }
    const auto type = static_cast<PieceType>(index);
    Bitboard pieces = position.pieces(enemy, type);
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const Bitboard attacks =
          context.piece_attacks[static_cast<std::size_t>(square)];
      if ((attacks & king_zone) != 0) {
        ++attackers;
        attack_penalty += weight;
      }
    }
  }
  if (attackers > 1) {
    attack_penalty += stack * (attackers - 1);
  }
  const int clamp_attackers = attackers > 8 ? 8 : attackers;
  attack_penalty += blended.king_attacker_count_penalty[clamp_attackers];
  const Score escape = blended.king_escape_bonus;
  if (escape != 0) {
    const Bitboard own_occupied = position.occupancy(color);
    const Bitboard enemy_attacks =
        context.attacks[static_cast<std::size_t>(enemy)];
    const int safe_escapes = bitboard::popcount(
        attack::king_attacks(king) & ~own_occupied & ~enemy_attacks);
    total += escape * static_cast<Score>(safe_escapes);
  }
  if (attackers > 0 && exposure_scales && shield_files == 0 &&
      attackers >= parameters.king_attack_exposure_min_attackers) {
    types::Score multiplier = 1000;
    const int missing_shield_files = available_shield_files - shield_files;
    multiplier += static_cast<types::Score>(missing_shield_files) *
                  parameters.king_attack_missing_shield_scale;
    if (position.pieces(enemy, PieceType::Queen) != 0) {
      multiplier += parameters.king_attack_queen_scale;
    }
    if (relative_rank(color, king) > 0) {
      multiplier += parameters.king_attack_off_back_rank_scale;
    }
    if (multiplier < 0) {
      multiplier = 0;
    }
    attack_penalty = attack_penalty * multiplier / 1000;
  }
  total -= attack_penalty;
  return total;
}

Score overloaded_defender_score(const position::Position& position,
                                Color color, const BlendedTerms& blended,
                                const EvalContext& context) noexcept {
  const Score penalty = blended.overloaded_defender_penalty;
  if (penalty == 0) {
    return 0;
  }
  const Color enemy = types::opposite(color);
  const Bitboard enemy_attacks =
      context.attacks[static_cast<std::size_t>(enemy)];
  Bitboard friendly = 0;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    friendly |= position.pieces(color, static_cast<PieceType>(index));
  }
  const Bitboard targets_mask = friendly & enemy_attacks;
  if (targets_mask == 0) {
    return 0;
  }
  Score total = 0;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    const auto type = static_cast<PieceType>(index);
    Bitboard pieces = position.pieces(color, type);
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const Bitboard attacks =
          context.piece_attacks[static_cast<std::size_t>(square)];
      const int defended =
          bitboard::popcount(attacks & targets_mask);
      if (defended >= 2) {
        total -= penalty * static_cast<Score>(defended - 1);
      }
    }
  }
  return total;
}

struct PawnCacheEntry {
  std::uint64_t key = 0;
  Score scores[2] = {0, 0};
};

thread_local std::array<PawnCacheEntry, 16384> pawn_cache{};

std::uint64_t pawn_parameters_hash(const Parameters& parameters) noexcept {
  std::uint64_t hash = 1469598103934665603ULL;
  const auto add = [&hash](types::Score value) noexcept {
    hash ^= static_cast<std::uint16_t>(value);
    hash *= 1099511628211ULL;
  };
  const auto add_tapered = [&add](const TaperedValue& value) noexcept {
    add(value.middlegame);
    add(value.endgame);
  };
  add_tapered(parameters.doubled_pawn_penalty);
  add_tapered(parameters.isolated_pawn_penalty);
  for (const TaperedValue& bonus : parameters.passed_pawn_bonus) {
    add_tapered(bonus);
  }
  add_tapered(parameters.passed_pawn_king_bonus);
  add_tapered(parameters.passed_pawn_enemy_king_penalty);
  add_tapered(parameters.pawn_island_penalty);
  add_tapered(parameters.backward_pawn_penalty);
  add_tapered(parameters.central_pawn_bonus);
  add_tapered(parameters.pawn_storm_bonus);
  add_tapered(parameters.connected_pawn_bonus);
  return hash;
}

struct TaperedPstCache {
  std::array<std::uint64_t, kMaxPhase + 1> tags{};
  std::array<std::array<std::array<Score, 64>, 6>, kMaxPhase + 1> tables{};
};

thread_local TaperedPstCache pst_cache{};

void fill_pst_tables(const Parameters& parameters, int phase,
                     std::array<std::array<Score, 64>, 6>& tables) noexcept {
  for (int index = 0; index < 6; ++index) {
    const bool king = index == static_cast<int>(PieceType::King);
    const Score weight = king ? parameters.king_endgame_weight
                              : parameters.piece_square_endgame_weight;
    if (weight == 0) {
      tables[index] = parameters.piece_square[index];
      continue;
    }
    const PieceSquareTable& endgame = king ? parameters.king_endgame
                                           : parameters.piece_square_endgame[index];
    for (int square = 0; square < 64; ++square) {
      const Score middlegame = parameters.piece_square[index][square];
      tables[index][square] =
          middlegame + (endgame[square] - middlegame) * (kMaxPhase - phase) *
                           weight / kMaxPhase;
    }
  }
}

std::uint64_t pawn_cache_key(const position::Position& position,
                             int phase,
                             std::uint64_t tag) noexcept {
  std::uint64_t key = position.pieces(Color::White, PieceType::Pawn) *
                      0x9E3779B97F4A7C15ULL;
  key ^= position.pieces(Color::Black, PieceType::Pawn) *
         0xC2B2AE3D27D4EB4FULL;
  const std::uint64_t white_king =
      static_cast<std::uint64_t>(position.king_square(Color::White));
  const std::uint64_t black_king =
      static_cast<std::uint64_t>(position.king_square(Color::Black));
  key ^= (white_king << 3) ^ (black_king << 11) ^
         (static_cast<std::uint64_t>(phase) << 19);
  key ^= tag * 0xD6E8FEB86659FD93ULL;
  key ^= key >> 30;
  key *= 0xBF58476D1CE4E5B9ULL;
  key ^= key >> 27;
  key *= 0x94D049BB133111EBULL;
  key ^= key >> 31;
  return key;
}

Score pawn_terms_for_color(const position::Position& position, Color color,
                           const BlendedTerms& blended) noexcept {
  Score total = 0;
  total += pawn_structure_score(position, color, blended);
  if (blended.pawn_island_penalty != 0) {
    total += pawn_island_score(position, color, blended);
  }
  if (blended.backward_pawn_penalty != 0) {
    total += backward_pawn_score(position, color, blended);
  }
  if (blended.central_pawn_bonus != 0) {
    total += central_pawn_score(position, color, blended);
  }
  if (blended.pawn_storm_bonus != 0) {
    total += pawn_storm_score(position, color, blended);
  }
  if (blended.connected_pawn_bonus != 0) {
    total += connected_pawn_score(position, color, blended);
  }
  return total;
}

std::array<Score, 2> cached_pawn_terms(const position::Position& position,
                                       const Parameters& parameters,
                                       int phase,
                                       const BlendedTerms& blended) noexcept {
  const Score blockade = blended.passed_pawn_blockade_penalty;
  if (blockade != 0) {
    return {pawn_terms_for_color(position, Color::White, blended),
            pawn_terms_for_color(position, Color::Black, blended)};
  }
  const std::uint64_t tag =
      parameters.pawn_cache_tag != 0 ? parameters.pawn_cache_tag
                                     : pawn_parameters_hash(parameters);
  const std::uint64_t key = pawn_cache_key(position, phase, tag);
  const std::size_t slot = static_cast<std::size_t>(key) & (pawn_cache.size() - 1);
  if (key != 0 && pawn_cache[slot].key == key) {
    return {pawn_cache[slot].scores[0], pawn_cache[slot].scores[1]};
  }
  std::array<Score, 2> scores = {
      pawn_terms_for_color(position, Color::White, blended),
      pawn_terms_for_color(position, Color::Black, blended)};
  if (key != 0) {
    pawn_cache[slot].key = key;
    pawn_cache[slot].scores[0] = scores[0];
    pawn_cache[slot].scores[1] = scores[1];
  }
  return scores;
}

std::array<Score, kConceptCount> score_for_color(
    const position::Position& position, Color color,
    const Parameters& parameters, const BlendedTerms& blended,
    const EvalContext& context, Score pawn_terms,
    const std::array<std::array<Score, 64>, 6>& pst) noexcept {
  std::array<Score, kConceptCount> scores{};
  for (int index = 0; index < 6; ++index) {
    const auto type = static_cast<PieceType>(index);
    int concept_index = static_cast<int>(Concept::King);
    if (type == PieceType::Pawn) {
      concept_index = static_cast<int>(Concept::Pawns);
    } else if (type == PieceType::Knight || type == PieceType::Bishop) {
      concept_index = static_cast<int>(Concept::Minors);
    } else if (type == PieceType::Rook || type == PieceType::Queen) {
      concept_index = static_cast<int>(Concept::Heavies);
    }
    Bitboard pieces = position.pieces(color, type);
    scores[static_cast<std::size_t>(Concept::Material)] +=
        parameters.piece_values[index] *
        static_cast<Score>(bitboard::popcount(pieces));
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const int table = table_index(color, square);
      scores[static_cast<std::size_t>(concept_index)] +=
          pst[static_cast<std::size_t>(index)]
             [static_cast<std::size_t>(table)];
    }
  }

  if (bitboard::popcount(position.pieces(color, PieceType::Bishop)) >= 2 &&
      blended.bishop_pair_bonus != 0) {
    scores[static_cast<std::size_t>(Concept::Minors)] +=
        blended.bishop_pair_bonus;
  }
  scores[static_cast<std::size_t>(Concept::Pawns)] += pawn_terms;

  const MobilityScores mobility =
      mobility_score(position, color, parameters, blended, context);
  scores[static_cast<std::size_t>(Concept::Activity)] += mobility.activity;
  scores[static_cast<std::size_t>(Concept::Minors)] += mobility.minors;
  scores[static_cast<std::size_t>(Concept::Heavies)] += mobility.heavies;

  scores[static_cast<std::size_t>(Concept::King)] +=
      king_safety_score(position, color, parameters, blended, context);
  scores[static_cast<std::size_t>(Concept::Heavies)] +=
      rook_placement_score(position, color, blended);
  if (blended.knight_outpost_bonus != 0) {
    scores[static_cast<std::size_t>(Concept::Minors)] +=
        knight_outpost_score(position, color, blended);
  }
  if (blended.bishop_outpost_bonus != 0) {
    scores[static_cast<std::size_t>(Concept::Minors)] +=
        bishop_outpost_score(position, color, blended);
  }
  scores[static_cast<std::size_t>(Concept::Pawns)] +=
      pawn_threat_score(position, color, blended, context);

  const HangingScores hanging =
      hanging_piece_score(position, color, blended, context);
  scores[static_cast<std::size_t>(Concept::Minors)] += hanging.minors;
  scores[static_cast<std::size_t>(Concept::Heavies)] += hanging.heavies;

  if (blended.overloaded_defender_penalty != 0) {
    scores[static_cast<std::size_t>(Concept::Activity)] +=
        overloaded_defender_score(position, color, blended, context);
  }
  if (blended.rook_behind_passed_pawn_bonus != 0) {
    scores[static_cast<std::size_t>(Concept::Heavies)] +=
        rook_behind_passed_pawn_score(position, color, blended);
  }
  return scores;
}

}  // namespace

std::uint64_t parameter_cache_tag(const Parameters& parameters) noexcept {
  std::uint64_t hash = pawn_parameters_hash(parameters) | 1ULL;
  const auto mix = [&hash](std::uint64_t value) noexcept {
    hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 6) + (hash >> 2);
  };
  for (const Score value : parameters.piece_values) {
    mix(static_cast<std::uint16_t>(value));
  }
  mix(static_cast<std::uint16_t>(parameters.king_endgame_weight));
  mix(static_cast<std::uint16_t>(parameters.piece_square_endgame_weight));
  for (int piece = 0; piece < 6; ++piece) {
    for (const Score value : parameters.piece_square[piece]) {
      mix(static_cast<std::uint16_t>(value));
    }
  }
  for (const Score value : parameters.king_endgame) {
    mix(static_cast<std::uint16_t>(value));
  }
  for (int piece = 0; piece < 6; ++piece) {
    for (const Score value : parameters.piece_square_endgame[piece]) {
      mix(static_cast<std::uint16_t>(value));
    }
  }
  const auto mix_tapered = [&mix](const TaperedValue& value) noexcept {
    mix(static_cast<std::uint16_t>(value.middlegame));
    mix(static_cast<std::uint16_t>(value.endgame));
  };
  mix_tapered(parameters.bishop_pair_bonus);
  mix_tapered(parameters.doubled_pawn_penalty);
  mix_tapered(parameters.isolated_pawn_penalty);
  for (const TaperedValue& value : parameters.passed_pawn_bonus) {
    mix_tapered(value);
  }
  for (const TaperedValue& value : parameters.mobility) {
    mix_tapered(value);
  }
  for (const TaperedValue& value : parameters.safe_mobility) {
    mix_tapered(value);
  }
  mix_tapered(parameters.pawn_shield_bonus);
  for (const TaperedValue& value : parameters.king_attack_weight) {
    mix_tapered(value);
  }
  mix_tapered(parameters.rook_open_file_bonus);
  mix_tapered(parameters.rook_semi_open_file_bonus);
  mix_tapered(parameters.rook_seventh_rank_bonus);
  mix_tapered(parameters.knight_outpost_bonus);
  mix_tapered(parameters.king_attack_stack_bonus);
  for (const TaperedValue& value : parameters.king_attacker_count_penalty) {
    mix_tapered(value);
  }
  mix_tapered(parameters.king_escape_bonus);
  for (const TaperedValue& value : parameters.trapped_piece_penalty) {
    mix_tapered(value);
  }
  mix_tapered(parameters.passed_pawn_king_bonus);
  for (const TaperedValue& value : parameters.pawn_threat_penalty) {
    mix_tapered(value);
  }
  mix_tapered(parameters.connected_pawn_bonus);
  mix_tapered(parameters.rook_behind_passed_pawn_bonus);
  mix_tapered(parameters.king_open_file_penalty);
  mix_tapered(parameters.bishop_outpost_bonus);
  mix_tapered(parameters.backward_pawn_penalty);
  mix_tapered(parameters.passed_pawn_enemy_king_penalty);
  mix_tapered(parameters.central_pawn_bonus);
  mix_tapered(parameters.pawn_storm_bonus);
  mix_tapered(parameters.passed_pawn_blockade_penalty);
  for (const TaperedValue& value : parameters.hanging_piece_penalty) {
    mix_tapered(value);
  }
  mix_tapered(parameters.overloaded_defender_penalty);
  mix_tapered(parameters.pawn_island_penalty);
  mix_tapered(parameters.king_front_pawn_bonus);
  mix_tapered(parameters.tapered_tempo_bonus);
  mix(static_cast<std::uint16_t>(parameters.trapped_mobility_threshold));
  mix(static_cast<std::uint16_t>(parameters.king_attack_missing_shield_scale));
  mix(static_cast<std::uint16_t>(parameters.king_attack_queen_scale));
  mix(static_cast<std::uint16_t>(parameters.king_attack_off_back_rank_scale));
  mix(static_cast<std::uint16_t>(parameters.king_attack_exposure_min_attackers));
  mix(static_cast<std::uint16_t>(parameters.tempo_bonus));
  mix(static_cast<std::uint16_t>(parameters.eval_scale_permille));
  mix(static_cast<std::uint16_t>(parameters.enable_kpk_bitbase ? 1 : 0));
  return hash;
}

const Parameters& default_parameters() noexcept {
  static const Parameters kDefaultParameters = [] {
    Parameters parameters = make_default_parameters();
    parameters.pawn_cache_tag = parameter_cache_tag(parameters);
    return parameters;
  }();
  return kDefaultParameters;
}

ConceptBreakdown evaluate_breakdown(const position::Position& position,
                                    const Parameters& parameters) noexcept {
  ConceptBreakdown breakdown;
  Score kpk = 0;
  if (parameters.enable_kpk_bitbase &&
      bitboard::popcount(position.occupancy()) == 3 &&
      probe_kpk(position, kpk)) {
    breakdown.values[static_cast<std::size_t>(Concept::Endgame)] = kpk;
    breakdown.endgame_override = true;
    return breakdown;
  }
  const int phase = game_phase(position);
  const EvalContext context = make_eval_context(position);
  BlendedTerms local_blended;
  const BlendedTerms* blended_ptr = nullptr;
  if (parameters.pawn_cache_tag != 0) {
    BlendCacheEntry& entry = blend_cache[static_cast<std::size_t>(phase)];
    if (entry.tag != parameters.pawn_cache_tag) {
      entry.terms = make_blended_terms(parameters, phase);
      entry.tag = parameters.pawn_cache_tag;
    }
    blended_ptr = &entry.terms;
  } else {
    local_blended = make_blended_terms(parameters, phase);
    blended_ptr = &local_blended;
  }
  const BlendedTerms& blended = *blended_ptr;
  const std::array<Score, 2> pawn_terms =
      cached_pawn_terms(position, parameters, phase, blended);
  std::array<std::array<Score, 64>, 6> local_pst{};
  const std::array<std::array<Score, 64>, 6>* pst = nullptr;
  if (parameters.pawn_cache_tag != 0) {
    const std::size_t phase_slot = static_cast<std::size_t>(phase);
    if (pst_cache.tags[phase_slot] != parameters.pawn_cache_tag) {
      fill_pst_tables(parameters, phase, pst_cache.tables[phase_slot]);
      pst_cache.tags[phase_slot] = parameters.pawn_cache_tag;
    }
    pst = &pst_cache.tables[phase_slot];
  } else {
    fill_pst_tables(parameters, phase, local_pst);
    pst = &local_pst;
  }
  const std::array<Score, kConceptCount> white =
      score_for_color(position, Color::White, parameters, blended, context,
                      pawn_terms[0], *pst);
  const std::array<Score, kConceptCount> black =
      score_for_color(position, Color::Black, parameters, blended, context,
                      pawn_terms[1], *pst);
  const bool white_to_move = position.side_to_move() == Color::White;
  for (int c = 0; c < kConceptCount; ++c) {
    const Score difference =
        white[static_cast<std::size_t>(c)] -
        black[static_cast<std::size_t>(c)];
    breakdown.values[static_cast<std::size_t>(c)] =
        white_to_move ? difference : -difference;
  }
  breakdown.values[static_cast<std::size_t>(Concept::Tempo)] +=
      parameters.tempo_bonus + blended.tapered_tempo_bonus;
  return breakdown;
}

ConceptBreakdown evaluate_breakdown(
    const position::Position& position) noexcept {
  return evaluate_breakdown(position, default_parameters());
}

types::Score evaluate(const position::Position& position,
                      const Parameters& parameters) noexcept {
  const ConceptBreakdown breakdown = evaluate_breakdown(position, parameters);
  if (breakdown.endgame_override) {
    return breakdown.values[static_cast<std::size_t>(Concept::Endgame)];
  }
  Score score = 0;
  for (const Score value : breakdown.values) {
    score += value;
  }
  if (parameters.eval_scale_permille != 0) {
    score = score * parameters.eval_scale_permille / 1000;
  }
  return score;
}

types::Score evaluate(const position::Position& position) noexcept {
  return evaluate(position, default_parameters());
}

types::Score evaluate_skeleton(const position::Position& position,
                               const Parameters& parameters) noexcept {
  const int phase = game_phase(position);
  Score white = 0;
  Score black = 0;
  for (const Color color : {Color::White, Color::Black}) {
    Score total = 0;
    for (int index = 0; index < 6; ++index) {
      const auto type = static_cast<PieceType>(index);
      Bitboard pieces = position.pieces(color, type);
      total += parameters.piece_values[index] *
               static_cast<Score>(bitboard::popcount(pieces));
      while (pieces != 0) {
        const Square square = bitboard::pop_lsb(pieces);
        const int table = table_index(color, square);
        if (index == static_cast<int>(PieceType::King) &&
            parameters.king_endgame_weight != 0) {
          const Score middlegame = parameters.piece_square[index][table];
          const Score endgame = parameters.king_endgame[table];
          total += middlegame +
                   (endgame - middlegame) * (kMaxPhase - phase) *
                       parameters.king_endgame_weight / kMaxPhase;
        } else if (index != static_cast<int>(PieceType::King) &&
                   parameters.piece_square_endgame_weight != 0) {
          const Score middlegame = parameters.piece_square[index][table];
          const Score endgame = parameters.piece_square_endgame[index][table];
          total += middlegame +
                   (endgame - middlegame) * (kMaxPhase - phase) *
                       parameters.piece_square_endgame_weight / kMaxPhase;
        } else {
          total += parameters.piece_square[index][table];
        }
      }
    }
    if (color == Color::White) {
      white = total;
    } else {
      black = total;
    }
  }
  const Score difference = white - black;
  return position.side_to_move() == Color::White ? difference : -difference;
}

types::Score evaluate_skeleton(const position::Position& position) noexcept {
  return evaluate_skeleton(position, default_parameters());
}

void clear_caches() noexcept {
  for (PawnCacheEntry& entry : pawn_cache) {
    entry.key = 0;
  }
  pst_cache.tags.fill(0);
  for (BlendCacheEntry& entry : blend_cache) {
    entry.tag = 0;
  }
}

}  // namespace trioxide::evaluation
