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

int table_index(Color color, Square square) noexcept {
  const int index = static_cast<int>(square);
  return color == Color::White ? index : (index ^ 56);
}

int relative_rank(Color color, Square square) noexcept {
  const int rank = types::rank_of(square);
  return color == Color::White ? rank : 7 - rank;
}

Score pawn_structure_score(const position::Position& position, Color color,
                           const Parameters& parameters, int phase) noexcept {
  Score total = 0;
  const Bitboard pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns =
      position.pieces(types::opposite(color), PieceType::Pawn);

  const Score doubled = blend(parameters.doubled_pawn_penalty, phase);
  if (doubled != 0) {
    for (int file = 0; file < 8; ++file) {
      const int count =
          bitboard::popcount(pawns & bitboard::file_bb(file));
      if (count > 1) {
        total -= doubled * (count - 1);
      }
    }
  }

  const Score isolated = blend(parameters.isolated_pawn_penalty, phase);
  if (isolated != 0) {
    Bitboard remaining = pawns;
    while (remaining != 0) {
      const Square square = bitboard::pop_lsb(remaining);
      const int file = types::file_of(square);
      Bitboard adjacent = 0;
      if (file > 0) {
        adjacent |= bitboard::file_bb(file - 1);
      }
      if (file < 7) {
        adjacent |= bitboard::file_bb(file + 1);
      }
      if ((pawns & adjacent) == 0) {
        total -= isolated;
      }
    }
  }

  const Score king_support = blend(parameters.passed_pawn_king_bonus, phase);
  const Score enemy_king_block =
      blend(parameters.passed_pawn_enemy_king_penalty, phase);
  const Score blockade = blend(parameters.passed_pawn_blockade_penalty, phase);
  const Bitboard enemy_occupied = position.occupancy(types::opposite(color));
  const int direction = color == Color::White ? 1 : -1;
  const Square king = position.king_square(color);
  const Square enemy_king = position.king_square(types::opposite(color));
  Bitboard remaining = pawns;
  while (remaining != 0) {
    const Square square = bitboard::pop_lsb(remaining);
    const int color_index = color == Color::White ? 0 : 1;
    if ((enemy_pawns & kPassedMasks[color_index][static_cast<int>(square)]) ==
        0) {
      total += blend(parameters.passed_pawn_bonus[relative_rank(color, square)],
                     phase);
      if (king != Square::None && king_support != 0) {
        const int file_distance =
            std::abs(types::file_of(square) - types::file_of(king));
        const int rank_distance =
            std::abs(types::rank_of(square) - types::rank_of(king));
        const int distance = std::max(file_distance, rank_distance);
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
        const int file_distance =
            std::abs(types::file_of(square) - types::file_of(enemy_king));
        const int rank_distance =
            std::abs(types::rank_of(square) - types::rank_of(enemy_king));
        const int distance = std::max(file_distance, rank_distance);
        if (distance < 5) {
          total -= enemy_king_block * (5 - distance);
        }
      }
    }
  }
  return total;
}

Score pawn_island_score(const position::Position& position, Color color,
                        const Parameters& parameters, int phase) noexcept {
  const Score penalty = blend(parameters.pawn_island_penalty, phase);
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

Score hanging_piece_score(const position::Position& position, Color color,
                          const Parameters& parameters, int phase,
                          const EvalContext& context) noexcept {
  Score penalties[5] = {};
  bool any = false;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    penalties[index] = blend(parameters.hanging_piece_penalty[index], phase);
    if (penalties[index] != 0) {
      any = true;
    }
  }
  if (!any) {
    return 0;
  }
  const Bitboard enemy_attacks =
      context.attacks[static_cast<std::size_t>(types::opposite(color))];
  const Bitboard own_attacks =
      context.attacks[static_cast<std::size_t>(color)];
  Score total = 0;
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
        total -= penalties[index];
      }
    }
  }
  return total;
}

Score rook_placement_score(const position::Position& position, Color color,
                           const Parameters& parameters, int phase) noexcept {
  const Score open = blend(parameters.rook_open_file_bonus, phase);
  const Score semi = blend(parameters.rook_semi_open_file_bonus, phase);
  const Score seventh = blend(parameters.rook_seventh_rank_bonus, phase);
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
                           const Parameters& parameters, int phase) noexcept {
  const Score bonus = blend(parameters.knight_outpost_bonus, phase);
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
                           const Parameters& parameters, int phase) noexcept {
  const Score bonus = blend(parameters.bishop_outpost_bonus, phase);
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
                          const Parameters& parameters, int phase) noexcept {
  const Score penalty = blend(parameters.backward_pawn_penalty, phase);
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
                         const Parameters& parameters, int phase) noexcept {
  const Score bonus = blend(parameters.central_pawn_bonus, phase);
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
                       const Parameters& parameters, int phase) noexcept {
  const Score bonus = blend(parameters.pawn_storm_bonus, phase);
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
                        const Parameters& parameters, int phase,
                        const EvalContext& context) noexcept {
  Score penalties[5] = {};
  bool any = false;
  for (int index = static_cast<int>(PieceType::Pawn);
       index < static_cast<int>(PieceType::King); ++index) {
    penalties[index] = blend(parameters.pawn_threat_penalty[index], phase);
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
                           const Parameters& parameters, int phase) noexcept {
  const Score bonus = blend(parameters.connected_pawn_bonus, phase);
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
                                    const Parameters& parameters,
                                    int phase) noexcept {
  const Score bonus = blend(parameters.rook_behind_passed_pawn_bonus, phase);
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

Score mobility_score(const position::Position& position, Color color,
                     const Parameters& parameters, int phase,
                     const EvalContext& context) noexcept {
  Score total = 0;
  const Bitboard own_occupied = position.occupancy(color);
  const int trapped_threshold = parameters.trapped_mobility_threshold;
  bool need_safe = false;
  for (int index = static_cast<int>(PieceType::Knight);
       index <= static_cast<int>(PieceType::Queen); ++index) {
    if (blend(parameters.safe_mobility[index], phase) != 0 ||
        (trapped_threshold > 0 &&
         blend(parameters.trapped_piece_penalty[index], phase) != 0)) {
      need_safe = true;
      break;
    }
  }
  const Bitboard enemy_pawn_attacks =
      need_safe
          ? context.pawn_attacks[static_cast<std::size_t>(
                types::opposite(color))]
          : Bitboard{0};
  const auto accumulate = [&](PieceType type) noexcept {
    const int index = static_cast<int>(type);
    const Score weight = blend(parameters.mobility[index], phase);
    const Score safe_weight = blend(parameters.safe_mobility[index], phase);
    const Score trapped_weight =
        trapped_threshold > 0
            ? blend(parameters.trapped_piece_penalty[index], phase)
            : 0;
    if (weight == 0 && safe_weight == 0 && trapped_weight == 0) {
      return;
    }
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
          total += weight * moves_count;
        }
        if (trapped_weight != 0 && moves_count <= 3) {
          const Bitboard safe_moves = moves & ~enemy_pawn_attacks;
          const Score safe_count =
              static_cast<Score>(bitboard::popcount(safe_moves));
          if (safe_weight != 0) {
            total += safe_weight * safe_count;
          }
          if (safe_count < trapped_threshold) {
            total -= trapped_weight * (trapped_threshold - safe_count);
          }
        } else if (safe_weight != 0) {
          total += safe_weight * static_cast<Score>(
              bitboard::popcount(moves & ~enemy_pawn_attacks));
        }
      } else if (safe_weight != 0) {
        total += safe_weight * static_cast<Score>(
            bitboard::popcount(moves & ~enemy_pawn_attacks));
      }
    }
  };
  accumulate(PieceType::Knight);
  accumulate(PieceType::Bishop);
  accumulate(PieceType::Rook);
  accumulate(PieceType::Queen);
  return total;
}

Score king_safety_score(const position::Position& position, Color color,
                        const Parameters& parameters, int phase,
                        const EvalContext& context) noexcept {
  const Square king = position.king_square(color);
  if (king == Square::None) {
    return 0;
  }
  Score total = 0;

  const Score shield = blend(parameters.pawn_shield_bonus, phase);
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

  const Score front_pawn = blend(parameters.king_front_pawn_bonus, phase);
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

  const Score open_file = blend(parameters.king_open_file_penalty, phase);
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
  const Score stack = blend(parameters.king_attack_stack_bonus, phase);
  Score attack_penalty = 0;
  int attackers = 0;
  for (int index = static_cast<int>(PieceType::Pawn);
       index < static_cast<int>(PieceType::King); ++index) {
    const Score weight = blend(parameters.king_attack_weight[index], phase);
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
  attack_penalty +=
      blend(parameters.king_attacker_count_penalty[clamp_attackers], phase);
  const Score escape = blend(parameters.king_escape_bonus, phase);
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
                                Color color, const Parameters& parameters,
                                int phase,
                                const EvalContext& context) noexcept {
  const Score penalty = blend(parameters.overloaded_defender_penalty, phase);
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

thread_local std::array<PawnCacheEntry, 4096> pawn_cache{};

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
                           const Parameters& parameters, int phase) noexcept {
  Score total = 0;
  total += pawn_structure_score(position, color, parameters, phase);
  total += pawn_island_score(position, color, parameters, phase);
  total += backward_pawn_score(position, color, parameters, phase);
  total += central_pawn_score(position, color, parameters, phase);
  total += pawn_storm_score(position, color, parameters, phase);
  total += connected_pawn_score(position, color, parameters, phase);
  return total;
}

std::array<Score, 2> cached_pawn_terms(const position::Position& position,
                                       const Parameters& parameters,
                                       int phase) noexcept {
  const Score blockade = blend(parameters.passed_pawn_blockade_penalty, phase);
  if (blockade != 0) {
    return {pawn_terms_for_color(position, Color::White, parameters, phase),
            pawn_terms_for_color(position, Color::Black, parameters, phase)};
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
      pawn_terms_for_color(position, Color::White, parameters, phase),
      pawn_terms_for_color(position, Color::Black, parameters, phase)};
  if (key != 0) {
    pawn_cache[slot].key = key;
    pawn_cache[slot].scores[0] = scores[0];
    pawn_cache[slot].scores[1] = scores[1];
  }
  return scores;
}

Score score_for_color(const position::Position& position, Color color,
                      const Parameters& parameters, int phase,
                      const EvalContext& context,
                      Score pawn_terms,
                      const std::array<std::array<Score, 64>, 6>& pst) noexcept {
  Score total = 0;
  for (int index = 0; index < 6; ++index) {
    const auto type = static_cast<PieceType>(index);
    Bitboard pieces = position.pieces(color, type);
    total += parameters.piece_values[index] *
             static_cast<Score>(bitboard::popcount(pieces));
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const int table = table_index(color, square);
      total += pst[static_cast<std::size_t>(index)]
                  [static_cast<std::size_t>(table)];
    }
  }

  if (bitboard::popcount(position.pieces(color, PieceType::Bishop)) >= 2) {
    total += blend(parameters.bishop_pair_bonus, phase);
  }
  total += pawn_terms;
  total += mobility_score(position, color, parameters, phase, context);
  total += king_safety_score(position, color, parameters, phase, context);
  total += rook_placement_score(position, color, parameters, phase);
  total += knight_outpost_score(position, color, parameters, phase);
  total += bishop_outpost_score(position, color, parameters, phase);
  total += pawn_threat_score(position, color, parameters, phase, context);
  total += hanging_piece_score(position, color, parameters, phase, context);
  total += overloaded_defender_score(position, color, parameters, phase,
                                     context);
  total += rook_behind_passed_pawn_score(position, color, parameters, phase);
  return total;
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

types::Score evaluate(const position::Position& position,
                      const Parameters& parameters) noexcept {
  Score kpk = 0;
  if (parameters.enable_kpk_bitbase &&
      bitboard::popcount(position.occupancy()) == 3 &&
      probe_kpk(position, kpk)) {
    return kpk;
  }
  const int phase = game_phase(position);
  const EvalContext context = make_eval_context(position);
  const std::array<Score, 2> pawn_terms =
      cached_pawn_terms(position, parameters, phase);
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
  const Score white =
      score_for_color(position, Color::White, parameters, phase, context,
                      pawn_terms[0], *pst);
  const Score black =
      score_for_color(position, Color::Black, parameters, phase, context,
                      pawn_terms[1], *pst);
  const Score difference = white - black;
  const Score relative = position.side_to_move() == Color::White ? difference
                                                                 : -difference;
  Score score = relative + parameters.tempo_bonus +
                blend(parameters.tapered_tempo_bonus, phase);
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
}

}  // namespace trioxide::evaluation
