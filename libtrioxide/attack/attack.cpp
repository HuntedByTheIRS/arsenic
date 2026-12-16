#include "trioxide/attack.hpp"

namespace trioxide::attack {

using types::Color;
using types::PieceType;
using types::Square;
using types::file_of;
using types::make_square;
using types::opposite;
using types::rank_of;
using bitboard::square_bb;

namespace {

constexpr int kKnightDeltas[8][2] = {
    {1, 2},  {2, 1},   {2, -1},  {1, -2},
    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
};

constexpr int kKingDeltas[8][2] = {
    {1, 0},  {1, 1},   {0, 1},  {-1, 1},
    {-1, 0}, {-1, -1}, {0, -1}, {1, -1},
};

constexpr int kBishopDeltas[4][2] = {
    {1, 1}, {-1, 1}, {-1, -1}, {1, -1},
};

constexpr int kRookDeltas[4][2] = {
    {1, 0}, {-1, 0}, {0, 1}, {0, -1},
};

constexpr bool is_on_board(int file, int rank) noexcept {
  return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Bitboard step_attacks(Square square, const int deltas[][2], int count) noexcept {
  Bitboard attacks = 0;
  const int file = file_of(square);
  const int rank = rank_of(square);
  for (int i = 0; i < count; ++i) {
    const int target_file = file + deltas[i][0];
    const int target_rank = rank + deltas[i][1];
    if (is_on_board(target_file, target_rank)) {
      attacks |= square_bb(make_square(target_file, target_rank));
    }
  }
  return attacks;
}

Bitboard ray_attacks(Square square, const int deltas[][2], int count,
                     Bitboard occupied) noexcept {
  Bitboard attacks = 0;
  const int start_file = file_of(square);
  const int start_rank = rank_of(square);
  for (int i = 0; i < count; ++i) {
    int file = start_file + deltas[i][0];
    int rank = start_rank + deltas[i][1];
    while (is_on_board(file, rank)) {
      const Bitboard target = square_bb(make_square(file, rank));
      attacks |= target;
      if ((occupied & target) != 0) {
        break;
      }
      file += deltas[i][0];
      rank += deltas[i][1];
    }
  }
  return attacks;
}

}  // namespace

Bitboard pawn_attacks(Color color, Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  const int file = file_of(square);
  const int rank = rank_of(square) + (color == Color::White ? 1 : -1);
  Bitboard attacks = 0;
  if (rank >= 0 && rank < 8) {
    if (file > 0) {
      attacks |= square_bb(make_square(file - 1, rank));
    }
    if (file < 7) {
      attacks |= square_bb(make_square(file + 1, rank));
    }
  }
  return attacks;
}

Bitboard knight_attacks(Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return step_attacks(square, kKnightDeltas, 8);
}

Bitboard king_attacks(Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return step_attacks(square, kKingDeltas, 8);
}

Bitboard bishop_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return ray_attacks(square, kBishopDeltas, 4, occupied);
}

Bitboard rook_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return ray_attacks(square, kRookDeltas, 4, occupied);
}

Bitboard queen_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return bishop_attacks(square, occupied) | rook_attacks(square, occupied);
}

Bitboard attacks_from(PieceType type, Color color, Square square,
                      Bitboard occupied) noexcept {
  switch (type) {
    case PieceType::Pawn:
      return pawn_attacks(color, square);
    case PieceType::Knight:
      return knight_attacks(square);
    case PieceType::Bishop:
      return bishop_attacks(square, occupied);
    case PieceType::Rook:
      return rook_attacks(square, occupied);
    case PieceType::Queen:
      return queen_attacks(square, occupied);
    case PieceType::King:
      return king_attacks(square);
    case PieceType::None:
      return 0;
  }
  return 0;
}

Bitboard attackers_to(const position::Position& position, Square square,
                      Color by) noexcept {
  if (square == Square::None) {
    return 0;
  }
  Bitboard attackers = 0;
  const Bitboard occupied = position.occupancy();
  attackers |= pawn_attacks(opposite(by), square) &
               position.pieces(by, PieceType::Pawn);
  attackers |= knight_attacks(square) & position.pieces(by, PieceType::Knight);
  attackers |= king_attacks(square) & position.pieces(by, PieceType::King);
  const Bitboard diagonal = position.pieces(by, PieceType::Bishop) |
                            position.pieces(by, PieceType::Queen);
  attackers |= bishop_attacks(square, occupied) & diagonal;
  const Bitboard straight = position.pieces(by, PieceType::Rook) |
                            position.pieces(by, PieceType::Queen);
  attackers |= rook_attacks(square, occupied) & straight;
  return attackers;
}

bool is_attacked(const position::Position& position, Square square,
                 Color by) noexcept {
  return attackers_to(position, square, by) != 0;
}

bool is_in_check(const position::Position& position, Color color) noexcept {
  const Square king = position.king_square(color);
  if (king == Square::None) {
    return false;
  }
  return is_attacked(position, king, opposite(color));
}

}  // namespace trioxide::attack
