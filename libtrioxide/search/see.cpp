#include "trioxide/search.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::search {

namespace {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Score;
using types::Square;

constexpr int kKingValue = 20000;
constexpr int kMaxSeeSteps = 32;

int piece_value(PieceType type) noexcept {
  switch (type) {
    case PieceType::Pawn:
      return 100;
    case PieceType::Knight:
      return 320;
    case PieceType::Bishop:
      return 330;
    case PieceType::Rook:
      return 500;
    case PieceType::Queen:
      return 900;
    case PieceType::King:
      return kKingValue;
    default:
      return 0;
  }
}

int color_index(Color color) noexcept {
  return color == Color::White ? 0 : 1;
}

struct BoardState {
  Bitboard pieces[2][6]{};
  Bitboard occupied = 0;
};

Bitboard attackers_to(Square square, Color by,
                      const BoardState& board) noexcept {
  const int ci = color_index(by);
  Bitboard attackers = 0;
  attackers |= attack::pawn_attacks(types::opposite(by), square) &
               board.pieces[ci][static_cast<int>(PieceType::Pawn)];
  attackers |= attack::knight_attacks(square) &
               board.pieces[ci][static_cast<int>(PieceType::Knight)];
  attackers |= attack::king_attacks(square) &
               board.pieces[ci][static_cast<int>(PieceType::King)];
  const Bitboard diagonal =
      board.pieces[ci][static_cast<int>(PieceType::Bishop)] |
      board.pieces[ci][static_cast<int>(PieceType::Queen)];
  attackers |= attack::bishop_attacks(square, board.occupied) & diagonal;
  const Bitboard straight =
      board.pieces[ci][static_cast<int>(PieceType::Rook)] |
      board.pieces[ci][static_cast<int>(PieceType::Queen)];
  attackers |= attack::rook_attacks(square, board.occupied) & straight;
  return attackers;
}

}  // namespace

Score evaluate_exchange(const position::Position& position,
                        const move::Move& move) noexcept {
  using types::file_of;
  using types::make_square;
  using types::rank_of;

  if (!move.is_capture() && !move.is_promotion()) {
    return 0;
  }
  const Square from = move.from();
  const Square to = move.to();
  if (from == Square::None || to == Square::None) {
    return 0;
  }
  const PieceType moving_type =
      types::type_of(position.piece_on(from));
  if (moving_type == PieceType::None) {
    return 0;
  }

  const Color us = position.side_to_move();
  const Color them = types::opposite(us);
  BoardState board;
  for (int color_index_value = 0; color_index_value < 2;
       ++color_index_value) {
    const Color color =
        color_index_value == 0 ? Color::White : Color::Black;
    for (int type_index = 0; type_index < 6; ++type_index) {
      board.pieces[color_index_value][type_index] = position.pieces(
          color, static_cast<PieceType>(type_index));
    }
  }
  board.occupied = position.occupancy();

  const Bitboard from_bb = bitboard::square_bb(from);
  const Bitboard to_bb = bitboard::square_bb(to);
  int victim = 0;
  if (move.is_en_passant()) {
    const Square captured_square = make_square(file_of(to), rank_of(from));
    victim = piece_value(PieceType::Pawn);
    board.pieces[color_index(them)][static_cast<int>(PieceType::Pawn)] &=
        ~bitboard::square_bb(captured_square);
    board.occupied &= ~bitboard::square_bb(captured_square);
  } else if (move.is_capture()) {
    const PieceType captured_type = types::type_of(position.piece_on(to));
    if (captured_type != PieceType::None) {
      victim = piece_value(captured_type);
      board.pieces[color_index(them)][static_cast<int>(captured_type)] &=
          ~to_bb;
    }
  }

  board.pieces[color_index(us)][static_cast<int>(moving_type)] &= ~from_bb;
  board.occupied &= ~from_bb;

  PieceType target_type = moving_type;
  int promotion_delta = 0;
  if (move.is_promotion()) {
    target_type = move.promotion();
    promotion_delta =
        piece_value(target_type) - piece_value(moving_type);
  }
  board.pieces[color_index(us)][static_cast<int>(target_type)] |= to_bb;
  board.occupied |= to_bb;

  std::array<int, kMaxSeeSteps> total{};
  std::array<int, kMaxSeeSteps> moved{};
  total[0] = victim + promotion_delta;
  moved[0] = piece_value(target_type);

  Color side = them;
  int depth = 0;
  while (depth + 1 < kMaxSeeSteps) {
    const Bitboard attackers = attackers_to(to, side, board);
    if (attackers == 0) {
      break;
    }
    PieceType attacker_type = PieceType::None;
    Square attacker_square = Square::None;
    const int side_index = color_index(side);
    for (int type_index = 0; type_index < 6; ++type_index) {
      const Bitboard subset =
          attackers & board.pieces[side_index][type_index];
      if (subset != 0) {
        attacker_type = static_cast<PieceType>(type_index);
        attacker_square = bitboard::lsb(subset);
        break;
      }
    }
    if (attacker_type == PieceType::None) {
      break;
    }
    const Bitboard attacker_bb = bitboard::square_bb(attacker_square);
    if (attacker_type == PieceType::King) {
      board.pieces[side_index][static_cast<int>(PieceType::King)] &=
          ~attacker_bb;
      board.occupied &= ~attacker_bb;
      const Bitboard defenders =
          attackers_to(to, types::opposite(side), board);
      board.pieces[side_index][static_cast<int>(PieceType::King)] |=
          attacker_bb;
      board.occupied |= attacker_bb;
      if (defenders != 0) {
        break;
      }
    }

    board.pieces[side_index][static_cast<int>(attacker_type)] &=
        ~attacker_bb;
    board.occupied &= ~attacker_bb;
    board.pieces[color_index(types::opposite(side))]
                [static_cast<int>(target_type)] &= ~to_bb;
    board.pieces[side_index][static_cast<int>(attacker_type)] |= to_bb;
    board.occupied |= to_bb;

    moved[depth + 1] = piece_value(attacker_type);
    const int sign = ((depth + 1) % 2 == 1) ? -1 : 1;
    total[depth + 1] = total[depth] + sign * moved[depth];
    target_type = attacker_type;
    side = types::opposite(side);
    ++depth;
  }

  int best = total[depth];
  for (int step = depth - 1; step >= 0; --step) {
    const bool mover_is_them = ((step + 1) % 2 == 1);
    if (mover_is_them) {
      best = std::min(total[step], best);
    } else {
      best = std::max(total[step], best);
    }
  }
  return static_cast<Score>(best);
}

}  // namespace trioxide::search
