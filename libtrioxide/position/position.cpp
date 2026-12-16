#include "trioxide/position.hpp"

namespace trioxide::position {

using types::Bitboard;
using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::color_of;
using types::type_of;
using bitboard::lsb;
using bitboard::square_bb;

Color Position::side_to_move() const noexcept {
  return side_to_move_;
}

CastlingRight Position::castling_rights() const noexcept {
  return castling_rights_;
}

Square Position::ep_square() const noexcept {
  return ep_square_;
}

std::uint32_t Position::halfmove_clock() const noexcept {
  return halfmove_clock_;
}

std::uint32_t Position::fullmove_number() const noexcept {
  return fullmove_number_;
}

Bitboard Position::pieces(Color color, PieceType type) const noexcept {
  if (type == PieceType::None) {
    return 0;
  }
  return pieces_[static_cast<int>(color)][static_cast<int>(type)];
}

Bitboard Position::occupancy(Color color) const noexcept {
  return occupied_[static_cast<int>(color)];
}

Bitboard Position::occupancy() const noexcept {
  return occupied_[0] | occupied_[1];
}

Piece Position::piece_on(Square square) const noexcept {
  const auto index = static_cast<unsigned>(square);
  return index < 64 ? board_[index] : Piece::None;
}

bool Position::is_empty(Square square) const noexcept {
  return piece_on(square) == Piece::None;
}

Square Position::king_square(Color color) const noexcept {
  return lsb(pieces(color, PieceType::King));
}

void Position::put_piece(Square square, Piece piece) noexcept {
  if (static_cast<unsigned>(square) >= 64) {
    return;
  }
  clear_square(square);
  if (piece == Piece::None) {
    return;
  }
  const int color = static_cast<int>(color_of(piece));
  const int type = static_cast<int>(type_of(piece));
  const Bitboard mask = square_bb(square);
  pieces_[color][type] |= mask;
  occupied_[color] |= mask;
  board_[static_cast<unsigned>(square)] = piece;
}

void Position::clear_square(Square square) noexcept {
  const auto index = static_cast<unsigned>(square);
  if (index >= 64) {
    return;
  }
  const Piece piece = board_[index];
  if (piece == Piece::None) {
    return;
  }
  const int color = static_cast<int>(color_of(piece));
  const int type = static_cast<int>(type_of(piece));
  const Bitboard mask = square_bb(square);
  pieces_[color][type] &= ~mask;
  occupied_[color] &= ~mask;
  board_[index] = Piece::None;
}

void Position::set_side_to_move(Color color) noexcept {
  side_to_move_ = color;
}

void Position::set_castling_rights(CastlingRight rights) noexcept {
  castling_rights_ = rights;
}

void Position::set_ep_square(Square square) noexcept {
  ep_square_ = square;
}

void Position::set_halfmove_clock(std::uint32_t clock) noexcept {
  halfmove_clock_ = clock;
}

void Position::set_fullmove_number(std::uint32_t number) noexcept {
  fullmove_number_ = number;
}

}  // namespace trioxide::position
