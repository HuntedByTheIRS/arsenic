#include "trioxide/position.hpp"

#include "trioxide/zobrist.hpp"

namespace trioxide::position {

using types::Bitboard;
using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::color_of;
using types::file_of;
using types::make_piece;
using types::make_square;
using types::opposite;
using types::rank_of;
using types::type_of;
using bitboard::lsb;
using bitboard::square_bb;
using move::Move;
using zobrist::castling_key;
using zobrist::ep_key;
using zobrist::piece_key;
using zobrist::side_key;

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

types::Key Position::key() const noexcept {
  return key_;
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
  key_ ^= piece_key(piece, square);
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
  key_ ^= piece_key(piece, square);
}

void Position::set_side_to_move(Color color) noexcept {
  if (side_to_move_ == color) {
    return;
  }
  key_ ^= side_key();
  side_to_move_ = color;
}

void Position::set_castling_rights(CastlingRight rights) noexcept {
  key_ ^= castling_key(castling_rights_);
  key_ ^= castling_key(rights);
  castling_rights_ = rights;
}

void Position::set_ep_square(Square square) noexcept {
  key_ ^= ep_key(ep_square_);
  key_ ^= ep_key(square);
  ep_square_ = square;
}

void Position::set_halfmove_clock(std::uint32_t clock) noexcept {
  halfmove_clock_ = clock;
}

void Position::set_fullmove_number(std::uint32_t number) noexcept {
  fullmove_number_ = number;
}

void Position::apply_move(const Move& move) noexcept {
  const Square from = move.from();
  const Square to = move.to();
  const Piece moved = piece_on(from);
  if (moved == Piece::None) {
    return;
  }

  const Color us = side_to_move_;
  const Color them = opposite(us);
  const PieceType moved_type = type_of(moved);
  const Piece captured = piece_on(to);
  const bool is_capture = move.is_capture() || captured != Piece::None;

  clear_square(from);

  if (move.is_en_passant()) {
    clear_square(make_square(file_of(to), rank_of(from)));
  }

  if (move.is_castle()) {
    const bool king_side = file_of(to) == 6;
    const int rank = rank_of(from);
    const Square rook_from = make_square(king_side ? 7 : 0, rank);
    const Square rook_to = make_square(king_side ? 5 : 3, rank);
    const Piece rook = piece_on(rook_from);
    if (rook != Piece::None) {
      clear_square(rook_from);
      put_piece(rook_to, rook);
    }
  }

  const Piece placed = move.is_promotion() ? make_piece(us, move.promotion()) : moved;
  put_piece(to, placed);

  const auto strip_rights = [this](CastlingRight rights) noexcept {
    set_castling_rights(static_cast<CastlingRight>(
        static_cast<std::uint8_t>(castling_rights_) &
        ~static_cast<std::uint8_t>(rights)));
  };
  const auto update_corner = [&strip_rights](Square square) noexcept {
    switch (square) {
      case Square::H1:
        strip_rights(CastlingRight::WhiteKingSide);
        break;
      case Square::A1:
        strip_rights(CastlingRight::WhiteQueenSide);
        break;
      case Square::H8:
        strip_rights(CastlingRight::BlackKingSide);
        break;
      case Square::A8:
        strip_rights(CastlingRight::BlackQueenSide);
        break;
      default:
        break;
    }
  };

  if (moved_type == PieceType::King) {
    strip_rights(us == Color::White
                     ? CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide
                     : CastlingRight::BlackKingSide | CastlingRight::BlackQueenSide);
  } else if (moved_type == PieceType::Rook) {
    update_corner(from);
  }
  if (captured != Piece::None && type_of(captured) == PieceType::Rook) {
    update_corner(to);
  }

  if (move.is_double_push()) {
    set_ep_square(make_square(file_of(from), (rank_of(from) + rank_of(to)) / 2));
  } else {
    set_ep_square(Square::None);
  }

  if (moved_type == PieceType::Pawn || is_capture) {
    halfmove_clock_ = 0;
  } else {
    ++halfmove_clock_;
  }
  if (us == Color::Black) {
    ++fullmove_number_;
  }
  set_side_to_move(them);
}

void Position::refresh_key() noexcept {
  key_ = zobrist::compute_key(*this);
}

}  // namespace trioxide::position
