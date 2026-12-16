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
using bitboard::square_bb;
using move::Move;
using zobrist::castling_key;
using zobrist::ep_key;
using zobrist::piece_key;
using zobrist::side_key;

template <bool UpdateKey>
void Position::put_piece_impl(Square square, Piece piece) noexcept {
  if (static_cast<unsigned>(square) >= 64) {
    return;
  }
  clear_square_impl<UpdateKey>(square);
  if (piece == Piece::None) {
    return;
  }
  const int color = static_cast<int>(color_of(piece));
  const int type = static_cast<int>(type_of(piece));
  const Bitboard mask = square_bb(square);
  pieces_[color][type] |= mask;
  occupied_[color] |= mask;
  board_[static_cast<unsigned>(square)] = piece;
  if constexpr (UpdateKey) {
    key_ ^= piece_key(piece, square);
  }
}

void Position::put_piece(Square square, Piece piece) noexcept {
  put_piece_impl<true>(square, piece);
}

template <bool UpdateKey>
void Position::clear_square_impl(Square square) noexcept {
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
  if constexpr (UpdateKey) {
    key_ ^= piece_key(piece, square);
  }
}

void Position::clear_square(Square square) noexcept {
  clear_square_impl<true>(square);
}

void Position::set_side_to_move(Color color) noexcept {
  if (side_to_move_ == color) {
    return;
  }
  key_ ^= side_key();
  side_to_move_ = color;
}

void Position::set_castling_rights(CastlingRight rights) noexcept {
  if (castling_rights_ == rights) {
    return;
  }
  key_ ^= castling_key(castling_rights_);
  key_ ^= castling_key(rights);
  castling_rights_ = rights;
}

void Position::set_ep_square(Square square) noexcept {
  if (ep_square_ == square) {
    return;
  }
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

template <bool UpdateKey>
void Position::apply_move_impl(const Move& move) noexcept {
  const Square from = move.from();
  const Square to = move.to();
  const Piece moved = piece_on(from);
  if (move.is_null() || moved == Piece::None) {
    return;
  }

  const Color us = side_to_move_;
  const Color them = opposite(us);
  const PieceType moved_type = type_of(moved);
  const Piece captured = piece_on(to);
  const bool is_capture = move.is_capture() || captured != Piece::None;

  clear_square_impl<UpdateKey>(from);

  if (move.is_en_passant()) {
    clear_square_impl<UpdateKey>(make_square(file_of(to), rank_of(from)));
  }

  if (move.is_castle()) {
    const bool king_side = file_of(to) == 6;
    const int rank = rank_of(from);
    const Square rook_from = make_square(king_side ? 7 : 0, rank);
    const Square rook_to = make_square(king_side ? 5 : 3, rank);
    const Piece rook = piece_on(rook_from);
    if (rook != Piece::None) {
      clear_square_impl<UpdateKey>(rook_from);
      put_piece_impl<UpdateKey>(rook_to, rook);
    }
  }

  const Piece placed = move.is_promotion() ? make_piece(us, move.promotion()) : moved;
  put_piece_impl<UpdateKey>(to, placed);

  const auto set_rights = [this](CastlingRight rights) noexcept {
    if constexpr (UpdateKey) {
      set_castling_rights(rights);
    } else {
      castling_rights_ = rights;
    }
  };
  const auto strip_rights = [this, &set_rights](CastlingRight rights) noexcept {
    set_rights(static_cast<CastlingRight>(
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

  const Square next_ep =
      move.is_double_push()
          ? make_square(file_of(from), (rank_of(from) + rank_of(to)) / 2)
          : Square::None;
  if constexpr (UpdateKey) {
    set_ep_square(next_ep);
  } else {
    ep_square_ = next_ep;
  }

  if (moved_type == PieceType::Pawn || is_capture) {
    halfmove_clock_ = 0;
  } else {
    ++halfmove_clock_;
  }
  if (us == Color::Black) {
    ++fullmove_number_;
  }
  if constexpr (UpdateKey) {
    set_side_to_move(them);
  } else {
    side_to_move_ = them;
  }
}

void Position::apply_move(const Move& move) noexcept {
  apply_move_impl<true>(move);
}

void Position::apply_move_no_key(const Move& move) noexcept {
  apply_move_impl<false>(move);
}

void Position::refresh_key() noexcept {
  key_ = zobrist::compute_key(*this);
}

}  // namespace trioxide::position
