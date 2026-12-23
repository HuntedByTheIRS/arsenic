#include "trioxide/position.hpp"

#include <array>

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

constexpr std::array<std::uint8_t, 64> make_rook_rights_clear() {
  std::array<std::uint8_t, 64> table{};
  table[static_cast<std::size_t>(Square::A1)] =
      static_cast<std::uint8_t>(CastlingRight::WhiteQueenSide);
  table[static_cast<std::size_t>(Square::H1)] =
      static_cast<std::uint8_t>(CastlingRight::WhiteKingSide);
  table[static_cast<std::size_t>(Square::A8)] =
      static_cast<std::uint8_t>(CastlingRight::BlackQueenSide);
  table[static_cast<std::size_t>(Square::H8)] =
      static_cast<std::uint8_t>(CastlingRight::BlackKingSide);
  return table;
}

constexpr std::array<std::uint8_t, 64> kRookRightsClear =
    make_rook_rights_clear();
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
  const unsigned to_index = static_cast<unsigned>(to);
  if (to_index >= 64) {
    return;
  }

  const Color us = side_to_move_;
  const Color them = opposite(us);
  const PieceType moved_type = type_of(moved);
  const Piece captured = piece_on(to);
  const bool is_capture = move.is_capture() || captured != Piece::None;
  const Bitboard from_bb = square_bb(from);
  const Bitboard to_bb = square_bb(to);
  const int us_index = static_cast<int>(us);
  const int moved_type_index = static_cast<int>(moved_type);
  const unsigned from_index = static_cast<unsigned>(from);
  types::Key key = key_;

  const bool special_move = move.is_en_passant() || move.is_castle() ||
                            move.is_promotion();
  if (!special_move) {
    if (captured != Piece::None) {
      const int captured_color = static_cast<int>(color_of(captured));
      const int captured_type = static_cast<int>(type_of(captured));
      pieces_[captured_color][captured_type] &= ~to_bb;
      occupied_[captured_color] &= ~to_bb;
      if constexpr (UpdateKey) {
        key ^= piece_key(captured, to);
      }
    }
    pieces_[us_index][moved_type_index] =
        (pieces_[us_index][moved_type_index] & ~from_bb) | to_bb;
    occupied_[us_index] = (occupied_[us_index] & ~from_bb) | to_bb;
    board_[from_index] = Piece::None;
    board_[to_index] = moved;
    if constexpr (UpdateKey) {
      key ^= piece_key(moved, from);
      key ^= piece_key(moved, to);
    }
  } else {
    pieces_[us_index][moved_type_index] &= ~from_bb;
    occupied_[us_index] &= ~from_bb;
    board_[from_index] = Piece::None;
    if constexpr (UpdateKey) {
      key ^= piece_key(moved, from);
    }

    if (move.is_en_passant()) {
      const Square captured_square =
          make_square(file_of(to), rank_of(from));
      const Piece captured_pawn =
          board_[static_cast<unsigned>(captured_square)];
      if (captured_pawn != Piece::None) {
        const int captured_color = static_cast<int>(color_of(captured_pawn));
        const int captured_type = static_cast<int>(type_of(captured_pawn));
        const Bitboard captured_bb = square_bb(captured_square);
        pieces_[captured_color][captured_type] &= ~captured_bb;
        occupied_[captured_color] &= ~captured_bb;
        board_[static_cast<unsigned>(captured_square)] = Piece::None;
        if constexpr (UpdateKey) {
          key ^= piece_key(captured_pawn, captured_square);
        }
      }
    }

    if (move.is_castle()) {
      const bool king_side = file_of(to) == 6;
      const int rank = rank_of(from);
      const Square rook_from = make_square(king_side ? 7 : 0, rank);
      const Square rook_to = make_square(king_side ? 5 : 3, rank);
      const Piece rook = piece_on(rook_from);
      if (rook != Piece::None) {
        const int rook_color = static_cast<int>(color_of(rook));
        const int rook_type = static_cast<int>(type_of(rook));
        const Bitboard rook_from_bb = square_bb(rook_from);
        const Bitboard rook_to_bb = square_bb(rook_to);
        pieces_[rook_color][rook_type] &= ~rook_from_bb;
        occupied_[rook_color] &= ~rook_from_bb;
        board_[static_cast<unsigned>(rook_from)] = Piece::None;
        if constexpr (UpdateKey) {
          key ^= piece_key(rook, rook_from);
        }
        const Piece rook_dest = board_[static_cast<unsigned>(rook_to)];
        if (rook_dest != Piece::None) {
          const int dest_color = static_cast<int>(color_of(rook_dest));
          const int dest_type = static_cast<int>(type_of(rook_dest));
          pieces_[dest_color][dest_type] &= ~rook_to_bb;
          occupied_[dest_color] &= ~rook_to_bb;
          if constexpr (UpdateKey) {
            key ^= piece_key(rook_dest, rook_to);
          }
        }
        pieces_[rook_color][rook_type] |= rook_to_bb;
        occupied_[rook_color] |= rook_to_bb;
        board_[static_cast<unsigned>(rook_to)] = rook;
        if constexpr (UpdateKey) {
          key ^= piece_key(rook, rook_to);
        }
      }
    }

    if (captured != Piece::None) {
      const int captured_color = static_cast<int>(color_of(captured));
      const int captured_type = static_cast<int>(type_of(captured));
      pieces_[captured_color][captured_type] &= ~to_bb;
      occupied_[captured_color] &= ~to_bb;
      if constexpr (UpdateKey) {
        key ^= piece_key(captured, to);
      }
    }

    const Piece placed =
        move.is_promotion() ? make_piece(us, move.promotion()) : moved;
    const int placed_type = static_cast<int>(type_of(placed));
    pieces_[us_index][placed_type] |= to_bb;
    occupied_[us_index] |= to_bb;
    board_[to_index] = placed;
    if constexpr (UpdateKey) {
      key ^= piece_key(placed, to);
    }
  }

  if (castling_rights_ != CastlingRight::None) {
    std::uint8_t rights_bits = static_cast<std::uint8_t>(castling_rights_);
    if (moved_type == PieceType::King) {
      const std::uint8_t clear =
          us == Color::White
              ? static_cast<std::uint8_t>(CastlingRight::WhiteKingSide) |
                    static_cast<std::uint8_t>(CastlingRight::WhiteQueenSide)
              : static_cast<std::uint8_t>(CastlingRight::BlackKingSide) |
                    static_cast<std::uint8_t>(CastlingRight::BlackQueenSide);
      rights_bits &= static_cast<std::uint8_t>(~clear);
    } else if (moved_type == PieceType::Rook) {
      rights_bits &= static_cast<std::uint8_t>(~kRookRightsClear[from_index]);
    }
    if (captured != Piece::None && type_of(captured) == PieceType::Rook) {
      rights_bits &= static_cast<std::uint8_t>(~kRookRightsClear[to_index]);
    }
    const CastlingRight rights = static_cast<CastlingRight>(rights_bits);
    if (rights != castling_rights_) {
      if constexpr (UpdateKey) {
        key ^= castling_key(castling_rights_);
        key ^= castling_key(rights);
      }
      castling_rights_ = rights;
    }
  }

  const Square next_ep =
      move.is_double_push()
          ? make_square(file_of(from), (rank_of(from) + rank_of(to)) / 2)
          : Square::None;
  if (next_ep != ep_square_) {
    if constexpr (UpdateKey) {
      key ^= ep_key(ep_square_);
      key ^= ep_key(next_ep);
    }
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
    key ^= side_key();
    key_ = key;
  }
  side_to_move_ = them;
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
