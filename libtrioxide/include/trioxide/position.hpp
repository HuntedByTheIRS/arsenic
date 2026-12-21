#pragma once

#include <array>
#include <cstdint>

#include "trioxide/bitboard.hpp"
#include "trioxide/move.hpp"
#include "trioxide/types.hpp"

namespace trioxide::position {

class Position {
 public:
  Position() = default;

  types::Color side_to_move() const noexcept { return side_to_move_; }
  types::CastlingRight castling_rights() const noexcept {
    return castling_rights_;
  }
  types::Square ep_square() const noexcept { return ep_square_; }
  std::uint32_t halfmove_clock() const noexcept { return halfmove_clock_; }
  std::uint32_t fullmove_number() const noexcept { return fullmove_number_; }
  types::Key key() const noexcept { return key_; }

  types::Bitboard pieces(types::Color color,
                         types::PieceType type) const noexcept {
    if (type == types::PieceType::None) {
      return 0;
    }
    return pieces_[static_cast<unsigned>(color)][static_cast<unsigned>(type)];
  }

  types::Bitboard occupancy(types::Color color) const noexcept {
    return occupied_[static_cast<unsigned>(color)];
  }

  types::Bitboard occupancy() const noexcept {
    return occupied_[0] | occupied_[1];
  }

  types::Piece piece_on(types::Square square) const noexcept {
    const auto index = static_cast<unsigned>(square);
    return index < 64 ? board_[index] : types::Piece::None;
  }

  const std::array<types::Piece, 64>& board() const noexcept { return board_; }

  bool is_empty(types::Square square) const noexcept {
    return piece_on(square) == types::Piece::None;
  }

  types::Square king_square(types::Color color) const noexcept {
    return bitboard::lsb(pieces(color, types::PieceType::King));
  }

  void put_piece(types::Square square, types::Piece piece) noexcept;
  void clear_square(types::Square square) noexcept;
  void set_side_to_move(types::Color color) noexcept;
  void set_castling_rights(types::CastlingRight rights) noexcept;
  void set_ep_square(types::Square square) noexcept;
  void set_halfmove_clock(std::uint32_t clock) noexcept;
  void set_fullmove_number(std::uint32_t number) noexcept;
  void apply_move(const move::Move& move) noexcept;
  // Leaves key() stale. Callers must refresh_key() before using the key.
  void apply_move_no_key(const move::Move& move) noexcept;
  void refresh_key() noexcept;

 private:
  template <bool UpdateKey>
  void put_piece_impl(types::Square square, types::Piece piece) noexcept;
  template <bool UpdateKey>
  void clear_square_impl(types::Square square) noexcept;
  template <bool UpdateKey>
  void apply_move_impl(const move::Move& move) noexcept;
  types::Bitboard pieces_[2][6] = {};
  types::Bitboard occupied_[2] = {};
  std::array<types::Piece, 64> board_{};
  types::Key key_ = 0;
  types::Color side_to_move_ = types::Color::White;
  types::CastlingRight castling_rights_ = types::CastlingRight::None;
  types::Square ep_square_ = types::Square::None;
  std::uint32_t halfmove_clock_ = 0;
  std::uint32_t fullmove_number_ = 1;
};

}  // namespace trioxide::position
