#pragma once

#include <array>
#include <cstdint>

#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide {

class Position {
 public:
  Position() = default;

  Color side_to_move() const noexcept;
  CastlingRight castling_rights() const noexcept;
  Square ep_square() const noexcept;
  std::uint32_t halfmove_clock() const noexcept;
  std::uint32_t fullmove_number() const noexcept;

  Bitboard pieces(Color color, PieceType type) const noexcept;
  Bitboard occupancy(Color color) const noexcept;
  Bitboard occupancy() const noexcept;
  Piece piece_on(Square square) const noexcept;
  bool is_empty(Square square) const noexcept;
  Square king_square(Color color) const noexcept;

  void put_piece(Square square, Piece piece) noexcept;
  void clear_square(Square square) noexcept;
  void set_side_to_move(Color color) noexcept;
  void set_castling_rights(CastlingRight rights) noexcept;
  void set_ep_square(Square square) noexcept;
  void set_halfmove_clock(std::uint32_t clock) noexcept;
  void set_fullmove_number(std::uint32_t number) noexcept;

 private:
  Bitboard pieces_[2][6] = {};
  Bitboard occupied_[2] = {};
  std::array<Piece, 64> board_{};
  Color side_to_move_ = Color::White;
  CastlingRight castling_rights_ = CastlingRight::None;
  Square ep_square_ = Square::None;
  std::uint32_t halfmove_clock_ = 0;
  std::uint32_t fullmove_number_ = 1;
};

}  // namespace trioxide
