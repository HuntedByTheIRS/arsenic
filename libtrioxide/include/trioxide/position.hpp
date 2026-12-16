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

  types::Color side_to_move() const noexcept;
  types::CastlingRight castling_rights() const noexcept;
  types::Square ep_square() const noexcept;
  std::uint32_t halfmove_clock() const noexcept;
  std::uint32_t fullmove_number() const noexcept;
  types::Key key() const noexcept;

  types::Bitboard pieces(types::Color color, types::PieceType type) const noexcept;
  types::Bitboard occupancy(types::Color color) const noexcept;
  types::Bitboard occupancy() const noexcept;
  types::Piece piece_on(types::Square square) const noexcept;
  bool is_empty(types::Square square) const noexcept;
  types::Square king_square(types::Color color) const noexcept;

  void put_piece(types::Square square, types::Piece piece) noexcept;
  void clear_square(types::Square square) noexcept;
  void set_side_to_move(types::Color color) noexcept;
  void set_castling_rights(types::CastlingRight rights) noexcept;
  void set_ep_square(types::Square square) noexcept;
  void set_halfmove_clock(std::uint32_t clock) noexcept;
  void set_fullmove_number(std::uint32_t number) noexcept;
  void apply_move(const move::Move& move) noexcept;
  void refresh_key() noexcept;

 private:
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
