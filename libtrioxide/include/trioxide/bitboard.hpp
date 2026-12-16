#pragma once

#include <bit>
#include <cstdint>

#include "trioxide/types.hpp"

namespace trioxide::bitboard {

using types::Bitboard;
using types::Square;

inline constexpr Bitboard kFileA = 0x0101010101010101ULL;
inline constexpr Bitboard kFileH = kFileA << 7;
inline constexpr Bitboard kRank1 = 0xFFULL;
inline constexpr Bitboard kRank8 = kRank1 << 56;
inline constexpr Bitboard kDarkSquares  = 0xAA55AA55AA55AA55ULL;
inline constexpr Bitboard kLightSquares = ~kDarkSquares;
inline constexpr Bitboard kAllSquares   = ~Bitboard{0};

constexpr Bitboard square_bb(Square sq) noexcept {
  return sq == Square::None ? Bitboard{0} : (Bitboard{1} << static_cast<unsigned>(sq));
}

constexpr bool test(Bitboard bb, Square sq) noexcept {
  return (bb & square_bb(sq)) != 0;
}

constexpr Bitboard set(Bitboard bb, Square sq) noexcept {
  return bb | square_bb(sq);
}

constexpr Bitboard clear(Bitboard bb, Square sq) noexcept {
  return bb & ~square_bb(sq);
}

constexpr Bitboard toggle(Bitboard bb, Square sq) noexcept {
  return bb ^ square_bb(sq);
}

constexpr bool empty(Bitboard bb) noexcept {
  return bb == 0;
}

constexpr Bitboard file_bb(int file) noexcept {
  return kFileA << file;
}

constexpr Bitboard rank_bb(int rank) noexcept {
  return kRank1 << (rank * 8);
}

constexpr int popcount(Bitboard bb) noexcept {
  return std::popcount(bb);
}

constexpr Square lsb(Bitboard bb) noexcept {
  return bb == 0 ? Square::None : static_cast<Square>(std::countr_zero(bb));
}

constexpr Square msb(Bitboard bb) noexcept {
  return bb == 0 ? Square::None : static_cast<Square>(std::bit_width(bb) - 1);
}

constexpr Square pop_lsb(Bitboard& bb) noexcept {
  const Square sq = lsb(bb);
  if (sq != Square::None) {
    bb &= bb - 1;
  }
  return sq;
}

constexpr Square pop_msb(Bitboard& bb) noexcept {
  const Square sq = msb(bb);
  if (sq != Square::None) {
    bb ^= square_bb(sq);
  }
  return sq;
}

constexpr bool more_than_one(Bitboard bb) noexcept {
  return (bb & (bb - 1)) != 0;
}

constexpr bool is_single(Bitboard bb) noexcept {
  return std::has_single_bit(bb);
}

}  // namespace trioxide::bitboard
