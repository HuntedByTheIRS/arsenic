#pragma once

#include <bit>
#include <cstdint>

#include "trioxide/types.hpp"

namespace trioxide {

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

}  // namespace trioxide
