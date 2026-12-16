#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::attack {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Square;

namespace detail {

using PawnTable = std::array<std::array<Bitboard, 64>, 2>;

struct SliderEntry {
  Bitboard mask;
  Bitboard magic;
  const Bitboard* table;
  std::uint8_t shift;
};

#if defined(__BMI2__)
struct PextEntry {
  Bitboard mask;
  const Bitboard* table;
};

extern const std::array<PextEntry, 64> kRookPextEntries;
extern const std::array<PextEntry, 64> kBishopPextEntries;
#else
extern const std::array<SliderEntry, 64> kRookEntries;
extern const std::array<SliderEntry, 64> kBishopEntries;
#endif
extern const PawnTable kPawnAttacks;
extern const std::array<Bitboard, 64> kKnightAttacks;
extern const std::array<Bitboard, 64> kKingAttacks;

}  // namespace detail

inline Bitboard pawn_attacks(Color color, Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return detail::kPawnAttacks[static_cast<std::size_t>(color)]
                             [static_cast<std::size_t>(square)];
}

inline Bitboard knight_attacks(Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return detail::kKnightAttacks[static_cast<std::size_t>(square)];
}

inline Bitboard king_attacks(Square square) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return detail::kKingAttacks[static_cast<std::size_t>(square)];
}

#if defined(__BMI2__)
inline Bitboard bishop_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  const detail::PextEntry& entry =
      detail::kBishopPextEntries[static_cast<std::size_t>(square)];
  return entry.table[static_cast<std::size_t>(
      _pext_u64(occupied, entry.mask))];
}

inline Bitboard rook_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  const detail::PextEntry& entry =
      detail::kRookPextEntries[static_cast<std::size_t>(square)];
  return entry.table[static_cast<std::size_t>(
      _pext_u64(occupied, entry.mask))];
}
#else
inline Bitboard bishop_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  const detail::SliderEntry& entry =
      detail::kBishopEntries[static_cast<std::size_t>(square)];
  const auto slot = static_cast<std::size_t>(
      ((occupied & entry.mask) * entry.magic) >> entry.shift);
  return entry.table[slot];
}

inline Bitboard rook_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  const detail::SliderEntry& entry =
      detail::kRookEntries[static_cast<std::size_t>(square)];
  const auto slot = static_cast<std::size_t>(
      ((occupied & entry.mask) * entry.magic) >> entry.shift);
  return entry.table[slot];
}
#endif

inline Bitboard queen_attacks(Square square, Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  return bishop_attacks(square, occupied) |
         rook_attacks(square, occupied);
}

inline Bitboard attacks_from(PieceType type, Color color, Square square,
                             Bitboard occupied) noexcept {
  if (square == Square::None) {
    return 0;
  }
  switch (type) {
    case PieceType::Pawn:
      return pawn_attacks(color, square);
    case PieceType::Knight:
      return knight_attacks(square);
    case PieceType::Bishop:
      return bishop_attacks(square, occupied);
    case PieceType::Rook:
      return rook_attacks(square, occupied);
    case PieceType::Queen:
      return bishop_attacks(square, occupied) |
             rook_attacks(square, occupied);
    case PieceType::King:
      return king_attacks(square);
    case PieceType::None:
      return 0;
  }
  return 0;
}

Bitboard attackers_to(const position::Position& position, Square square,
                      Color by) noexcept;
bool is_attacked(const position::Position& position, Square square,
                 Color by) noexcept;
bool is_in_check(const position::Position& position, Color color) noexcept;

}  // namespace trioxide::attack
