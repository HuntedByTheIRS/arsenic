#pragma once

#include <cstdint>

namespace trioxide::types {

using Bitboard = std::uint64_t;
using Key      = std::uint64_t;
using Score    = std::int32_t;
using Depth    = std::int32_t;

enum class Color : std::uint8_t {
  White,
  Black,
};

enum class PieceType : std::uint8_t {
  Pawn,
  Knight,
  Bishop,
  Rook,
  Queen,
  King,
  None,
};

enum class Square : std::uint8_t {
  A1, B1, C1, D1, E1, F1, G1, H1,
  A2, B2, C2, D2, E2, F2, G2, H2,
  A3, B3, C3, D3, E3, F3, G3, H3,
  A4, B4, C4, D4, E4, F4, G4, H4,
  A5, B5, C5, D5, E5, F5, G5, H5,
  A6, B6, C6, D6, E6, F6, G6, H6,
  A7, B7, C7, D7, E7, F7, G7, H7,
  A8 = 56, B8, C8, D8, E8, F8, G8, H8,
  None = 64,
};

enum class Piece : std::uint8_t {
  None = 0,
  WhitePawn,
  WhiteKnight,
  WhiteBishop,
  WhiteRook,
  WhiteQueen,
  WhiteKing,
  BlackPawn,
  BlackKnight,
  BlackBishop,
  BlackRook,
  BlackQueen,
  BlackKing,
};

enum class CastlingRight : std::uint8_t {
  None = 0,
  WhiteKingSide = 1 << 0,
  WhiteQueenSide = 1 << 1,
  BlackKingSide = 1 << 2,
  BlackQueenSide = 1 << 3,
};

constexpr int file_of(Square sq) noexcept {
  return static_cast<int>(sq) & 7;
}

constexpr int rank_of(Square sq) noexcept {
  return static_cast<int>(sq) >> 3;
}

constexpr Square make_square(int file, int rank) noexcept {
  return static_cast<Square>(rank * 8 + file);
}

constexpr Color opposite(Color color) noexcept {
  return color == Color::White ? Color::Black : Color::White;
}

constexpr Color color_of(Piece piece) noexcept {
  if (piece == Piece::None) {
    return Color::White;
  }
  return static_cast<std::uint8_t>(piece) <= static_cast<std::uint8_t>(Piece::WhiteKing)
             ? Color::White
             : Color::Black;
}

constexpr PieceType type_of(Piece piece) noexcept {
  if (piece == Piece::None) {
    return PieceType::None;
  }
  const auto value = static_cast<std::uint8_t>(piece);
  const auto offset = value <= static_cast<std::uint8_t>(Piece::WhiteKing) ? value - 1 : value - 7;
  return static_cast<PieceType>(offset);
}

constexpr Piece make_piece(Color color, PieceType type) noexcept {
  if (type == PieceType::None) {
    return Piece::None;
  }
  const int base = color == Color::White ? 1 : 7;
  return static_cast<Piece>(base + static_cast<int>(type));
}

constexpr CastlingRight operator|(CastlingRight a, CastlingRight b) noexcept {
  return static_cast<CastlingRight>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
}

constexpr CastlingRight operator&(CastlingRight a, CastlingRight b) noexcept {
  return static_cast<CastlingRight>(static_cast<std::uint8_t>(a) & static_cast<std::uint8_t>(b));
}

constexpr bool has_castling(CastlingRight rights, CastlingRight right) noexcept {
  return (static_cast<std::uint8_t>(rights) & static_cast<std::uint8_t>(right)) != 0;
}

}  // namespace trioxide::types
