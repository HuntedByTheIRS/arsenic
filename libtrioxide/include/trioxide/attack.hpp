#pragma once

#include <cstdint>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::attack {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Square;

Bitboard pawn_attacks(Color color, Square square) noexcept;
Bitboard knight_attacks(Square square) noexcept;
Bitboard king_attacks(Square square) noexcept;
Bitboard bishop_attacks(Square square, Bitboard occupied) noexcept;
Bitboard rook_attacks(Square square, Bitboard occupied) noexcept;
Bitboard queen_attacks(Square square, Bitboard occupied) noexcept;
Bitboard attacks_from(PieceType type, Color color, Square square, Bitboard occupied) noexcept;

Bitboard attackers_to(const position::Position& position, Square square, Color by) noexcept;
bool is_attacked(const position::Position& position, Square square, Color by) noexcept;
bool is_in_check(const position::Position& position, Color color) noexcept;

}  // namespace trioxide::attack
