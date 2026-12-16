#include "trioxide/zobrist.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include "trioxide/bitboard.hpp"

namespace trioxide::zobrist {
namespace {

using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::make_piece;
using bitboard::pop_lsb;

constexpr Key splitmix64(Key& state) noexcept {
  state += 0x9e3779b97f4a7c15ULL;
  Key value = state;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

struct Tables {
  std::array<Key, 12 * 64> pieces{};
  std::array<Key, 16> castling{};
  std::array<Key, 64> ep{};
  Key side = 0;
};

constexpr Tables make_tables() noexcept {
  Tables tables{};
  Key state = 0x9e3779b97f4a7c15ULL;
  for (Key& key : tables.pieces) {
    key = splitmix64(state);
  }
  for (std::size_t i = 1; i < tables.castling.size(); ++i) {
    tables.castling[i] = splitmix64(state);
  }
  for (Key& key : tables.ep) {
    key = splitmix64(state);
  }
  tables.side = splitmix64(state);
  return tables;
}

inline constexpr Tables kTables = make_tables();

}  // namespace

Key piece_key(Piece piece, Square square) noexcept {
  if (piece == Piece::None || static_cast<unsigned>(square) >= 64) {
    return 0;
  }
  const auto piece_index = static_cast<std::size_t>(piece) - 1;
  return kTables.pieces[piece_index * 64 + static_cast<std::size_t>(square)];
}

Key castling_key(CastlingRight rights) noexcept {
  return kTables.castling[static_cast<std::uint8_t>(rights) & 0x0F];
}

Key ep_key(Square square) noexcept {
  if (square == Square::None || static_cast<unsigned>(square) >= 64) {
    return 0;
  }
  return kTables.ep[static_cast<unsigned>(square)];
}

Key side_key() noexcept {
  return kTables.side;
}

Key compute_key(const position::Position& position) noexcept {
  Key key = 0;
  for (const Color color : {Color::White, Color::Black}) {
    for (const PieceType type : {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen, PieceType::King}) {
      types::Bitboard pieces = position.pieces(color, type);
      const Piece piece = make_piece(color, type);
      while (pieces != 0) {
        const Square square = pop_lsb(pieces);
        key ^= piece_key(piece, square);
      }
    }
  }
  key ^= castling_key(position.castling_rights());
  if (position.ep_square() != Square::None) {
    key ^= ep_key(position.ep_square());
  }
  if (position.side_to_move() == Color::Black) {
    key ^= side_key();
  }
  return key;
}

}  // namespace trioxide::zobrist
