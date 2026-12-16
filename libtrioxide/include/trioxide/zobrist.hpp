#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::zobrist {

using Key = types::Key;

namespace detail {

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

}  // namespace detail

inline Key piece_key(types::Piece piece, types::Square square) noexcept {
  if (piece == types::Piece::None || static_cast<unsigned>(square) >= 64) {
    return 0;
  }
  const auto piece_index = static_cast<std::size_t>(piece) - 1;
  return detail::kTables.pieces[piece_index * 64 +
                                static_cast<std::size_t>(square)];
}

inline Key castling_key(types::CastlingRight rights) noexcept {
  return detail::kTables.castling[static_cast<std::uint8_t>(rights) & 0x0F];
}

inline Key ep_key(types::Square square) noexcept {
  if (square == types::Square::None || static_cast<unsigned>(square) >= 64) {
    return 0;
  }
  return detail::kTables.ep[static_cast<unsigned>(square)];
}

inline Key side_key() noexcept {
  return detail::kTables.side;
}

Key compute_key(const position::Position& position) noexcept;

}  // namespace trioxide::zobrist
