#pragma once

#include <array>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

using PieceSquareTable = std::array<types::Score, 64>;

struct Parameters {
  std::array<types::Score, 6> piece_values{};
  std::array<PieceSquareTable, 6> piece_square{};
};

// Tables are written with rank 8 first. This flips them into square order,
// where A1 is index 0 and H8 is index 63.
constexpr PieceSquareTable make_table_from_view(PieceSquareTable view) noexcept {
  PieceSquareTable table{};
  for (int index = 0; index < 64; ++index) {
    table[index] = view[index ^ 56];
  }
  return table;
}

const Parameters& default_parameters() noexcept;

types::Score evaluate(const position::Position& position,
                      const Parameters& parameters) noexcept;
types::Score evaluate(const position::Position& position) noexcept;

}  // namespace trioxide::evaluation
