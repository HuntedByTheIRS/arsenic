#include "trioxide/evaluation.hpp"

#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

namespace {

constexpr types::Score kPieceValues[5] = {100, 320, 330, 500, 900};

types::Score material_for(const position::Position& position,
                          types::Color color) noexcept {
  types::Score total = 0;
  for (int index = 0; index < 5; ++index) {
    const auto type = static_cast<types::PieceType>(index);
    total += kPieceValues[index] * static_cast<types::Score>(
        bitboard::popcount(position.pieces(color, type)));
  }
  return total;
}

}  // namespace

types::Score evaluate(const position::Position& position) noexcept {
  const types::Score white = material_for(position, types::Color::White);
  const types::Score black = material_for(position, types::Color::Black);
  const types::Score difference = white - black;
  return position.side_to_move() == types::Color::White ? difference : -difference;
}

}  // namespace trioxide::evaluation
