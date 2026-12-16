#include "trioxide/perft.hpp"

#include <cstddef>
#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"

namespace trioxide::perft {

namespace {

using move::Move;

std::uint64_t count_nodes(position::Position& position, int depth,
                          std::vector<std::vector<Move>>& move_stack) {
  if (depth == 0) {
    return 1;
  }
  if (depth == 1) {
    return movegen::count_legal(position);
  }
  std::vector<Move>& moves = move_stack[static_cast<std::size_t>(depth)];
  movegen::generate_legal(position, moves);
  std::uint64_t nodes = 0;
  for (const Move& move : moves) {
    position::Position next = position;
    next.apply_move_no_key(move);
    nodes += count_nodes(next, depth - 1, move_stack);
  }
  return nodes;
}

}  // namespace

std::uint64_t perft(const position::Position& position, int depth) {
  if (depth < 0) {
    return 0;
  }
  position::Position copy = position;
  std::vector<std::vector<Move>> move_stack(
      static_cast<std::size_t>(depth) + 1);
  for (auto& moves : move_stack) {
    moves.reserve(256);
  }
  return count_nodes(copy, depth, move_stack);
}

}  // namespace trioxide::perft
