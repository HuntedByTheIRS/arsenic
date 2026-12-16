#include "trioxide/perft.hpp"

#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"

namespace trioxide::perft {

namespace {

using move::Move;

std::uint64_t count_nodes(position::Position& position, int depth) {
  if (depth == 0) {
    return 1;
  }
  std::vector<Move> moves;
  movegen::generate_legal(position, moves);
  if (depth == 1) {
    return moves.size();
  }
  std::uint64_t nodes = 0;
  for (const Move& move : moves) {
    position::Position next = position;
    next.apply_move(move);
    nodes += count_nodes(next, depth - 1);
  }
  return nodes;
}

}  // namespace

std::uint64_t perft(const position::Position& position, int depth) {
  if (depth < 0) {
    return 0;
  }
  position::Position copy = position;
  return count_nodes(copy, depth);
}

}  // namespace trioxide::perft
