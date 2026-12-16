#pragma once

#include <cstddef>
#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"

namespace trioxide::movegen {

void generate_pseudo_legal(const position::Position& position,
                           std::vector<move::Move>& moves);
void generate_legal(const position::Position& position,
                    std::vector<move::Move>& moves);
std::vector<move::Move> generate_legal(const position::Position& position);
std::size_t count_legal(const position::Position& position);

}  // namespace trioxide::movegen
