#pragma once

#include <cstdint>

#include "trioxide/position.hpp"

namespace trioxide::perft {

std::uint64_t perft(const position::Position& position, int depth);

}  // namespace trioxide::perft
