#pragma once

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

types::Score evaluate(const position::Position& position) noexcept;

}  // namespace trioxide::evaluation
