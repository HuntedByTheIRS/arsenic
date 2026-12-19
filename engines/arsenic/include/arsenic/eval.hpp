#pragma once

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

trioxide::types::Score evaluate_skeleton(
    const trioxide::position::Position& position) noexcept;

}  // namespace arsenic::eval
