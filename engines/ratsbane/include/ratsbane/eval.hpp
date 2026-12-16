#pragma once

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

}  // namespace ratsbane::eval
