#pragma once

#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

trioxide::types::Score evaluate_skeleton(
    const trioxide::position::Position& position) noexcept;

void set_experiment_option(std::string_view name, int value);
void reset_experiments() noexcept;

}  // namespace ratsbane::eval
