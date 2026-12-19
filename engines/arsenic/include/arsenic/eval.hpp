#pragma once

#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

trioxide::types::Score evaluate(
    const trioxide::position::Position& position) noexcept;

trioxide::types::Score evaluate_skeleton(
    const trioxide::position::Position& position) noexcept;

// Loads a quantized network for evaluate. An empty path or "<empty>" clears
// the active network. Call only while no search is running.
bool load_nnue(std::string_view path);
void clear_nnue() noexcept;
bool has_nnue() noexcept;

}  // namespace arsenic::eval
