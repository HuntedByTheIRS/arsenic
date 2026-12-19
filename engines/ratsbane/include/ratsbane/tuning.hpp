#pragma once

#include <string_view>

#include "trioxide/search.hpp"

namespace ratsbane::tuning {

// Runtime search policy knobs for experiments. Defaults match the shared
// libtrioxide search behavior.
void set_option(std::string_view name, int value) noexcept;
void reset() noexcept;
void apply(trioxide::search::Limits& limits) noexcept;

}  // namespace ratsbane::tuning
