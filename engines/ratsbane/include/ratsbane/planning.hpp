#pragma once

#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/time.hpp"

namespace ratsbane::planning {

void set_option(std::string_view name, int value) noexcept;
void reset() noexcept;

// Root-only plan guidance and optional Search Prophet time scaling. The hook
// leaves search limits untouched while every experimental option is zero.
void on_search_limits(trioxide::search::Limits& limits,
                      const trioxide::position::Position& position,
                      const trioxide::time::Clock& clock);

}  // namespace ratsbane::planning
