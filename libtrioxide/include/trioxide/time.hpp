#pragma once

#include <cstdint>

namespace trioxide::time {

struct Clock {
  std::int64_t remaining_ms = 0;
  std::int64_t increment_ms = 0;
  int moves_to_go = 0;
  std::int64_t move_time_ms = 0;
};

struct Values {
  int default_moves = 30;
  int increment_percent = 75;
  std::int64_t safety_margin_ms = 50;
  std::int64_t move_overhead_ms = 0;
  // Move horizon used in place of default_moves for small clock increments.
  // Zero keeps default_moves for increment clocks.
  int increment_moves = 0;
};

constexpr Values kDefaultValues{};

// Soft target for a clock move and the hard cap the search must not exceed.
// A zero soft_ms disables soft-stop checks, so fixed movetime searches run to
// hard_ms. A zero hard_ms means the clock carries no time limit.
struct Budget {
  std::int64_t soft_ms = 0;
  std::int64_t hard_ms = 0;
};

std::int64_t allocate(const Clock& clock,
                      const Values& values = kDefaultValues) noexcept;

Budget allocate_budget(const Clock& clock,
                       const Values& values = kDefaultValues) noexcept;

}  // namespace trioxide::time
