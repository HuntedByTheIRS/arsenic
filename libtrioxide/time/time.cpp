#include "trioxide/time.hpp"

namespace trioxide::time {

std::int64_t allocate(const Clock& clock, const Values& values) noexcept {
  const std::int64_t overhead =
      values.move_overhead_ms > 0 ? values.move_overhead_ms : 0;
  if (clock.move_time_ms > 0) {
    std::int64_t budget = clock.move_time_ms - overhead;
    if (budget < 1) {
      budget = 1;
    }
    return budget;
  }
  if (clock.remaining_ms <= 0) {
    return 0;
  }
  const int moves = clock.moves_to_go > 0 ? clock.moves_to_go : values.default_moves;
  if (moves <= 0) {
    return 0;
  }
  std::int64_t remaining = clock.remaining_ms - overhead;
  if (remaining < 1) {
    remaining = 1;
  }
  std::int64_t budget = remaining / moves;
  if (clock.increment_ms > 0 && values.increment_percent > 0) {
    budget += clock.increment_ms * values.increment_percent / 100;
  }
  std::int64_t cap = remaining > values.safety_margin_ms
                         ? remaining - values.safety_margin_ms
                         : remaining / 2;
  if (cap < 1) {
    cap = 1;
  }
  if (budget > cap) {
    budget = cap;
  }
  if (budget < 1) {
    budget = 1;
  }
  return budget;
}

}  // namespace trioxide::time
