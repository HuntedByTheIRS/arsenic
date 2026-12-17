#include "trioxide/time.hpp"

namespace trioxide::time {

namespace {

constexpr std::int64_t kHardTimeFactor = 2;
// Small increments benefit from spending more of the remaining clock; large
// increments already spread time across the game on their own.
constexpr std::int64_t kSmallIncrementLimitMs = 500;

std::int64_t move_overhead(const Values& values) noexcept {
  return values.move_overhead_ms > 0 ? values.move_overhead_ms : 0;
}

std::int64_t safe_clock_cap(std::int64_t remaining,
                            const Values& values) noexcept {
  std::int64_t cap = remaining > values.safety_margin_ms
                         ? remaining - values.safety_margin_ms
                         : remaining / 2;
  if (cap < 1) {
    cap = 1;
  }
  return cap;
}

}  // namespace

std::int64_t allocate(const Clock& clock, const Values& values) noexcept {
  const std::int64_t overhead = move_overhead(values);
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
  const bool use_increment_moves =
      clock.increment_ms > 0 &&
      clock.increment_ms <= kSmallIncrementLimitMs &&
      values.increment_percent > 0 && values.increment_moves > 0;
  const int moves =
      clock.moves_to_go > 0
          ? clock.moves_to_go
          : (use_increment_moves ? values.increment_moves
                                 : values.default_moves);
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
  const std::int64_t cap = safe_clock_cap(remaining, values);
  if (budget > cap) {
    budget = cap;
  }
  if (budget < 1) {
    budget = 1;
  }
  return budget;
}

Budget allocate_budget(const Clock& clock, const Values& values) noexcept {
  if (clock.move_time_ms > 0) {
    // A fixed movetime is an exact search duration; no soft early stop.
    return Budget{0, allocate(clock, values)};
  }
  if (clock.remaining_ms <= 0) {
    return Budget{};
  }
  const std::int64_t soft = allocate(clock, values);
  const std::int64_t overhead = move_overhead(values);
  std::int64_t remaining = clock.remaining_ms - overhead;
  if (remaining < 1) {
    remaining = 1;
  }
  const std::int64_t cap = safe_clock_cap(remaining, values);
  // Unstable positions can run to twice the soft target, but never past the
  // time left after overhead and the safety margin.
  std::int64_t hard = soft;
  if (soft <= cap / kHardTimeFactor) {
    hard = soft * kHardTimeFactor;
  } else {
    hard = cap;
  }
  if (hard > cap) {
    hard = cap;
  }
  if (hard < soft) {
    hard = soft;
  }
  return Budget{soft, hard};
}

}  // namespace trioxide::time
