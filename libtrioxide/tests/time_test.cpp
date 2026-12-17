#include <iostream>
#include <string_view>

#include "trioxide/time.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide::time;

  {
    Clock clock;
    clock.remaining_ms = 3000;
    check(allocate(clock) == 100, "default moves splits remaining time");
  }
  {
    Clock clock;
    clock.remaining_ms = 1000;
    clock.moves_to_go = 5;
    check(allocate(clock) == 200, "movestogo divides remaining time");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.moves_to_go = 30;
    clock.increment_ms = 100;
    check(allocate(clock) == 175, "increment adds a fraction");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.move_time_ms = 200;
    check(allocate(clock) == 200, "movetime overrides clock");
  }
  {
    Clock clock;
    check(allocate(clock) == 0, "empty clock is untimed");
  }
  {
    Clock clock;
    clock.remaining_ms = 30;
    clock.moves_to_go = 1;
    check(allocate(clock) == 15, "safety margin caps budget");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    Values values;
    values.default_moves = 10;
    check(allocate(clock, values) == 300, "custom values change allocation");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    Values stable;
    stable.default_moves = 30;
    Values aggressive;
    aggressive.default_moves = 20;
    check(allocate(clock, stable) == 100,
          "stable engine values keep default pacing");
    check(allocate(clock, aggressive) == 150,
          "aggressive engine values spend more per move");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.moves_to_go = 30;
    clock.increment_ms = 100;
    Values aggressive;
    aggressive.increment_percent = 100;
    check(allocate(clock, aggressive) == 200,
          "aggressive engine values use full increment");
  }
  {
    Clock clock;
    clock.remaining_ms = 30;
    clock.moves_to_go = 1;
    Values values;
    values.safety_margin_ms = 20;
    check(allocate(clock, values) == 10,
          "smaller safety margin leaves more time");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    Values values;
    values.move_overhead_ms = 30;
    check(allocate(clock, values) == 99,
          "move overhead is subtracted from remaining time");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.move_time_ms = 200;
    Values values;
    values.move_overhead_ms = 30;
    check(allocate(clock, values) == 170,
          "move overhead is subtracted from movetime");
  }
  {
    Clock clock;
    clock.remaining_ms = 20;
    clock.moves_to_go = 1;
    Values values;
    values.move_overhead_ms = 30;
    const std::int64_t budget = allocate(clock, values);
    check(budget == 1, "overhead larger than clock clamps to one millisecond");
    check(budget > 0, "overhead never returns non-positive time for a clock");
  }
  {
    Clock clock;
    clock.move_time_ms = 10;
    Values values;
    values.move_overhead_ms = 30;
    check(allocate(clock, values) == 1,
          "overhead larger than movetime clamps to one millisecond");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    const Budget budget = allocate_budget(clock);
    check(budget.soft_ms == 100, "budget soft target matches allocate");
    check(budget.hard_ms == 200, "budget hard cap scales from soft target");
    check(budget.hard_ms > budget.soft_ms,
          "clock budget has room to extend unstable positions");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.moves_to_go = 30;
    clock.increment_ms = 100;
    const Budget budget = allocate_budget(clock);
    check(budget.soft_ms == 175, "budget includes increment in soft target");
    check(budget.hard_ms == 350, "budget hard cap scales with increment");
  }
  {
    Clock clock;
    clock.move_time_ms = 200;
    Values values;
    values.move_overhead_ms = 30;
    const Budget budget = allocate_budget(clock, values);
    check(budget.soft_ms == 0,
          "movetime disables soft early stopping");
    check(budget.hard_ms == 170, "movetime becomes the hard limit");
  }
  {
    Clock clock;
    const Budget budget = allocate_budget(clock);
    check(budget.soft_ms == 0 && budget.hard_ms == 0,
          "empty clock has no timing budget");
  }
  {
    Clock clock;
    clock.remaining_ms = 30;
    clock.moves_to_go = 1;
    const Budget budget = allocate_budget(clock);
    check(budget.soft_ms == 15 && budget.hard_ms == 15,
          "safety margin caps the hard limit too");
  }
  {
    Clock clock;
    clock.remaining_ms = 100;
    clock.moves_to_go = 3;
    const Budget budget = allocate_budget(clock);
    check(budget.soft_ms == 33, "short clock soft target divides remaining");
    check(budget.hard_ms == 50,
          "hard cap stays under the safe remaining time");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.moves_to_go = 30;
    clock.increment_ms = 100;
    Values values;
    values.move_overhead_ms = 30;
    const Budget budget = allocate_budget(clock, values);
    check(budget.soft_ms == 174,
          "budget soft target subtracts move overhead");
    check(budget.hard_ms == 348,
          "budget hard cap keeps the overhead margin");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.increment_ms = 100;
    Values values;
    values.increment_moves = 60;
    check(allocate(clock, values) == 125,
          "increment clocks use the increment move horizon");
    const Budget budget = allocate_budget(clock, values);
    check(budget.soft_ms == 125 && budget.hard_ms == 250,
          "increment move horizon drives the full budget");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.moves_to_go = 10;
    clock.increment_ms = 100;
    Values values;
    values.increment_moves = 60;
    check(allocate(clock, values) == 375,
          "explicit movestogo overrides the increment move horizon");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    Values values;
    values.increment_moves = 60;
    check(allocate(clock, values) == 100,
          "increment move horizon is ignored without an increment");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.increment_ms = 100;
    Values values;
    values.increment_moves = 60;
    values.increment_percent = 0;
    check(allocate(clock, values) == 100,
          "disabled increment usage ignores the increment move horizon");
  }
  {
    Clock clock;
    clock.remaining_ms = 3000;
    clock.increment_ms = 1000;
    Values values;
    values.increment_moves = 60;
    check(allocate(clock, values) == 850,
          "large increments keep the default move horizon");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "time_test passed\n";
  return 0;
}
