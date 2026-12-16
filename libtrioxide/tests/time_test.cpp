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

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "time_test passed\n";
  return 0;
}
