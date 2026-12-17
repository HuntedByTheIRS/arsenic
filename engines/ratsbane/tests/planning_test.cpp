#include <iostream>
#include <string_view>

#include "ratsbane/planning.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/search.hpp"
#include "trioxide/time.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

bool contains(const std::vector<trioxide::move::Move>& moves,
              trioxide::move::Move move) {
  for (const auto& item : moves) {
    if (item == move) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::fen;
  using namespace trioxide::search;
  using namespace trioxide::time;
  using namespace trioxide::move;
  using namespace ratsbane::planning;

  const auto passed = parse_fen("k7/8/8/4P3/8/8/8/4K3 w - - 0 1");
  check(passed.has_value(), "parse planning position");
  if (passed.has_value()) {
    reset();
    Limits limits;
    on_search_limits(limits, *passed, Clock{});
    check(limits.root_bonus_moves.empty(), "default options do not touch limits");
    check(limits.root_extended_moves.empty(), "default options do not extend");

    set_option("Plan Bonus", 5000);
    set_option("Plan Extension", 1);
    set_option("Plan Count", 1);
    on_search_limits(limits, *passed, Clock{});
    check(limits.root_ordering_bonus == 5000, "plan bonus reaches limits");
    check(contains(limits.root_bonus_moves, Move(Square::E5, Square::E6)),
          "passed pawn push gets a plan bonus");
    check(contains(limits.root_extended_moves, Move(Square::E5, Square::E6)),
          "passed pawn push gets an extension");

    reset();
    Limits reset_limits;
    on_search_limits(reset_limits, *passed, Clock{});
    check(reset_limits.root_bonus_moves.empty(), "reset clears plan options");
  }

  reset();
  set_option("Prophet Extra Percent", 100);
  Limits timed;
  timed.soft_time_ms = 1000;
  timed.max_time_ms = 2000;
  on_search_limits(timed, passed.value(), Clock{});
  check(timed.soft_time_ms == 1000 && timed.max_time_ms == 2000,
        "missing prophet model leaves time unchanged");
  reset();

  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "planning tests passed\n";
  return 0;
}
