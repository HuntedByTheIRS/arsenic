#include <algorithm>
#include <iostream>
#include <string_view>

#include "ratsbane/planning.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/plan.hpp"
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
    check(reset_limits.plan.move_count == 0, "reset clears plan context");
    check(reset_limits.tuning.plan_lmr_matched_delta == 0 &&
              reset_limits.tuning.plan_lmr_low_confidence_extra == 0 &&
              reset_limits.tuning.plan_order_bonus == 0,
          "reset clears plan reduction options");

    reset();
    Limits default_limits;
    on_search_limits(default_limits, *passed, Clock{});
    check(default_limits.plan.move_count == 0 &&
              default_limits.plan.plan_score == 0 &&
              default_limits.plan.confidence == 0,
          "default options leave the plan context empty");
    check(default_limits.tuning.plan_lmr_matched_delta == 0 &&
              default_limits.tuning.plan_lmr_low_confidence_extra == 0 &&
              default_limits.tuning.plan_order_bonus == 0,
          "default options leave plan reductions off");

    clear_tables();
    const auto plain_result = search(*passed, Limits{.max_depth = 5});
    clear_tables();
    Limits default_search{.max_depth = 5};
    on_search_limits(default_search, *passed, Clock{});
    const auto planned_default = search(*passed, default_search);
    check(planned_default.best_move == plain_result.best_move &&
              planned_default.score == plain_result.score &&
              planned_default.nodes == plain_result.nodes,
          "default planning options keep baseline search exact");

    set_option("Plan LMR Matched Delta", 2);
    set_option("Plan LMR Low Confidence Extra", 1);
    set_option("Plan Confidence Threshold", 400);
    set_option("Plan Order Bonus", 2500);
    set_option("Plan Count", 1);
    Limits conditioned;
    on_search_limits(conditioned, *passed, Clock{});
    check(conditioned.tuning.plan_lmr_matched_delta == 2,
          "plan lmr matched delta reaches limits");
    check(conditioned.tuning.plan_lmr_low_confidence_extra == 1,
          "plan lmr low confidence extra reaches limits");
    check(conditioned.tuning.plan_confidence_threshold == 400,
          "plan confidence threshold reaches limits");
    check(conditioned.tuning.plan_order_bonus == 2500,
          "plan order bonus reaches limits");
    check(conditioned.plan.move_count > 0,
          "plan conditioned options populate the plan context");
    check(has_plan_move(conditioned.plan, Move(Square::E5, Square::E6)),
          "passed pawn push enters the plan context");
    const auto top_options = trioxide::plan::options(*passed, 1);
    check(!top_options.empty(), "passed position has a plan option");
    if (!top_options.empty()) {
      check(conditioned.plan.plan_score == top_options.front().value,
            "plan score records the top option value");
      const int expected_confidence =
          std::clamp(top_options.front().value * 1000 / 200, 0, 1000);
      check(conditioned.plan.confidence == expected_confidence,
            "plan confidence scales the top option value");
    }

    // Option effect sanity: the order bonus changes the search on this
    // position relative to the planning defaults.
    clear_tables();
    Limits ordered_limits{.max_depth = 5};
    on_search_limits(ordered_limits, *passed, Clock{});
    ordered_limits.tuning.plan_order_bonus = 100000;
    const auto ordered_result = search(*passed, ordered_limits);
    check(ordered_result.best_move.is_null() ||
              ordered_result.nodes > 0,
          "plan conditioned search returns a result");
    check(ordered_result.nodes != plain_result.nodes,
          "plan order bonus changes search node count");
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
