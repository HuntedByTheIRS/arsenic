#include <array>
#include <iostream>
#include <string_view>

#include "ratsbane/eval.hpp"
#include "ratsbane/planning.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

namespace {

constexpr std::array<trioxide::uci::SpinOption, 12> kExperimentOptions{{
    {"King Attack Scale", 150, 25, 300},
    {"King Attack Stack Scale", 200, 0, 400},
    {"Mobility Scale", 125, 0, 250},
    {"Passed Pawn Scale", 150, 0, 300},
    {"Hanging Piece Scale", 150, 0, 300},
    {"Tempo Bonus", 14, -50, 100},
    {"Plan Bonus", 0, 0, 200000},
    {"Plan Extension", 0, 0, 1},
    {"Plan Count", 2, 0, 8},
    {"Prophet Extra Percent", 0, 0, 300},
    {"Prophet Threshold", 150, 0, 1000},
    {"Plan Gain Only", 0, 0, 1},
}};

void set_ratsbane_option(std::string_view name, int value) {
  ratsbane::eval::set_experiment_option(name, value);
  ratsbane::planning::set_option(name, value);
}

}  // namespace

int main() {
  const trioxide::uci::EngineInfo info{
      "Ratsbane",
      "huntedbytheirs",
      trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 50,
                             .increment_percent = 75,
                             .safety_margin_ms = 50,
                             .move_overhead_ms = 30,
                             .increment_moves = 25},
      kExperimentOptions,
      set_ratsbane_option,
      ratsbane::planning::on_search_limits};
  trioxide::uci::run(info, std::cin, std::cout, ratsbane::eval::evaluate);
  return 0;
}
