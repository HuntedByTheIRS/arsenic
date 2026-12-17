#include <array>
#include <iostream>

#include "ratsbane/eval.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

namespace {

constexpr std::array<trioxide::uci::SpinOption, 6> kExperimentOptions{{
    {"King Attack Scale", 150, 25, 300},
    {"King Attack Stack Scale", 200, 0, 400},
    {"Mobility Scale", 125, 0, 250},
    {"Passed Pawn Scale", 150, 0, 300},
    {"Hanging Piece Scale", 150, 0, 300},
    {"Tempo Bonus", 14, -50, 100},
}};

}  // namespace

int main() {
  const trioxide::uci::EngineInfo info{
      "Ratsbane",
      "huntedbytheirs",
      trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 30,
                             .increment_percent = 75,
                             .safety_margin_ms = 50,
                             .move_overhead_ms = 30,
                             .increment_moves = 25},
      kExperimentOptions,
      ratsbane::eval::set_experiment_option};
  trioxide::uci::run(info, std::cin, std::cout, ratsbane::eval::evaluate);
  return 0;
}
