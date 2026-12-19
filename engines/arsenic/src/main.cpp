#include <iostream>

#include "arsenic/eval.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

int main() {
  trioxide::uci::EngineInfo info{
      "Arsenic", "huntedbytheirs", trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 50,
                             .increment_percent = 75,
                             .safety_margin_ms = 50,
                             .move_overhead_ms = 30,
                             .increment_moves = 25}};
  info.skeleton_eval = arsenic::eval::evaluate_skeleton;
  trioxide::uci::run(info, std::cin, std::cout, arsenic::eval::evaluate);
  return 0;
}
