#include <iostream>

#include "ratsbane/eval.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

int main() {
  const trioxide::uci::EngineInfo info{
      "Ratsbane", "huntedbytheirs", trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 20,
                             .increment_percent = 100,
                             .safety_margin_ms = 20,
                             .move_overhead_ms = 10}};
  trioxide::uci::run(info, std::cin, std::cout, ratsbane::eval::evaluate);
  return 0;
}
