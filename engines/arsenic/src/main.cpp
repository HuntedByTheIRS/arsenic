#include <iostream>

#include "arsenic/eval.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

int main() {
  const trioxide::uci::EngineInfo info{
      "Arsenic", "huntedbytheirs", trioxide::util::kVersion};
  trioxide::uci::run(info, std::cin, std::cout, arsenic::eval::evaluate);
  return 0;
}
