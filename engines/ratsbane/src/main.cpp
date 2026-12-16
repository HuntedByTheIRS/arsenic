#include <iostream>

#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

int main() {
  const trioxide::uci::EngineInfo info{
      "Ratsbane", "huntedbytheirs", trioxide::util::kVersion};
  trioxide::uci::run(info, std::cin, std::cout);
  return 0;
}
