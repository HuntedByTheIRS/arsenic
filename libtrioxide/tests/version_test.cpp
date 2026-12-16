#include <iostream>

#include "trioxide/version.hpp"

int main() {
  if (trioxide::util::name() != "libtrioxide" || trioxide::util::version().empty()) {
    std::cerr << "version_test failed\n";
    return 1;
  }
  std::cout << "version_test passed\n";
  return 0;
}
