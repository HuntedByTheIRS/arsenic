#include <iostream>

#include "trioxide/version.hpp"

int main() {
  std::cout << "Ratsbane " << trioxide::util::kVersion << " (libtrioxide "
            << trioxide::util::kVersion << ")\n";
  return 0;
}
