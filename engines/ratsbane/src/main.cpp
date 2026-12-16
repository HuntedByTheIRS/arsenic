#include <iostream>

#include "trioxide/version.hpp"

int main() {
  std::cout << "Ratsbane " << trioxide::kVersion << " (libtrioxide " << trioxide::kVersion << ")\n";
  return 0;
}
