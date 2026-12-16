#include <iostream>
#include <string_view>

#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide;

  const auto start = fen::parse_fen(fen::kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    check(evaluation::evaluate(*start) == 0, "start position is even");
  }

  const auto white_up = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1");
  check(white_up.has_value(), "parse white up");
  if (white_up.has_value()) {
    check(evaluation::evaluate(*white_up) == 900, "white queen counts for white");
  }

  const auto black_to_move = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 b - - 0 1");
  check(black_to_move.has_value(), "parse black to move");
  if (black_to_move.has_value()) {
    check(evaluation::evaluate(*black_to_move) == -900,
          "score is from side to move");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "evaluation_test passed\n";
  return 0;
}
