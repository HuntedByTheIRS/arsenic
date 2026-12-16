#include <iostream>
#include <string_view>

#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/types.hpp"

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
  using types::PieceType;
  using types::Score;
  using types::Square;

  const auto start = fen::parse_fen(fen::kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    check(evaluation::evaluate(*start) == 0, "start position is even");
  }

  evaluation::Parameters material;
  material.piece_values = {1, 3, 3, 5, 9, 0};
  const auto white_up = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1");
  check(white_up.has_value(), "parse white up");
  if (white_up.has_value()) {
    check(evaluation::evaluate(*white_up, material) == 9,
          "white queen counts for white");
  }

  const auto black_to_move = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 b - - 0 1");
  check(black_to_move.has_value(), "parse black to move");
  if (black_to_move.has_value()) {
    check(evaluation::evaluate(*black_to_move, material) == -9,
          "score is from side to move");
  }

  evaluation::PieceSquareTable view{};
  view[0] = 7;
  const auto table = evaluation::make_table_from_view(view);
  check(table[56] == 7, "view a8 lands on square a8");

  evaluation::Parameters mirrored;
  mirrored.piece_square[static_cast<int>(PieceType::Knight)]
                       [static_cast<int>(Square::E4)] = 11;
  const auto white_knight =
      fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  const auto black_knight =
      fen::parse_fen("4k3/8/8/4n3/8/8/8/4K3 b - - 0 1");
  check(white_knight.has_value() && black_knight.has_value(),
        "parse knight positions");
  if (white_knight.has_value() && black_knight.has_value()) {
    check(evaluation::evaluate(*white_knight, mirrored) == 11,
          "white piece uses table square");
    check(evaluation::evaluate(*black_knight, mirrored) == 11,
          "black piece uses mirrored table square");
  }

  evaluation::Parameters changed = evaluation::default_parameters();
  const auto knight_position =
      fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  check(knight_position.has_value(), "parse default knight position");
  if (knight_position.has_value()) {
    const Score original = evaluation::evaluate(*knight_position);
    changed.piece_values[static_cast<int>(PieceType::Knight)] += 50;
    const Score modified = evaluation::evaluate(*knight_position, changed);
    check(modified == original + 50, "custom piece value changes score");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "evaluation_test passed\n";
  return 0;
}
