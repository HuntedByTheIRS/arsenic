#include <cstdint>
#include <iostream>
#include <optional>
#include <string_view>

#include "trioxide/fen.hpp"
#include "trioxide/perft.hpp"
#include "trioxide/position.hpp"

namespace {

int failures = 0;

void check_perft(std::string_view name, std::string_view fen, int depth,
                 std::uint64_t expected) {
  const auto position = trioxide::fen::parse_fen(fen);
  if (!position.has_value()) {
    std::cerr << "FAIL: parse " << name << '\n';
    ++failures;
    return;
  }
  const std::uint64_t nodes = trioxide::perft::perft(*position, depth);
  if (nodes != expected) {
    std::cerr << "FAIL: " << name << " depth " << depth << " expected "
              << expected << " got " << nodes << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  check_perft("start", trioxide::fen::kStartFen, 0, 1);
  check_perft("start", trioxide::fen::kStartFen, 1, 20);
  check_perft("start", trioxide::fen::kStartFen, 2, 400);
  check_perft("start", trioxide::fen::kStartFen, 3, 8902);
  check_perft("start", trioxide::fen::kStartFen, 4, 197281);
  check_perft("start", trioxide::fen::kStartFen, 5, 4865609);

  check_perft("kiwipete",
              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
              1, 48);
  check_perft("kiwipete",
              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
              2, 2039);
  check_perft("kiwipete",
              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
              3, 97862);
  check_perft("kiwipete",
              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
              4, 4085603);

  check_perft("position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2812);
  check_perft("position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238);
  check_perft("position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624);

  check_perft("position 4",
              "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
              2, 264);
  check_perft("position 4",
              "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
              3, 9467);
  check_perft("position 4",
              "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
              4, 422333);

  check_perft("position 5",
              "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2,
              1486);
  check_perft("position 5",
              "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3,
              62379);
  check_perft("position 5",
              "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4,
              2103487);

  check_perft("position 6",
              "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
              2, 2079);
  check_perft("position 6",
              "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
              3, 89890);
  check_perft("position 6",
              "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
              4, 3894594);

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "perft_test passed\n";
  return 0;
}
