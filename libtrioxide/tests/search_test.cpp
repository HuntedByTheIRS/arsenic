#include <atomic>
#include <chrono>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/types.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

trioxide::position::Position must_parse(std::string_view text) {
  const auto parsed = trioxide::fen::parse_fen(text);
  check(parsed.has_value(), "parse fen");
  return parsed.has_value() ? *parsed : trioxide::position::Position{};
}

bool is_legal(const trioxide::position::Position& position,
              const trioxide::move::Move& move) {
  for (const auto& legal : trioxide::movegen::generate_legal(position)) {
    if (legal == move) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::move;
  using namespace trioxide::position;
  using namespace trioxide::search;

  {
    const Position mate_in_one =
        must_parse("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
    const auto result = search(mate_in_one, Limits{.max_depth = 3});
    check(result.best_move == Move(Square::A1, Square::A8), "finds mate in one");
    check(result.score > kMateScore - 1000, "reports winning mate score");
    check(result.depth == 1, "stops after finding mate");
    check(result.nodes > 0, "counts nodes");
    check(result.nps > 0, "reports nps");
  }

  {
    const Position hanging_pawn =
        must_parse("7k/8/8/4p3/8/5N2/8/4K3 w - - 0 1");
    const auto result = search(hanging_pawn, Limits{.max_depth = 3});
    check(result.best_move ==
              Move(Square::F3, Square::E5, PieceType::None, MoveFlags::Capture),
          "captures hanging pawn");
    check(result.score > 200, "wins material");
  }

  {
    const Position checkmate =
        must_parse("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    const auto result = search(checkmate, Limits{.max_depth = 3});
    check(result.best_move.is_null(), "no move when already mated");
    check(result.score == -kMateScore, "mated side reports mate score");
    check(result.depth == 0, "mated search stops at depth zero");
  }

  {
    const Position stalemate =
        must_parse("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    const auto result = search(stalemate, Limits{.max_depth = 3});
    check(result.best_move.is_null(), "no move when stalemated");
    check(result.score == 0, "stalemate scores zero");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::vector<Depth> depths;
    bool has_nps = false;
    const auto result = search(
        start, Limits{.max_depth = 2}, trioxide::evaluation::evaluate,
        [&depths, &has_nps](const Info& info) {
          depths.push_back(info.depth);
          has_nps = has_nps || info.nps > 0;
        });
    check(depths.size() == 2, "reports one info per completed depth");
    check(has_nps, "info reports nps");
    if (depths.size() == 2) {
      check(depths[0] == 1 && depths[1] == 2, "depths increase");
    }
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "start best move is legal");
    check(result.depth == 2, "reaches requested depth");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto result = search(start, Limits{.max_depth = 6, .max_nodes = 50});
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "node limit still returns a legal move");
    check(result.nodes > 0, "node limit counts visited nodes");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto result = search(
        start, Limits{.max_depth = 64, .max_time_ms = 1});
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "time limit still returns a legal move");
    check(result.depth < 64, "time limit stops iterative deepening");
    check(result.nodes > 0, "time limit counts visited nodes");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto result = search(start, Limits{.max_depth = 0});
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "zero depth returns a legal move");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::atomic<bool> stop_requested{false};
    std::thread stopper([&stop_requested]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      stop_requested.store(true, std::memory_order_relaxed);
    });
    const auto begin = std::chrono::steady_clock::now();
    const auto result =
        search(start, Limits{.max_depth = 128, .stop_flag = &stop_requested});
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    stopper.join();
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "stop flag still returns a legal move");
    check(elapsed < 2000, "stop flag ends search promptly");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::atomic<bool> hit{false};
    std::atomic<bool> finished{false};
    Move searched = Move::none();
    std::thread ponderer([&hit, &finished, &searched, &start]() {
      const auto result =
          search(start, Limits{.max_depth = 1, .ponderhit_flag = &hit});
      searched = result.best_move;
      finished.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check(!finished.load(std::memory_order_acquire),
          "ponder search waits for ponderhit");
    hit.store(true, std::memory_order_relaxed);
    ponderer.join();
    check(finished.load(std::memory_order_acquire),
          "ponder search returns after ponderhit");
    check(searched.is_null() || is_legal(start, searched),
          "ponder search returns a legal move");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::atomic<bool> hit{false};
    std::atomic<bool> stop_requested{false};
    std::thread stopper([&stop_requested]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      stop_requested.store(true, std::memory_order_relaxed);
    });
    const auto begin = std::chrono::steady_clock::now();
    const auto result = search(
        start, Limits{.max_depth = 1, .stop_flag = &stop_requested,
                      .ponderhit_flag = &hit});
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    stopper.join();
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "stop ends pondering with a legal move");
    check(elapsed < 2000, "stop ends pondering promptly");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "search_test passed\n";
  return 0;
}
