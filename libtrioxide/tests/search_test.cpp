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
#include "trioxide/zobrist.hpp"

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

  {
    set_hash_size(1);
    clear_tables();
    const Position mate_in_two =
        must_parse("7k/8/5K2/8/8/8/8/1Q6 w - - 0 1");
    const auto result = search(mate_in_two, Limits{.max_depth = 5});
    check(result.best_move.is_null() ||
              is_legal(mate_in_two, result.best_move),
          "mate in two returns legal move");
    check(result.score > kMateScore - 1000, "finds forced mate");
    check(result.depth <= 5, "mate search finishes at bounded depth");
  }

  {
    clear_tables();
    const Position checking_mate =
        must_parse("7k/8/5K2/8/8/8/8/R1Q5 w - - 0 1");
    const auto result = search(checking_mate, Limits{.max_depth = 2});
    check(result.best_move.is_null() ||
              is_legal(checking_mate, result.best_move),
          "checking mate tactic returns legal move");
    check(result.score > kMateScore - 1000,
          "check extension finds mate with checking move");
  }

  {
    clear_tables();
    const Position quiet_check_mate =
        must_parse("7k/8/5K2/8/8/8/8/2Q5 w - - 0 1");
    const auto result = search(quiet_check_mate, Limits{.max_depth = 3});
    check(result.best_move == Move(Square::C1, Square::H6),
          "finds mate with quiet checking move");
    check(result.score > kMateScore - 1000,
          "quiet checking move reports mate");
  }

  {
    clear_tables();
    const Position wins_queen = must_parse("4k3/8/8/8/3q4/5N2/8/4K3 w - - 0 1");
    const auto result = search(wins_queen, Limits{.max_depth = 3});
    check(result.best_move ==
              Move(Square::F3, Square::D4, PieceType::None, MoveFlags::Capture),
          "captures undefended queen");
    check(result.score > 300, "winning capture scores material");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::vector<Move> reported_pv;
    bool info_pv_ok = true;
    const auto result = search(
        start, Limits{.max_depth = 3}, trioxide::evaluation::evaluate,
        [&reported_pv, &info_pv_ok, &start](const Info& info) {
          if (!info.pv.empty()) {
            reported_pv = info.pv;
            if (info.pv.front() != info.best_move) {
              info_pv_ok = false;
            }
            if (!is_legal(start, info.pv.front())) {
              info_pv_ok = false;
            }
          }
        });
    check(!result.pv.empty(), "root search reports a principal variation");
    check(result.pv.front() == result.best_move,
          "pv starts with best move");
    check(info_pv_ok, "info pv agrees with best move");
    if (!result.pv.empty()) {
      Position walk = start;
      bool legal_pv = true;
      for (const Move& move : result.pv) {
        if (!is_legal(walk, move)) {
          legal_pv = false;
          break;
        }
        walk.apply_move(move);
      }
      check(legal_pv, "principal variation is a legal move sequence");
    }
    check(!reported_pv.empty(), "info callback carries pv");
  }

  {
    set_hash_size(1);
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto first = search(start, Limits{.max_depth = 3});
    const std::uint64_t full = hashfull_permille();
    check(full > 0 && full <= 1000, "hashfull is in range after search");
    check(first.seldepth >= first.depth && first.seldepth > 0,
          "seldepth is at least depth");
    clear_tables();
    check(hashfull_permille() == 0, "clear_tables empties the hash");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto first = search(start, Limits{.max_depth = 3});
    clear_tables();
    const auto second = search(start, Limits{.max_depth = 3});
    check(first.best_move == second.best_move,
          "repeated search picks the same move");
    check(first.score == second.score, "repeated search reports same score");
    check(first.depth == second.depth, "repeated search reaches same depth");
  }

  {
    set_hash_size(0);
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto result = search(start, Limits{.max_depth = 2});
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "search works without a transposition table");
    check(hashfull_permille() == 0, "disabled table reports zero hashfull");
    set_hash_size(1);
    clear_tables();
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    const Move forced =
        Move(Square::E2, Square::E4, PieceType::None, MoveFlags::DoublePush);
    const Move other = Move(Square::D2, Square::D4, PieceType::None,
                            MoveFlags::DoublePush);
    Limits limits{.max_depth = 2};
    limits.search_moves = {other, forced};
    const auto result = search(start, limits);
    check(result.best_move == forced || result.best_move == other,
          "searchmoves restricts the root move list");
    Limits single{.max_depth = 2};
    single.search_moves = {forced};
    const auto only = search(start, single);
    check(only.best_move == forced,
          "a single searchmove is always chosen when legal");
    Limits impossible{.max_depth = 2};
    impossible.search_moves = {Move(Square::A1, Square::A2)};
    const auto none = search(start, impossible);
    check(none.best_move.is_null(),
          "illegal searchmoves leave no move to search");
  }

  {
    const Position position =
        must_parse("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const Move repeat =
        Move(Square::D1, Square::D2, PieceType::None, MoveFlags::None);
    Position after = position;
    after.apply_move(repeat);
    Limits repeating{.max_depth = 2};
    repeating.search_moves = {repeat};
    const auto fresh = search(position, repeating);
    check(fresh.score > 0, "queen move scores well without repetition");
    repeating.history_keys = {trioxide::zobrist::compute_key(after)};
    const auto drawn = search(position, repeating);
    check(drawn.best_move == repeat, "repeating move is still legal");
    check(drawn.score == 0, "history repetition scores as a draw");
  }

  {
    clear_tables();
    const Position position =
        must_parse("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const Move repeat =
        Move(Square::D1, Square::D2, PieceType::None, MoveFlags::None);
    Position after = position;
    after.apply_move(repeat);
    std::vector<Key> history;
    history.reserve(301);
    const Key base_key = position.key() ^ 0x5555555555555555ULL;
    for (Key i = 0; i < 300; ++i) {
      history.push_back(base_key + i * 0x9E3779B97F4A7C15ULL);
    }
    Limits limits{.max_depth = 2};
    limits.search_moves = {repeat};
    limits.history_keys = history;
    const auto fresh = search(position, limits);
    check(fresh.score > 0,
          "unrelated history keys do not trigger repetition");
    history.push_back(trioxide::zobrist::compute_key(after));
    limits.history_keys = history;
    const auto drawn = search(position, limits);
    check(drawn.best_move == repeat,
          "repeated position with long history is still legal");
    check(drawn.score == 0, "long history repetition is detected as a draw");
  }

  {
    const Position quiet = must_parse("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    check(evaluate_exchange(
              quiet, Move(Square::E2, Square::E3, PieceType::None,
                          MoveFlags::None)) == 0,
          "see ignores quiet moves");

    const Position free_pawn = must_parse("4k3/8/8/8/3p4/2P5/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              free_pawn, Move(Square::C3, Square::D4, PieceType::None,
                              MoveFlags::Capture)) == 100,
          "see scores undefended pawn capture");

    const Position equal_trade =
        must_parse("4k3/8/8/4p3/3p4/2P5/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              equal_trade, Move(Square::C3, Square::D4, PieceType::None,
                                MoveFlags::Capture)) == 0,
          "see scores traded pawns as zero");

    const Position losing_knight =
        must_parse("4k3/8/8/4p3/3p4/5N2/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              losing_knight, Move(Square::F3, Square::D4, PieceType::None,
                                  MoveFlags::Capture)) == -220,
          "see scores knight for pawn as losing");

    const Position free_queen =
        must_parse("4k3/8/8/8/3q4/5N2/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              free_queen, Move(Square::F3, Square::D4, PieceType::None,
                               MoveFlags::Capture)) == 900,
          "see scores undefended queen capture");

    const Position ep_free =
        must_parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    check(evaluate_exchange(
              ep_free, Move(Square::E5, Square::D6, PieceType::None,
                            MoveFlags::Capture | MoveFlags::EnPassant)) == 100,
          "see handles undefended en passant");

    const Position ep_defended =
        must_parse("4k3/2p5/8/3pP3/8/8/8/4K3 w - d6 0 1");
    check(evaluate_exchange(
              ep_defended, Move(Square::E5, Square::D6, PieceType::None,
                                MoveFlags::Capture | MoveFlags::EnPassant)) == 0,
          "see handles defended en passant");

    const Position promotion_free =
        must_parse("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              promotion_free, Move(Square::A7, Square::A8, PieceType::Queen,
                                   MoveFlags::None)) == 800,
          "see scores free promotion");

    const Position promotion_captured =
        must_parse("1r5k/P7/8/8/8/8/8/4K3 w - - 0 1");
    check(evaluate_exchange(
              promotion_captured, Move(Square::A7, Square::A8,
                                       PieceType::Queen, MoveFlags::None)) ==
              -100,
          "see scores promotion captured by a rook");
    check(evaluate_exchange(
              promotion_captured, Move(Square::A7, Square::B8,
                                       PieceType::Queen, MoveFlags::Capture)) ==
              1300,
          "see scores capture promotion");

    const Position xray =
        must_parse("3r3k/8/3q4/3r4/2P5/8/8/3Q2K1 w - - 0 1");
    check(evaluate_exchange(
              xray, Move(Square::D1, Square::D5, PieceType::None,
                         MoveFlags::Capture)) == 400,
          "see follows x-ray attackers");
  }

  {
    const Position fifty_move =
        must_parse("4k3/8/8/8/8/8/8/3QK3 w - - 100 1");
    const auto result = search(fifty_move, Limits{.max_depth = 3});
    check(result.score == 0, "fifty move rule scores as a draw");
    check(result.best_move.is_null() || is_legal(fifty_move, result.best_move),
          "fifty move draw still returns a legal move");
  }

  {
    const Position bare_kings = must_parse("7k/8/8/8/8/8/8/4K3 w - - 0 1");
    const auto bare_result = search(bare_kings, Limits{.max_depth = 2});
    check(bare_result.score == 0, "bare kings score as a draw");
    check(bare_result.best_move.is_null() ||
              is_legal(bare_kings, bare_result.best_move),
          "bare kings return a legal move");

    const Position bishop_endgame =
        must_parse("7k/8/8/8/8/8/8/4KB2 w - - 0 1");
    const auto bishop_result = search(bishop_endgame, Limits{.max_depth = 2});
    check(bishop_result.score == 0, "king and bishop versus king scores zero");

    const Position same_color_bishops =
        must_parse("2b4k/8/8/8/8/8/8/4KB2 w - - 0 1");
    const auto bishops_result =
        search(same_color_bishops, Limits{.max_depth = 2});
    check(bishops_result.score == 0,
          "same color bishops score as a draw");
  }

  {
    const Position ep =
        must_parse("4k3/8/8/3pP3/8/8/8/R3K3 w - d6 0 1");
    const auto result = search(ep, Limits{.max_depth = 2});
    check(result.best_move ==
              Move(Square::E5, Square::D6, PieceType::None,
                   MoveFlags::Capture | MoveFlags::EnPassant),
          "quiescence searches en passant capture");
    check(result.score > 0, "en passant capture scores positively");

    const Position promotion =
        must_parse("1r5k/P7/8/8/8/8/8/4K3 w - - 0 1");
    const auto promo_result = search(promotion, Limits{.max_depth = 2});
    check(promo_result.best_move ==
              Move(Square::A7, Square::B8, PieceType::Queen,
                   MoveFlags::Capture),
          "quiescence searches capture promotion");
    check(promo_result.score > 500, "capture promotion wins material");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    for (const int threads : {2, 4}) {
      clear_tables();
      Limits limits{.max_depth = 3};
      limits.threads = threads;
      const auto result = search(start, limits);
      check(result.best_move.is_null() || is_legal(start, result.best_move),
            "multithreaded search returns a legal move");
      check(!result.pv.empty() && result.pv.front() == result.best_move,
            "multithreaded pv starts with best move");
      if (!result.pv.empty()) {
        Position walk = start;
        bool legal_pv = true;
        for (const Move& move : result.pv) {
          if (!is_legal(walk, move)) {
            legal_pv = false;
            break;
          }
          walk.apply_move(move);
        }
        check(legal_pv, "multithreaded pv is a legal move sequence");
      }
    }
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::atomic<bool> stop_requested{false};
    std::thread stopper([&stop_requested]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      stop_requested.store(true, std::memory_order_relaxed);
    });
    clear_tables();
    Limits limits{.max_depth = 128};
    limits.threads = 4;
    limits.stop_flag = &stop_requested;
    const auto begin = std::chrono::steady_clock::now();
    const auto result = search(start, limits);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    stopper.join();
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "multithreaded stop still returns a legal move");
    check(elapsed < 2000, "multithreaded stop ends search promptly");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    const Move forced =
        Move(Square::E2, Square::E4, PieceType::None, MoveFlags::DoublePush);
    Limits limits{.max_depth = 2};
    limits.threads = 4;
    limits.search_moves = {forced};
    const auto result = search(start, limits);
    check(result.best_move == forced,
          "multithreaded search honors searchmoves");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    std::uint64_t last_info_nodes = 0;
    Limits limits{.max_depth = 4};
    limits.threads = 4;
    const auto result = search(
        start, limits, trioxide::evaluation::evaluate,
        [&last_info_nodes](const Info& info) {
          last_info_nodes = info.nodes;
        });
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "multithreaded info search returns a legal move");
    check(result.nodes > 0 && result.nps > 0,
          "multithreaded info search reports positive totals");
    check(last_info_nodes > 0,
          "multithreaded info lines report positive nodes");
    check(result.nodes >= last_info_nodes,
          "multithreaded result nodes include worker totals");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    Limits limits{.max_depth = 6, .max_nodes = 50};
    limits.threads = 4;
    const auto result = search(start, limits);
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "multithreaded node limit returns a legal move");
    check(result.nodes > 0, "multithreaded node limit counts nodes");
  }

  {
    clear_tables();
    const Position position =
        must_parse("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const Move repeat =
        Move(Square::D1, Square::D2, PieceType::None, MoveFlags::None);
    Position after = position;
    after.apply_move(repeat);
    Limits limits{.max_depth = 2};
    limits.threads = 4;
    limits.search_moves = {repeat};
    limits.history_keys = {trioxide::zobrist::compute_key(after)};
    const auto drawn = search(position, limits);
    check(drawn.best_move == repeat,
          "multithreaded history repetition keeps a legal move");
    check(drawn.score == 0,
          "multithreaded history repetition scores as a draw");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    Limits limits{.max_depth = 3};
    limits.tuning.correction_history_weight = 64;
    const auto result = search(start, limits);
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "correction history search returns a legal move");
    check(result.nodes > 0, "correction history search counts nodes");
    limits.tuning.correction_history_weight = 128;
    const auto stronger = search(start, limits);
    check(stronger.best_move.is_null() || is_legal(start, stronger.best_move),
          "stronger correction history search returns a legal move");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    Limits limits{.max_depth = 3};
    const auto plain = search(start, limits);
    Stats stats;
    stats.nodes = 999;
    Limits stats_limits{.max_depth = 3};
    stats_limits.stats = &stats;
    clear_tables();
    const auto instrumented = search(start, stats_limits);
    check(instrumented.nodes == plain.nodes &&
              instrumented.best_move == plain.best_move &&
              instrumented.score == plain.score,
          "stats collection leaves search results unchanged");
    check(stats.nodes == instrumented.nodes,
          "stats node count matches result nodes");
    check(stats.quiescence_nodes > 0 && stats.nodes >= stats.quiescence_nodes,
          "stats count quiescence nodes within total nodes");
    check(stats.tt_probes > 0 && stats.tt_hits > 0,
          "stats count table probes and hits");
    check(stats.cutoffs > 0 && stats.first_move_cutoffs <= stats.cutoffs,
          "stats count cutoffs and first move cutoffs");
    check(stats.reverse_futility_attempts > 0 ||
              stats.null_move_attempts > 0 ||
              stats.late_move_pruning_attempts > 0,
          "stats count search pruning attempts");
  }

  {
    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    Stats stats;
    Limits limits{.max_depth = 3};
    limits.stats = &stats;
    limits.threads = 4;
    const auto result = search(start, limits);
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "multithreaded stats search returns a legal move");
    check(stats.nodes == result.nodes,
          "multithreaded stats merge into total node count");
  }

  {
    const Tuning defaults{};
    check(defaults.iir_min_depth == 0 && defaults.null_adaptive_margin == 0 &&
              defaults.tt_lmr_weight == 0 &&
              defaults.continuation_correction_weight == 0 &&
              defaults.lmr_fractional_weight == 0,
          "experimental reductions default off");
    check(defaults.pawn_history_weight == 0 &&
              defaults.multi_extension_cap == 0 &&
              defaults.multi_extension_budget == 0,
          "pawn history and multi extensions default off");

    clear_tables();
    const Position start = must_parse(trioxide::fen::kStartFen);
    const auto baseline = search(start, Limits{.max_depth = 4});
    clear_tables();
    Limits neutral{.max_depth = 4};
    neutral.tuning = Tuning{};
    const auto repeated = search(start, neutral);
    check(repeated.best_move == baseline.best_move &&
              repeated.score == baseline.score &&
              repeated.nodes == baseline.nodes,
          "default tuning reproduces the baseline search exactly");

    clear_tables();
    Limits clamped_limits{.max_depth = 4};
    clamped_limits.tuning.continuation_correction_weight = -5;
    clamped_limits.tuning.lmr_fractional_weight = -5;
    const auto clamped = search(start, clamped_limits);
    check(clamped.best_move == baseline.best_move &&
              clamped.score == baseline.score &&
              clamped.nodes == baseline.nodes,
          "negative experiment weights behave as disabled");

    clear_tables();
    Limits iir{.max_depth = 4};
    iir.tuning.iir_min_depth = 2;
    const auto iir_result = search(start, iir);
    check(iir_result.best_move.is_null() ||
              is_legal(start, iir_result.best_move),
          "iir search returns a legal move");
    check(iir_result.nodes > 0, "iir search counts nodes");

    clear_tables();
    Limits null_adaptive{.max_depth = 4};
    null_adaptive.tuning.null_adaptive_margin = 50;
    const auto null_result = search(start, null_adaptive);
    check(null_result.best_move.is_null() ||
              is_legal(start, null_result.best_move),
          "adaptive null search returns a legal move");
    check(null_result.nodes > 0, "adaptive null search counts nodes");

    clear_tables();
    Limits tt_lmr{.max_depth = 4};
    tt_lmr.tuning.tt_lmr_weight = 1;
    const auto tt_result = search(start, tt_lmr);
    check(tt_result.best_move.is_null() ||
              is_legal(start, tt_result.best_move),
          "tt lmr search returns a legal move");
    check(tt_result.nodes > 0, "tt lmr search counts nodes");

    clear_tables();
    Limits pawn_history{.max_depth = 4};
    pawn_history.tuning.pawn_history_weight = 64;
    pawn_history.tuning.history_malus = 1;
    const auto pawn_result = search(start, pawn_history);
    check(pawn_result.best_move.is_null() ||
              is_legal(start, pawn_result.best_move),
          "pawn history search returns a legal move");
    check(pawn_result.nodes > 0, "pawn history search counts nodes");

    clear_tables();
    Limits multi_extension{.max_depth = 4};
    multi_extension.tuning.multi_extension_cap = 2;
    multi_extension.tuning.multi_extension_budget = 8;
    const auto extended_result = search(start, multi_extension);
    check(extended_result.best_move.is_null() ||
              is_legal(start, extended_result.best_move),
          "multi extension search returns a legal move");
    check(extended_result.nodes > 0, "multi extension search counts nodes");

    clear_tables();
    Limits triple_extension{.max_depth = 4};
    triple_extension.tuning.multi_extension_cap = 3;
    triple_extension.tuning.multi_extension_budget = 12;
    const auto triple_result = search(start, triple_extension);
    check(triple_result.best_move.is_null() ||
              is_legal(start, triple_result.best_move),
          "triple extension search returns a legal move");
    check(triple_result.nodes > 0, "triple extension search counts nodes");

    clear_tables();
    const Position capture_start =
        must_parse("4k3/8/8/8/3q4/5N2/8/4K3 w - - 0 1");
    Limits continuation_correction{.max_depth = 4};
    continuation_correction.tuning.continuation_correction_weight = 64;
    const auto continuation_result =
        search(capture_start, continuation_correction);
    check(continuation_result.best_move.is_null() ||
              is_legal(capture_start, continuation_result.best_move),
          "continuation correction search returns a legal move");
    check(continuation_result.nodes > 0,
          "continuation correction search counts nodes");
    continuation_correction.tuning.continuation_correction_weight = 128;
    continuation_correction.tuning.correction_history_weight = 64;
    const auto continuation_strong =
        search(capture_start, continuation_correction);
    check(continuation_strong.best_move.is_null() ||
              is_legal(capture_start, continuation_strong.best_move),
          "combined continuation correction search returns a legal move");
    check(continuation_strong.nodes > 0,
          "combined continuation correction search counts nodes");

    clear_tables();
    Limits fractional_lmr{.max_depth = 4};
    fractional_lmr.tuning.lmr_fractional_weight = 64;
    const auto fractional_result = search(start, fractional_lmr);
    check(fractional_result.best_move.is_null() ||
              is_legal(start, fractional_result.best_move),
          "fractional lmr search returns a legal move");
    check(fractional_result.nodes > 0,
          "fractional lmr search counts nodes");
    clear_tables();
    const auto fractional_repeat = search(start, fractional_lmr);
    check(fractional_repeat.best_move == fractional_result.best_move &&
              fractional_repeat.score == fractional_result.score &&
              fractional_repeat.nodes == fractional_result.nodes,
          "fractional lmr search is deterministic");
    fractional_lmr.tuning.lmr_fractional_weight = 128;
    clear_tables();
    const auto fractional_strong = search(start, fractional_lmr);
    check(fractional_strong.best_move.is_null() ||
              is_legal(start, fractional_strong.best_move),
          "stronger fractional lmr search returns a legal move");
    check(fractional_strong.nodes > 0,
          "stronger fractional lmr search counts nodes");
  }

  {
    const Tuning defaults{};
    check(defaults.plan_lmr_matched_delta == 0 &&
              defaults.plan_lmr_low_confidence_extra == 0 &&
              defaults.plan_order_bonus == 0,
          "plan conditioned options default off");

    const Position passed =
        must_parse("k7/8/8/4P3/8/8/8/4K3 w - - 0 1");
    PlanContext plan;
    plan.moves[0] = Move(Square::E5, Square::E6);
    plan.move_count = 1;
    plan.plan_score = 113;
    plan.confidence = 565;
    check(has_plan_move(plan, Move(Square::E5, Square::E6)),
          "plan context matches a listed move");
    check(!has_plan_move(plan, Move(Square::E1, Square::E2)),
          "plan context rejects an unlisted move");

    clear_tables();
    const auto baseline = search(passed, Limits{.max_depth = 5});
    clear_tables();
    Limits hinted{.max_depth = 5};
    hinted.plan = plan;
    const auto unchanged = search(passed, hinted);
    check(unchanged.best_move == baseline.best_move &&
              unchanged.score == baseline.score &&
              unchanged.nodes == baseline.nodes,
          "plan hint with default weights keeps baseline search exactly");

    // All legal moves listed so late quiet moves match the plan hint and lose
    // reduction plies.
    std::vector<Move> legal;
    trioxide::movegen::generate_legal(passed, legal);
    PlanContext broad;
    broad.move_count = legal.size() < PlanContext::kMaxMoves
                           ? legal.size()
                           : PlanContext::kMaxMoves;
    for (std::size_t index = 0; index < broad.move_count; ++index) {
      broad.moves[index] = legal[index];
    }
    broad.plan_score = 113;
    broad.confidence = 565;
    clear_tables();
    const auto broad_base = search(passed, Limits{.max_depth = 6});
    clear_tables();
    Limits matched{.max_depth = 6};
    matched.plan = broad;
    matched.tuning.plan_lmr_matched_delta = 2;
    const auto matched_result = search(passed, matched);
    check(matched_result.best_move.is_null() ||
              is_legal(passed, matched_result.best_move),
          "plan matched reduction returns a legal move");
    check(matched_result.nodes > 0, "plan matched reduction counts nodes");
    check(matched_result.nodes != broad_base.nodes,
          "plan matched reduction changes late move search");

    const Position start = must_parse(trioxide::fen::kStartFen);
    PlanContext root_plan;
    root_plan.moves[0] = Move(Square::E2, Square::E4, PieceType::None,
                              MoveFlags::DoublePush);
    root_plan.move_count = 1;
    root_plan.plan_score = 120;
    root_plan.confidence = 0;
    clear_tables();
    const auto start_base = search(start, Limits{.max_depth = 5});
    clear_tables();
    Limits low_confidence{.max_depth = 5};
    low_confidence.plan = root_plan;
    low_confidence.tuning.plan_lmr_low_confidence_extra = 2;
    low_confidence.tuning.plan_confidence_threshold = 500;
    const auto low_result = search(start, low_confidence);
    check(low_result.best_move.is_null() ||
              is_legal(start, low_result.best_move),
          "low confidence reduction returns a legal move");
    check(low_result.nodes > 0, "low confidence reduction counts nodes");
    check(low_result.nodes != start_base.nodes,
          "low confidence reduction changes late move search");

    clear_tables();
    Limits ordered{.max_depth = 5};
    ordered.plan = root_plan;
    ordered.tuning.plan_order_bonus = 100000;
    const auto ordered_result = search(start, ordered);
    check(ordered_result.best_move.is_null() ||
              is_legal(start, ordered_result.best_move),
          "plan ordering returns a legal move");
    check(ordered_result.nodes != start_base.nodes,
          "plan ordering changes search order");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    clear_tables();
    for (int iteration = 0; iteration < 3; ++iteration) {
      Limits limits{.max_depth = 3};
      limits.threads = (iteration % 2 == 0) ? 4 : 2;
      const auto result = search(start, limits);
      check(result.best_move.is_null() || is_legal(start, result.best_move),
            "reused worker pool returns a legal move");
      check(result.nodes > 0, "reused worker pool counts nodes");
    }
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    clear_tables();
    Stats stats;
    Limits limits{.max_depth = 3};
    limits.threads = 5;
    limits.stats = &stats;
    const auto result = search(start, limits);
    check(result.best_move.is_null() || is_legal(start, result.best_move),
          "pooled stats search returns a legal move");
    check(stats.nodes == result.nodes,
          "pooled stats merge into total node count");
  }

  {
    const Position start = must_parse(trioxide::fen::kStartFen);
    clear_tables();
    std::atomic<int> completed{0};
    const auto run = [&start, &completed]() {
      Limits limits{.max_depth = 4};
      limits.threads = 2;
      const auto result = search(start, limits);
      if ((result.best_move.is_null() ||
           is_legal(start, result.best_move)) &&
          result.nodes > 0) {
        completed.fetch_add(1, std::memory_order_relaxed);
      }
    };
    std::thread first(run);
    std::thread second(run);
    first.join();
    second.join();
    check(completed.load() == 2,
          "concurrent multithreaded searches fall back safely");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "search_test passed\n";
  return 0;
}
