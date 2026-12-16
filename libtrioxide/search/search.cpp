#include "trioxide/search.hpp"

#include <chrono>
#include <thread>

#include "trioxide/attack.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/types.hpp"

namespace trioxide::search {

namespace {

using types::Depth;
using types::Score;

constexpr Score kInfinity = 32000;

class Searcher {
 public:
  Searcher(EvalFunction eval, std::uint64_t max_nodes, std::uint64_t max_time_ms,
           const std::atomic<bool>* stop_flag,
           const std::atomic<bool>* ponderhit_flag)
      : eval_(eval),
        max_nodes_(max_nodes),
        max_time_ms_(max_time_ms),
        stop_flag_(stop_flag),
        ponderhit_flag_(ponderhit_flag),
        pondering_(ponderhit_flag != nullptr),
        start_(std::chrono::steady_clock::now()) {}

  std::uint64_t elapsed_ms() const noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_)
            .count());
  }

  bool out_of_time() const noexcept {
    if (max_time_ms_ == 0) {
      return false;
    }
    return elapsed_ms() >= max_time_ms_;
  }

  std::uint64_t nps() const noexcept {
    const std::uint64_t ms = elapsed_ms() > 0 ? elapsed_ms() : 1;
    return nodes_ * 1000 / ms;
  }

  bool is_pondering() const noexcept {
    return pondering_;
  }

  // Ends pondering the moment the hit flag is set and restarts the clock so
  // the time budget is measured from the hit.
  void refresh_ponder_state() noexcept {
    if (pondering_ && ponderhit_flag_->load(std::memory_order_relaxed)) {
      pondering_ = false;
      start_ = std::chrono::steady_clock::now();
    }
  }

  void wait_for_ponderhit() {
    refresh_ponder_state();
    while (pondering_) {
      if (stop_flag_ != nullptr &&
          stop_flag_->load(std::memory_order_relaxed)) {
        stopped_ = true;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      refresh_ponder_state();
    }
  }

  Score search_root(const position::Position& position, Depth depth,
                    move::Move& best_move) {
    Score alpha = -kInfinity;
    Score best_score = -kInfinity;
    move::Move best = move::Move::none();
    for (const move::Move& move : movegen::generate_legal(position)) {
      position::Position next = position;
      next.apply_move(move);
      const Score score = -negamax(next, depth - 1, -kInfinity, -alpha, 1);
      if (stopped_) {
        return 0;
      }
      if (score > best_score) {
        best_score = score;
        best = move;
        if (score > alpha) {
          alpha = score;
        }
      }
    }
    best_move = best;
    return best_score;
  }

  bool stopped() const noexcept {
    return stopped_;
  }

  std::uint64_t nodes() const noexcept {
    return nodes_;
  }

 private:
  void count_node() noexcept {
    ++nodes_;
    refresh_ponder_state();
    if (stop_flag_ != nullptr &&
        stop_flag_->load(std::memory_order_relaxed)) {
      stopped_ = true;
      return;
    }
    if (pondering_) {
      return;
    }
    if (max_nodes_ != 0 && nodes_ >= max_nodes_) {
      stopped_ = true;
      return;
    }
    if (max_time_ms_ != 0 && (nodes_ & 1023) == 0 && out_of_time()) {
      stopped_ = true;
    }
  }

  Score quiescence(const position::Position& position, Score alpha, Score beta,
                   int ply) {
    count_node();
    if (stopped_) {
      return 0;
    }
    const bool in_check =
        attack::is_in_check(position, position.side_to_move());
    const auto moves = movegen::generate_legal(position);
    if (moves.empty()) {
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }
    if (!in_check) {
      const Score stand_pat = eval_(position);
      if (stand_pat >= beta) {
        return stand_pat;
      }
      if (stand_pat > alpha) {
        alpha = stand_pat;
      }
    }
    for (const move::Move& move : moves) {
      if (!in_check && !move.is_capture() && !move.is_promotion()) {
        continue;
      }
      position::Position next = position;
      next.apply_move(move);
      const Score score = -quiescence(next, -beta, -alpha, ply + 1);
      if (stopped_) {
        return 0;
      }
      if (score >= beta) {
        return score;
      }
      if (score > alpha) {
        alpha = score;
      }
    }
    return alpha;
  }

  Score negamax(const position::Position& position, Depth depth, Score alpha,
                Score beta, int ply) {
    if (depth <= 0) {
      return quiescence(position, alpha, beta, ply);
    }
    count_node();
    if (stopped_) {
      return 0;
    }
    const auto moves = movegen::generate_legal(position);
    if (moves.empty()) {
      const bool in_check =
          attack::is_in_check(position, position.side_to_move());
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }
    for (const move::Move& move : moves) {
      position::Position next = position;
      next.apply_move(move);
      const Score score = -negamax(next, depth - 1, -beta, -alpha, ply + 1);
      if (stopped_) {
        return 0;
      }
      if (score >= beta) {
        return score;
      }
      if (score > alpha) {
        alpha = score;
      }
    }
    return alpha;
  }

  EvalFunction eval_;
  std::uint64_t max_nodes_ = 0;
  std::uint64_t max_time_ms_ = 0;
  const std::atomic<bool>* stop_flag_ = nullptr;
  const std::atomic<bool>* ponderhit_flag_ = nullptr;
  bool pondering_ = false;
  std::chrono::steady_clock::time_point start_;
  std::uint64_t nodes_ = 0;
  bool stopped_ = false;
};

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept { (void)megabytes; }

void clear_tables() noexcept {}

std::uint64_t hashfull_permille() noexcept { return 0; }

Result search(const position::Position& position, const Limits& limits,
              EvalFunction eval, const InfoCallback& info) {
  const auto legal = movegen::generate_legal(position);
  if (legal.empty()) {
    Result result;
    result.score = attack::is_in_check(position, position.side_to_move())
                       ? -kMateScore
                       : 0;
    return result;
  }

  Searcher searcher(eval, limits.max_nodes, limits.max_time_ms,
                    limits.stop_flag, limits.ponderhit_flag);
  Result result;
  result.best_move = legal.front();
  for (Depth depth = 1; depth <= limits.max_depth; ++depth) {
    move::Move best = move::Move::none();
    const Score score = searcher.search_root(position, depth, best);
    if (searcher.stopped() || best.is_null()) {
      break;
    }
    result.best_move = best;
    result.score = score;
    result.depth = depth;
    result.nodes = searcher.nodes();
    result.nps = searcher.nps();
    if (info) {
      Info entry;
      entry.depth = depth;
      entry.score = score;
      entry.nodes = searcher.nodes();
      entry.nps = searcher.nps();
      entry.best_move = best;
      info(entry);
    }
    if (score > kMateScore - 1000) {
      break;
    }
    if (!searcher.is_pondering() && searcher.out_of_time()) {
      break;
    }
  }
  if (searcher.is_pondering()) {
    searcher.wait_for_ponderhit();
  }
  result.nodes = searcher.nodes();
  result.nps = searcher.nps();
  return result;
}

}  // namespace trioxide::search
