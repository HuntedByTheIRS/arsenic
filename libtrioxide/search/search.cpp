#include "trioxide/search.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <thread>
#include <unordered_set>
#include <vector>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/tt.hpp"
#include "trioxide/types.hpp"
#include "trioxide/zobrist.hpp"

namespace trioxide::search {

namespace {

using types::Color;
using types::Depth;
using types::PieceType;
using types::Score;
using types::Square;

constexpr Score kInfinity = 32000;
constexpr int kMaxPly = 128;
constexpr Score kMateBound = kMateScore - kMaxPly;
constexpr Score kDeltaMargin = 200;
constexpr int kHistoryLimit = 100000;

struct ScoredMove {
  move::Move move;
  int score = 0;
};

int piece_value(PieceType type) noexcept {
  switch (type) {
    case PieceType::Pawn:
      return 100;
    case PieceType::Knight:
      return 320;
    case PieceType::Bishop:
      return 330;
    case PieceType::Rook:
      return 500;
    case PieceType::Queen:
      return 900;
    default:
      return 0;
  }
}

int victim_value(const position::Position& position,
                 const move::Move& move) noexcept {
  if (move.is_en_passant()) {
    return piece_value(PieceType::Pawn);
  }
  return piece_value(types::type_of(position.piece_on(move.to())));
}

int capture_order_score(const position::Position& position,
                        const move::Move& move) noexcept {
  int score = 0;
  if (move.is_promotion()) {
    score += 10000 + piece_value(move.promotion());
  }
  if (move.is_capture()) {
    const int victim = victim_value(position, move);
    const int attacker =
        piece_value(types::type_of(position.piece_on(move.from())));
    score += victim * 10 - attacker + 500;
  }
  return score;
}

int non_pawn_material(const position::Position& position, Color color) noexcept {
  int total = 0;
  total += piece_value(PieceType::Knight) *
           bitboard::popcount(position.pieces(color, PieceType::Knight));
  total += piece_value(PieceType::Bishop) *
           bitboard::popcount(position.pieces(color, PieceType::Bishop));
  total += piece_value(PieceType::Rook) *
           bitboard::popcount(position.pieces(color, PieceType::Rook));
  total += piece_value(PieceType::Queen) *
           bitboard::popcount(position.pieces(color, PieceType::Queen));
  return total;
}

Score score_to_tt(Score score, int ply) noexcept {
  if (score > kMateBound) {
    return score + static_cast<Score>(ply);
  }
  if (score < -kMateBound) {
    return score - static_cast<Score>(ply);
  }
  return score;
}

Score score_from_tt(Score score, int ply) noexcept {
  if (score > kMateBound) {
    return score - static_cast<Score>(ply);
  }
  if (score < -kMateBound) {
    return score + static_cast<Score>(ply);
  }
  return score;
}

int color_index(Color color) noexcept {
  return color == Color::White ? 0 : 1;
}

class Searcher {
 public:
  Searcher(EvalFunction eval, std::uint64_t max_nodes, std::uint64_t max_time_ms,
           const std::atomic<bool>* stop_flag,
           const std::atomic<bool>* ponderhit_flag,
           const std::vector<move::Move>& search_moves,
           const std::vector<types::Key>& history_keys)
      : eval_(eval),
        max_nodes_(max_nodes),
        max_time_ms_(max_time_ms),
        stop_flag_(stop_flag),
        ponderhit_flag_(ponderhit_flag),
        pondering_(ponderhit_flag != nullptr),
        start_(std::chrono::steady_clock::now()),
        search_moves_(search_moves),
        history_keys_(history_keys.begin(), history_keys.end()) {}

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

  bool search_root(const position::Position& position, Depth depth,
                   Score alpha, Score beta, move::Move& best_move,
                   Score& out_score) {
    const types::Key key = zobrist::compute_key(position);
    path_keys_[0] = key;
    const tt::Probe entry = tt::probe(key);
    const move::Move tt_move =
        entry.found ? entry.best_move : move::Move::none();
    std::vector<move::Move> moves = movegen::generate_legal(position);
    if (!search_moves_.empty()) {
      moves.erase(
          std::remove_if(moves.begin(), moves.end(),
                         [this](const move::Move& move) {
                           return std::find(search_moves_.begin(),
                                            search_moves_.end(),
                                            move) == search_moves_.end();
                         }),
          moves.end());
      if (moves.empty()) {
        return false;
      }
    }
    order_moves(position, moves, tt_move, 0);

    const Score alpha_orig = alpha;
    Score best = -kInfinity;
    move::Move best_move_found = move::Move::none();
    pv_length_[0] = 0;
    int move_index = 0;
    for (const move::Move& move : moves) {
      if (stopped_) {
        return false;
      }
      position::Position next = position;
      next.apply_move(move);
      Score score = 0;
      if (move_index == 0) {
        score = -negamax(next, depth - 1, -beta, -alpha, 1, true);
      } else {
        score = -negamax(next, depth - 1, -alpha - 1, -alpha, 1, true);
        if (!stopped_ && score > alpha && score < beta) {
          score = -negamax(next, depth - 1, -beta, -alpha, 1, true);
        }
      }
      if (stopped_) {
        return false;
      }
      if (score > best) {
        best = score;
        best_move_found = move;
      }
      if (score > alpha) {
        alpha = score;
        pv_[0][0] = move;
        int child_len = pv_length_[1];
        if (child_len > kMaxPly - 1) {
          child_len = kMaxPly - 1;
        }
        for (int i = 0; i < child_len; ++i) {
          pv_[0][i + 1] = pv_[1][i];
        }
        pv_length_[0] = 1 + child_len;
      }
      if (alpha >= beta) {
        break;
      }
      ++move_index;
    }
    if (best_move_found.is_null()) {
      return false;
    }
    best_move = best_move_found;
    out_score = best;

    tt::Bound bound = tt::Bound::Exact;
    if (best <= alpha_orig && alpha_orig > -kInfinity) {
      bound = tt::Bound::Upper;
    } else if (best >= beta && beta < kInfinity) {
      bound = tt::Bound::Lower;
    }
    tt::store(key, depth, score_to_tt(best, 0), bound, best_move);
    return true;
  }

  bool stopped() const noexcept {
    return stopped_;
  }

  std::uint64_t nodes() const noexcept {
    return nodes_;
  }

  Depth seldepth() const noexcept {
    return seldepth_;
  }

  std::vector<move::Move> pv() const {
    std::vector<move::Move> line;
    const int length = std::min(pv_length_[0], kMaxPly);
    line.reserve(static_cast<std::size_t>(length));
    for (int i = 0; i < length; ++i) {
      line.push_back(pv_[0][i]);
    }
    return line;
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

  int score_move(const position::Position& position, const move::Move& move,
                 const move::Move& tt_move, int ply) const noexcept {
    if (!tt_move.is_null() && move == tt_move) {
      return 1000000;
    }
    if (move.is_capture() || move.is_promotion()) {
      return 500000 + capture_order_score(position, move);
    }
    if (ply < kMaxPly) {
      if (move == killers_[static_cast<std::size_t>(ply)][0]) {
        return 300000;
      }
      if (move == killers_[static_cast<std::size_t>(ply)][1]) {
        return 290000;
      }
    }
    const int history =
        history_[color_index(position.side_to_move())]
                [static_cast<unsigned>(move.from())]
                [static_cast<unsigned>(move.to())];
    return std::min(history, kHistoryLimit);
  }

  void order_moves(const position::Position& position,
                   std::vector<move::Move>& moves, const move::Move& tt_move,
                   int ply) const {
    std::vector<ScoredMove> scored;
    scored.reserve(moves.size());
    for (const move::Move& move : moves) {
      scored.push_back({move, score_move(position, move, tt_move, ply)});
    }
    std::sort(scored.begin(), scored.end(),
              [](const ScoredMove& a, const ScoredMove& b) {
                if (a.score != b.score) {
                  return a.score > b.score;
                }
                return a.move.raw() < b.move.raw();
              });
    moves.clear();
    moves.reserve(scored.size());
    for (const ScoredMove& entry : scored) {
      moves.push_back(entry.move);
    }
  }

  void record_pv(int ply, const move::Move& move) noexcept {
    pv_[ply][0] = move;
    int child_len = pv_length_[ply + 1];
    if (child_len > kMaxPly - ply - 1) {
      child_len = kMaxPly - ply - 1;
    }
    for (int i = 0; i < child_len; ++i) {
      pv_[ply][i + 1] = pv_[ply + 1][i];
    }
    pv_length_[ply] = 1 + child_len;
  }

  void update_quiet_stats(Color color, const move::Move& move, Depth depth,
                          int ply) noexcept {
    if (ply >= kMaxPly) {
      return;
    }
    auto& slots = killers_[static_cast<std::size_t>(ply)];
    if (slots[0] != move) {
      slots[1] = slots[0];
      slots[0] = move;
    }
    int& value = history_[color_index(color)]
                         [static_cast<unsigned>(move.from())]
                         [static_cast<unsigned>(move.to())];
    value += depth * depth;
    if (value > kHistoryLimit) {
      value = kHistoryLimit;
    }
  }

  Score quiescence(const position::Position& position, Score alpha, Score beta,
                   int ply) {
    count_node();
    if (stopped_) {
      return 0;
    }
    if (ply >= kMaxPly - 1) {
      if (ply < kMaxPly) {
        pv_length_[ply] = 0;
      }
      return eval_(position);
    }
    pv_length_[ply] = 0;
    if (ply > seldepth_) {
      seldepth_ = ply;
    }
    const bool in_check =
        attack::is_in_check(position, position.side_to_move());
    std::vector<move::Move> moves = movegen::generate_legal(position);
    if (moves.empty()) {
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }
    Score stand_pat = -kInfinity;
    if (!in_check) {
      stand_pat = eval_(position);
      if (stand_pat >= beta) {
        return stand_pat;
      }
      if (stand_pat > alpha) {
        alpha = stand_pat;
      }
    }

    std::vector<ScoredMove> ordered;
    ordered.reserve(moves.size());
    for (const move::Move& move : moves) {
      if (!in_check && !move.is_capture() && !move.is_promotion()) {
        continue;
      }
      ordered.push_back({move, capture_order_score(position, move)});
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const ScoredMove& a, const ScoredMove& b) {
                if (a.score != b.score) {
                  return a.score > b.score;
                }
                return a.move.raw() < b.move.raw();
              });

    for (const ScoredMove& item : ordered) {
      if (stopped_) {
        return 0;
      }
      const move::Move& move = item.move;
      if (!in_check && !move.is_promotion()) {
        const Score gain = static_cast<Score>(victim_value(position, move));
        if (stand_pat + gain + kDeltaMargin <= alpha) {
          continue;
        }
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
                Score beta, int ply, bool null_move_allowed) {
    if (depth <= 0) {
      return quiescence(position, alpha, beta, ply);
    }
    count_node();
    if (stopped_) {
      return 0;
    }
    if (ply >= kMaxPly - 1) {
      if (ply < kMaxPly) {
        pv_length_[ply] = 0;
      }
      return eval_(position);
    }
    pv_length_[ply] = 0;
    if (ply > seldepth_) {
      seldepth_ = ply;
    }

    const bool in_check =
        attack::is_in_check(position, position.side_to_move());
    alpha = std::max(alpha, static_cast<Score>(-kMateScore + ply));
    beta = std::min(beta, static_cast<Score>(kMateScore - ply - 1));
    if (alpha >= beta) {
      return alpha;
    }

    const types::Key key = zobrist::compute_key(position);
    for (int ancestor = 0; ancestor < ply; ++ancestor) {
      if (path_keys_[static_cast<std::size_t>(ancestor)] == key) {
        return 0;
      }
    }
    if (history_keys_.contains(key)) {
      return 0;
    }
    path_keys_[static_cast<std::size_t>(ply)] = key;
    const tt::Probe entry = tt::probe(key);
    if (entry.found) {
      const Score tt_score = score_from_tt(entry.score, ply);
      if (entry.depth >= depth) {
        if (entry.bound == tt::Bound::Exact) {
          return tt_score;
        }
        if (entry.bound == tt::Bound::Lower && tt_score >= beta) {
          return tt_score;
        }
        if (entry.bound == tt::Bound::Upper && tt_score <= alpha) {
          return tt_score;
        }
      }
    }
    const move::Move tt_move =
        entry.found ? entry.best_move : move::Move::none();

    std::vector<move::Move> moves = movegen::generate_legal(position);
    if (moves.empty()) {
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }

    if (null_move_allowed && !in_check && depth >= 3 && beta < kMateBound &&
        non_pawn_material(position, position.side_to_move()) >= 500) {
      const Score static_eval = eval_(position);
      if (static_eval >= beta) {
        const Depth reduction = 2 + (depth >= 6 ? 1 : 0);
        position::Position null_position = position;
        null_position.set_side_to_move(types::opposite(position.side_to_move()));
        null_position.set_ep_square(Square::None);
        null_position.set_halfmove_clock(position.halfmove_clock() + 1);
        const Score null_score =
            -negamax(null_position, depth - 1 - reduction, -beta, -beta + 1,
                     ply + 1, false);
        if (stopped_) {
          return 0;
        }
        if (null_score >= beta) {
          return null_score >= kMateBound ? beta : null_score;
        }
      }
    }

    order_moves(position, moves, tt_move, ply);

    const Score alpha_orig = alpha;
    Score best_score = -kInfinity;
    move::Move best_move = move::Move::none();
    const Depth extension = in_check ? 1 : 0;
    const Depth base_child_depth = depth - 1 + extension;
    int move_index = 0;
    for (const move::Move& move : moves) {
      if (stopped_) {
        return 0;
      }
      position::Position next = position;
      next.apply_move(move);
      const bool quiet = !move.is_capture() && !move.is_promotion();
      int reduction = 0;
      if (depth >= 3 && move_index >= 3 && quiet && !in_check) {
        reduction = 1;
        if (depth >= 5 && move_index >= 6) {
          reduction = 2;
        }
      }
      const Depth child_depth = base_child_depth - reduction;
      Score score = 0;
      if (move_index == 0) {
        score = -negamax(next, base_child_depth, -beta, -alpha, ply + 1, true);
      } else {
        score = -negamax(next, child_depth, -alpha - 1, -alpha, ply + 1, true);
        if (!stopped_ && score > alpha && child_depth < base_child_depth) {
          score = -negamax(next, base_child_depth, -alpha - 1, -alpha,
                           ply + 1, true);
        }
        if (!stopped_ && score > alpha && score < beta) {
          score = -negamax(next, base_child_depth, -beta, -alpha, ply + 1,
                           true);
        }
      }
      if (stopped_) {
        return 0;
      }
      if (score > best_score) {
        best_score = score;
        best_move = move;
      }
      if (score > alpha) {
        alpha = score;
        record_pv(ply, move);
      }
      if (alpha >= beta) {
        if (quiet) {
          update_quiet_stats(position.side_to_move(), move, depth, ply);
        }
        break;
      }
      ++move_index;
    }

    if (best_move.is_null()) {
      best_move = tt_move;
    }
    tt::Bound bound = tt::Bound::Exact;
    if (best_score <= alpha_orig) {
      bound = tt::Bound::Upper;
    } else if (best_score >= beta) {
      bound = tt::Bound::Lower;
    }
    tt::store(key, depth, score_to_tt(best_score, ply), bound, best_move);
    return best_score;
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
  Depth seldepth_ = 0;
  std::array<std::array<move::Move, 2>, static_cast<std::size_t>(kMaxPly)>
      killers_{};
  std::array<std::array<std::array<int, 64>, 64>, 2> history_{};
  std::array<std::array<move::Move, static_cast<std::size_t>(kMaxPly)>,
             static_cast<std::size_t>(kMaxPly)>
      pv_{};
  std::array<int, static_cast<std::size_t>(kMaxPly)> pv_length_{};
  const std::vector<move::Move>& search_moves_;
  std::unordered_set<types::Key> history_keys_;
  std::array<types::Key, static_cast<std::size_t>(kMaxPly)> path_keys_{};
};

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept {
  tt::set_hash_size(megabytes);
}

void clear_tables() noexcept { tt::clear(); }

std::uint64_t hashfull_permille() noexcept { return tt::hashfull_permille(); }

Result search(const position::Position& position, const Limits& limits,
              EvalFunction eval, const InfoCallback& info) {
  std::vector<move::Move> legal = movegen::generate_legal(position);
  if (!limits.search_moves.empty()) {
    legal.erase(
        std::remove_if(legal.begin(), legal.end(),
                       [&limits](const move::Move& move) {
                         return std::find(limits.search_moves.begin(),
                                          limits.search_moves.end(),
                                          move) == limits.search_moves.end();
                       }),
        legal.end());
  }
  if (legal.empty()) {
    Result result;
    if (limits.search_moves.empty()) {
      result.score = attack::is_in_check(position, position.side_to_move())
                         ? -kMateScore
                         : 0;
    }
    return result;
  }

  Searcher searcher(eval, limits.max_nodes, limits.max_time_ms,
                    limits.stop_flag, limits.ponderhit_flag,
                    limits.search_moves, limits.history_keys);
  Result result;
  result.best_move = legal.front();
  Score prev_score = 0;
  for (Depth depth = 1; depth <= limits.max_depth; ++depth) {
    move::Move best = move::Move::none();
    Score score = 0;
    bool completed = false;
    if (depth == 1 || prev_score > kMateBound || prev_score < -kMateBound) {
      completed = searcher.search_root(position, depth, -kInfinity, kInfinity,
                                       best, score);
    } else {
      constexpr Score kInitialDelta = 50;
      Score delta = kInitialDelta;
      Score alpha = std::max(-kInfinity, prev_score - delta);
      Score beta = std::min(kInfinity, prev_score + delta);
      for (int attempt = 0;; ++attempt) {
        completed = searcher.search_root(position, depth, alpha, beta, best,
                                         score);
        if (!completed || searcher.stopped()) {
          break;
        }
        const bool fail_low = score <= alpha && alpha > -kInfinity;
        const bool fail_high = score >= beta && beta < kInfinity;
        if (!fail_low && !fail_high) {
          break;
        }
        if (attempt < 8) {
          const Score widen = delta * 2;
          if (fail_low) {
            alpha = std::max(-kInfinity, alpha - widen);
          }
          if (fail_high) {
            beta = std::min(kInfinity, beta + widen);
          }
          delta = widen;
          continue;
        }
        alpha = -kInfinity;
        beta = kInfinity;
      }
    }
    if (searcher.stopped() || !completed || best.is_null()) {
      break;
    }
    result.best_move = best;
    result.score = score;
    result.depth = depth;
    result.seldepth = searcher.seldepth();
    result.nodes = searcher.nodes();
    result.nps = searcher.nps();
    result.pv = searcher.pv();
    if (info) {
      Info entry;
      entry.depth = depth;
      entry.seldepth = result.seldepth;
      entry.score = score;
      entry.nodes = result.nodes;
      entry.nps = result.nps;
      entry.hashfull = hashfull_permille();
      entry.best_move = best;
      entry.pv = result.pv;
      info(entry);
    }
    prev_score = score;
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
