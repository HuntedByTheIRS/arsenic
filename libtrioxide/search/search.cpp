#include "trioxide/search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/tt.hpp"
#include "trioxide/types.hpp"

namespace trioxide::search {

namespace {

using types::Bitboard;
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
constexpr std::size_t kEvalCacheSize = 16384;
constexpr int kRfpMaxDepth = 6;
constexpr int kRfpMargin = 100;
constexpr int kRfpImprovingMargin = 75;
constexpr int kRfpDecliningBonus = 15;
constexpr int kNullMoveNonImprovingMargin = 50;
constexpr int kUnknownEval = kInfinity + 1;
constexpr int kFutilityMaxDepth = 4;
constexpr int kFutilityMargin = 100;
constexpr int kLateMoveMargin = 50;
constexpr int kLateMoveMaxDepth = 4;
constexpr int kProbCutDepth = 5;
constexpr int kProbCutMargin = 185;
constexpr int kSingularDepth = 5;
constexpr int kSingularMargin = 2;
constexpr int kLmrScale = 30;
constexpr int kLmrMaxDepth = 64;
constexpr int kLmrMaxMove = 64;
constexpr int kMoveBufferCapacity = 256;
constexpr int kTtMoveScore = 1000000;
constexpr int kWinningCaptureScore = 600000;
constexpr int kLosingCaptureScore = -kHistoryLimit;
constexpr int kLosingCaptureLimit = 500000;
constexpr int kKillerScore = 300000;
constexpr int kCounterMoveScore = 280000;
constexpr int kSoftMinFactorPermille = 600;
constexpr int kSoftMaxFactorPermille = 1500;
constexpr int kSoftNearScoreChange = 10;
constexpr int kSoftMidScoreChange = 25;
constexpr int kSoftWideScoreChange = 60;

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

bool is_insufficient_material(const position::Position& position) noexcept {
  if (position.pieces(Color::White, PieceType::Pawn) != 0 ||
      position.pieces(Color::Black, PieceType::Pawn) != 0 ||
      position.pieces(Color::White, PieceType::Rook) != 0 ||
      position.pieces(Color::Black, PieceType::Rook) != 0 ||
      position.pieces(Color::White, PieceType::Queen) != 0 ||
      position.pieces(Color::Black, PieceType::Queen) != 0) {
    return false;
  }
  const Bitboard white_bishops = position.pieces(Color::White, PieceType::Bishop);
  const Bitboard black_bishops = position.pieces(Color::Black, PieceType::Bishop);
  const int white_knights =
      bitboard::popcount(position.pieces(Color::White, PieceType::Knight));
  const int black_knights =
      bitboard::popcount(position.pieces(Color::Black, PieceType::Knight));
  const int white_bishop_count = bitboard::popcount(white_bishops);
  const int black_bishop_count = bitboard::popcount(black_bishops);
  const int total_minors = white_knights + black_knights +
                           white_bishop_count + black_bishop_count;
  if (total_minors == 0) {
    return true;
  }
  // A lone bishop cannot mate. A lone knight stays out of the draw test so
  // its material continues to score in the existing search tests.
  if (total_minors == 1 && white_bishop_count + black_bishop_count == 1) {
    return true;
  }
  if (white_knights == 0 && black_knights == 0 &&
      white_bishop_count == 1 && black_bishop_count == 1) {
    const Square white_square = bitboard::lsb(white_bishops);
    const Square black_square = bitboard::lsb(black_bishops);
    const int white_color =
        (types::file_of(white_square) + types::rank_of(white_square)) & 1;
    const int black_color =
        (types::file_of(black_square) + types::rank_of(black_square)) & 1;
    return white_color == black_color;
  }
  return false;
}

void add_promotions(std::vector<move::Move>& moves, Square from, Square to,
                    move::MoveFlags flags) {
  moves.emplace_back(from, to, PieceType::Queen, flags);
  moves.emplace_back(from, to, PieceType::Rook, flags);
  moves.emplace_back(from, to, PieceType::Bishop, flags);
  moves.emplace_back(from, to, PieceType::Knight, flags);
}

void generate_quiescence_moves(const position::Position& position,
                               std::vector<move::Move>& moves) {
  moves.clear();
  const Color us = position.side_to_move();
  const Color them = types::opposite(us);
  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied = own | enemy;
  const Square ep_square = position.ep_square();
  const int rank_step = us == Color::White ? 1 : -1;
  const int promotion_rank = us == Color::White ? 7 : 0;

  Bitboard pawns = position.pieces(us, PieceType::Pawn);
  while (pawns != 0) {
    const Square from = bitboard::pop_lsb(pawns);
    const int file = types::file_of(from);
    const int rank = types::rank_of(from);
    const int next_rank = rank + rank_step;
    if (next_rank < 0 || next_rank >= 8) {
      continue;
    }
    for (int file_delta = -1; file_delta <= 1; file_delta += 2) {
      const int target_file = file + file_delta;
      if (target_file < 0 || target_file >= 8) {
        continue;
      }
      const Square to = types::make_square(target_file, next_rank);
      const types::Piece occupant = position.piece_on(to);
      if (occupant != types::Piece::None) {
        if (types::color_of(occupant) != them) {
          continue;
        }
        if (next_rank == promotion_rank) {
          add_promotions(moves, from, to, move::MoveFlags::Capture);
        } else {
          moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
        }
      } else if (to == ep_square) {
        const Square captured = types::make_square(target_file, rank);
        if (position.piece_on(captured) ==
            types::make_piece(them, PieceType::Pawn)) {
          moves.emplace_back(from, to, PieceType::None,
                             move::MoveFlags::Capture | move::MoveFlags::EnPassant);
        }
      }
    }
    if (next_rank == promotion_rank) {
      const Square to = types::make_square(file, next_rank);
      if (position.is_empty(to)) {
        add_promotions(moves, from, to, move::MoveFlags::None);
      }
    }
  }

  constexpr PieceType kCapturePieceTypes[] = {
      PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen,
  };
  for (const PieceType type : kCapturePieceTypes) {
    Bitboard pieces = position.pieces(us, type);
    while (pieces != 0) {
      const Square from = bitboard::pop_lsb(pieces);
      Bitboard targets =
          attack::attacks_from(type, us, from, occupied) & enemy;
      while (targets != 0) {
        const Square to = bitboard::pop_lsb(targets);
        moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
      }
    }
  }

  const Square king = bitboard::lsb(position.pieces(us, PieceType::King));
  if (king != Square::None) {
    Bitboard targets = attack::king_attacks(king) & enemy;
    while (targets != 0) {
      const Square to = bitboard::pop_lsb(targets);
      moves.emplace_back(king, to, PieceType::None, move::MoveFlags::Capture);
    }
  }
  if (moves.empty()) {
    return;
  }
  if (king == Square::None) {
    return;
  }

  const Bitboard enemy_pawns = position.pieces(them, PieceType::Pawn);
  const Bitboard enemy_knights = position.pieces(them, PieceType::Knight);
  const Bitboard enemy_bishops = position.pieces(them, PieceType::Bishop);
  const Bitboard enemy_rooks = position.pieces(them, PieceType::Rook);
  const Bitboard enemy_queens = position.pieces(them, PieceType::Queen);
  const Bitboard enemy_king = position.pieces(them, PieceType::King);
  std::size_t legal_count = 0;
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const move::Move move = moves[i];
    const Square from = move.from();
    const Square to = move.to();
    const Bitboard from_bb = bitboard::square_bb(from);
    const Bitboard to_bb = bitboard::square_bb(to);
    Bitboard occupied_after = occupied ^ from_bb;
    Bitboard captured_enemy = 0;
    Square king_square = king;
    if (move.is_en_passant()) {
      captured_enemy =
          bitboard::square_bb(types::make_square(types::file_of(to),
                                                 types::rank_of(from)));
      occupied_after &= ~captured_enemy;
    } else {
      captured_enemy = enemy & to_bb;
    }
    occupied_after |= to_bb;
    if (from == king) {
      king_square = to;
    }
    const Bitboard surviving = ~captured_enemy;
    const Bitboard diagonal =
        (enemy_bishops | enemy_queens) & surviving;
    const Bitboard straight =
        (enemy_rooks | enemy_queens) & surviving;
    bool attacked = false;
    if ((attack::pawn_attacks(us, king_square) &
         (enemy_pawns & surviving)) != 0) {
      attacked = true;
    } else if ((attack::knight_attacks(king_square) &
                (enemy_knights & surviving)) != 0) {
      attacked = true;
    } else if ((attack::king_attacks(king_square) &
                (enemy_king & surviving)) != 0) {
      attacked = true;
    } else if ((attack::bishop_attacks(king_square, occupied_after) &
                diagonal) != 0) {
      attacked = true;
    } else if ((attack::rook_attacks(king_square, occupied_after) &
                straight) != 0) {
      attacked = true;
    }
    if (!attacked) {
      moves[legal_count++] = move;
    }
  }
  moves.resize(legal_count);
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

constexpr int log2_fixed(int value) noexcept {
  if (value <= 1) {
    return 0;
  }
  const int floor_log =
      static_cast<int>(std::bit_width(static_cast<unsigned>(value))) - 1;
  const int base = 1 << floor_log;
  const int fraction = ((value - base) * 256) / base;
  return floor_log * 256 + fraction;
}

constexpr std::array<std::array<std::uint8_t, kLmrMaxMove>, kLmrMaxDepth>
make_lmr_table() noexcept {
  std::array<std::array<std::uint8_t, kLmrMaxMove>, kLmrMaxDepth> table{};
  for (int depth = 1; depth < kLmrMaxDepth; ++depth) {
    for (int move_number = 1; move_number < kLmrMaxMove; ++move_number) {
      const int depth_log = log2_fixed(depth);
      const int move_log = log2_fixed(move_number);
      const int hundredths =
          75 + (depth_log * move_log * kLmrScale) / 65536;
      table[static_cast<std::size_t>(depth)]
           [static_cast<std::size_t>(move_number)] =
          static_cast<std::uint8_t>(hundredths / 100);
    }
  }
  return table;
}

constexpr auto kLmrTable = make_lmr_table();

int lmr_reduction(Depth depth, int move_number) noexcept {
  const int clamped_depth =
      std::clamp(depth, 1, kLmrMaxDepth - 1);
  const int clamped_move =
      std::clamp(move_number, 1, kLmrMaxMove - 1);
  return static_cast<int>(
      kLmrTable[static_cast<std::size_t>(clamped_depth)]
               [static_cast<std::size_t>(clamped_move)]);
}

int soft_time_factor_permille(int stable_iterations, bool have_previous,
                              Score score, Score previous_score,
                              int best_share) noexcept {
  int stability = 1150;
  if (stable_iterations >= 2) {
    stability = 850;
  } else if (stable_iterations == 1) {
    stability = 950;
  }
  int score_factor = 1100;
  if (have_previous) {
    if (score > -kMateBound && score < kMateBound) {
      const int delta = std::abs(score - previous_score);
      if (delta <= kSoftNearScoreChange) {
        score_factor = 900;
      } else if (delta <= kSoftMidScoreChange) {
        score_factor = 1000;
      } else if (delta >= kSoftWideScoreChange) {
        score_factor = 1250;
      } else {
        score_factor =
            1000 + (delta - kSoftMidScoreChange) * 250 /
                       (kSoftWideScoreChange - kSoftMidScoreChange);
      }
    } else {
      score_factor = 1000;
    }
  }
  int node_factor = 1150;
  if (best_share >= 700) {
    node_factor = 850;
  } else if (best_share >= 500) {
    node_factor = 950;
  } else if (best_share >= 300) {
    node_factor = 1050;
  }
  const int factor = stability * score_factor * node_factor / 1000000;
  return std::clamp(factor, kSoftMinFactorPermille, kSoftMaxFactorPermille);
}

class Searcher {
 public:
  Searcher(EvalFunction eval, std::uint64_t max_nodes, std::uint64_t max_time_ms,
           const std::atomic<bool>* stop_flag,
           const std::atomic<bool>* ponderhit_flag,
           const std::vector<move::Move>& search_moves,
           const std::vector<types::Key>& history_keys,
           const std::atomic<bool>* shared_stop_flag = nullptr,
           int variant = 0,
           std::atomic<std::uint64_t>* shared_nodes = nullptr,
           const std::vector<move::Move>& root_bonus_moves = {},
           int root_ordering_bonus = 0,
           const std::vector<move::Move>& root_extended_moves = {})
      : eval_(eval),
        max_nodes_(max_nodes),
        max_time_ms_(max_time_ms),
        stop_flag_(stop_flag),
        shared_stop_flag_(shared_stop_flag),
        ponderhit_flag_(ponderhit_flag),
        pondering_(ponderhit_flag != nullptr),
        variant_(variant),
        start_(std::chrono::steady_clock::now()),
        shared_nodes_(shared_nodes),
        search_moves_(search_moves),
        history_keys_(history_keys.begin(), history_keys.end()),
        root_bonus_moves_(root_bonus_moves.begin(), root_bonus_moves.end()),
        root_ordering_bonus_(root_ordering_bonus),
        root_extended_moves_(root_extended_moves.begin(), root_extended_moves.end()) {
    for (std::size_t ply = 0; ply < static_cast<std::size_t>(kMaxPly); ++ply) {
      move_buffers_[ply].reserve(kMoveBufferCapacity);
      scored_buffers_[ply].reserve(kMoveBufferCapacity);
      quiet_buffers_[ply].reserve(kMoveBufferCapacity);
      losing_buffers_[ply].reserve(kMoveBufferCapacity);
    }
    std::sort(history_keys_.begin(), history_keys_.end());
    history_keys_.erase(std::unique(history_keys_.begin(), history_keys_.end()),
                        history_keys_.end());
    for (const types::Key history_key : history_keys_) {
      const std::uint64_t mixed = mix_key(history_key);
      const std::size_t first = static_cast<std::size_t>(mixed) &
                                (kHistoryFilterBits - 1);
      const std::size_t second = static_cast<std::size_t>(mixed >> 32) &
                                 (kHistoryFilterBits - 1);
      history_filter_[first / 64] |= std::uint64_t{1} << (first % 64);
      history_filter_[second / 64] |= std::uint64_t{1} << (second % 64);
    }
  }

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

  void publish_nodes() noexcept {
    if (shared_nodes_ == nullptr) {
      return;
    }
    const std::uint64_t delta = nodes_ - published_nodes_;
    if (delta != 0) {
      shared_nodes_->fetch_add(delta, std::memory_order_relaxed);
      published_nodes_ = nodes_;
    }
  }

  std::uint64_t total_nodes() noexcept {
    publish_nodes();
    if (shared_nodes_ != nullptr) {
      return shared_nodes_->load(std::memory_order_relaxed);
    }
    return nodes_;
  }

  std::uint64_t nps() noexcept {
    const std::uint64_t total = total_nodes();
    const std::uint64_t ms = elapsed_ms() > 0 ? elapsed_ms() : 1;
    return total * 1000 / ms;
  }

  bool is_pondering() const noexcept {
    return pondering_;
  }

  bool stop_requested() const noexcept {
    if (stop_flag_ != nullptr &&
        stop_flag_->load(std::memory_order_relaxed)) {
      return true;
    }
    return shared_stop_flag_ != nullptr &&
           shared_stop_flag_->load(std::memory_order_relaxed);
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
      if (stop_requested()) {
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
    root_nodes_total_ = 0;
    root_best_nodes_ = 0;
    const types::Key key = position.key();
    path_keys_[0] = key;
    const tt::Probe entry = tt::probe(key);
    const move::Move tt_move =
        entry.found ? entry.best_move : move::Move::none();
    auto& moves = move_buffers_[0];
    movegen::generate_legal(position, moves);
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
    init_picker(position, moves, tt_move, 0);

    const Score alpha_orig = alpha;
    Score best = -kInfinity;
    move::Move best_move_found = move::Move::none();
    pv_length_[0] = 0;
    const bool root_in_check =
        attack::is_in_check(position, position.side_to_move());
    const Score root_eval = root_in_check ? 0 : eval_cached(position);
    static_eval_stack_[0] =
        root_in_check ? static_cast<Score>(kUnknownEval) : root_eval;
    for (int move_index = 0;; ++move_index) {
      move::Move move;
      int item_score = 0;
      if (!next_picker_move(0, move, item_score)) {
        break;
      }
      if (stopped_) {
        return false;
      }
      position::Position next = position;
      next.apply_move(move);
      move_stack_[0] = move;
      Depth child_depth = depth - 1;
      if (std::find(root_extended_moves_.begin(), root_extended_moves_.end(),
                    move) != root_extended_moves_.end()) {
        ++child_depth;
      }
      const std::uint64_t nodes_before = nodes_;
      Score score = 0;
      if (move_index == 0) {
        score = -negamax(next, child_depth, -beta, -alpha, 1, true);
      } else {
        score = -negamax(next, child_depth, -alpha - 1, -alpha, 1, true);
        if (!stopped_ && score > alpha && score < beta) {
          score = -negamax(next, child_depth, -beta, -alpha, 1, true);
        }
      }
      if (stopped_) {
        return false;
      }
      const std::uint64_t move_nodes = nodes_ - nodes_before;
      root_nodes_total_ += move_nodes;
      if (score > best) {
        best = score;
        best_move_found = move;
        root_best_nodes_ = move_nodes;
      }
      if (score > alpha) {
        alpha = score;
        record_pv(0, move);
      }
      if (alpha >= beta) {
        break;
      }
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
    tt::store(key, depth, score_to_tt(best, 0), bound, best_move, root_eval,
              true, !root_in_check);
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

  int root_best_share_permille() const noexcept {
    if (root_nodes_total_ == 0) {
      return 0;
    }
    const std::uint64_t share =
        root_best_nodes_ * 1000 / root_nodes_total_;
    return static_cast<int>(std::min<std::uint64_t>(share, 1000));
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
  static constexpr std::size_t kHistoryFilterBits = 4096;

  static std::uint64_t mix_key(types::Key key) noexcept {
    std::uint64_t mixed = key * 0x9E3779B97F4A7C15ULL;
    mixed ^= mixed >> 29;
    return mixed;
  }

  // A Bloom filter rejects nearly every non-history key before the binary
  // search, which keeps the per-node repetition check off the slow path.
  bool is_history_key(types::Key key) const noexcept {
    if (history_keys_.empty()) {
      return false;
    }
    const std::uint64_t mixed = mix_key(key);
    const std::size_t first =
        static_cast<std::size_t>(mixed) & (kHistoryFilterBits - 1);
    if ((history_filter_[first / 64] & (std::uint64_t{1} << (first % 64))) ==
        0) {
      return false;
    }
    const std::size_t second =
        static_cast<std::size_t>(mixed >> 32) & (kHistoryFilterBits - 1);
    if ((history_filter_[second / 64] &
         (std::uint64_t{1} << (second % 64))) == 0) {
      return false;
    }
    return std::binary_search(history_keys_.begin(), history_keys_.end(), key);
  }

  void count_node() noexcept {
    ++nodes_;
    refresh_ponder_state();
    if (stop_requested()) {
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
    if ((nodes_ & 1023) == 0) {
      publish_nodes();
      if (max_time_ms_ != 0 && out_of_time()) {
        stopped_ = true;
      }
    }
  }

  ScoredMove score_move(const position::Position& position,
                        const move::Move& move, const move::Move& tt_move,
                        int ply) const noexcept {
    ScoredMove item = score_move_base(position, move, tt_move, ply);
    if (ply == 0 && root_ordering_bonus_ != 0 &&
        std::find(root_bonus_moves_.begin(), root_bonus_moves_.end(), move) !=
            root_bonus_moves_.end()) {
      item.score += root_ordering_bonus_;
    }
    return item;
  }

  ScoredMove score_move_base(const position::Position& position,
                             const move::Move& move, const move::Move& tt_move,
                             int ply) const noexcept {
    if (!tt_move.is_null() && move == tt_move) {
      return {move, kTtMoveScore};
    }
    if (move.is_capture() || move.is_promotion()) {
      int see = 0;
      if (move.is_promotion()) {
        see = evaluate_exchange(position, move);
      } else {
        const int victim = victim_value(position, move);
        const int attacker =
            piece_value(types::type_of(position.piece_on(move.from())));
        if (victim >= attacker) {
          see = victim - attacker;
        } else {
          see = evaluate_exchange(position, move);
        }
      }
      if (see >= 0) {
        return {move, kWinningCaptureScore + std::min(see, 10000)};
      }
      return {move, kLosingCaptureScore + std::max(see, -10000)};
    }
    if (ply < kMaxPly) {
      if (move == killers_[static_cast<std::size_t>(ply)][0]) {
        return {move, kKillerScore};
      }
      if (move == killers_[static_cast<std::size_t>(ply)][1]) {
        return {move, kKillerScore - 10000};
      }
    }
    if (ply > 0 && ply < kMaxPly) {
      const move::Move previous = move_stack_[static_cast<std::size_t>(ply - 1)];
      if (!previous.is_null()) {
        const move::Move counter =
            counter_moves_[static_cast<std::size_t>(
                               color_index(position.side_to_move()))]
                          [static_cast<unsigned>(previous.from())]
                          [static_cast<unsigned>(previous.to())];
        if (move == counter) {
          return {move, kCounterMoveScore};
        }
      }
    }
    const int history =
        history_[color_index(position.side_to_move())]
                [static_cast<unsigned>(move.from())]
                [static_cast<unsigned>(move.to())];
    return {move, std::min(history, kHistoryLimit)};
  }

  void order_moves(const position::Position& position,
                   const std::vector<move::Move>& moves,
                   std::vector<ScoredMove>& scored, const move::Move& tt_move,
                   int ply) const {
    scored.clear();
    for (const move::Move& move : moves) {
      ScoredMove item = score_move(position, move, tt_move, ply);
      if (variant_ != 0 && item.score < kCounterMoveScore) {
        // Small deterministic jitter gives each worker a different ordering.
        const std::uint32_t mixed =
            static_cast<std::uint32_t>(move.raw()) * 0x9E3779B1u +
            static_cast<std::uint32_t>(variant_) * 0x85EBCA6Bu;
        item.score += static_cast<int>((mixed >> 24) & 0x0Fu);
      }
      scored.push_back(item);
    }
  }

  struct PickerState {
    const position::Position* position = nullptr;
    const std::vector<move::Move>* legal = nullptr;
    move::Move tt_move{};
    int phase = 8;
    std::size_t index = 0;
    bool wins_ready = false;
    bool quiets_ready = false;
    bool losses_ready = false;
  };

  static bool scored_before(const ScoredMove& a,
                            const ScoredMove& b) noexcept {
    if (a.score != b.score) {
      return a.score > b.score;
    }
    return a.move.raw() < b.move.raw();
  }

  static bool pick_next_scored(std::vector<ScoredMove>& list,
                               std::size_t& index, move::Move& out,
                               int& out_score) noexcept {
    if (index >= list.size()) {
      return false;
    }
    std::size_t best = index;
    for (std::size_t i = index + 1; i < list.size(); ++i) {
      if (scored_before(list[i], list[best])) {
        best = i;
      }
    }
    if (best != index) {
      std::swap(list[index], list[best]);
    }
    out = list[index].move;
    out_score = list[index].score;
    ++index;
    return true;
  }

  void init_picker(const position::Position& position,
                   const std::vector<move::Move>& moves,
                   const move::Move& tt_move, int ply) {
    PickerState& state = pickers_[static_cast<std::size_t>(ply)];
    state.position = &position;
    state.legal = &moves;
    state.tt_move = tt_move;
    state.phase = 1;
    state.index = 0;
    state.wins_ready = false;
    state.quiets_ready = false;
    state.losses_ready = false;
    scored_buffers_[static_cast<std::size_t>(ply)].clear();
    quiet_buffers_[static_cast<std::size_t>(ply)].clear();
    losing_buffers_[static_cast<std::size_t>(ply)].clear();
  }

  static bool legal_contains(const std::vector<move::Move>& moves,
                             const move::Move& move) noexcept {
    return std::find(moves.begin(), moves.end(), move) != moves.end();
  }

  bool next_picker_move(int ply, move::Move& out, int& out_score) {
    PickerState& state = pickers_[static_cast<std::size_t>(ply)];
    const position::Position& position = *state.position;
    const std::vector<move::Move>& legal = *state.legal;
    for (;;) {
      switch (state.phase) {
        case 1: {
          state.phase = 2;
          if (!state.tt_move.is_null() &&
              legal_contains(legal, state.tt_move)) {
            out = state.tt_move;
            out_score = kTtMoveScore;
            return true;
          }
          break;
        }
        case 2: {
          auto& wins = scored_buffers_[static_cast<std::size_t>(ply)];
          auto& losses = losing_buffers_[static_cast<std::size_t>(ply)];
          if (!state.wins_ready) {
            wins.clear();
            losses.clear();
            for (const move::Move& move : legal) {
              if (move == state.tt_move) {
                continue;
              }
              if (!move.is_capture() && !move.is_promotion()) {
                continue;
              }
              const ScoredMove item =
                  score_move(position, move, move::Move::none(), ply);
              if (item.score >= kWinningCaptureScore) {
                wins.push_back(item);
              } else {
                losses.push_back(item);
              }
            }
            state.wins_ready = true;
            state.index = 0;
          }
          if (pick_next_scored(wins, state.index, out, out_score)) {
            return true;
          }
          state.phase = 3;
          state.index = 0;
          break;
        }
        case 3: {
          state.phase = 4;
          const move::Move killer =
              killers_[static_cast<std::size_t>(ply)][0];
          if (!killer.is_null() && killer != state.tt_move &&
              !killer.is_capture() && !killer.is_promotion() &&
              legal_contains(legal, killer)) {
            out = killer;
            out_score = kKillerScore;
            return true;
          }
          break;
        }
        case 4: {
          state.phase = 5;
          const move::Move killer =
              killers_[static_cast<std::size_t>(ply)][1];
          if (!killer.is_null() && killer != state.tt_move &&
              killer != killers_[static_cast<std::size_t>(ply)][0] &&
              !killer.is_capture() && !killer.is_promotion() &&
              legal_contains(legal, killer)) {
            out = killer;
            out_score = kKillerScore - 10000;
            return true;
          }
          break;
        }
        case 5: {
          state.phase = 6;
          if (ply > 0) {
            const move::Move previous =
                move_stack_[static_cast<std::size_t>(ply - 1)];
            if (!previous.is_null()) {
              const move::Move counter =
                  counter_moves_[static_cast<std::size_t>(
                                     color_index(position.side_to_move()))]
                                [static_cast<unsigned>(previous.from())]
                                [static_cast<unsigned>(previous.to())];
              if (!counter.is_null() && counter != state.tt_move &&
                  counter !=
                      killers_[static_cast<std::size_t>(ply)][0] &&
                  counter !=
                      killers_[static_cast<std::size_t>(ply)][1] &&
                  !counter.is_capture() && !counter.is_promotion() &&
                  legal_contains(legal, counter)) {
                out = counter;
                out_score = kCounterMoveScore;
                return true;
              }
            }
          }
          break;
        }
        case 6: {
          auto& quiets = quiet_buffers_[static_cast<std::size_t>(ply)];
          if (!state.quiets_ready) {
            quiets.clear();
            const move::Move killer1 =
                killers_[static_cast<std::size_t>(ply)][0];
            const move::Move killer2 =
                killers_[static_cast<std::size_t>(ply)][1];
            move::Move counter{};
            if (ply > 0) {
              const move::Move previous =
                  move_stack_[static_cast<std::size_t>(ply - 1)];
              if (!previous.is_null()) {
                counter =
                    counter_moves_[static_cast<std::size_t>(
                                       color_index(position.side_to_move()))]
                                  [static_cast<unsigned>(previous.from())]
                                  [static_cast<unsigned>(previous.to())];
              }
            }
            for (const move::Move& move : legal) {
              if (move == state.tt_move || move == killer1 ||
                  move == killer2 || move == counter) {
                continue;
              }
              if (move.is_capture() || move.is_promotion()) {
                continue;
              }
              ScoredMove item =
                  score_move(position, move, move::Move::none(), ply);
              if (variant_ != 0 && item.score < kCounterMoveScore) {
                const std::uint32_t mixed =
                    static_cast<std::uint32_t>(move.raw()) * 0x9E3779B1u +
                    static_cast<std::uint32_t>(variant_) * 0x85EBCA6Bu;
                item.score += static_cast<int>((mixed >> 24) & 0x0Fu);
              }
              quiets.push_back(item);
            }
            state.quiets_ready = true;
            state.index = 0;
          }
          if (pick_next_scored(quiets, state.index, out, out_score)) {
            return true;
          }
          state.phase = 7;
          state.index = 0;
          break;
        }
        case 7: {
          auto& losses = losing_buffers_[static_cast<std::size_t>(ply)];
          if (!state.losses_ready) {
            state.losses_ready = true;
            state.index = 0;
          }
          if (pick_next_scored(losses, state.index, out, out_score)) {
            return true;
          }
          state.phase = 8;
          return false;
        }
        default:
          return false;
      }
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
    if (ply > 0) {
      const move::Move previous =
          move_stack_[static_cast<std::size_t>(ply - 1)];
      if (!previous.is_null()) {
        counter_moves_[static_cast<std::size_t>(color_index(color))]
                      [static_cast<unsigned>(previous.from())]
                      [static_cast<unsigned>(previous.to())] = move;
      }
    }
  }

  Score eval_cached(const position::Position& position) noexcept {
    const types::Key key = position.key();
    if (key == 0) {
      return eval_(position);
    }
    const std::size_t slot = static_cast<std::size_t>(key) &
                             (kEvalCacheSize - 1);
    if (eval_cache_keys_[slot] == key) {
      return eval_cache_scores_[slot];
    }
    const Score score = eval_(position);
    eval_cache_keys_[slot] = key;
    eval_cache_scores_[slot] = score;
    return score;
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
      return eval_cached(position);
    }
    pv_length_[ply] = 0;
    if (ply > seldepth_) {
      seldepth_ = ply;
    }
    const bool in_check =
        attack::is_in_check(position, position.side_to_move());
    if (in_check && position.halfmove_clock() >= 100) {
      auto& moves = move_buffers_[ply];
      movegen::generate_legal(position, moves);
      return moves.empty() ? static_cast<Score>(-kMateScore + ply) : 0;
    }

    Score stand_pat = -kInfinity;
    if (!in_check) {
      stand_pat = eval_cached(position);
      if (stand_pat >= beta) {
        return stand_pat;
      }
      if (stand_pat > alpha) {
        alpha = stand_pat;
      }
    }

    auto& moves = move_buffers_[ply];
    if (in_check) {
      movegen::generate_legal(position, moves);
      if (moves.empty()) {
        return -kMateScore + static_cast<Score>(ply);
      }
    } else {
      generate_quiescence_moves(position, moves);
      if (moves.empty()) {
        return alpha;
      }
    }
    init_picker(position, moves, move::Move::none(), ply);

    while (true) {
      move::Move move;
      int item_score = 0;
      if (!next_picker_move(ply, move, item_score)) {
        break;
      }
      if (stopped_) {
        return 0;
      }
      if (!in_check && !move.is_promotion()) {
        if (item_score < kLosingCaptureLimit) {
          continue;
        }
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
      if (position.halfmove_clock() >= 100) {
        count_node();
        if (stopped_) {
          return 0;
        }
        if (ply < kMaxPly) {
          pv_length_[ply] = 0;
        }
        const bool in_check =
            attack::is_in_check(position, position.side_to_move());
        if (!in_check) {
          return 0;
        }
        if (ply >= kMaxPly - 1) {
          return 0;
        }
        auto& moves = move_buffers_[ply];
        movegen::generate_legal(position, moves);
        return moves.empty() ? static_cast<Score>(-kMateScore + ply) : 0;
      }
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
      return eval_cached(position);
    }
    pv_length_[ply] = 0;
    if (ply > seldepth_) {
      seldepth_ = ply;
    }

    const bool in_check =
        attack::is_in_check(position, position.side_to_move());
    if (position.halfmove_clock() >= 100) {
      if (!in_check) {
        return 0;
      }
      auto& moves = move_buffers_[ply];
      movegen::generate_legal(position, moves);
      return moves.empty() ? static_cast<Score>(-kMateScore + ply) : 0;
    }
    if (is_insufficient_material(position)) {
      return 0;
    }

    alpha = std::max(alpha, static_cast<Score>(-kMateScore + ply));
    beta = std::min(beta, static_cast<Score>(kMateScore - ply - 1));
    if (alpha >= beta) {
      return alpha;
    }

    const types::Key key = position.key();
    for (int ancestor = 0; ancestor < ply; ++ancestor) {
      if (path_keys_[static_cast<std::size_t>(ancestor)] == key) {
        return 0;
      }
    }
    if (is_history_key(key)) {
      return 0;
    }
    path_keys_[static_cast<std::size_t>(ply)] = key;
    const bool pv_node = (beta - alpha) > 1;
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

    Score static_eval = 0;
    bool have_static_eval = false;
    if (!in_check && entry.found && entry.has_eval) {
      static_eval = entry.eval;
      have_static_eval = true;
    }
    if (!in_check && depth >= 2 && !have_static_eval) {
      static_eval = eval_cached(position);
      have_static_eval = true;
    }
    static_eval_stack_[static_cast<std::size_t>(ply)] =
        (in_check || !have_static_eval) ? static_cast<Score>(kUnknownEval)
                                        : static_eval;
    const auto ensure_static_eval = [&]() noexcept -> Score {
      if (!have_static_eval) {
        static_eval = eval_cached(position);
        have_static_eval = true;
        static_eval_stack_[static_cast<std::size_t>(ply)] = static_eval;
      }
      return static_eval;
    };
    const Score eval_two_plies_ago =
        ply >= 2 ? static_eval_stack_[static_cast<std::size_t>(ply - 2)]
                 : static_cast<Score>(kUnknownEval);
    const bool improving =
        !in_check && ply >= 2 && have_static_eval &&
        (eval_two_plies_ago == kUnknownEval || static_eval > eval_two_plies_ago);
    const Score eval_one_ply_ago =
        ply >= 1 ? static_eval_stack_[static_cast<std::size_t>(ply - 1)]
                 : static_cast<Score>(kUnknownEval);
    const bool opponent_declining =
        !in_check && have_static_eval &&
        eval_one_ply_ago != kUnknownEval &&
        static_eval + eval_one_ply_ago > 1;

    if (!in_check && !pv_node && depth >= 3 && depth <= kRfpMaxDepth &&
        beta < kMateBound && beta > -kMateBound) {
      const Score eval_score = ensure_static_eval();
      const int margin = (improving ? kRfpImprovingMargin : kRfpMargin) -
                         (opponent_declining ? kRfpDecliningBonus : 0);
      if (eval_score - static_cast<Score>(margin * depth) >= beta) {
        return eval_score;
      }
    }

    if (null_move_allowed && !in_check && depth >= 3 && beta < kMateBound &&
        non_pawn_material(position, position.side_to_move()) >= 500) {
      const Score eval_score = ensure_static_eval();
      const Score null_threshold =
          beta + (improving ? 0 : kNullMoveNonImprovingMargin);
      if (eval_score >= null_threshold) {
        const Depth reduction = 2 + (depth >= 6 ? 1 : 0);
        move_stack_[static_cast<std::size_t>(ply)] = move::Move::none();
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

    auto& moves = move_buffers_[ply];
    movegen::generate_legal(position, moves);
    if (moves.empty()) {
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }

    if (!in_check && !pv_node && depth >= kProbCutDepth &&
        beta > -kMateBound && beta < kMateBound) {
      order_moves(position, moves, scored_buffers_[ply], tt_move, ply);
      const auto& ordered = scored_buffers_[ply];
      const Score prob_beta = beta + kProbCutMargin;
      const Score static_eval = ensure_static_eval();
      for (const ScoredMove& item : ordered) {
        const move::Move move = item.move;
        if (!move.is_capture() && !move.is_promotion()) {
          continue;
        }
        if (evaluate_exchange(position, move) < prob_beta - static_eval) {
          continue;
        }
        position::Position next = position;
        next.apply_move(move);
        move_stack_[static_cast<std::size_t>(ply)] = move;
        Score score =
            -quiescence(next, -prob_beta, -prob_beta + 1, ply + 1);
        if (stopped_) {
          return 0;
        }
        if (score >= prob_beta) {
          score = -negamax(next, depth - 4, -prob_beta, -prob_beta + 1,
                           ply + 1, true);
          if (stopped_) {
            return 0;
          }
        }
        if (score >= prob_beta) {
          tt::store(key, depth - 3, score_to_tt(score, ply),
                    tt::Bound::Lower, move, static_eval, false, true);
          return score;
        }
      }
    }

    const bool futility_allowed =
        !in_check && !pv_node && depth >= 3 && depth <= kFutilityMaxDepth;
    const Score futility_eval =
        futility_allowed ? ensure_static_eval() : 0;
    const Score futility_margin =
        static_cast<Score>(kFutilityMargin * depth);

    const Score alpha_orig = alpha;
    Score best_score = -kInfinity;
    move::Move best_move = move::Move::none();
    const Depth extension = in_check ? 1 : 0;

    bool tt_move_singular = false;
    if (!skip_singular_ && !in_check && depth >= kSingularDepth &&
        entry.found && !tt_move.is_null() &&
        entry.depth >= depth - 3 && entry.bound != tt::Bound::Upper &&
        entry.score > -kMateBound && entry.score < kMateBound &&
        legal_contains(moves, tt_move)) {
      const Score tt_score = score_from_tt(entry.score, ply);
      const Score singular_beta =
          tt_score - static_cast<Score>(kSingularMargin * depth);
      const Depth singular_depth = (depth - 1) / 2;
      if (singular_depth >= 1) {
        bool singular = true;
        skip_singular_ = true;
        init_picker(position, moves, tt_move, ply);
        while (true) {
          move::Move candidate;
          int candidate_score = 0;
          if (!next_picker_move(ply, candidate, candidate_score)) {
            break;
          }
          if (candidate == tt_move) {
            continue;
          }
          position::Position next = position;
          next.apply_move(candidate);
          move_stack_[static_cast<std::size_t>(ply)] = candidate;
          const Score value =
              -negamax(next, singular_depth - 1, -singular_beta,
                       -singular_beta + 1, ply + 1, true);
          if (stopped_) {
            singular = false;
            break;
          }
          if (value >= singular_beta) {
            singular = false;
            break;
          }
        }
        skip_singular_ = false;
        if (stopped_) {
          return 0;
        }
        tt_move_singular = singular;
      }
    }

    init_picker(position, moves, tt_move, ply);
    for (int move_index = 0;; ++move_index) {
      move::Move move;
      int item_score = 0;
      if (!next_picker_move(ply, move, item_score)) {
        break;
      }
      if (stopped_) {
        return 0;
      }
      const bool quiet = !move.is_capture() && !move.is_promotion();
      const Depth base_child_depth =
          depth - 1 + extension +
          ((tt_move_singular && move == tt_move) ? 1 : 0);

      const int lmp_base = 4 + depth * depth;
      const int lmp_limit = improving ? (lmp_base * 3) / 2 : lmp_base;
      const bool lmp_candidate =
          !in_check && !pv_node && depth <= kLateMoveMaxDepth && quiet &&
          move_index >= lmp_limit;
      // Late quiet moves are only pruned when static eval is already well
      // below alpha, and never when the move gives check.

      position::Position next = position;
      next.apply_move(move);
      const bool futility_candidate =
          futility_allowed && quiet && move_index > 0 &&
          futility_eval + futility_margin <= alpha;
      bool gives_check = false;
      if ((futility_candidate || lmp_candidate) && !in_check) {
        gives_check = attack::is_in_check(next, next.side_to_move());
      }
      if (lmp_candidate && !gives_check) {
        const Score eval_score = ensure_static_eval();
        if (eval_score + static_cast<Score>(kLateMoveMargin * depth) <=
            alpha) {
          continue;
        }
      }
      if (futility_candidate && !gives_check) {
        continue;
      }

      int reduction = 0;
      if (depth >= 3 && move_index > 0 && quiet && !in_check && !pv_node) {
        reduction = lmr_reduction(depth, move_index + 1);
        // Killer and counter moves keep full depth even when ordered late.
        if (item_score >= kCounterMoveScore && reduction > 0) {
          --reduction;
        }
        // Non-improving positions get one extra ply of reduction on late quiets.
        if (!improving && reduction > 0) {
          ++reduction;
        }
        const Depth max_reduction =
            base_child_depth > 1 ? base_child_depth - 1 : 0;
        if (reduction > max_reduction) {
          reduction = max_reduction;
        }
      }
      const Depth child_depth = base_child_depth - reduction;
      move_stack_[static_cast<std::size_t>(ply)] = move;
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
    tt::store(key, depth, score_to_tt(best_score, ply), bound, best_move,
              static_eval, pv_node, have_static_eval);
    return best_score;
  }

  EvalFunction eval_;
  std::uint64_t max_nodes_ = 0;
  std::uint64_t max_time_ms_ = 0;
  const std::atomic<bool>* stop_flag_ = nullptr;
  const std::atomic<bool>* shared_stop_flag_ = nullptr;
  const std::atomic<bool>* ponderhit_flag_ = nullptr;
  bool pondering_ = false;
  int variant_ = 0;
  std::chrono::steady_clock::time_point start_;
  std::uint64_t nodes_ = 0;
  std::atomic<std::uint64_t>* shared_nodes_ = nullptr;
  std::uint64_t published_nodes_ = 0;
  std::uint64_t root_nodes_total_ = 0;
  std::uint64_t root_best_nodes_ = 0;
  bool stopped_ = false;
  bool skip_singular_ = false;
  Depth seldepth_ = 0;
  std::array<std::array<move::Move, 2>, static_cast<std::size_t>(kMaxPly)>
      killers_{};
  std::array<std::array<std::array<int, 64>, 64>, 2> history_{};
  std::array<types::Key, kEvalCacheSize> eval_cache_keys_{};
  std::array<Score, kEvalCacheSize> eval_cache_scores_{};
  std::array<std::array<std::array<move::Move, 64>, 64>, 2> counter_moves_{};
  std::array<move::Move, static_cast<std::size_t>(kMaxPly)> move_stack_{};
  std::array<std::array<move::Move, static_cast<std::size_t>(kMaxPly)>,
             static_cast<std::size_t>(kMaxPly)>
      pv_{};
  std::array<int, static_cast<std::size_t>(kMaxPly)> pv_length_{};
  std::array<Score, static_cast<std::size_t>(kMaxPly)> static_eval_stack_{};
  std::array<std::vector<move::Move>, static_cast<std::size_t>(kMaxPly)>
      move_buffers_;
  std::array<std::vector<ScoredMove>, static_cast<std::size_t>(kMaxPly)>
      scored_buffers_;
  std::array<std::vector<ScoredMove>, static_cast<std::size_t>(kMaxPly)>
      quiet_buffers_;
  std::array<std::vector<ScoredMove>, static_cast<std::size_t>(kMaxPly)>
      losing_buffers_;
  std::array<PickerState, static_cast<std::size_t>(kMaxPly)> pickers_{};
  const std::vector<move::Move>& search_moves_;
  std::vector<types::Key> history_keys_;
  std::vector<move::Move> root_bonus_moves_;
  int root_ordering_bonus_;
  std::vector<move::Move> root_extended_moves_;
  std::array<std::uint64_t, kHistoryFilterBits / 64> history_filter_{};
  std::array<types::Key, static_cast<std::size_t>(kMaxPly)> path_keys_{};
};

Result run_deepening(const position::Position& position, const Limits& limits,
                     EvalFunction eval, const std::atomic<bool>* shared_stop,
                     int variant, move::Move fallback_best,
                     const InfoCallback& info, bool report_info,
                     std::atomic<std::uint64_t>* shared_nodes = nullptr) {
  Searcher searcher(eval, limits.max_nodes, limits.max_time_ms,
                    limits.stop_flag, limits.ponderhit_flag,
                    limits.search_moves, limits.history_keys, shared_stop,
                    variant, shared_nodes, limits.root_bonus_moves,
                    limits.root_ordering_bonus, limits.root_extended_moves);
  Result result;
  result.best_move = fallback_best;
  Score prev_score = 0;
  move::Move previous_best = move::Move::none();
  Score previous_score = 0;
  bool have_previous = false;
  int stable_iterations = 0;
  const Depth start_depth =
      variant == 0
          ? 1
          : std::max<Depth>(
                1, std::min<Depth>(limits.max_depth,
                                   static_cast<Depth>(1 + (variant % 2))));
  for (Depth depth = start_depth; depth <= limits.max_depth; ++depth) {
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
    result.nodes = searcher.total_nodes();
    result.nps = searcher.nps();
    result.pv = searcher.pv();
    const bool same_best = have_previous && best == previous_best;
    if (same_best) {
      ++stable_iterations;
    } else {
      stable_iterations = 0;
    }
    const int soft_factor = soft_time_factor_permille(
        stable_iterations, have_previous, score, previous_score,
        searcher.root_best_share_permille());
    const std::uint64_t soft_limit =
        limits.soft_time_ms * static_cast<std::uint64_t>(soft_factor) / 1000;
    if (report_info && info) {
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
    previous_best = best;
    previous_score = score;
    have_previous = true;
    prev_score = score;
    if (score > kMateScore - 1000) {
      const int mate_plies = static_cast<int>(kMateScore - score);
      if (depth >= mate_plies) {
        break;
      }
    }
    if (!searcher.is_pondering() && searcher.out_of_time()) {
      break;
    }
    if (!searcher.is_pondering() && limits.soft_time_ms > 0 &&
        searcher.elapsed_ms() >= soft_limit) {
      break;
    }
  }
  if (searcher.is_pondering()) {
    searcher.wait_for_ponderhit();
  }
  result.nodes = searcher.total_nodes();
  result.nps = searcher.nps();
  return result;
}

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept {
  tt::set_hash_size(megabytes);
}

void clear_tables() noexcept { tt::clear(); }

std::uint64_t hashfull_permille() noexcept { return tt::hashfull_permille(); }

Result search(const position::Position& position, const Limits& limits,
              EvalFunction eval, const InfoCallback& info) {
  std::vector<move::Move> legal;
  legal.reserve(kMoveBufferCapacity);
  movegen::generate_legal(position, legal);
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
  if (position.halfmove_clock() >= 100 ||
      is_insufficient_material(position)) {
    Result result;
    result.best_move = legal.front();
    result.score = 0;
    return result;
  }

  // Workers only run outside pondering. A ponder search keeps one thread that
  // owns the ponderhit wait and the time reset that follows it.
  tt::new_generation();
  const int thread_count = std::clamp(limits.threads, 1, 256);
  bool use_smp = thread_count > 1 && limits.ponderhit_flag == nullptr;
  std::atomic<bool> smp_stop{false};
  std::atomic<std::uint64_t> shared_nodes{0};
  const auto search_start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  if (use_smp) {
    workers.reserve(static_cast<std::size_t>(thread_count - 1));
    try {
      for (int index = 1; index < thread_count; ++index) {
        workers.emplace_back([&position, &limits, eval, &smp_stop,
                              &shared_nodes, index]() {
          run_deepening(position, limits, eval, &smp_stop, index,
                        move::Move::none(), InfoCallback{}, false,
                        &shared_nodes);
        });
      }
    } catch (...) {
      smp_stop.store(true, std::memory_order_relaxed);
      for (std::thread& worker : workers) {
        if (worker.joinable()) {
          worker.join();
        }
      }
      workers.clear();
      use_smp = false;
    }
  }
  Result result = run_deepening(
      position, limits, eval, use_smp ? &smp_stop : nullptr, 0, legal.front(),
      info, true, use_smp ? &shared_nodes : nullptr);
  if (use_smp) {
    smp_stop.store(true, std::memory_order_relaxed);
    for (std::thread& worker : workers) {
      worker.join();
    }
    const std::uint64_t total_nodes =
        shared_nodes.load(std::memory_order_relaxed);
    const std::uint64_t total_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - search_start)
            .count());
    result.nodes = total_nodes;
    result.nps = total_nodes * 1000 / (total_ms > 0 ? total_ms : 1);
  }
  return result;
}

}  // namespace trioxide::search
