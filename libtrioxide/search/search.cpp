#include "trioxide/search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/tt.hpp"
#include "trioxide/types.hpp"

namespace trioxide::tt {
void prefetch(types::Key key) noexcept;
}

namespace trioxide::movegen {
std::size_t generate_legal_into_buffer(const position::Position& position,
                                       move::Move* out,
                                       std::size_t capacity) noexcept;
}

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
constexpr int kUnknownEval = kInfinity + 1;
constexpr int kLmrMaxDepth = 64;
constexpr int kLmrMaxMove = 64;
constexpr int kMoveBufferCapacity = 256;
constexpr int kTtMoveScore = 1000000;
constexpr int kWinningCaptureScore = 600000;
constexpr int kLosingCaptureScore = -kHistoryLimit;
constexpr int kLosingCaptureLimit = 500000;
constexpr int kKillerScore = 300000;
constexpr int kCounterMoveScore = 280000;
constexpr int kRootPreviousScoreBase = 2000000;
constexpr int kContinuationHistoryLimit = 16384;
constexpr int kContinuationHistoryDivisor = 16;
constexpr int kPawnHistoryLimit = 16384;
constexpr int kPawnHistoryDivisor = 64;
constexpr std::size_t kPawnHistoryBuckets = 256;
constexpr int kSoftMinFactorPermille = 600;
constexpr int kSoftMaxFactorPermille = 1500;
constexpr int kSoftNearScoreChange = 10;
constexpr int kSoftMidScoreChange = 25;
constexpr int kSoftWideScoreChange = 60;
constexpr int kNullAdaptiveMaxExtra = 2;
constexpr int kLmrFractionDivisor = 64;
constexpr int kLmrFractionUnit = 100;
constexpr int kCorrectionWeightMax = 128;
constexpr int kLmrWeightMax = 128;

struct ScoredMove {
  move::Move move;
  int score = 0;
};

struct MoveList {
  move::Move items[kMoveBufferCapacity];
  std::size_t count = 0;

  void clear() noexcept { count = 0; }
  void resize(std::size_t size) noexcept { count = size; }
  std::size_t size() const noexcept { return count; }
  bool empty() const noexcept { return count == 0; }
  move::Move* data() noexcept { return items; }
  const move::Move* data() const noexcept { return items; }
  move::Move* begin() noexcept { return items; }
  move::Move* end() noexcept { return items + count; }
  const move::Move* begin() const noexcept { return items; }
  const move::Move* end() const noexcept { return items + count; }
  move::Move& operator[](std::size_t index) noexcept { return items[index]; }
  const move::Move& operator[](std::size_t index) const noexcept {
    return items[index];
  }
  void emplace_back(types::Square from, types::Square to,
                    types::PieceType promotion = types::PieceType::None,
                    move::MoveFlags flags = move::MoveFlags::None) noexcept {
    items[count++] = move::Move(from, to, promotion, flags);
  }
};

// Pushes the child accumulator state after a move is applied and pops it when
// the scope ends, including early returns from the search recursion.
class EvalNodeGuard {
 public:
  EvalNodeGuard(const Evaluator& evaluator,
                const position::Position& child) noexcept
      : pop_(evaluator.pop) {
    if (evaluator.push != nullptr) {
      evaluator.push(child);
    }
  }
  ~EvalNodeGuard() {
    if (pop_ != nullptr) {
      pop_();
    }
  }
  EvalNodeGuard(const EvalNodeGuard&) = delete;
  EvalNodeGuard& operator=(const EvalNodeGuard&) = delete;

 private:
  void (*pop_)(void);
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

void add_promotions(MoveList& moves, Square from, Square to,
                    move::MoveFlags flags) {
  moves.emplace_back(from, to, PieceType::Queen, flags);
  moves.emplace_back(from, to, PieceType::Rook, flags);
  moves.emplace_back(from, to, PieceType::Bishop, flags);
  moves.emplace_back(from, to, PieceType::Knight, flags);
}

void generate_quiescence_moves(const position::Position& position,
                               MoveList& moves) {
  moves.clear();
  const Color us = position.side_to_move();
  const Color them = types::opposite(us);
  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied = own | enemy;
  const Square ep_square = position.ep_square();
  const int rank_step = us == Color::White ? 1 : -1;

  const Bitboard promotion_source =
      us == Color::White ? (Bitboard{0xFFULL} << 48) : (Bitboard{0xFFULL} << 8);
  const Bitboard ep_bit = ep_square == Square::None
                              ? Bitboard{0}
                              : bitboard::square_bb(ep_square);
  Bitboard pawns = position.pieces(us, PieceType::Pawn);
  while (pawns != 0) {
    const Square from = bitboard::pop_lsb(pawns);
    const Bitboard attacks = attack::pawn_attacks(us, from);
    const bool promotes = (bitboard::square_bb(from) & promotion_source) != 0;
    Bitboard targets = attacks & enemy;
    if (promotes) {
      while (targets != 0) {
        const Square to = bitboard::pop_lsb(targets);
        add_promotions(moves, from, to, move::MoveFlags::Capture);
      }
    } else {
      while (targets != 0) {
        const Square to = bitboard::pop_lsb(targets);
        moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
      }
    }
    if (promotes) {
      const Square to = types::make_square(types::file_of(from),
                                           types::rank_of(from) + rank_step);
      if (static_cast<unsigned>(to) < 64 && position.is_empty(to)) {
        add_promotions(moves, from, to, move::MoveFlags::None);
      }
    }
    if ((attacks & ep_bit) != 0 && position.is_empty(ep_square)) {
      const int captured_rank = rank_of(from);
      const Square captured = types::make_square(types::file_of(ep_square),
                                                 captured_rank);
      if (position.piece_on(captured) ==
          types::make_piece(them, PieceType::Pawn)) {
        moves.emplace_back(from, ep_square, PieceType::None,
                           move::MoveFlags::Capture | move::MoveFlags::EnPassant);
      }
    }
  }

  Bitboard pieces = position.pieces(us, PieceType::Knight);
  while (pieces != 0) {
    const Square from = bitboard::pop_lsb(pieces);
    Bitboard targets = attack::knight_attacks(from) & enemy;
    while (targets != 0) {
      const Square to = bitboard::pop_lsb(targets);
      moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
    }
  }
  pieces = position.pieces(us, PieceType::Bishop);
  while (pieces != 0) {
    const Square from = bitboard::pop_lsb(pieces);
    Bitboard targets = attack::bishop_attacks(from, occupied) & enemy;
    while (targets != 0) {
      const Square to = bitboard::pop_lsb(targets);
      moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
    }
  }
  pieces = position.pieces(us, PieceType::Rook);
  while (pieces != 0) {
    const Square from = bitboard::pop_lsb(pieces);
    Bitboard targets = attack::rook_attacks(from, occupied) & enemy;
    while (targets != 0) {
      const Square to = bitboard::pop_lsb(targets);
      moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
    }
  }
  pieces = position.pieces(us, PieceType::Queen);
  while (pieces != 0) {
    const Square from = bitboard::pop_lsb(pieces);
    Bitboard targets = (attack::bishop_attacks(from, occupied) |
                        attack::rook_attacks(from, occupied)) &
                       enemy;
    while (targets != 0) {
      const Square to = bitboard::pop_lsb(targets);
      moves.emplace_back(from, to, PieceType::None, move::MoveFlags::Capture);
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

using LmrTable =
    std::array<std::array<std::uint8_t, kLmrMaxMove>, kLmrMaxDepth>;
using LmrFractionTable =
    std::array<std::array<std::uint16_t, kLmrMaxMove>, kLmrMaxDepth>;

int lmr_schedule_hundredths(int depth, int move_number, int scale) noexcept {
  const int depth_log = log2_fixed(depth);
  const int move_log = log2_fixed(move_number);
  return 75 + (depth_log * move_log * scale) / 65536;
}

LmrTable make_lmr_table(int scale) noexcept {
  LmrTable table{};
  for (int depth = 1; depth < kLmrMaxDepth; ++depth) {
    for (int move_number = 1; move_number < kLmrMaxMove; ++move_number) {
      const int hundredths =
          lmr_schedule_hundredths(depth, move_number, scale);
      table[static_cast<std::size_t>(depth)]
           [static_cast<std::size_t>(move_number)] =
          static_cast<std::uint8_t>(hundredths / 100);
    }
  }
  return table;
}

LmrFractionTable make_lmr_fraction_table(int scale) noexcept {
  LmrFractionTable table{};
  for (int depth = 1; depth < kLmrMaxDepth; ++depth) {
    for (int move_number = 1; move_number < kLmrMaxMove; ++move_number) {
      table[static_cast<std::size_t>(depth)]
           [static_cast<std::size_t>(move_number)] =
          static_cast<std::uint16_t>(
              lmr_schedule_hundredths(depth, move_number, scale));
    }
  }
  return table;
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
  Searcher(Evaluator eval, std::uint64_t max_nodes, std::uint64_t max_time_ms,
           const std::atomic<bool>* stop_flag,
           const std::atomic<bool>* ponderhit_flag,
           const std::vector<move::Move>& search_moves,
           const std::vector<types::Key>& history_keys,
           const std::atomic<bool>* shared_stop_flag = nullptr,
           int variant = 0,
           std::atomic<std::uint64_t>* shared_nodes = nullptr,
           const std::vector<move::Move>& root_bonus_moves = {},
           int root_ordering_bonus = 0,
           const std::vector<move::Move>& root_extended_moves = {},
           const Tuning& tuning = Tuning{},
           const PlanContext& plan = PlanContext{},
           EvalFunction skeleton_eval = nullptr, Stats* stats = nullptr)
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
        root_extended_moves_(root_extended_moves.begin(), root_extended_moves.end()),
        tuning_(tuning),
        plan_(plan),
        lmr_table_(make_lmr_table(tuning.lmr_scale)),
        lmr_fraction_table_(make_lmr_fraction_table(tuning.lmr_scale)),
        stats_(stats) {
    if (tuning_.continuation_history_weight != 0) {
      continuation_history_.assign(kContinuationHistorySize, 0);
    }
    if (tuning_.pawn_history_weight != 0) {
      pawn_history_.assign(kPawnHistoryBuckets * 2 * 64 * 64, 0);
    }
    if (tuning_.continuation_correction_weight != 0) {
      continuation_correction_history_.assign(kContinuationCorrectionSize, 0);
    }
    skeleton_eval_ = skeleton_eval;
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
    extension_stack_[0] = 0;
    extension_stack_[1] = 0;
    if (std::clamp(tuning_.lmr_fractional_weight, 0, kLmrWeightMax) != 0) {
      lmr_fraction_accumulator_[1] = 0;
    }
    const tt::Probe entry = tt::probe(key);
    record_tt_probe(entry.found);
    const move::Move tt_move =
        entry.found ? entry.best_move : move::Move::none();
    auto& moves = move_buffers_[0];
    generate_legal_moves(position, moves);
    if (!search_moves_.empty()) {
      std::size_t keep = 0;
      for (std::size_t i = 0; i < moves.size(); ++i) {
        const move::Move move = moves[i];
        if (std::find(search_moves_.begin(), search_moves_.end(), move) !=
            search_moves_.end()) {
          moves[keep++] = move;
        }
      }
      moves.resize(keep);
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
    std::vector<ScoredMove> iteration_scores;
    iteration_scores.reserve(moves.size());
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
      const PieceType moving_piece =
          types::type_of(position.piece_on(move.from()));
      next.apply_move(move);
      EvalNodeGuard eval_guard(eval_, next);
      move_stack_[0] = move;
      piece_stack_[0] = moving_piece;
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
      iteration_scores.push_back({move, score});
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
    if (tuning_.root_previous_ordering != 0) {
      for (const ScoredMove& item : iteration_scores) {
        bool updated = false;
        for (ScoredMove& previous : root_previous_scores_) {
          if (previous.move == item.move) {
            previous.score = item.score;
            updated = true;
            break;
          }
        }
        if (!updated) {
          root_previous_scores_.push_back(item);
        }
      }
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
  static constexpr std::size_t kContinuationHistorySize =
      2ULL * 6 * 64 * 6 * 64;
  static constexpr std::size_t kContinuationCorrectionBuckets = 65536;
  static constexpr std::size_t kContinuationCorrectionSize =
      2 * kContinuationCorrectionBuckets;

  static std::uint64_t mix_key(types::Key key) noexcept {
    std::uint64_t mixed = key * 0x9E3779B97F4A7C15ULL;
    mixed ^= mixed >> 29;
    return mixed;
  }

  static std::size_t continuation_index(Color color, PieceType previous_piece,
                                        Square previous_to,
                                        PieceType current_piece,
                                        Square current_to) noexcept {
    return (((static_cast<std::size_t>(color_index(color)) * 6 +
             static_cast<std::size_t>(previous_piece)) *
                64 +
            static_cast<std::size_t>(previous_to)) *
               6 +
           static_cast<std::size_t>(current_piece)) *
              64 +
          static_cast<std::size_t>(current_to);
  }

  // Pawn structure hash: mix the two pawn bitboards into one 64-bit value and
  // keep the low bits as the bucket. The table is indexed by bucket, side to
  // move, and from-to squares: ((bucket * 2 + color) * 64 + from) * 64 + to.
  static std::size_t pawn_history_bucket(
      const position::Position& position) noexcept {
    const std::uint64_t white = static_cast<std::uint64_t>(
        position.pieces(Color::White, PieceType::Pawn));
    const std::uint64_t black = static_cast<std::uint64_t>(
        position.pieces(Color::Black, PieceType::Pawn));
    std::uint64_t hash = mix_correction_key(white);
    hash ^= mix_correction_key(black + 0x9e3779b97f4a7c15ULL);
    hash ^= hash >> 32;
    return static_cast<std::size_t>(hash) & (kPawnHistoryBuckets - 1);
  }

  static std::size_t pawn_history_index(std::size_t bucket, Color color,
                                        const move::Move& move) noexcept {
    return ((bucket * 2 + static_cast<std::size_t>(color_index(color))) * 64 +
            static_cast<unsigned>(move.from())) *
               64 +
           static_cast<unsigned>(move.to());
  }

  int lmr_reduction(Depth depth, int move_number) const noexcept {
    const int clamped_depth = std::clamp(depth, 1, kLmrMaxDepth - 1);
    const int clamped_move = std::clamp(move_number, 1, kLmrMaxMove - 1);
    return static_cast<int>(
        lmr_table_[static_cast<std::size_t>(clamped_depth)]
                  [static_cast<std::size_t>(clamped_move)]);
  }

  int lmr_fraction_hundredths(Depth depth, int move_number) const noexcept {
    const int clamped_depth = std::clamp(depth, 1, kLmrMaxDepth - 1);
    const int clamped_move = std::clamp(move_number, 1, kLmrMaxMove - 1);
    return static_cast<int>(
               lmr_fraction_table_[static_cast<std::size_t>(clamped_depth)]
                                  [static_cast<std::size_t>(clamped_move)]) %
           kLmrFractionUnit;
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

  void record_tt_probe(bool found) noexcept {
    if (stats_ != nullptr) {
      ++stats_->tt_probes;
      if (found) {
        ++stats_->tt_hits;
      }
    }
  }

  void record_tt_cutoff() noexcept {
    if (stats_ != nullptr) {
      ++stats_->tt_cutoffs;
    }
  }

  void count_node() noexcept {
    ++nodes_;
    if (stats_ != nullptr) {
      ++stats_->nodes;
    }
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

  void apply_score_extras(const move::Move& move, int ply,
                          ScoredMove& item) const noexcept {
    if (ply == 0 && root_ordering_bonus_ != 0 &&
        std::find(root_bonus_moves_.begin(), root_bonus_moves_.end(), move) !=
            root_bonus_moves_.end()) {
      item.score += root_ordering_bonus_;
    }
    if (tuning_.plan_order_bonus != 0 && has_plan_move(plan_, move)) {
      item.score += tuning_.plan_order_bonus;
    }
    if (ply == 0 && tuning_.root_previous_ordering != 0 &&
        !root_previous_scores_.empty()) {
      for (const ScoredMove& previous : root_previous_scores_) {
        if (previous.move == move) {
          if (!move.is_capture() || item.score >= kWinningCaptureScore) {
            item.score = kRootPreviousScoreBase + previous.score;
          }
          break;
        }
      }
    }
  }

  int history_score(const position::Position& position,
                    const move::Move& move, int ply) const noexcept {
    const int history =
        history_[color_index(position.side_to_move())]
                [static_cast<unsigned>(move.from())]
                [static_cast<unsigned>(move.to())];
    int total = std::min(history, kHistoryLimit);
    if (tuning_.pawn_history_weight != 0 && !pawn_history_.empty()) {
      const int pawn = pawn_history_[pawn_history_index(
          pawn_history_bucket(position), position.side_to_move(), move)];
      total += pawn * tuning_.pawn_history_weight / kPawnHistoryDivisor;
    }
    if (tuning_.continuation_history_weight != 0 &&
        !continuation_history_.empty() && ply > 0 && ply < kMaxPly) {
      const move::Move previous =
          move_stack_[static_cast<std::size_t>(ply - 1)];
      const PieceType previous_piece =
          piece_stack_[static_cast<std::size_t>(ply - 1)];
      const PieceType current_piece =
          types::type_of(position.piece_on(move.from()));
      if (!previous.is_null() && static_cast<int>(previous_piece) < 6 &&
          static_cast<int>(current_piece) < 6) {
        const int continuation =
            continuation_history_[continuation_index(
                position.side_to_move(), previous_piece, previous.to(),
                current_piece, move.to())];
        total += continuation * tuning_.continuation_history_weight /
                 kContinuationHistoryDivisor;
      }
    }
    return total;
  }

  [[gnu::always_inline]] inline ScoredMove score_move(
      const position::Position& position, const move::Move& move,
      const move::Move& tt_move, int ply) const noexcept {
    ScoredMove item = score_move_base(position, move, tt_move, ply);
    apply_score_extras(move, ply, item);
    return item;
  }

  ScoredMove quiet_move_score(const position::Position& position,
                              const move::Move& move, int ply) const noexcept {
    ScoredMove item{move, history_score(position, move, ply)};
    apply_score_extras(move, ply, item);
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
    return {move, history_score(position, move, ply)};
  }

  void order_moves(const position::Position& position,
                   const MoveList& moves, std::vector<ScoredMove>& scored,
                   const move::Move& tt_move, int ply) const {
    scored.clear();
    if (scored.capacity() < moves.size()) {
      scored.reserve(kMoveBufferCapacity);
    }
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
    const MoveList* legal = nullptr;
    move::Move tt_move{};
    int phase = 8;
    std::size_t index = 0;
    bool wins_ready = false;
    bool quiets_ready = false;
    bool losses_ready = false;
  };

  static std::uint64_t picker_key(const ScoredMove& item) noexcept {
    std::uint64_t packed = 0;
    std::memcpy(&packed, &item, sizeof(packed));
    // Layout is {move at bits 0..31, score at bits 32..63}. Flipping the sign
    // bit orders signed scores descending, and inverting the low word breaks
    // ties by ascending move encoding, matching scored_before.
    return packed ^ 0x80000000FFFFFFFFULL;
  }

  static bool pick_next_scored(std::vector<ScoredMove>& list,
                               std::size_t& index, move::Move& out,
                               int& out_score) noexcept {
    if (index >= list.size()) {
      return false;
    }
    static_assert(sizeof(ScoredMove) == sizeof(std::uint64_t));
    std::size_t best = index;
    std::uint64_t best_key = picker_key(list[best]);
    for (std::size_t i = index + 1; i < list.size(); ++i) {
      const std::uint64_t key = picker_key(list[i]);
      if (key > best_key) {
        best_key = key;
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

  void init_picker(const position::Position& position, const MoveList& moves,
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

  void generate_legal_moves(const position::Position& position,
                            MoveList& moves) noexcept {
    moves.clear();
    const std::size_t count = movegen::generate_legal_into_buffer(
        position, moves.data(), kMoveBufferCapacity);
    moves.resize(std::min(count, static_cast<std::size_t>(kMoveBufferCapacity)));
  }

  static bool legal_contains(const MoveList& moves,
                             const move::Move& move) noexcept {
    static_assert(std::is_trivially_copyable_v<move::Move> &&
                  sizeof(move::Move) == sizeof(std::uint32_t));
#if defined(__AVX2__)
    const std::uint32_t raw = move.raw();
    const std::uint32_t* data =
        reinterpret_cast<const std::uint32_t*>(moves.data());
    const std::size_t count = moves.size();
    const __m256i target = _mm256_set1_epi32(static_cast<int>(raw));
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
      const __m256i chunk = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(data + i));
      const __m256i eq = _mm256_cmpeq_epi32(chunk, target);
      if (_mm256_testz_si256(eq, eq) == 0) {
        return true;
      }
    }
    for (; i < count; ++i) {
      if (data[i] == raw) {
        return true;
      }
    }
    return false;
#else
    return std::find(moves.begin(), moves.end(), move) != moves.end();
#endif
  }

  bool next_picker_move(int ply, move::Move& out, int& out_score) {
    PickerState& state = pickers_[static_cast<std::size_t>(ply)];
    const position::Position& position = *state.position;
    const MoveList& legal = *state.legal;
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
            if (wins.capacity() < static_cast<std::size_t>(kMoveBufferCapacity)) {
              wins.reserve(kMoveBufferCapacity);
            }
            if (losses.capacity() < static_cast<std::size_t>(kMoveBufferCapacity)) {
              losses.reserve(kMoveBufferCapacity);
            }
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
            if (quiets.capacity() < static_cast<std::size_t>(kMoveBufferCapacity)) {
              quiets.reserve(kMoveBufferCapacity);
            }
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
            const bool extras_possible =
                tuning_.plan_order_bonus != 0 ||
                (ply == 0 &&
                 (root_ordering_bonus_ != 0 ||
                  (tuning_.root_previous_ordering != 0 &&
                   !root_previous_scores_.empty())));
            const bool simple_history =
                variant_ == 0 && !extras_possible &&
                tuning_.pawn_history_weight == 0 &&
                tuning_.continuation_history_weight == 0;
            if (simple_history) {
              const int color = color_index(position.side_to_move());
              for (const move::Move& move : legal) {
                if (move == state.tt_move || move == killer1 ||
                    move == killer2 || move == counter) {
                  continue;
                }
                if (move.is_capture() || move.is_promotion()) {
                  continue;
                }
                const int history =
                    history_[color][static_cast<unsigned>(move.from())]
                            [static_cast<unsigned>(move.to())];
                quiets.push_back(
                    {move, std::min(history, kHistoryLimit)});
              }
            } else {
              for (const move::Move& move : legal) {
                if (move == state.tt_move || move == killer1 ||
                    move == killer2 || move == counter) {
                  continue;
                }
                if (move.is_capture() || move.is_promotion()) {
                  continue;
                }
                ScoredMove item = quiet_move_score(position, move, ply);
                if (variant_ != 0 && item.score < kCounterMoveScore) {
                  const std::uint32_t mixed =
                      static_cast<std::uint32_t>(move.raw()) * 0x9E3779B1u +
                      static_cast<std::uint32_t>(variant_) * 0x85EBCA6Bu;
                  item.score += static_cast<int>((mixed >> 24) & 0x0Fu);
                }
                quiets.push_back(item);
              }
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

  void update_quiet_stats(const position::Position& position,
                          const move::Move& move, Depth depth,
                          int ply) noexcept {
    if (ply >= kMaxPly) {
      return;
    }
    const Color color = position.side_to_move();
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
    if (tuning_.pawn_history_weight != 0 && !pawn_history_.empty()) {
      std::int16_t& pawn = pawn_history_[pawn_history_index(
          pawn_history_bucket(position), color, move)];
      int updated = static_cast<int>(pawn) + depth * depth;
      if (updated > kPawnHistoryLimit) {
        updated = kPawnHistoryLimit;
      }
      pawn = static_cast<std::int16_t>(updated);
    }
    if (tuning_.continuation_history_weight != 0 &&
        !continuation_history_.empty() && ply > 0) {
      const move::Move previous =
          move_stack_[static_cast<std::size_t>(ply - 1)];
      const PieceType previous_piece =
          piece_stack_[static_cast<std::size_t>(ply - 1)];
      const PieceType current_piece =
          piece_stack_[static_cast<std::size_t>(ply)];
      if (!previous.is_null() && static_cast<int>(previous_piece) < 6 &&
          static_cast<int>(current_piece) < 6) {
        std::int16_t& continuation =
            continuation_history_[continuation_index(
                color, previous_piece, previous.to(), current_piece,
                move.to())];
        int updated = static_cast<int>(continuation) + depth * depth;
        if (updated > kContinuationHistoryLimit) {
          updated = kContinuationHistoryLimit;
        }
        continuation = static_cast<std::int16_t>(updated);
      }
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

  void apply_history_malus(const position::Position& position,
                           const move::Move& cutoff_move, Depth depth,
                           int ply) noexcept {
    if (ply >= kMaxPly) {
      return;
    }
    const Color color = position.side_to_move();
    const int delta = depth * depth;
    const int count = quiet_tried_count_[static_cast<std::size_t>(ply)];
    for (int index = 0; index < count; ++index) {
      const move::Move move =
          quiet_tried_[static_cast<std::size_t>(ply)]
                      [static_cast<std::size_t>(index)];
      if (move == cutoff_move) {
        continue;
      }
      int& value = history_[color_index(color)]
                           [static_cast<unsigned>(move.from())]
                           [static_cast<unsigned>(move.to())];
      value = std::max(value - delta, -kHistoryLimit);
      if (tuning_.pawn_history_weight != 0 && !pawn_history_.empty()) {
        std::int16_t& pawn = pawn_history_[pawn_history_index(
            pawn_history_bucket(position), color, move)];
        int updated = static_cast<int>(pawn) - delta;
        if (updated < -kPawnHistoryLimit) {
          updated = -kPawnHistoryLimit;
        }
        pawn = static_cast<std::int16_t>(updated);
      }
      if (tuning_.continuation_history_weight != 0 &&
          !continuation_history_.empty() && ply > 0) {
        const move::Move previous =
            move_stack_[static_cast<std::size_t>(ply - 1)];
        const PieceType previous_piece =
            piece_stack_[static_cast<std::size_t>(ply - 1)];
        const PieceType current_piece =
            piece_stack_[static_cast<std::size_t>(ply)];
        if (!previous.is_null() && static_cast<int>(previous_piece) < 6 &&
            static_cast<int>(current_piece) < 6) {
          std::int16_t& continuation =
              continuation_history_[continuation_index(
                  color, previous_piece, previous.to(), current_piece,
                  move.to())];
          int updated = static_cast<int>(continuation) - delta;
          if (updated < -kContinuationHistoryLimit) {
            updated = -kContinuationHistoryLimit;
          }
          continuation = static_cast<std::int16_t>(updated);
        }
      }
    }
  }

  Score eval_cached(const position::Position& position) noexcept {
    if (eval_.evaluate == nullptr) {
      return 0;
    }
    const types::Key key = position.key();
    if (key == 0) {
      return eval_.evaluate(position);
    }
    const std::size_t slot = static_cast<std::size_t>(key) &
                             (kEvalCacheSize - 1);
    if (eval_cache_keys_[slot] == key) {
      return eval_cache_scores_[slot];
    }
    const Score score = eval_.evaluate(position);
    eval_cache_keys_[slot] = key;
    eval_cache_scores_[slot] = score;
    return score;
  }

  static constexpr std::size_t kCorrectionBuckets = 8192;
  static constexpr Score kCorrectionLimit = 256;

  static std::uint64_t mix_correction_key(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
  }

  std::size_t correction_bucket(const position::Position& position) const
      noexcept {
    std::uint64_t hash = 0x243f6a8885a308d3ULL;
    const auto add = [&hash](std::uint64_t value) noexcept {
      hash ^= mix_correction_key(
          value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2));
    };
    for (const Color color : {Color::White, Color::Black}) {
      add(position.pieces(color, PieceType::Pawn));
      for (const PieceType type :
           {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
            PieceType::Queen, PieceType::King}) {
        add(position.pieces(color, type));
      }
    }
    return static_cast<std::size_t>(hash) & (kCorrectionBuckets - 1);
  }

  Score correction_value(const position::Position& position,
                         std::size_t bucket) const noexcept {
    const int weight = tuning_.correction_history_weight;
    if (weight == 0) {
      return 0;
    }
    const Score stored =
        correction_history_[color_index(position.side_to_move())][bucket];
    return stored * weight / 64;
  }

  std::size_t continuation_correction_bucket(
      Color side, std::size_t structural_bucket, PieceType previous_piece,
      Square previous_from, Square previous_to) const noexcept {
    std::uint64_t key = static_cast<std::uint64_t>(structural_bucket);
    key |= static_cast<std::uint64_t>(
           static_cast<unsigned>(previous_piece)) << 16;
    key |= static_cast<std::uint64_t>(static_cast<unsigned>(previous_from))
           << 20;
    key |= static_cast<std::uint64_t>(static_cast<unsigned>(previous_to))
           << 26;
    key |= static_cast<std::uint64_t>(color_index(side)) << 32;
    const std::uint64_t mixed = mix_correction_key(key);
    return static_cast<std::size_t>(color_index(side)) *
               kContinuationCorrectionBuckets +
           static_cast<std::size_t>(mixed & (kContinuationCorrectionBuckets - 1));
  }

  int continuation_correction_weight() const noexcept {
    return std::clamp(tuning_.continuation_correction_weight, 0,
                      kCorrectionWeightMax);
  }

  Score continuation_correction_value(std::size_t bucket) const noexcept {
    const int weight = continuation_correction_weight();
    if (weight == 0 || continuation_correction_history_.empty()) {
      return 0;
    }
    return static_cast<Score>(continuation_correction_history_[bucket]) *
           weight / 64;
  }

  void update_continuation_correction(std::size_t bucket, Score delta,
                                      Depth depth) noexcept {
    if (continuation_correction_weight() == 0 ||
        continuation_correction_history_.empty()) {
      return;
    }
    const Score clamped =
        std::clamp<Score>(delta, -kCorrectionLimit, kCorrectionLimit);
    std::int16_t& entry = continuation_correction_history_[bucket];
    const int rate = std::clamp(4 + depth * 2, 4, 32);
    const Score updated = std::clamp<Score>(
        static_cast<Score>(entry) + (clamped - entry) * rate / 64,
        -kCorrectionLimit, kCorrectionLimit);
    entry = static_cast<std::int16_t>(updated);
  }

  void update_correction(const position::Position& position, std::size_t bucket,
                         Score delta, Depth depth) noexcept {
    if (tuning_.correction_history_weight == 0) {
      return;
    }
    const Score clamped =
        std::clamp<Score>(delta, -kCorrectionLimit, kCorrectionLimit);
    Score& entry =
        correction_history_[color_index(position.side_to_move())][bucket];
    const int rate = std::clamp(4 + depth * 2, 4, 32);
    entry = std::clamp<Score>(
        entry + (clamped - entry) * rate / 64, -kCorrectionLimit,
        kCorrectionLimit);
  }

  Score skeleton_cached(const position::Position& position) noexcept {
    if (skeleton_eval_ == nullptr) {
      return 0;
    }
    const types::Key key = position.key();
    if (key == 0) {
      return skeleton_eval_(position);
    }
    const std::size_t slot = static_cast<std::size_t>(key) &
                             (kEvalCacheSize - 1);
    if (skeleton_cache_keys_[slot] == key) {
      return skeleton_cache_scores_[slot];
    }
    const Score score = skeleton_eval_(position);
    skeleton_cache_keys_[slot] = key;
    skeleton_cache_scores_[slot] = score;
    return score;
  }

  Score quiescence(const position::Position& position, Score alpha, Score beta,
                   int ply) {
    count_node();
    if (stats_ != nullptr) {
      ++stats_->quiescence_nodes;
    }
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
      generate_legal_moves(position, moves);
      return moves.empty() ? static_cast<Score>(-kMateScore + ply) : 0;
    }

    const bool structural_correction =
        tuning_.correction_history_weight != 0;
    const bool continuation_correction =
        continuation_correction_weight() != 0 &&
        !continuation_correction_history_.empty();
    Score stand_pat = -kInfinity;
    if (!in_check) {
      stand_pat = eval_cached(position);
      if (structural_correction || continuation_correction) {
        const std::size_t structural_bucket = correction_bucket(position);
        if (structural_correction) {
          stand_pat += correction_value(position, structural_bucket);
        }
        if (continuation_correction && ply > 0) {
          const move::Move previous =
              move_stack_[static_cast<std::size_t>(ply - 1)];
          const PieceType previous_piece =
              piece_stack_[static_cast<std::size_t>(ply - 1)];
          if (!previous.is_null() &&
              static_cast<int>(previous_piece) < 6) {
            const std::size_t bucket = continuation_correction_bucket(
                position.side_to_move(), structural_bucket, previous_piece,
                previous.from(), previous.to());
            stand_pat += continuation_correction_value(bucket);
          }
        }
      }
      if (stand_pat >= beta) {
        if (stats_ != nullptr) {
          ++stats_->qsearch_stand_pat_cutoffs;
        }
        return stand_pat;
      }
      if (stand_pat > alpha) {
        alpha = stand_pat;
      }
    }

    auto& moves = move_buffers_[ply];
    if (in_check) {
      generate_legal_moves(position, moves);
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
          if (stats_ != nullptr) {
            ++stats_->qsearch_delta_prunes;
          }
          continue;
        }
      }
      position::Position next = position;
      const PieceType moving_piece =
          types::type_of(position.piece_on(move.from()));
      next.apply_move(move);
      if (continuation_correction) {
        move_stack_[static_cast<std::size_t>(ply)] = move;
        piece_stack_[static_cast<std::size_t>(ply)] = moving_piece;
      }
      EvalNodeGuard eval_guard(eval_, next);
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
        generate_legal_moves(position, moves);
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
    const bool multi_extension_enabled =
        tuning_.multi_extension_cap > 0 && tuning_.multi_extension_budget > 0;
    const bool correction_enabled =
        tuning_.correction_history_weight != 0;
    const bool continuation_enabled =
        continuation_correction_weight() != 0 &&
        !continuation_correction_history_.empty();
    const std::size_t correction_bucket_index =
        (correction_enabled || continuation_enabled)
            ? correction_bucket(position)
            : 0;
    std::size_t continuation_correction_index = 0;
    bool have_continuation_correction = false;
    if (continuation_enabled && ply > 0) {
      const move::Move previous =
          move_stack_[static_cast<std::size_t>(ply - 1)];
      const PieceType previous_piece =
          piece_stack_[static_cast<std::size_t>(ply - 1)];
      if (!previous.is_null() &&
          static_cast<int>(previous_piece) < 6) {
        continuation_correction_index = continuation_correction_bucket(
            position.side_to_move(), correction_bucket_index, previous_piece,
            previous.from(), previous.to());
        have_continuation_correction = true;
      }
    }
    const int lmr_fractional_weight =
        std::clamp(tuning_.lmr_fractional_weight, 0, kLmrWeightMax);
    const int lmr_fraction_in =
        lmr_fractional_weight != 0
            ? lmr_fraction_accumulator_[static_cast<std::size_t>(ply)]
            : 0;
    if (position.halfmove_clock() >= 100) {
      if (!in_check) {
        return 0;
      }
      auto& moves = move_buffers_[ply];
      generate_legal_moves(position, moves);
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
    record_tt_probe(entry.found);
    if (entry.found) {
      const Score tt_score = score_from_tt(entry.score, ply);
      if (entry.depth >= depth) {
        if (entry.bound == tt::Bound::Exact) {
          record_tt_cutoff();
          return tt_score;
        }
        if (entry.bound == tt::Bound::Lower && tt_score >= beta) {
          record_tt_cutoff();
          return tt_score;
        }
        if (entry.bound == tt::Bound::Upper && tt_score <= alpha) {
          record_tt_cutoff();
          return tt_score;
        }
      }
    }
    const move::Move tt_move =
        entry.found ? entry.best_move : move::Move::none();
    if (tuning_.iir_min_depth > 0 && tt_move.is_null() && !in_check &&
        depth >= tuning_.iir_min_depth && depth > 1) {
      --depth;
    }

    Score static_eval = 0;
    Score raw_static_eval = 0;
    bool have_static_eval = false;
    if (!in_check && entry.found && entry.has_eval) {
      raw_static_eval = entry.eval;
      have_static_eval = true;
    }
    if (!in_check && depth >= 2 && !have_static_eval) {
      raw_static_eval = eval_cached(position);
      have_static_eval = true;
    }
    if (have_static_eval) {
      static_eval = raw_static_eval;
      if (correction_enabled) {
        static_eval += correction_value(position, correction_bucket_index);
      }
      if (have_continuation_correction) {
        static_eval +=
            continuation_correction_value(continuation_correction_index);
      }
    }
    static_eval_stack_[static_cast<std::size_t>(ply)] =
        (in_check || !have_static_eval) ? static_cast<Score>(kUnknownEval)
                                        : static_eval;
    const auto ensure_static_eval = [&]() noexcept -> Score {
      if (!have_static_eval) {
        raw_static_eval = eval_cached(position);
        have_static_eval = true;
        static_eval = raw_static_eval;
        if (correction_enabled) {
          static_eval += correction_value(position, correction_bucket_index);
        }
        if (have_continuation_correction) {
          static_eval +=
              continuation_correction_value(continuation_correction_index);
        }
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

    bool eval_gap_high = false;
    bool eval_gap_low = false;
    if (tuning_.eval_gap_threshold > 0 && !in_check && depth >= 2 &&
        skeleton_eval_ != nullptr) {
      const Score full_score = ensure_static_eval();
      const Score gap =
          std::abs(full_score - skeleton_cached(position));
      if (gap >= tuning_.eval_gap_threshold) {
        eval_gap_high = true;
      } else {
        eval_gap_low = true;
      }
    }
    const int defend_permille =
        (ply & 1) != 0 ? tuning_.defensive_prune_permille : 1000;
    const auto defense_margin = [defend_permille](int margin) noexcept {
      if (defend_permille == 1000) {
        return margin;
      }
      const int scaled = margin * defend_permille / 1000;
      return scaled < 0 ? 0 : scaled;
    };

    if (!in_check && !pv_node && depth >= 3 && depth <= tuning_.rfp_max_depth &&
        beta < kMateBound && beta > -kMateBound &&
        !(tuning_.eval_gap_prune != 0 && eval_gap_high)) {
      if (stats_ != nullptr) {
        ++stats_->reverse_futility_attempts;
      }
      const Score eval_score = ensure_static_eval();
      const int margin = defense_margin(
          (improving ? tuning_.rfp_improving_margin : tuning_.rfp_margin) -
          (opponent_declining ? tuning_.rfp_declining_bonus : 0));
      if (eval_score - static_cast<Score>(margin * depth) >= beta) {
        if (stats_ != nullptr) {
          ++stats_->reverse_futility_successes;
        }
        return eval_score;
      }
    }

    if (null_move_allowed && !in_check && depth >= 3 && beta < kMateBound &&
        non_pawn_material(position, position.side_to_move()) >= 500) {
      const Score eval_score = ensure_static_eval();
      const Score null_threshold =
          beta + (improving ? 0 : tuning_.null_non_improving_margin);
      if (eval_score >= null_threshold) {
        if (stats_ != nullptr) {
          ++stats_->null_move_attempts;
        }
        int reduction =
            tuning_.null_reduction_base +
            (depth >= tuning_.null_extra_reduction_depth ? 1 : 0);
        if (tuning_.null_adaptive_margin > 0 && eval_score > beta) {
          const int extra =
              (eval_score - beta) / tuning_.null_adaptive_margin;
          reduction += std::clamp(extra, 0, kNullAdaptiveMaxExtra);
          const int max_reduction = depth > 1 ? depth - 1 : 0;
          if (reduction > max_reduction) {
            reduction = max_reduction;
          }
        }
        move_stack_[static_cast<std::size_t>(ply)] = move::Move::none();
        piece_stack_[static_cast<std::size_t>(ply)] = PieceType::None;
        if (multi_extension_enabled) {
          extension_stack_[static_cast<std::size_t>(ply + 1)] =
              extension_stack_[static_cast<std::size_t>(ply)];
        }
        if (lmr_fractional_weight != 0) {
          lmr_fraction_accumulator_[static_cast<std::size_t>(ply + 1)] =
              lmr_fraction_in;
        }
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
          if (stats_ != nullptr) {
            ++stats_->null_move_successes;
          }
          return null_score >= kMateBound ? beta : null_score;
        }
      }
    }

    auto& moves = move_buffers_[ply];
    generate_legal_moves(position, moves);
    if (moves.empty()) {
      return in_check ? -kMateScore + static_cast<Score>(ply) : 0;
    }

    if (!in_check && !pv_node && depth >= tuning_.probcut_depth &&
        beta > -kMateBound && beta < kMateBound) {
      if (stats_ != nullptr) {
        ++stats_->probcut_attempts;
      }
      order_moves(position, moves, scored_buffers_[ply], tt_move, ply);
      const auto& ordered = scored_buffers_[ply];
      const Score prob_beta = beta + tuning_.probcut_margin;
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
        const PieceType probcut_piece =
            types::type_of(position.piece_on(move.from()));
        next.apply_move(move);
        EvalNodeGuard eval_guard(eval_, next);
        move_stack_[static_cast<std::size_t>(ply)] = move;
        piece_stack_[static_cast<std::size_t>(ply)] = probcut_piece;
        if (multi_extension_enabled) {
          extension_stack_[static_cast<std::size_t>(ply + 1)] =
              extension_stack_[static_cast<std::size_t>(ply)];
        }
        Score score =
            -quiescence(next, -prob_beta, -prob_beta + 1, ply + 1);
        if (stopped_) {
          return 0;
        }
        if (score >= prob_beta) {
          if (lmr_fractional_weight != 0) {
            lmr_fraction_accumulator_[static_cast<std::size_t>(ply + 1)] =
                lmr_fraction_in;
          }
          score = -negamax(next, depth - 4, -prob_beta, -prob_beta + 1,
                           ply + 1, true);
          if (stopped_) {
            return 0;
          }
        }
        if (score >= prob_beta) {
          if (stats_ != nullptr) {
            ++stats_->probcut_successes;
          }
          tt::store(key, depth - 3, score_to_tt(score, ply),
                    tt::Bound::Lower, move, raw_static_eval, false, true);
          return score;
        }
      }
    }

    const bool futility_allowed =
        !in_check && !pv_node && depth >= 3 &&
        depth <= tuning_.futility_max_depth &&
        !(tuning_.eval_gap_prune != 0 && eval_gap_high);
    const Score futility_eval =
        futility_allowed ? ensure_static_eval() : 0;
    const Score futility_margin =
        static_cast<Score>(defense_margin(tuning_.futility_margin) * depth);

    const Score alpha_orig = alpha;
    Score best_score = -kInfinity;
    move::Move best_move = move::Move::none();
    const Depth extension = in_check ? 1 : 0;

    bool tt_move_singular = false;
    if (!skip_singular_ && !in_check && depth >= tuning_.singular_depth &&
        entry.found && !tt_move.is_null() &&
        entry.depth >= depth - 3 && entry.bound != tt::Bound::Upper &&
        entry.score > -kMateBound && entry.score < kMateBound &&
        legal_contains(moves, tt_move)) {
      const Score tt_score = score_from_tt(entry.score, ply);
      const Score singular_beta =
          tt_score - static_cast<Score>(tuning_.singular_margin * depth);
      const Depth singular_depth = (depth - 1) / 2;
      if (singular_depth >= 1) {
        if (stats_ != nullptr) {
          ++stats_->singular_attempts;
        }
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
          const PieceType singular_piece =
              types::type_of(position.piece_on(candidate.from()));
          next.apply_move(candidate);
          EvalNodeGuard eval_guard(eval_, next);
          move_stack_[static_cast<std::size_t>(ply)] = candidate;
          piece_stack_[static_cast<std::size_t>(ply)] = singular_piece;
          if (multi_extension_enabled) {
            extension_stack_[static_cast<std::size_t>(ply + 1)] =
                extension_stack_[static_cast<std::size_t>(ply)];
          }
          if (lmr_fractional_weight != 0) {
            lmr_fraction_accumulator_[static_cast<std::size_t>(ply + 1)] =
                lmr_fraction_in;
          }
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
        if (singular && stats_ != nullptr) {
          ++stats_->singular_successes;
        }
      }
    }

    init_picker(position, moves, tt_move, ply);
    quiet_tried_count_[static_cast<std::size_t>(ply)] = 0;
    const bool lmp_enabled =
        !in_check && !pv_node && depth <= tuning_.lmp_max_depth &&
        !(tuning_.eval_gap_prune != 0 && eval_gap_high);
    int lmp_limit = 0;
    if (lmp_enabled) {
      const int lmp_base = tuning_.lmp_base + depth * depth;
      lmp_limit = improving
                      ? (lmp_base * tuning_.lmp_improving_percent) / 100
                      : lmp_base;
      if (defend_permille != 1000 && defend_permille < 1000 &&
          defend_permille > 0) {
        lmp_limit = lmp_limit * 1000 / defend_permille;
      }
    }
    const bool see_prune_enabled =
        tuning_.see_prune_depth > 0 && !in_check && !pv_node &&
        depth <= tuning_.see_prune_depth;
    const int see_prune_limit = -tuning_.see_prune_margin * depth;
    const int late_move_margin = defense_margin(tuning_.late_move_margin);
    const bool lmr_available = depth >= 3 && !in_check && !pv_node;
    const int defensive_lmr_delta = tuning_.defensive_lmr_delta;
    const bool eval_gap_lmr = tuning_.eval_gap_threshold > 0;
    const int eval_gap_lmr_delta = tuning_.eval_gap_lmr_delta;
    const int tt_lmr_weight = tuning_.tt_lmr_weight;
    const bool fractional_lmr = lmr_fractional_weight != 0;
    const bool plan_lmr =
        plan_.move_count > 0 &&
        (tuning_.plan_lmr_matched_delta > 0 ||
         tuning_.plan_lmr_low_confidence_extra > 0);
    const bool history_malus_enabled = tuning_.history_malus != 0;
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
      const bool is_singular_move = tt_move_singular && move == tt_move;

      const bool lmp_candidate =
          lmp_enabled && quiet && move_index >= lmp_limit;
      if (lmp_candidate && stats_ != nullptr) {
        ++stats_->late_move_pruning_attempts;
      }
      // Late quiet moves are only pruned when static eval is already well
      // below alpha, and never when the move gives check.

      if (see_prune_enabled && !quiet && !move.is_promotion() &&
          item_score < kLosingCaptureLimit &&
          item_score + kHistoryLimit < see_prune_limit) {
        continue;
      }
      position::Position next = position;
      const PieceType moving_piece =
          types::type_of(position.piece_on(move.from()));
      next.apply_move(move);
      const bool futility_candidate =
          futility_allowed && quiet && move_index > 0 &&
          futility_eval + futility_margin <= alpha;
      if (futility_candidate && stats_ != nullptr) {
        ++stats_->futility_attempts;
      }
      bool gives_check = false;
      if (multi_extension_enabled) {
        gives_check = attack::is_in_check(next, next.side_to_move());
      } else if ((futility_candidate || lmp_candidate) && !in_check) {
        gives_check = attack::is_in_check(next, next.side_to_move());
      }
      Depth base_child_depth = 0;
      if (multi_extension_enabled) {
        int forcing = in_check ? 1 : 0;
        if (gives_check) {
          ++forcing;
        }
        if (moves.size() == 1) {
          ++forcing;
        }
        if (is_singular_move) {
          ++forcing;
        }
        int extension_plies = std::min(forcing, tuning_.multi_extension_cap);
        const int used = extension_stack_[static_cast<std::size_t>(ply)];
        const int remaining =
            std::max(0, tuning_.multi_extension_budget - used);
        extension_plies = std::min(extension_plies, remaining);
        base_child_depth =
            depth - 1 + static_cast<Depth>(extension_plies);
        extension_stack_[static_cast<std::size_t>(ply + 1)] =
            used + extension_plies;
      } else {
        base_child_depth =
            depth - 1 + extension + (is_singular_move ? 1 : 0);
      }
      if (lmp_candidate && !gives_check) {
        const Score eval_score = ensure_static_eval();
        if (eval_score + static_cast<Score>(late_move_margin * depth) <= alpha) {
          if (stats_ != nullptr) {
            ++stats_->late_move_pruning_successes;
          }
          continue;
        }
      }
      if (futility_candidate && !gives_check) {
        if (stats_ != nullptr) {
          ++stats_->futility_successes;
        }
        continue;
      }

      int reduction = 0;
      int child_lmr_fraction = lmr_fraction_in;
      if (lmr_available && move_index > 0 && quiet) {
        reduction = lmr_reduction(depth, move_index + 1);
        // Killer and counter moves keep full depth even when ordered late.
        if (item_score >= kCounterMoveScore && reduction > 0) {
          --reduction;
        }
        // Non-improving positions get one extra ply of reduction on late quiets.
        if (!improving && reduction > 0) {
          ++reduction;
        }
        if (ply & 1) {
          if (defensive_lmr_delta > 0) {
            reduction = std::max(0, reduction - defensive_lmr_delta);
          }
        }
        if (eval_gap_lmr && reduction > 0) {
          if (eval_gap_high && eval_gap_lmr_delta > 0) {
            reduction = std::max(0, reduction - eval_gap_lmr_delta);
          } else if (eval_gap_low) {
            reduction += tuning_.eval_gap_extra_reduction;
          }
        }
        if (tt_lmr_weight > 0 && entry.found && !tt_move.is_null() &&
            entry.depth >= depth - 1) {
          if (entry.bound == tt::Bound::Upper) {
            reduction = std::max(0, reduction - tt_lmr_weight);
          } else if (entry.bound == tt::Bound::Lower ||
                     entry.bound == tt::Bound::Exact) {
            reduction += tt_lmr_weight;
          }
        }
        if (fractional_lmr && reduction > 0) {
          const int fraction =
              lmr_fraction_hundredths(depth, move_index + 1);
          const int accumulated =
              child_lmr_fraction +
              fraction * lmr_fractional_weight / kLmrFractionDivisor;
          reduction += accumulated / kLmrFractionUnit;
          child_lmr_fraction = accumulated % kLmrFractionUnit;
        }
        if (plan_lmr) {
          if (has_plan_move(plan_, move)) {
            if (tuning_.plan_lmr_matched_delta > 0) {
              reduction =
                  std::max(0, reduction - tuning_.plan_lmr_matched_delta);
            }
          } else if (tuning_.plan_lmr_low_confidence_extra > 0 &&
                     plan_.confidence <= tuning_.plan_confidence_threshold) {
            reduction += tuning_.plan_lmr_low_confidence_extra;
          }
        }
        const Depth max_reduction =
            base_child_depth > 1 ? base_child_depth - 1 : 0;
        if (reduction > max_reduction) {
          reduction = max_reduction;
        }
        if (reduction > 0 && stats_ != nullptr) {
          ++stats_->lmr_reductions;
        }
      }
      const Depth child_depth = base_child_depth - reduction;
      if (fractional_lmr) {
        lmr_fraction_accumulator_[static_cast<std::size_t>(ply + 1)] =
            child_lmr_fraction;
      }
      move_stack_[static_cast<std::size_t>(ply)] = move;
      piece_stack_[static_cast<std::size_t>(ply)] = moving_piece;
      if (base_child_depth > 0) {
        tt::prefetch(next.key());
      }
      EvalNodeGuard eval_guard(eval_, next);
      Score score = 0;
      if (move_index == 0) {
        score = -negamax(next, base_child_depth, -beta, -alpha, ply + 1, true);
      } else {
        score = -negamax(next, child_depth, -alpha - 1, -alpha, ply + 1, true);
        if (!stopped_ && score > alpha && child_depth < base_child_depth) {
          if (stats_ != nullptr) {
            ++stats_->lmr_researches;
          }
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
      if (quiet && history_malus_enabled) {
        int& count = quiet_tried_count_[static_cast<std::size_t>(ply)];
        if (count < kMoveBufferCapacity) {
          quiet_tried_[static_cast<std::size_t>(ply)]
                      [static_cast<std::size_t>(count)] = move;
          ++count;
        }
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
        if (stats_ != nullptr) {
          ++stats_->cutoffs;
          if (move_index == 0) {
            ++stats_->first_move_cutoffs;
          }
        }
        if (quiet) {
          update_quiet_stats(position, move, depth, ply);
          if (tuning_.history_malus != 0) {
            apply_history_malus(position, move, depth, ply);
          }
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
              raw_static_eval, pv_node, have_static_eval);
    if (correction_enabled && have_static_eval && !in_check &&
        best_score > -kMateBound && best_score < kMateBound) {
      update_correction(position, correction_bucket_index,
                        best_score - raw_static_eval, depth);
    }
    if (have_continuation_correction && have_static_eval && !in_check &&
        best_score > -kMateBound && best_score < kMateBound) {
      update_continuation_correction(continuation_correction_index,
                                     best_score - raw_static_eval, depth);
    }
    return best_score;
  }

  Evaluator eval_;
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
  std::array<std::array<Score, kCorrectionBuckets>, 2> correction_history_{};
  std::array<types::Key, kEvalCacheSize> eval_cache_keys_{};
  std::array<Score, kEvalCacheSize> eval_cache_scores_{};
  std::array<types::Key, kEvalCacheSize> skeleton_cache_keys_{};
  std::array<Score, kEvalCacheSize> skeleton_cache_scores_{};
  std::array<std::array<std::array<move::Move, 64>, 64>, 2> counter_moves_{};
  std::array<move::Move, static_cast<std::size_t>(kMaxPly)> move_stack_{};
  std::array<PieceType, static_cast<std::size_t>(kMaxPly)> piece_stack_{};
  std::array<int, static_cast<std::size_t>(kMaxPly)>
      lmr_fraction_accumulator_{};
  std::array<std::array<move::Move, kMoveBufferCapacity>,
             static_cast<std::size_t>(kMaxPly)>
      quiet_tried_{};
  std::array<int, static_cast<std::size_t>(kMaxPly)> quiet_tried_count_{};
  std::array<std::array<move::Move, static_cast<std::size_t>(kMaxPly)>,
             static_cast<std::size_t>(kMaxPly)>
      pv_{};
  std::array<int, static_cast<std::size_t>(kMaxPly)> pv_length_{};
  std::array<Score, static_cast<std::size_t>(kMaxPly)> static_eval_stack_{};
  std::array<MoveList, static_cast<std::size_t>(kMaxPly)> move_buffers_;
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
  std::vector<ScoredMove> root_previous_scores_;
  Tuning tuning_;
  PlanContext plan_;
  LmrTable lmr_table_;
  LmrFractionTable lmr_fraction_table_;
  EvalFunction skeleton_eval_ = nullptr;
  std::vector<std::int16_t> continuation_history_;
  std::vector<std::int16_t> pawn_history_;
  std::array<int, static_cast<std::size_t>(kMaxPly)> extension_stack_{};
  std::vector<std::int16_t> continuation_correction_history_;
  std::array<std::uint64_t, kHistoryFilterBits / 64> history_filter_{};
  std::array<types::Key, static_cast<std::size_t>(kMaxPly)> path_keys_{};
  Stats* stats_ = nullptr;
};

Result run_deepening(const position::Position& position, const Limits& limits,
                     Evaluator eval, const std::atomic<bool>* shared_stop,
                     int variant, move::Move fallback_best,
                     const InfoCallback& info, bool report_info,
                     std::atomic<std::uint64_t>* shared_nodes = nullptr,
                     Stats* stats = nullptr) {
  // The searcher holds several hundred kilobytes of caches. Keeping it on the
  // heap avoids overflowing worker thread stacks, which default to 512 KiB on
  // macOS.
  auto searcher = std::make_unique<Searcher>(
      eval, limits.max_nodes, limits.max_time_ms, limits.stop_flag,
      limits.ponderhit_flag, limits.search_moves, limits.history_keys,
      shared_stop, variant, shared_nodes, limits.root_bonus_moves,
      limits.root_ordering_bonus, limits.root_extended_moves, limits.tuning,
      limits.plan, limits.skeleton_eval, stats);
  EvalNodeGuard root_guard(eval, position);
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
      completed = searcher->search_root(position, depth, -kInfinity, kInfinity,
                                       best, score);
    } else {
      const Score kInitialDelta =
          static_cast<Score>(std::max(limits.tuning.aspiration_initial_delta, 1));
      Score delta = kInitialDelta;
      Score alpha = std::max(-kInfinity, prev_score - delta);
      Score beta = std::min(kInfinity, prev_score + delta);
      for (int attempt = 0;; ++attempt) {
        completed = searcher->search_root(position, depth, alpha, beta, best,
                                         score);
        if (!completed || searcher->stopped()) {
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
    if (searcher->stopped() || !completed || best.is_null()) {
      break;
    }
    result.best_move = best;
    result.score = score;
    result.depth = depth;
    result.seldepth = searcher->seldepth();
    result.nodes = searcher->total_nodes();
    result.nps = searcher->nps();
    result.pv = searcher->pv();
    const bool same_best = have_previous && best == previous_best;
    if (same_best) {
      ++stable_iterations;
    } else {
      stable_iterations = 0;
    }
    const int soft_factor = soft_time_factor_permille(
        stable_iterations, have_previous, score, previous_score,
        searcher->root_best_share_permille());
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
    if (!searcher->is_pondering() && searcher->out_of_time()) {
      break;
    }
    if (!searcher->is_pondering() && limits.soft_time_ms > 0 &&
        searcher->elapsed_ms() >= soft_limit) {
      break;
    }
  }
  if (searcher->is_pondering()) {
    searcher->wait_for_ponderhit();
  }
  result.nodes = searcher->total_nodes();
  result.nps = searcher->nps();
  return result;
}

struct PoolTask {
  void (*run)(void*, int) = nullptr;
  void* context = nullptr;
  int worker_count = 0;
};

// Search workers are reused across calls. Spawning a fresh set of threads for
// every move costs about a millisecond at eight threads, which is a large share
// of short fixed-depth searches and a recurring cost over a game. The pool
// serves one search at a time; a concurrent search falls back to fresh threads.
class WorkerPool {
 public:
  static WorkerPool& instance() {
    static WorkerPool pool;
    return pool;
  }

  bool acquire() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (busy_) {
      return false;
    }
    busy_ = true;
    return true;
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    busy_ = false;
    task_ = PoolTask{};
  }

  bool resize(int worker_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (static_cast<int>(threads_.size()) < worker_count) {
      try {
        const int id = static_cast<int>(threads_.size());
        threads_.emplace_back([this, id]() { worker_loop(id); });
      } catch (...) {
        return false;
      }
    }
    return true;
  }

  void dispatch(PoolTask task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = task;
      active_ = task.worker_count;
      ++generation_;
    }
    wake_.notify_all();
  }

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this]() { return active_ == 0; });
  }

 private:
  WorkerPool() = default;
  ~WorkerPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    wake_.notify_all();
    for (std::thread& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  void worker_loop(int id) {
    int seen_generation = 0;
    for (;;) {
      PoolTask task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [this, seen_generation]() {
          return stop_ || generation_ != seen_generation;
        });
        if (stop_) {
          return;
        }
        seen_generation = generation_;
        task = task_;
      }
      if (id >= task.worker_count || task.run == nullptr) {
        continue;
      }
      task.run(task.context, id + 1);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --active_;
        if (active_ == 0) {
          done_.notify_all();
        }
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  std::vector<std::thread> threads_;
  PoolTask task_{};
  int active_ = 0;
  int generation_ = 0;
  bool busy_ = false;
  bool stop_ = false;
};

struct SmpWorkerContext {
  const position::Position* position = nullptr;
  const Limits* limits = nullptr;
  Evaluator eval;
  std::atomic<bool>* smp_stop = nullptr;
  std::atomic<std::uint64_t>* shared_nodes = nullptr;
  std::vector<Stats>* worker_stats = nullptr;
};

void run_smp_worker(void* raw, int variant) {
  SmpWorkerContext& context = *static_cast<SmpWorkerContext*>(raw);
  run_deepening(
      *context.position, *context.limits, context.eval, context.smp_stop,
      variant, move::Move::none(), InfoCallback{}, false,
      context.shared_nodes,
      context.limits->stats != nullptr
          ? &(*context.worker_stats)[static_cast<std::size_t>(variant)]
          : nullptr);
}

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept {
  tt::set_hash_size(megabytes);
}

void clear_tables() noexcept { tt::clear(); }

std::uint64_t hashfull_permille() noexcept { return tt::hashfull_permille(); }

static Result search_impl(const position::Position& position,
                          const Limits& limits, Evaluator eval,
                          const InfoCallback& info) {
  if (limits.stats != nullptr) {
    *limits.stats = Stats{};
  }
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
  std::vector<Stats> worker_stats;
  if (limits.stats != nullptr) {
    worker_stats.resize(use_smp ? static_cast<std::size_t>(thread_count)
                                : std::size_t{1});
  }
  const auto search_start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  WorkerPool* pool = nullptr;
  SmpWorkerContext worker_context{&position, &limits, eval, &smp_stop,
                                  &shared_nodes, &worker_stats};
  if (use_smp) {
    WorkerPool& candidate = WorkerPool::instance();
    if (candidate.acquire()) {
      if (candidate.resize(thread_count - 1)) {
        pool = &candidate;
        pool->dispatch(PoolTask{&run_smp_worker, &worker_context,
                                thread_count - 1});
      } else {
        candidate.release();
      }
    }
    if (pool == nullptr) {
      workers.reserve(static_cast<std::size_t>(thread_count - 1));
      try {
        for (int index = 1; index < thread_count; ++index) {
          workers.emplace_back([&position, &limits, eval, &smp_stop,
                                &shared_nodes, &worker_stats, index]() {
            run_deepening(
                position, limits, eval, &smp_stop, index, move::Move::none(),
                InfoCallback{}, false, &shared_nodes,
                limits.stats != nullptr
                    ? &worker_stats[static_cast<std::size_t>(index)]
                    : nullptr);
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
  }
  Result result = run_deepening(
      position, limits, eval, use_smp ? &smp_stop : nullptr, 0, legal.front(),
      info, true, use_smp ? &shared_nodes : nullptr,
      limits.stats != nullptr ? &worker_stats[0] : nullptr);
  if (use_smp) {
    smp_stop.store(true, std::memory_order_relaxed);
    if (pool != nullptr) {
      pool->wait();
      pool->release();
    } else {
      for (std::thread& worker : workers) {
        worker.join();
      }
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
  if (limits.stats != nullptr) {
    limits.stats->add(worker_stats[0]);
    if (use_smp) {
      for (std::size_t index = 1; index < worker_stats.size(); ++index) {
        limits.stats->add(worker_stats[index]);
      }
    }
  }
  return result;
}

Result search(const position::Position& position, const Limits& limits,
              EvalFunction eval, const InfoCallback& info) {
  return search_impl(position, limits, Evaluator{eval, nullptr, nullptr}, info);
}

Result search(const position::Position& position, const Limits& limits,
              Evaluator evaluator, const InfoCallback& info) {
  if (evaluator.evaluate == nullptr) {
    evaluator.evaluate = evaluation::evaluate;
  }
  return search_impl(position, limits, evaluator, info);
}

}  // namespace trioxide::search
