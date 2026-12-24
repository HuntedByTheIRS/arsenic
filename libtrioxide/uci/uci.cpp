#include "trioxide/uci.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "trioxide/book.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/perft.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/tablebase.hpp"
#include "trioxide/time.hpp"
#include "trioxide/types.hpp"
#include "trioxide/util.hpp"

namespace trioxide::uci {

using types::PieceType;
using types::Square;
using types::file_of;
using types::make_square;
using types::rank_of;

namespace {

char promotion_char(PieceType type) noexcept {
  switch (type) {
    case PieceType::Queen:
      return 'q';
    case PieceType::Rook:
      return 'r';
    case PieceType::Bishop:
      return 'b';
    case PieceType::Knight:
      return 'n';
    default:
      return '\0';
  }
}

PieceType promotion_type(char c) noexcept {
  switch (c) {
    case 'q':
      return PieceType::Queen;
    case 'r':
      return PieceType::Rook;
    case 'b':
      return PieceType::Bishop;
    case 'n':
      return PieceType::Knight;
    default:
      return PieceType::None;
  }
}

std::optional<Square> parse_square(char file, char rank) noexcept {
  if (file < 'a' || file > 'h' || rank < '1' || rank > '8') {
    return std::nullopt;
  }
  return make_square(file - 'a', rank - '1');
}

std::string to_lower(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  for (const char c : text) {
    if (c >= 'A' && c <= 'Z') {
      result.push_back(static_cast<char>(c - 'A' + 'a'));
    } else {
      result.push_back(c);
    }
  }
  return result;
}

bool iequals(std::string_view a, std::string_view b) {
  return to_lower(a) == to_lower(b);
}

std::string join_fields(const std::vector<std::string_view>& fields,
                        std::size_t begin, std::size_t end) {
  std::string result;
  for (std::size_t index = begin; index < end; ++index) {
    if (!result.empty()) {
      result.push_back(' ');
    }
    result.append(fields[index]);
  }
  return result;
}

std::string normalize_line(std::string_view line) {
  std::string result;
  result.reserve(line.size());
  for (const char c : line) {
    if (c == '\r' || c == '\n') {
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\v' || c == '\f') {
      if (!result.empty() && result.back() != ' ') {
        result.push_back(' ');
      }
    } else {
      result.push_back(c);
    }
  }
  if (!result.empty() && result.back() == ' ') {
    result.pop_back();
  }
  return result;
}

position::Position start_position() {
  const auto parsed = fen::parse_fen(fen::kStartFen);
  return parsed.has_value() ? *parsed : position::Position{};
}

bool setup_position(const std::vector<std::string_view>& fields,
                    position::Position& position,
                    std::vector<types::Key>& history) {
  if (fields.size() < 2) {
    return false;
  }

  position::Position next;
  std::size_t index = 2;
  if (fields[1] == "startpos") {
    next = start_position();
  } else if (fields[1] == "fen") {
    std::string fen_text;
    while (index < fields.size() && fields[index] != "moves") {
      if (!fen_text.empty()) {
        fen_text.push_back(' ');
      }
      fen_text.append(fields[index]);
      ++index;
    }
    if (fen_text.empty()) {
      return false;
    }
    const auto parsed = fen::parse_fen(fen_text);
    if (!parsed.has_value()) {
      return false;
    }
    next = *parsed;
  } else {
    return false;
  }

  std::vector<types::Key> next_history;
  if (index < fields.size()) {
    if (fields[index] != "moves") {
      return false;
    }
    ++index;
    for (; index < fields.size(); ++index) {
      const auto move = parse_uci_move(next, fields[index]);
      if (!move.has_value()) {
        return false;
      }
      next_history.push_back(next.key());
      next.apply_move(*move);
    }
  }

  position = next;
  history = next_history;
  return true;
}

struct GoLimits {
  search::Limits search;
  time::Clock clock;
  bool has_depth = false;
  bool has_nodes = false;
  bool infinite = false;
  bool ponder = false;
};

constexpr types::Depth kInfiniteDepth = 128;
constexpr std::uint32_t kDefaultBenchDepth = 6;
constexpr std::uint32_t kMaxBenchDepth = 12;
constexpr std::size_t kBenchPositionCount = 12;

constexpr std::array<std::string_view, kBenchPositionCount> kBenchPositions = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1b2rk1/2q1bppp/p2ppn2/1p6/3NP3/1BN1B3/PPP1QPPP/R4RK1 w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "8/8/8/8/3Q4/k7/8/1K6 w - - 0 1",
    "8/8/8/4k3/8/8/4K3/3Q4 w - - 0 1",
    "8/4kp2/6p1/8/3P4/1r6/5PPP/3R2K1 w - - 0 1",
    "8/5pk1/6p1/7p/2P4P/6P1/5PK1/8 w - - 0 1",
    "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
};

GoLimits parse_go(const std::vector<std::string_view>& fields,
                  types::Color side_to_move) {
  GoLimits result;
  std::uint32_t wtime = 0;
  std::uint32_t btime = 0;
  std::uint32_t winc = 0;
  std::uint32_t binc = 0;
  std::uint32_t movestogo = 0;
  std::uint32_t movetime = 0;
  std::size_t index = 1;
  while (index < fields.size()) {
    const std::string_view field = fields[index];
    if (field == "depth" && index + 1 < fields.size()) {
      std::uint32_t depth = 0;
      if (util::parse_unsigned(fields[index + 1], 1, depth)) {
        result.search.max_depth = static_cast<types::Depth>(depth);
        result.has_depth = true;
      }
      index += 2;
    } else if (field == "mate" && index + 1 < fields.size()) {
      std::uint32_t moves = 0;
      if (util::parse_unsigned(fields[index + 1], 1, moves)) {
        std::uint64_t depth = 2ULL * moves - 1ULL;
        if (depth > static_cast<std::uint64_t>(kInfiniteDepth)) {
          depth = static_cast<std::uint64_t>(kInfiniteDepth);
        }
        result.search.max_depth = static_cast<types::Depth>(depth);
        result.has_depth = true;
      }
      index += 2;
    } else if (field == "nodes" && index + 1 < fields.size()) {
      std::uint32_t nodes = 0;
      if (util::parse_unsigned(fields[index + 1], 1, nodes)) {
        result.search.max_nodes = nodes;
        result.has_nodes = true;
      }
      index += 2;
    } else if (field == "movetime" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 1, movetime);
      index += 2;
    } else if (field == "wtime" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 0, wtime);
      index += 2;
    } else if (field == "btime" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 0, btime);
      index += 2;
    } else if (field == "winc" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 0, winc);
      index += 2;
    } else if (field == "binc" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 0, binc);
      index += 2;
    } else if (field == "movestogo" && index + 1 < fields.size()) {
      util::parse_unsigned(fields[index + 1], 1, movestogo);
      index += 2;
    } else if (field == "infinite") {
      result.infinite = true;
      ++index;
    } else if (field == "ponder") {
      result.ponder = true;
      ++index;
    } else {
      ++index;
    }
  }
  result.clock.move_time_ms = movetime;
  if (movetime == 0 && (wtime > 0 || btime > 0)) {
    result.clock.remaining_ms = side_to_move == types::Color::White ? wtime : btime;
    result.clock.increment_ms = side_to_move == types::Color::White ? winc : binc;
    result.clock.moves_to_go = static_cast<int>(movestogo);
  }
  return result;
}

std::string score_text(types::Score score) {
  if (score > search::kMateScore - 1000) {
    const int moves = (search::kMateScore - score + 1) / 2;
    return "score mate " + std::to_string(moves);
  }
  if (score < -search::kMateScore + 1000) {
    const int moves = (search::kMateScore + score + 1) / 2;
    return "score mate -" + std::to_string(moves);
  }
  return "score cp " + std::to_string(score);
}

// Map a centipawn score to win/draw/loss permille with a logistic model.
// The expected score follows the standard logistic curve
// 1 / (1 + exp(-0.00368208 * cp)), which maps +100 cp to about 59% expected
// score. The draw share shrinks as the expected score leaves even:
// draw = 0.5 * (1 - (2 * expected - 1)^2). Win and loss split the rest around
// the expected score, win = expected - draw / 2 and loss = 1 - expected -
// draw / 2. Scores clamp to +/-4000 cp so mate scores report as certain.
std::string wdl_text(types::Score score) {
  constexpr double kLogisticSlope = 0.00368208;
  constexpr double kMaxDraw = 0.5;
  constexpr double kMaxCp = 4000.0;
  const double cp = std::clamp(static_cast<double>(score), -kMaxCp, kMaxCp);
  const double expected = 1.0 / (1.0 + std::exp(-kLogisticSlope * cp));
  const double edge = 2.0 * expected - 1.0;
  const double draw = kMaxDraw * (1.0 - edge * edge);
  const double win = std::clamp(expected - 0.5 * draw, 0.0, 1.0);
  const double loss = std::clamp(1.0 - expected - 0.5 * draw, 0.0, 1.0);
  const int win_permille =
      static_cast<int>(std::lround(win * 1000.0));
  const int loss_permille =
      static_cast<int>(std::lround(loss * 1000.0));
  const int draw_permille =
      std::max(0, 1000 - win_permille - loss_permille);
  return " wdl " + std::to_string(win_permille) + ' ' +
         std::to_string(draw_permille) + ' ' +
         std::to_string(loss_permille);
}

std::string pv_text(const search::Info& info) {
  if (info.pv.empty()) {
    return move_to_uci(info.best_move);
  }
  std::string text;
  for (const move::Move& move : info.pv) {
    if (!text.empty()) {
      text.push_back(' ');
    }
    text.append(move_to_uci(move));
  }
  return text;
}

using EmitFunction = std::function<void(std::string_view)>;

void emit_info(const search::Info& info, bool show_wdl,
               const EmitFunction& emit) {
  const types::Depth seldepth =
      info.seldepth > 0 ? info.seldepth : info.depth;
  std::string line = "info depth " + std::to_string(info.depth) + ' ' +
                     score_text(info.score);
  if (show_wdl) {
    line += wdl_text(info.score);
  }
  line += " seldepth " + std::to_string(seldepth) + " nodes " +
          std::to_string(info.nodes) + " nps " +
          std::to_string(info.nps) + " hashfull " +
          std::to_string(info.hashfull) + " pv " + pv_text(info);
  emit(line);
}

std::string stats_text(const search::Stats& stats) {
  return "nodes " + std::to_string(stats.nodes) + " quiescence_nodes " +
         std::to_string(stats.quiescence_nodes) + " tt_probes " +
         std::to_string(stats.tt_probes) + " tt_hits " +
         std::to_string(stats.tt_hits) + " tt_cutoffs " +
         std::to_string(stats.tt_cutoffs) + " cutoffs " +
         std::to_string(stats.cutoffs) + " first_move_cutoffs " +
         std::to_string(stats.first_move_cutoffs) + " null_move_attempts " +
         std::to_string(stats.null_move_attempts) + " null_move_successes " +
         std::to_string(stats.null_move_successes) +
         " reverse_futility_attempts " +
         std::to_string(stats.reverse_futility_attempts) +
         " reverse_futility_successes " +
         std::to_string(stats.reverse_futility_successes) + " probcut_attempts " +
         std::to_string(stats.probcut_attempts) + " probcut_successes " +
         std::to_string(stats.probcut_successes) +
         " late_move_pruning_attempts " +
         std::to_string(stats.late_move_pruning_attempts) +
         " late_move_pruning_successes " +
         std::to_string(stats.late_move_pruning_successes) +
         " futility_attempts " + std::to_string(stats.futility_attempts) +
         " futility_successes " + std::to_string(stats.futility_successes) +
         " lmr_reductions " + std::to_string(stats.lmr_reductions) +
         " lmr_researches " + std::to_string(stats.lmr_researches) +
         " qsearch_stand_pat_cutoffs " +
         std::to_string(stats.qsearch_stand_pat_cutoffs) +
         " qsearch_delta_prunes " +
         std::to_string(stats.qsearch_delta_prunes) + " singular_attempts " +
         std::to_string(stats.singular_attempts) + " singular_successes " +
         std::to_string(stats.singular_successes);
}

void run_perft(const position::Position& position, int depth,
               const EmitFunction& emit) {
  std::uint64_t total = 0;
  if (depth == 0) {
    total = 1;
  } else {
    for (const move::Move& move : movegen::generate_legal(position)) {
      position::Position next = position;
      next.apply_move(move);
      const std::uint64_t count = perft::perft(next, depth - 1);
      total += count;
      emit(move_to_uci(move) + ": " + std::to_string(count));
    }
  }
  emit("nodes " + std::to_string(total));
}

void run_bench(int depth, const EmitFunction& emit, search::Evaluator eval,
               int threads) {
  search::clear_tables();
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t total_nodes = 0;
  std::size_t index = 0;
  for (const std::string_view fen_text : kBenchPositions) {
    const auto parsed = fen::parse_fen(fen_text);
    if (!parsed.has_value()) {
      continue;
    }
    ++index;
    const auto position_start = std::chrono::steady_clock::now();
    search::Limits limits;
    limits.max_depth = static_cast<types::Depth>(depth);
    limits.threads = threads;
    const auto result = search::search(*parsed, limits, eval);
    const auto position_end = std::chrono::steady_clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             position_end - position_start)
                             .count();
    total_nodes += result.nodes;
    emit("info string bench " + std::to_string(index) + "/" +
         std::to_string(kBenchPositionCount) + " depth " +
         std::to_string(result.depth) + ' ' + score_text(result.score) +
         " nodes " + std::to_string(result.nodes) + " time_ms " +
         std::to_string(elapsed) + " best " +
         move_to_uci(result.best_move));
  }
  const auto end = std::chrono::steady_clock::now();
  const std::uint64_t total_ms = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
          .count());
  const std::uint64_t nps = total_nodes * 1000 / (total_ms > 0 ? total_ms : 1);
  emit("info string bench summary positions " + std::to_string(index) +
       " depth " + std::to_string(depth) + " nodes " +
       std::to_string(total_nodes) + " time_ms " + std::to_string(total_ms) +
       " nps " + std::to_string(nps));
  search::clear_tables();
}

void run_benchstats(int depth, const EmitFunction& emit,
                    search::Evaluator eval, int threads) {
  search::clear_tables();
  search::Stats total;
  std::size_t index = 0;
  for (const std::string_view fen_text : kBenchPositions) {
    const auto parsed = fen::parse_fen(fen_text);
    if (!parsed.has_value()) {
      continue;
    }
    ++index;
    search::Limits limits;
    limits.max_depth = static_cast<types::Depth>(depth);
    limits.threads = threads;
    search::Stats stats;
    limits.stats = &stats;
    const auto result = search::search(*parsed, limits, eval);
    total.add(stats);
    emit("info string benchstats " + std::to_string(index) + "/" +
         std::to_string(kBenchPositionCount) + " depth " +
         std::to_string(result.depth) + " " + stats_text(stats));
  }
  emit("info string benchstats summary positions " + std::to_string(index) +
       " depth " + std::to_string(depth) + " " + stats_text(total));
  search::clear_tables();
}

void run_search(const position::Position& position,
                const std::vector<std::string_view>& fields,
                const EmitFunction& emit, search::Evaluator eval,
                time::Values time_values,
                const std::vector<types::Key>& history,
                const std::atomic<bool>& stop_requested,
                const std::atomic<bool>& ponderhit_requested, int threads,
                bool show_wdl, const SearchHook& on_search_limits,
                search::EvalFunction skeleton_eval) {
  const GoLimits params = parse_go(fields, position.side_to_move());
  search::Limits limits = params.search;
  limits.stop_flag = &stop_requested;
  if (params.ponder) {
    limits.ponderhit_flag = &ponderhit_requested;
  }
  limits.history_keys = history;
  limits.threads = threads;
  limits.skeleton_eval = skeleton_eval;
  for (std::size_t index = 1; index < fields.size(); ++index) {
    if (fields[index] != "searchmoves") {
      continue;
    }
    for (std::size_t move_index = index + 1; move_index < fields.size();
         ++move_index) {
      const auto move = parse_uci_move(position, fields[move_index]);
      if (!move.has_value()) {
        break;
      }
      limits.search_moves.push_back(*move);
    }
    break;
  }
  const time::Budget budget = time::allocate_budget(params.clock, time_values);
  if (params.infinite) {
    limits.max_depth = kInfiniteDepth;
  } else if (budget.hard_ms > 0) {
    limits.soft_time_ms = static_cast<std::uint64_t>(budget.soft_ms);
    limits.max_time_ms = static_cast<std::uint64_t>(budget.hard_ms);
    if (!params.has_depth && !params.has_nodes) {
      limits.max_depth = 64;
    }
  }
  if (on_search_limits) {
    on_search_limits(limits, position, params.clock);
  }
  const auto result = search::search(
      position, limits, eval,
      [&emit, show_wdl](const search::Info& info) {
        emit_info(info, show_wdl, emit);
      });
  if (result.best_move.is_null()) {
    emit("bestmove 0000");
    return;
  }
  std::string best = "bestmove " + move_to_uci(result.best_move);
  position::Position next = position;
  next.apply_move(result.best_move);
  const auto replies = movegen::generate_legal(next);
  if (!replies.empty()) {
    best += " ponder " + move_to_uci(replies.front());
  }
  emit(best);
}

struct Options {
  std::size_t hash_mb = 16;
  int threads = 1;
  int move_overhead_ms = 0;
  bool move_overhead_set = false;
  bool ponder = false;
  bool show_wdl = false;
  bool own_book = false;
  std::string book_file;
  bool use_tablebase = false;
  std::string tablebase_url = std::string(tablebase::kDefaultEndpoints);
  int tablebase_max_pieces = 7;
  int tablebase_timeout_ms = 1200;
};

bool apply_setoption(const std::vector<std::string_view>& fields,
                     Options& options) {
  if (fields.size() < 3 || !iequals(fields[1], "name")) {
    return false;
  }
  std::size_t value_index = fields.size();
  for (std::size_t index = 2; index < fields.size(); ++index) {
    if (iequals(fields[index], "value")) {
      value_index = index;
      break;
    }
  }
  if (value_index <= 2 || value_index >= fields.size()) {
    return false;
  }
  const std::string name = to_lower(join_fields(fields, 2, value_index));
  const std::string value = join_fields(fields, value_index + 1, fields.size());
  if (name == "hash") {
    std::uint32_t megabytes = 0;
    if (!util::parse_unsigned(value, 0, megabytes) || megabytes < 1 ||
        megabytes > 4096) {
      return false;
    }
    options.hash_mb = megabytes;
    return true;
  }
  if (name == "threads") {
    std::uint32_t threads = 0;
    if (!util::parse_unsigned(value, 1, threads) || threads > 256) {
      return false;
    }
    options.threads = static_cast<int>(threads);
    return false;
  }
  if (name == "move overhead") {
    std::uint32_t milliseconds = 0;
    if (!util::parse_unsigned(value, 0, milliseconds) || milliseconds > 5000) {
      return false;
    }
    options.move_overhead_ms = static_cast<int>(milliseconds);
    options.move_overhead_set = true;
    return false;
  }
  if (name == "ponder") {
    const std::string lowered = to_lower(value);
    if (lowered == "true" || lowered == "1") {
      options.ponder = true;
    } else if (lowered == "false" || lowered == "0") {
      options.ponder = false;
    }
  }
  if (name == "uci_showwdl") {
    const std::string lowered = to_lower(value);
    if (lowered == "true" || lowered == "1") {
      options.show_wdl = true;
    } else if (lowered == "false" || lowered == "0") {
      options.show_wdl = false;
    }
  }
  if (name == "ownbook") {
    const std::string lowered = to_lower(value);
    if (lowered == "true" || lowered == "1") {
      options.own_book = true;
    } else if (lowered == "false" || lowered == "0") {
      options.own_book = false;
    }
  }
  if (name == "bookfile") {
    if (to_lower(value) == "<empty>") {
      options.book_file.clear();
    } else {
      options.book_file = value;
    }
  }
  if (name == "usetablebase") {
    const std::string lowered = to_lower(value);
    if (lowered == "true" || lowered == "1") {
      options.use_tablebase = true;
    } else if (lowered == "false" || lowered == "0") {
      options.use_tablebase = false;
    }
  }
  if (name == "tablebaseurl") {
    if (to_lower(value) == "<empty>") {
      options.tablebase_url.clear();
    } else {
      options.tablebase_url = value;
    }
  }
  if (name == "tablebasemaxpieces") {
    std::uint32_t pieces = 0;
    if (util::parse_unsigned(value, 2, pieces) && pieces <= 7) {
      options.tablebase_max_pieces = static_cast<int>(pieces);
    }
  }
  if (name == "tablebasetimeout") {
    std::uint32_t milliseconds = 0;
    if (util::parse_unsigned(value, 100, milliseconds) &&
        milliseconds <= 10000) {
      options.tablebase_timeout_ms = static_cast<int>(milliseconds);
    }
  }
  return false;
}

}  // namespace

std::string move_to_uci(const move::Move& move) {
  if (move.is_null()) {
    return "0000";
  }
  std::string text;
  text.reserve(5);
  text.push_back(static_cast<char>('a' + file_of(move.from())));
  text.push_back(static_cast<char>('1' + rank_of(move.from())));
  text.push_back(static_cast<char>('a' + file_of(move.to())));
  text.push_back(static_cast<char>('1' + rank_of(move.to())));
  if (move.is_promotion()) {
    text.push_back(promotion_char(move.promotion()));
  }
  return text;
}

std::optional<move::Move> parse_uci_move(const position::Position& position,
                                         std::string_view text) {
  if (text.size() != 4 && text.size() != 5) {
    return std::nullopt;
  }
  const auto from = parse_square(text[0], text[1]);
  const auto to = parse_square(text[2], text[3]);
  if (!from.has_value() || !to.has_value()) {
    return std::nullopt;
  }
  PieceType promotion = PieceType::None;
  if (text.size() == 5) {
    promotion = promotion_type(text[4]);
    if (promotion == PieceType::None) {
      return std::nullopt;
    }
  }

  for (const move::Move& move : movegen::generate_legal(position)) {
    if (move.from() == *from && move.to() == *to &&
        move.promotion() == promotion) {
      return move;
    }
  }
  return std::nullopt;
}

void run(const EngineInfo& info, std::istream& input, std::ostream& output,
         search::EvalFunction eval) {
  search::Evaluator evaluator = info.evaluator;
  if (evaluator.evaluate == nullptr) {
    evaluator.evaluate = eval;
  }
  position::Position position = start_position();
  std::vector<types::Key> position_history;
  std::mutex output_mutex;
  auto emit = [&output, &output_mutex](std::string_view text) {
    std::lock_guard<std::mutex> lock(output_mutex);
    output << text << std::endl;
  };

  Options options;
  const int default_overhead =
      info.time_values.move_overhead_ms > 0
          ? static_cast<int>(info.time_values.move_overhead_ms)
          : 30;
  options.move_overhead_ms = default_overhead;
  search::set_hash_size(options.hash_mb);

  std::thread worker;
  std::atomic<bool> stop_requested{false};
  std::atomic<bool> ponderhit_requested{false};
  bool active_search_unbounded = false;
  std::optional<book::Book> loaded_book;
  std::string loaded_book_path;
  std::uint64_t book_seed = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::string working_tablebase_endpoint;
  auto stop_search = [&worker, &stop_requested, &active_search_unbounded]() {
    stop_requested.store(true, std::memory_order_relaxed);
    if (worker.joinable()) {
      worker.join();
    }
    active_search_unbounded = false;
  };
  auto settle_search = [&worker, &stop_requested, &active_search_unbounded]() {
    if (!worker.joinable()) {
      return;
    }
    if (active_search_unbounded) {
      stop_requested.store(true, std::memory_order_relaxed);
    }
    worker.join();
    active_search_unbounded = false;
  };

  std::string raw_line;
  while (std::getline(input, raw_line)) {
    const std::string line = normalize_line(raw_line);
    const auto fields = util::split_fields(line);
    if (fields.empty()) {
      continue;
    }

    const std::string_view command = fields[0];
    if (command == "uci") {
      emit("id name " + std::string(info.name) + ' ' +
           std::string(info.version));
      emit("id author " + std::string(info.author));
      emit("option name Hash type spin default 16 min 1 max 4096");
      emit("option name Threads type spin default 1 min 1 max 256");
      emit("option name Move Overhead type spin default " +
           std::to_string(default_overhead) + " min 0 max 5000");
      emit("option name Ponder type check default false");
      emit("option name UCI_ShowWDL type check default false");
      emit("option name OwnBook type check default false");
      emit("option name BookFile type string default <empty>");
      emit("option name UseTablebase type check default false");
      emit("option name TablebaseURL type string default " +
           std::string(tablebase::kDefaultEndpoints));
      emit("option name TablebaseMaxPieces type spin default 7 min 2 max 7");
      emit("option name TablebaseTimeout type spin default 1200 min 100 max 10000");
      for (const SpinOption& option : info.spin_options) {
        emit("option name " + std::string(option.name) +
             " type spin default " + std::to_string(option.default_value) +
             " min " + std::to_string(option.min_value) + " max " +
             std::to_string(option.max_value));
      }
      for (const StringOption& option : info.string_options) {
        emit("option name " + std::string(option.name) +
             " type string default " + std::string(option.default_value));
      }
      emit("uciok");
    } else if (command == "isready") {
      emit("readyok");
    } else if (command == "setoption") {
      bool extra_option_handled = false;
      if (fields.size() >= 3 && iequals(fields[0], "setoption") &&
          iequals(fields[1], "name")) {
        std::size_t value_index = fields.size();
        for (std::size_t index = 2; index < fields.size(); ++index) {
          if (iequals(fields[index], "value")) {
            value_index = index;
            break;
          }
        }
        if (value_index > 2 && value_index < fields.size()) {
          const std::string name =
              to_lower(join_fields(fields, 2, value_index));
          const std::string value =
              join_fields(fields, value_index + 1, fields.size());
          for (const SpinOption& option : info.spin_options) {
            if (to_lower(std::string(option.name)) != name) {
              continue;
            }
            extra_option_handled = true;
            int parsed = 0;
            const char* begin = value.data();
            const char* end = begin + value.size();
            const auto result = std::from_chars(begin, end, parsed);
            if (result.ec == std::errc{} && result.ptr == end &&
                parsed >= option.min_value && parsed <= option.max_value &&
                info.on_spin_option) {
              stop_search();
              info.on_spin_option(option.name, parsed);
            }
            break;
          }
          for (const StringOption& option : info.string_options) {
            if (to_lower(std::string(option.name)) != name) {
              continue;
            }
            extra_option_handled = true;
            stop_search();
            if (info.on_string_option) {
              info.on_string_option(option.name, value);
            }
            break;
          }
        }
      }
      if (!extra_option_handled) {
        working_tablebase_endpoint.clear();
        const bool hash_changed = apply_setoption(fields, options);
        if (hash_changed) {
          // Resizing swaps the shared table, so stop any active search first
          // instead of waiting on a pondering or infinite worker.
          stop_search();
          search::set_hash_size(options.hash_mb);
        }
      }
    } else if (command == "ucinewgame") {
      settle_search();
      search::clear_tables();
      position = start_position();
      position_history.clear();
    } else if (command == "position") {
      settle_search();
      setup_position(fields, position, position_history);
    } else if (command == "d") {
      emit("info string fen " + fen::to_fen(position));
    } else if (command == "eval" && fields.size() >= 2 &&
               iequals(fields[1], "trace")) {
      if (!info.on_eval_trace) {
        emit("info string eval trace is not supported by this engine");
      } else {
        const std::string text = info.on_eval_trace(position);
        std::size_t start = 0;
        while (start <= text.size()) {
          const std::size_t end = text.find('\n', start);
          const std::size_t stop = end == std::string::npos ? text.size() : end;
          if (stop > start) {
            emit("info string " + text.substr(start, stop - start));
          }
          if (end == std::string::npos) {
            break;
          }
          start = end + 1;
        }
      }
    } else if (command == "bench") {
      stop_search();
      stop_requested.store(false, std::memory_order_relaxed);
      ponderhit_requested.store(false, std::memory_order_relaxed);
      std::uint32_t depth = kDefaultBenchDepth;
      if (fields.size() >= 2) {
        if (!util::parse_unsigned(fields[1], 1, depth)) {
          emit("info string invalid bench depth");
          continue;
        }
        if (depth > kMaxBenchDepth) {
          depth = kMaxBenchDepth;
        }
      }
      run_bench(static_cast<int>(depth), emit, evaluator, options.threads);
    } else if (command == "benchstats") {
      stop_search();
      stop_requested.store(false, std::memory_order_relaxed);
      ponderhit_requested.store(false, std::memory_order_relaxed);
      std::uint32_t depth = kDefaultBenchDepth;
      if (fields.size() >= 2) {
        if (!util::parse_unsigned(fields[1], 1, depth)) {
          emit("info string invalid benchstats depth");
          continue;
        }
        if (depth > kMaxBenchDepth) {
          depth = kMaxBenchDepth;
        }
      }
      run_benchstats(static_cast<int>(depth), emit, evaluator, options.threads);
    } else if (command == "go") {
      settle_search();
      if (fields.size() >= 2 && fields[1] == "perft") {
        std::uint32_t depth = 0;
        if (fields.size() < 3 ||
            !util::parse_unsigned(fields[2], 0, depth) || depth > 30) {
          emit("info string invalid perft depth");
          continue;
        }
        run_perft(position, static_cast<int>(depth), emit);
        continue;
      }
      stop_requested.store(false, std::memory_order_relaxed);
      ponderhit_requested.store(false, std::memory_order_relaxed);
      std::string go_line = line;
      const position::Position search_position = position;
      const std::vector<types::Key> search_history = position_history;
      const GoLimits preview =
          parse_go(fields, search_position.side_to_move());
      if (options.own_book && !options.book_file.empty()) {
        if (loaded_book_path != options.book_file) {
          loaded_book_path = options.book_file;
          loaded_book = book::open_book(options.book_file);
        }
        if (loaded_book.has_value()) {
          const auto book_move =
              book::choose_move(*loaded_book, search_position, book_seed++);
          if (book_move.has_value()) {
            emit("info string book move " + move_to_uci(*book_move));
            std::string best = "bestmove " + move_to_uci(*book_move);
            position::Position next = search_position;
            next.apply_move(*book_move);
            const auto replies = movegen::generate_legal(next);
            if (!replies.empty()) {
              best += " ponder " + move_to_uci(replies.front());
            }
            emit(best);
            continue;
          }
        }
      }
      if (options.use_tablebase && !options.tablebase_url.empty() &&
          !preview.ponder && !preview.infinite &&
          (preview.clock.remaining_ms == 0 ||
           preview.clock.remaining_ms >= 150)) {
        std::string endpoints = options.tablebase_url;
        if (!working_tablebase_endpoint.empty()) {
          endpoints = working_tablebase_endpoint + "," + options.tablebase_url;
        }
        int timeout_ms = options.tablebase_timeout_ms;
        if (preview.clock.remaining_ms > 0) {
          const int cap = static_cast<int>(preview.clock.remaining_ms / 2);
          if (cap < timeout_ms) {
            timeout_ms = cap;
          }
        }
        if (timeout_ms >= 50) {
          const auto probed = tablebase::probe(
              search_position, endpoints, options.tablebase_max_pieces,
              timeout_ms);
          if (probed.has_value()) {
            working_tablebase_endpoint = probed->source;
            for (const std::string& text : probed->moves_uci) {
              const auto parsed = parse_uci_move(search_position, text);
              if (!parsed.has_value()) {
                continue;
              }
              emit("info string tablebase move " + move_to_uci(*parsed) +
                   " category " + probed->category + " dtz " +
                   std::to_string(probed->dtz) + " dtm " +
                   std::to_string(probed->dtm) + " source " +
                   probed->source);
              int score = 0;
              if (probed->category == "win" ||
                  probed->category == "syzygy-win" ||
                  probed->category == "maybe-win") {
                score = 20000 - std::min(probed->dtz, 1000);
              } else if (probed->category == "loss" ||
                         probed->category == "syzygy-loss" ||
                         probed->category == "maybe-loss") {
                score = -20000 + std::min(probed->dtz, 1000);
              }
              emit("info depth 0 score cp " + std::to_string(score) + " pv " +
                   move_to_uci(*parsed));
              std::string best = "bestmove " + move_to_uci(*parsed);
              position::Position next = search_position;
              next.apply_move(*parsed);
              const auto replies = movegen::generate_legal(next);
              if (!replies.empty()) {
                best += " ponder " + move_to_uci(replies.front());
              }
              emit(best);
              break;
            }
            if (!probed->moves_uci.empty()) {
              // Only skip search if one of the returned moves was legal.
              bool found = false;
              for (const std::string& text : probed->moves_uci) {
                if (parse_uci_move(search_position, text).has_value()) {
                  found = true;
                  break;
                }
              }
              if (found) {
                continue;
              }
            }
          }
        }
      }
      active_search_unbounded = preview.infinite || preview.ponder;
      time::Values time_values = info.time_values;
      if (options.move_overhead_set) {
        time_values.move_overhead_ms = options.move_overhead_ms;
      } else if (time_values.move_overhead_ms <= 0) {
        time_values.move_overhead_ms = default_overhead;
      }
      worker = std::thread([&emit, &stop_requested, &ponderhit_requested,
                            search_position, search_history, go_line, evaluator,
                            time_values, search_threads = options.threads,
                            show_wdl = options.show_wdl,
                            search_hook = info.on_search_limits,
                            skeleton_eval = info.skeleton_eval]() {
        const auto go_fields = util::split_fields(go_line);
        run_search(search_position, go_fields, emit, evaluator, time_values,
                   search_history, stop_requested, ponderhit_requested,
                   search_threads, show_wdl, search_hook, skeleton_eval);
      });
    } else if (command == "ponderhit") {
      ponderhit_requested.store(true, std::memory_order_relaxed);
    } else if (command == "stop") {
      stop_search();
    } else if (command == "quit") {
      stop_search();
      break;
    }
  }
  stop_search();
}

}  // namespace trioxide::uci
