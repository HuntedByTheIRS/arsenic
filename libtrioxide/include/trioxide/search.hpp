#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "trioxide/evaluation.hpp"
#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::search {

using EvalFunction = types::Score (*)(const position::Position&);

inline constexpr types::Score kMateScore = 30000;

struct Limits {
  types::Depth max_depth = 4;
  std::uint64_t max_nodes = 0;
  // Hard limit: the search stops mid-iteration once elapsed time reaches it.
  std::uint64_t max_time_ms = 0;
  // Soft target: after a completed iteration the search may stop early when
  // the root position looks stable and easy. Zero disables the soft check.
  std::uint64_t soft_time_ms = 0;
  // Number of search threads. Values below one are treated as one.
  int threads = 1;
  const std::atomic<bool>* stop_flag = nullptr;
  // When set, the search ponders until the flag turns true: it ignores node and
  // time limits and holds its result instead of returning early.
  const std::atomic<bool>* ponderhit_flag = nullptr;
  // When non-empty, the root search only considers these moves. Moves that are
  // not legal in the position are ignored.
  std::vector<move::Move> search_moves{};
  // Zobrist keys of positions seen before the root, oldest first. The search
  // treats a return to any of these keys as a draw.
  std::vector<types::Key> history_keys{};
  // Optional root move guidance for experimental planners. Bonus moves get an
  // ordering bonus at ply zero, and extended moves search one extra ply.
  std::vector<move::Move> root_bonus_moves{};
  int root_ordering_bonus = 0;
  std::vector<move::Move> root_extended_moves{};
};

struct Info {
  types::Depth depth = 0;
  types::Depth seldepth = 0;
  types::Score score = 0;
  std::uint64_t nodes = 0;
  std::uint64_t nps = 0;
  std::uint64_t hashfull = 0;
  move::Move best_move;
  std::vector<move::Move> pv;
};

struct Result {
  move::Move best_move;
  types::Score score = 0;
  types::Depth depth = 0;
  types::Depth seldepth = 0;
  std::uint64_t nodes = 0;
  std::uint64_t nps = 0;
  std::vector<move::Move> pv;
};

using InfoCallback = std::function<void(const Info&)>;

// Hash table controls. Sizes are in megabytes; hashfull_permille reports the
// current occupancy as a number from 0 to 1000.
void set_hash_size(std::size_t megabytes) noexcept;
void clear_tables() noexcept;
std::uint64_t hashfull_permille() noexcept;

// Static exchange evaluation of a capture or promotion, in centipawns for the
// side to move. Non-capturing, non-promoting moves score zero.
types::Score evaluate_exchange(const position::Position& position,
                               const move::Move& move) noexcept;

Result search(const position::Position& position, const Limits& limits = {},
              EvalFunction eval = evaluation::evaluate,
              const InfoCallback& info = {});

}  // namespace trioxide::search
