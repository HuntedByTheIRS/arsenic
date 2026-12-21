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

// Static evaluator plus optional incremental hooks. When push is set, search
// calls push(position) after every move is applied and pop() when returning to
// the parent, so an engine can keep one accumulator state per ply. Existing
// function-pointer callers leave the hooks null and use the wrapper overload.
struct Evaluator {
  EvalFunction evaluate = nullptr;
  void (*push)(const position::Position&) = nullptr;
  void (*pop)() = nullptr;
};

inline constexpr types::Score kMateScore = 30000;

// Bounded plan hint passed by an engine through Limits::plan. It carries the
// active root plan score, a permille confidence, and the plan-advancing root
// moves. Searches leave the context empty and the Tuning weights zero unless an
// engine opts in, so the default search policy is unchanged.
struct PlanContext {
  static constexpr std::size_t kMaxMoves = 16;
  move::Move moves[kMaxMoves]{};
  std::size_t move_count = 0;
  int plan_score = 0;
  int confidence = 0;
};

inline bool has_plan_move(const PlanContext& context,
                          const move::Move& candidate) noexcept {
  const std::size_t limit =
      context.move_count < PlanContext::kMaxMoves
          ? context.move_count
          : PlanContext::kMaxMoves;
  for (std::size_t index = 0; index < limit; ++index) {
    if (context.moves[index] == candidate) {
      return true;
    }
  }
  return false;
}

struct Tuning {
  // Search policy values. Defaults reproduce the long-standing engine
  // behavior; engines may override them through Limits::tuning.
  int lmr_scale = 30;
  int rfp_margin = 100;
  int rfp_improving_margin = 75;
  int rfp_declining_bonus = 15;
  int rfp_max_depth = 6;
  int futility_margin = 100;
  int futility_max_depth = 4;
  int lmp_base = 4;
  int lmp_improving_percent = 150;
  int lmp_max_depth = 4;
  int late_move_margin = 50;
  int null_reduction_base = 2;
  int null_extra_reduction_depth = 6;
  int null_non_improving_margin = 50;
  int probcut_depth = 5;
  int probcut_margin = 185;
  int singular_depth = 5;
  int singular_margin = 2;
  int aspiration_initial_delta = 50;

  // Experimental switches, all off by default.
  int root_previous_ordering = 0;
  int continuation_history_weight = 0;
  int see_prune_depth = 0;
  int see_prune_margin = 0;
  int history_malus = 0;
  // Defensive skepticism: scales pruning margins at odd plies (opponent to
  // move). 1000 keeps the symmetric policy.
  int defensive_prune_permille = 1000;
  int defensive_lmr_delta = 0;
  // Dual-eval consistency gate. A zero threshold disables the gate.
  int eval_gap_threshold = 0;
  int eval_gap_lmr_delta = 1;
  int eval_gap_prune = 1;
  int eval_gap_extra_reduction = 0;
  // Structural correction history weight. Zero disables correction; 64 applies
  // the stored correction at full strength. Updates resize the stored
  // correction toward search score minus raw static evaluation.
  int correction_history_weight = 0;
  // Continuation correction history weight. Adds a second correction table
  // keyed by side to move, structural evaluation bucket, and the previous move
  // piece and from/to squares. Zero disables it; 64 applies the stored
  // correction at full strength and values up to 128 scale it. Entries update
  // from search score minus raw static evaluation with the same depth-scaled
  // rate and bounded clamp as structural correction.
  int continuation_correction_weight = 0;
  // Internal iterative reduction. At a node with no transposition move and no
  // check, depth is reduced by one once it reaches this threshold. Zero
  // disables the reduction.
  int iir_min_depth = 0;
  // Adaptive null-move reduction. Each full multiple of this margin by which
  // static evaluation exceeds beta adds one ply of null reduction, capped at
  // two plies. Zero disables the adjustment.
  int null_adaptive_margin = 0;
  // Transposition-aware late move reduction. A recent transposition entry with
  // a move shifts late quiet reductions by this weight, adding it for exact or
  // lower bounds and subtracting it for upper bounds. Zero disables it.
  int tt_lmr_weight = 0;
  // Pawn-conditioned quiet move history. Quiet ordering adds stored history for
  // the current pawn-structure bucket, side, and move scaled by this weight
  // over 64. The bucket is a 256-entry hash of both pawn bitboards, so the
  // table stays bounded. Quiet updates use the normal depth-squared bonus and
  // malus. Zero disables the table.
  int pawn_history_weight = 0;
  // Multi-ply extension cap. When both this cap and the budget are positive,
  // a forcing move can receive up to this many extension plies. The forcing
  // count sums current check, move check, a single legal move at the node, and
  // singular transposition move status. Zero disables the experiment.
  int multi_extension_cap = 0;
  // Multi-ply extension budget. Total extension plies allowed along one
  // root-to-leaf path, tracked by a per-ply stack. Zero disables the
  // experiment.
  int multi_extension_budget = 0;
  // Fixed-point fractional late move reduction weight from 0 to 128. Zero
  // disables it. The unused hundredths of a ply from the LMR schedule
  // accumulate along the search path, and each full hundred adds one extra
  // ply of reduction to the current late move while keeping the remainder for
  // the child path. 64 uses the full schedule remainder and 128 doubles it.
  // The added ply obeys the normal LMR maximum reduction.
  int lmr_fractional_weight = 0;
  // Plan-conditioned search. Limits::plan supplies a bounded plan hint. Every
  // weight is zero by default, so searches without an opt-in keep their
  // policy. Plan-matched late quiet moves lose this many reduction plies,
  // clamped at zero. Non-plan late quiet moves take the extra reduction plies
  // when a plan hint is present and its confidence is at or below the
  // threshold. Plan moves also receive the ordering bonus in move scoring.
  int plan_lmr_matched_delta = 0;
  int plan_lmr_low_confidence_extra = 0;
  int plan_confidence_threshold = 500;
  int plan_order_bonus = 0;
};

// Optional search telemetry. A search fills these counters only when
// Limits::stats points at a Stats object; ordinary searches leave the pointer
// null and skip the bookkeeping. Nodes include quiescence nodes. Cutoffs count
// beta cutoffs found in the main move loop, separate from table cutoffs and
// pruning gates.
struct Stats {
  std::uint64_t nodes = 0;
  std::uint64_t quiescence_nodes = 0;
  std::uint64_t tt_probes = 0;
  std::uint64_t tt_hits = 0;
  std::uint64_t tt_cutoffs = 0;
  std::uint64_t cutoffs = 0;
  std::uint64_t first_move_cutoffs = 0;
  std::uint64_t null_move_attempts = 0;
  std::uint64_t null_move_successes = 0;
  std::uint64_t reverse_futility_attempts = 0;
  std::uint64_t reverse_futility_successes = 0;
  std::uint64_t probcut_attempts = 0;
  std::uint64_t probcut_successes = 0;
  std::uint64_t late_move_pruning_attempts = 0;
  std::uint64_t late_move_pruning_successes = 0;
  std::uint64_t futility_attempts = 0;
  std::uint64_t futility_successes = 0;
  std::uint64_t lmr_reductions = 0;
  std::uint64_t lmr_researches = 0;
  std::uint64_t qsearch_stand_pat_cutoffs = 0;
  std::uint64_t qsearch_delta_prunes = 0;
  std::uint64_t singular_attempts = 0;
  std::uint64_t singular_successes = 0;

  void add(const Stats& other) noexcept {
    nodes += other.nodes;
    quiescence_nodes += other.quiescence_nodes;
    tt_probes += other.tt_probes;
    tt_hits += other.tt_hits;
    tt_cutoffs += other.tt_cutoffs;
    cutoffs += other.cutoffs;
    first_move_cutoffs += other.first_move_cutoffs;
    null_move_attempts += other.null_move_attempts;
    null_move_successes += other.null_move_successes;
    reverse_futility_attempts += other.reverse_futility_attempts;
    reverse_futility_successes += other.reverse_futility_successes;
    probcut_attempts += other.probcut_attempts;
    probcut_successes += other.probcut_successes;
    late_move_pruning_attempts += other.late_move_pruning_attempts;
    late_move_pruning_successes += other.late_move_pruning_successes;
    futility_attempts += other.futility_attempts;
    futility_successes += other.futility_successes;
    lmr_reductions += other.lmr_reductions;
    lmr_researches += other.lmr_researches;
    qsearch_stand_pat_cutoffs += other.qsearch_stand_pat_cutoffs;
    qsearch_delta_prunes += other.qsearch_delta_prunes;
    singular_attempts += other.singular_attempts;
    singular_successes += other.singular_successes;
  }
};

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
  // Optional bounded plan hint used by the plan-conditioned Tuning weights.
  PlanContext plan{};
  // Engine-supplied search policy. Defaults keep policy-free behavior.
  Tuning tuning{};
  // Optional cheap skeleton evaluator used by the dual-eval gap gate.
  EvalFunction skeleton_eval = nullptr;
  // When set, the search resets and fills these counters. Null keeps ordinary
  // searches free of telemetry bookkeeping.
  Stats* stats = nullptr;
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

Result search(const position::Position& position, const Limits& limits,
              Evaluator evaluator, const InfoCallback& info = {});

}  // namespace trioxide::search
