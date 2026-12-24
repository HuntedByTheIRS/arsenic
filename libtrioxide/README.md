# libtrioxide

Shared C++23 library for the Arsenic and Ratsbane chess engines. Both engines link against it and supply their own evaluation profiles and engine-specific options.

libtrioxide owns the parts that should behave the same everywhere: board representation, FEN parsing, move generation, perft, attack lookups, transposition tables, zobrist hashing, evaluation plumbing, search, and the UCI loop. Engine directories hold the values passed into those pieces.

## Status

The library covers milestone 0.4 progress: board state with an incrementally maintained inline Zobrist key and accessors, FEN parsing and writing, move encoding, inline magic and BMI2 PEXT attack lookup, check and pin aware legal move generation with count-only perft leaves, perft, a concurrent packed 4-way transposition table with bound flags, static evaluation, generation age, and a PV flag, staged move picking with hash move, MVV-LVA, static exchange evaluation, killers, countermoves, and history, an alpha-beta search with PVS, aspiration windows, null-move pruning, late move reductions and pruning, improving and declining flags, ProbCut, singular extensions, check extensions, Lazy SMP threads with aggregated node counts, soft and hard time budgets, mate depth completion, repetition awareness, 50-move and insufficient-material draws, ordered quiescence, and a tapered evaluation with pawn structure, rook files, outposts, mobility, king safety, attacker-count penalties, bishop pair, passed pawn king support, hanging piece penalties, pawn storm, blockade, pawn island, king front, tapered tempo, and scale terms, exact king-and-pawn-versus-king lookup, cached pawn and tapered piece-square tables, and separate middlegame and endgame king tables. Runtime SIMD dispatch selects scalar, SSE4.1, AVX2, or NEON NNUE kernels from the detected CPU features. The UCI loop runs search on a worker thread, supports pondering, `go mate`, `go searchmoves`, `go perft`, `eval trace`, `bench`, options for `Hash`, `Threads`, `Move Overhead`, `UCI_ShowWDL`, `OwnBook`, and `BookFile`, optional Polyglot opening book probing, and a configurable time allocator with a short-increment horizon.

All APIs live under `trioxide::<subsystem>::*`; shared types are in `trioxide::types`.

Current headers:

- `include/trioxide/types.hpp`: `Bitboard`, `Key`, `Score`, `Depth`, `Color`, `PieceType`, `Piece`, `CastlingRight`, `Square`, and square and piece helpers (namespace `trioxide::types`).
- `include/trioxide/bitboard.hpp`: file and rank masks, `square_bb`, `test`, `set`, `clear`, `toggle`, `empty`, `popcount`, `lsb`, `msb`, `pop_lsb`, `pop_msb`, `more_than_one`, `is_single` (namespace `trioxide::bitboard`).
- `include/trioxide/position.hpp`: `Position` with piece bitboards, inline occupancy and accessors, side to move, castling rights, en passant square, move clocks, `apply_move`, `apply_move_no_key` for key-free paths, and an incrementally maintained `key()` (namespace `trioxide::position`).
- `include/trioxide/fen.hpp`: `kStartFen`, `parse_fen`, and `to_fen` (namespace `trioxide::fen`).
- `include/trioxide/move.hpp`: packed `Move` encoding, `MoveFlags`, promotion and special move flags (namespace `trioxide::move`).
- `include/trioxide/attack.hpp`: inline pawn, knight, king, bishop, rook, and queen attacks with magic and BMI2 PEXT tables, `attackers_to`, `is_attacked`, and `is_in_check` (namespace `trioxide::attack`).
- `include/trioxide/movegen.hpp`: `generate_pseudo_legal`, check and pin aware `generate_legal`, and popcount-based `count_legal` for quiet moves, captures, castling, en passant, and promotions (namespace `trioxide::movegen`).
- `include/trioxide/perft.hpp`: `perft` node counter using count-only legal generation at leaves (namespace `trioxide::perft`).
- `include/trioxide/evaluation.hpp`: `TaperedValue`, `Parameters` for material, piece-square tables, rook files, outposts, pawn structure, pawn-safe mobility, bishop pair, king shield, king attack weights and attacker-count penalties, passed pawn terms, hanging pieces, overloaded-defender penalties, pawn storm, blockade, pawn island, king front, tapered tempo, evaluation scale, and tempo, plus `make_table_from_view`, `default_parameters`, `evaluate`, `Concept`, `kConceptCount`, `kConceptNames`, `ConceptBreakdown`, `evaluate_breakdown`, `evaluate_skeleton`, `clear_caches`, `parameter_cache_tag`, and `probe_kpk` for the exact king-and-pawn lookup (namespace `trioxide::evaluation`).
- `include/trioxide/nnue.hpp`: `Network`, `Accumulator`, `IncrementalEvaluator`, `feature_index`, king bucket helpers, `reset_accumulator`, `add_piece`, `remove_piece`, `update_accumulator`, quantized `evaluate`, dual-perspective `evaluate_dual`, `serialize`, `deserialize`, `save`, `load`, `embedded_bytes`, and `load_embedded` for the TROXNNUE v5 format with v4, v2, and v1 compatibility (namespace `trioxide::nnue`). Version 4 uses Bullet-style dual-perspective SCReLU evaluation with material output buckets. Version 5 adds configurable mirrored king buckets indexed per perspective and a Finny accumulator cache for cheap king bucket refreshes. Accumulator and output kernels dispatch at runtime across scalar, SSE4.1, AVX2, and NEON implementations, and `IncrementalEvaluator` keeps both perspective accumulators warm across positions. `build.py` downloads the official network, verifies its SHA-256, and links its bytes into libtrioxide through a generated source file.
- `include/trioxide/simd.hpp`: CPU feature detection (`Features`), ISA selection (`Isa`, `detect_features`, `features`, `select_isa`, `active_isa`), and ISA names (namespace `trioxide::simd`). `TRIOXIDE_SIMD_ISA` can force `scalar`, `sse41`, `avx2`, or `neon` when the CPU supports it.
- `include/trioxide/search.hpp`: `EvalFunction`, `Tuning` policy values for pruning, reductions, ordering, defensive skepticism, correction, continuation correction, and pawn-conditioned history, multi-ply extensions, fractional LMR, plan-conditioned reductions, and the dual-eval gap gate, `Limits` with depth, node, time, thread count, stop flag, ponderhit flag, optional plan and stats pointers, root `search_moves`, game `history_keys`, `Info`, `Result`, hash table controls, `evaluate_exchange`, and iterative deepening search with quiescence, SEE ordering, staged move picking, ProbCut, singular extensions, pruning, draw detection, mate depth completion, and Lazy SMP (namespace `trioxide::search`).
- `include/trioxide/tt.hpp`: concurrent transposition table `Bound`, `Probe` with static evaluation and PV flag, `set_hash_size`, `clear`, `new_generation`, `hashfull_permille`, `probe`, and `store` (namespace `trioxide::tt`).
- `include/trioxide/time.hpp`: `Clock`, `Values` with move overhead and an `increment_moves` horizon, and `allocate` and `allocate_budget` for soft and hard move-time budgets from remaining time, increment, moves to go, or fixed move time (namespace `trioxide::time`).
- `include/trioxide/book.hpp`: Polyglot opening book loading, position hashing, move decoding, legal move validation, and deterministic or weighted selection (namespace `trioxide::book`).
- `include/trioxide/uci.hpp`: `EngineInfo` with per-engine time values, optional extra spin and string options, an optional skeleton evaluator, and an optional `on_eval_trace` handler, `SpinOption`, `StringOption`, `move_to_uci`, `parse_uci_move`, and `run` for the UCI command loop with `go` limits, `searchmoves`, `go perft`, `benchstats`, `eval trace`, options including `Hash`, `Threads`, `UCI_ShowWDL`, `OwnBook`, and `BookFile`, Polyglot book probing, info lines with optional WDL, and worker-thread search (namespace `trioxide::uci`).
- `include/trioxide/plan.hpp`: option-space planner with `GoalKind`, `PlanOption`, `PlanMove`, `options`, `remaining_distance`, and `advancing_moves` for outposts, open files, passed pawns, and king attacks (namespace `trioxide::plan`).
- `include/trioxide/prophet.hpp`: Search Prophet criticality features and `Model` for loading exported `.sprp` inference weights (namespace `trioxide::prophet`).
- `include/trioxide/zobrist.hpp`: inline piece, castling, en passant, and side keys plus `compute_key` (namespace `trioxide::zobrist`).
- `include/trioxide/util.hpp`: `split_fields` and `parse_unsigned` (namespace `trioxide::util`).
- `include/trioxide/version.hpp`: library name and version (namespace `trioxide::util`).

## Usage

```cpp
#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/zobrist.hpp"

using namespace trioxide::types;
using namespace trioxide::bitboard;
using namespace trioxide::fen;
using namespace trioxide::zobrist;

const auto position = parse_fen(kStartFen);
Bitboard occupied = square_bb(Square::E4) | square_bb(Square::D4);
while (occupied != 0) {
  const Square sq = pop_lsb(occupied);
  // use sq
}
if (position.has_value()) {
  const Key key = compute_key(*position);
}
```

Headers are included as `"trioxide/...hpp"` and live under `include/trioxide/`. Place new code in the topic directory that matches its job. Do not add catch-all files.

## Directories

```
attack/        precomputed attack tables and check detection
book/          Polyglot opening book reading and selection
evaluation/    evaluation framework and terms
fen/           FEN parsing and writing
movegen/       legal and pseudo-legal move generation
nnue/          quantized NNUE network format and inference
perft/         move generation verification
plan/          option-space planner and plan-advancing moves
position/      board state
prophet/       Search Prophet feature extraction and model inference
search/        search
simd/          CPU feature detection and runtime ISA selection
tests/         unit tests
time/          clock allocation and budgets
tt/            transposition table
uci/           UCI protocol
util/          small shared helpers
zobrist/       zobrist keys
```

## Build and tests

Build from the repository root:

```bash
python3 build.py --check test   # warning check plus tests
python3 build.py test           # build and run tests
python3 build.py                # debug build
python3 build.py --release      # release build
```

Style and naming rules are in [STYLEGUIDE.md](../STYLEGUIDE.md).
