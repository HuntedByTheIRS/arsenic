# Arsenic

Arsenic is the analysis and long-game engine. It is tuned for high depth, longer time controls, and stronger positional play, and it accepts the slower nodes per second that a fuller evaluation costs.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. This directory holds the values that make Arsenic play its own game:

```
include/arsenic/   engine headers, included as "arsenic/...hpp"
src/eval/          Arsenic evaluation weights
src/main.cpp       entry point and time values
tests/             engine tests
```

## Status

The engine speaks UCI through libtrioxide and searches with principal variation search, aspiration windows, a transposition table with static eval and age, null-move pruning, late move reductions and pruning, improving and declining pruning, ProbCut, singular extensions, staged move picking, check extensions, mate depth completion, static exchange ordering, and check and pin aware move generation. It supports Lazy SMP through the `Threads` option and optional Polyglot books through `OwnBook` and `BookFile`. Its evaluation scales the shared tapered terms for positional play: pawn-safe mobility with stronger rook and queen weights, placement weights, unscaled doubled and isolated pawn penalties, a larger bishop pair bonus, passed pawn king support and enemy king penalties, hanging piece penalties, king safety with an attacker-count penalty table, rook files, and tempo carry Arsenic weights. An exact king-and-pawn-versus-king table handles those endings, and cached pawn terms and tapered piece-square tables keep evaluation fast. Clock values reserve 30 ms of move overhead, split remaining time over 50 moves, credit 75% of the increment, use a 25-move horizon when the increment is at most 500 ms, and use a soft target with a hard cap at twice the target.

Search runs on a worker thread, so a GUI or match runner can send `stop` and `isready` while the engine is thinking and use `go infinite` for analysis. Search info reports depth, seldepth, score, nodes, nps, hashfull, and the principal variation, and the engine supports pondering through `go ponder`, `ponderhit`, and a `ponder` reply in `bestmove`.

The `EvalFile` string option defaults to `<embedded>`, the official NNUE network compiled into the binary. When loaded, `evaluate` uses the network instead of the handcrafted terms. Each thread keeps a warm `IncrementalEvaluator` bound to the active network and updates both perspective accumulators by board diff, so repeated positions avoid rebuilding from scratch; replacing or clearing the network forces a fresh bind. Version 5 networks use mirrored king buckets and a per-perspective Finny accumulator cache that refreshes through the cached board diff when a king changes bucket or mirror side. `<embedded>` reloads the compiled network, `<empty>` restores the handcrafted evaluation, a file with the SCENT magic loads a SCENT network with its own bounded concept residuals and incremental stack, and any other value loads a `.nnue` file produced by `tools/nnue/bullet_export.py` for a TROXNNUE v4 or v5 Bullet network or by legacy TROXNNUE v1/v2 tooling. `EvalConceptMask` disables named SCENT concepts and rejects unknown concept names, and `eval trace` prints the SCENT ledger or the handcrafted concept anchors. Changing an option stops any active search first.

## Build and run

From the repository root:

```bash
python3 build.py arsenic
./build/arsenic/arsenic
```

Use `python3 build.py --release --native arsenic` for strength and speed measurements. `python3 build.py test` builds and runs the tests.
