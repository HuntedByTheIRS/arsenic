# Arsenic

Arsenic is the analysis and long-game engine. It is tuned for high depth, longer time controls, and stronger positional play, and it accepts the slower nodes per second that a fuller evaluation costs.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. This directory holds the values and modules that make Arsenic play its own game:

```
include/arsenic/   engine headers, included as "arsenic/...hpp"
search-values/     search parameters and pruning margins
src/attack/        attacking and pressure heuristics
src/eval/          evaluation terms and weights
src/main.cpp       entry point
tests/             engine tests
```

## Status

The engine speaks UCI through libtrioxide and replies to `go` with a searched move using iterative deepening alpha-beta search and quiescence. Its evaluation module supplies Arsenic values: piece values and piece-square tables that weight placement higher. Basic clock handling uses the shared time allocator with `movetime` and `wtime`/`btime`/`movestogo` budgets. Search runs on a worker thread, so a GUI or match runner can send `stop` and `isready` while the engine is thinking and use `go infinite` for analysis. Search info reports nodes and nps, and the engine supports pondering through `go ponder`, `ponderhit`, and a `ponder` reply in `bestmove`. The attack and search-value modules will be added next.

## Build and run

From the repository root:

```bash
./build.sh arsenic
./build/arsenic/arsenic
```

Use `./build.sh --release --native arsenic` for strength and speed measurements. `./build.sh test` builds and runs the tests.
