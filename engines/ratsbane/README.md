# Ratsbane

Ratsbane is the blitz and bullet engine. It is built to make fast, practical moves on short clocks. It spends less time on deep positional evaluation, uses cheaper search choices, and manages time tightly so it does not flag in bullet or low increment games.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. Its own code holds the values and heuristics tuned for speed:

```
include/ratsbane/   engine headers, included as "ratsbane/...hpp"
search-values/      time-sensitive search parameters
src/attack/         fast attack and pressure checks
src/eval/           lightweight evaluation terms
src/sacrifice/      sacrifice and material balance heuristics for fast play
src/time/           clock and time management
src/main.cpp        entry point
tests/              engine tests
```

## Status

The engine speaks UCI through libtrioxide and replies to `go` with a searched move using iterative deepening alpha-beta search and quiescence. Its evaluation module supplies Ratsbane values: leaner piece values and flatter piece-square tables. Basic clock handling uses the shared time allocator with `movetime` and `wtime`/`btime`/`movestogo` budgets. Search runs on a worker thread, so a GUI or match runner can send `stop` and `isready` while the engine is thinking and use `go infinite` for analysis. The dedicated time, attack, and sacrifice modules will be added next.

## Build and run

From the repository root:

```bash
./build.sh ratsbane
./build/ratsbane/ratsbane
```

Use `./build.sh --release --native ratsbane` when measuring speed. `./build.sh test` builds and runs the tests.
