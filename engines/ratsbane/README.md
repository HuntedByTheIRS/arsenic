# Ratsbane

Ratsbane is the blitz and bullet engine. It is built to make fast, practical moves on short clocks. It spends less time on deep positional evaluation, uses cheaper search choices, and manages time tightly so it does not flag in bullet or low increment games.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. Its own code holds the values tuned for speed:

```
include/ratsbane/   engine headers, included as "ratsbane/...hpp"
src/eval/           Ratsbane evaluation weights
src/main.cpp        entry point and time values
tests/              engine tests
```

## Status

The engine speaks UCI through libtrioxide and searches with principal variation search, aspiration windows, a transposition table with static eval and age, null-move pruning, late move reductions and pruning, improving and declining pruning, ProbCut, singular extensions, staged move picking, check extensions, quiet checks in quiescence, mate depth completion, static exchange ordering, and check and pin aware move generation. It supports Lazy SMP through the `Threads` option and optional Polyglot books through `OwnBook` and `BookFile`. Its evaluation keeps default placement and king-endgame tables, lean piece values, half-strength doubled and isolated pawn penalties, safe mobility, passed-pawn and pawn-threat terms, and heavier king attack weights for sharp, direct play. Shared terms added for Arsenic stay at zero default in Ratsbane. Clock values reserve 10 ms of move overhead, split remaining time over 20 moves, credit the full increment, and use a soft target with a hard cap at twice the target.

Search runs on a worker thread, so a GUI or match runner can send `stop` and `isready` while the engine is thinking and use `go infinite` for analysis.

## Build and run

From the repository root:

```bash
./build.sh ratsbane
./build/ratsbane/ratsbane
```

Use `./build.sh --release --native ratsbane` when measuring speed. `./build.sh test` builds and runs the tests.
