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

The engine speaks UCI through libtrioxide and searches with principal variation search, aspiration windows, a transposition table, null-move pruning, late move reductions, check extensions, and ordered quiescence. Its evaluation scales the shared tapered terms for positional play: placement weights and mobility are raised, pawn structure and king safety are weighted higher than by default, and passed pawns keep a moderate bonus. Clock values reserve 30 ms of move overhead, split remaining time over 30 moves, and credit 75% of the increment.

Search runs on a worker thread, so a GUI or match runner can send `stop` and `isready` while the engine is thinking and use `go infinite` for analysis. Search info reports depth, seldepth, score, nodes, nps, hashfull, and the principal variation, and the engine supports pondering through `go ponder`, `ponderhit`, and a `ponder` reply in `bestmove`.

## Build and run

From the repository root:

```bash
./build.sh arsenic
./build/arsenic/arsenic
```

Use `./build.sh --release --native arsenic` for strength and speed measurements. `./build.sh test` builds and runs the tests.
