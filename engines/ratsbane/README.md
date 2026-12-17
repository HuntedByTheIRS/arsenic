# Ratsbane

Ratsbane is the experimental research engine. It starts from Arsenic's current evaluation profile and layers candidate changes on top, so an idea can be measured before Arsenic adopts it. It keeps Arsenic's clock policy for fair comparisons. Blitz and bullet play belongs to Arsenic on Lichess.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. Its own code holds the baseline profile and the experimental knobs:

```
include/ratsbane/   engine headers, included as "ratsbane/...hpp"
src/eval/           experimental evaluation profile and runtime scales
src/main.cpp        entry point, experiment options, and time values
tests/              engine tests
experiments.json    SPSA configuration for the experimental options
```

## Status

Ratsbane searches with the same libtrioxide search as Arsenic: principal variation search, aspiration windows, a transposition table with static eval and age, null-move pruning, late move reductions and pruning, improving and declining pruning, ProbCut, singular extensions, staged move picking, check extensions, mate depth completion, static exchange ordering, and check and pin aware move generation. It supports Lazy SMP through `Threads` and optional Polyglot books through `OwnBook` and `BookFile`.

The default evaluation starts from Arsenic's material, placement, mobility, pawn, king, and threat values. Six experimental scales are then applied and exposed as UCI spin options, so matches and SPSA runs can sweep them without rebuilding. The defaults are a bold candidate, not a settled profile. Setting every scale to 100 and `Tempo Bonus` to 12 recovers the Arsenic baseline.

| Option                     | Default | Range   | Effect                                        |
| -------------------------- | ------- | ------- | --------------------------------------------- |
| `King Attack Scale`        | 150     | 25-300  | Percent scaling of enemy attacks on the king  |
| `King Attack Stack Scale`  | 200     | 0-400   | Percent scaling of stacked king attackers     |
| `Mobility Scale`           | 125     | 0-250   | Percent scaling of pawn-safe mobility         |
| `Passed Pawn Scale`        | 150     | 0-300   | Percent scaling of passed pawn bonuses        |
| `Hanging Piece Scale`      | 150     | 0-300   | Percent scaling of undefended piece penalties |
| `Tempo Bonus`              | 14      | -50-100 | Flat side-to-move bonus in centipawns         |

Setting an option stops any active search before updating the parameters. Invalid values are ignored.

The defaults are about 55 Elo below Arsenic at depth 5 on the 400-opening suite. Treat that as the cost of the unproven candidate, not as a target. Use it as a starting point for experiments and compare every candidate against Arsenic at the same clock and thread count.

## Experiments

Run a quick SPSA sweep against Arsenic with the bundled config:

```bash
tools/spsa.py --config engines/ratsbane/experiments.json \
  --engine build/ratsbane/ratsbane --baseline build/arsenic/arsenic \
  --runner fastchess --tc 3+0.03 --rounds 50
```

Pass the parameters directly in a UCI session:

```
setoption name King Attack Scale value 165
setoption name King Attack Stack Scale value 250
position startpos
go movetime 1000
```

New ideas should be tried here first, measured against Arsenic with paired openings at the same Hash, Threads, and clock, then promoted to Arsenic only when the result holds at real clocks.

## Build and run

From the repository root:

```bash
./build.sh ratsbane
./build/ratsbane/ratsbane
```

Use `./build.sh --release --native ratsbane` for strength measurements. `./build.sh test` builds and runs the tests.
