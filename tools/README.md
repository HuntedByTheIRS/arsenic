# Tools

## Match harness

`tools/match.py` runs a UCI match between two engines. It uses only the Python
standard library: a compact board handles legality, mate, stalemate,
threefold repetition, the fifty-move rule, insufficient material, and a move
limit. It sends `uci`, `isready`, `ucinewgame`, `position`, and `go`, and it
counts engine crashes, timeouts, illegal moves, and clock losses as losses for
the engine that failed.

Engine arguments accept an executable path, `arsenic` or `ratsbane` (the
release binary under `build/`), or `stockfish`. Stockfish resolves from
`STOCKFISH`, then executable `stockfish*` files in
`~/.local/share/org.encroissant.app/engines/stockfish/`, then `PATH`, then
common install locations such as `/usr/local/bin/stockfish` and
`/usr/bin/stockfish`.

```bash
tools/match.py --a arsenic --b stockfish --games 10 --a-movetime 150 --b-depth 2
tools/match.py --a arsenic --b stockfish --games 2 --a-tc 5+0.05 --b-tc 5+0.05
tools/match.py --a build/arsenic/arsenic --b build/ratsbane/ratsbane \
  --games 2 --a-movetime 100 --b-movetime 100
tools/match.py --list-openings
```

Colors alternate with A white on odd games. By default 55 built-in openings
are used, covering 1.e4, 1.d4, and flank systems. `tools/openings.txt` holds a
larger 59-line opening file for the same runner.

```bash
tools/match.py --a arsenic --b stockfish --games 8 --openings tools/openings.txt --seed 7
```

`--openings FILE` reads one opening per line. A line is a UCI move sequence,
optionally prefixed by a name (`italian: e2e4 e7e5 ...` or `italian e2e4 ...`),
or a FEN string. Blank lines and lines starting with `#` are ignored. Every
loaded opening is validated against the board before the first game starts.
`--seed N` shuffles the order.

Search controls are per engine. Choose one of `--a-movetime MS` or
`--a-depth N` or `--a-tc SECONDS+INCREMENT`, and one of the matching `--b-*`
options. Combining two controls for the same engine is an error. Defaults are
depth 2 for Stockfish and movetime 200 ms for other engines. Stockfish accepts
clocks like any other engine.

`--a-option NAME=VALUE` and `--b-option NAME=VALUE` are repeatable and send
`setoption name NAME value VALUE` after `uci` and before `isready`. They set
engine options such as `Hash`, `Move Overhead`, or `Threads` without editing
the engine.

Clock matches send `go wtime <ms> btime <ms> winc <ms> binc <ms>` with the
remaining time for both sides. The runner measures each move, subtracts it
from the mover's clock, adds the increment, and flags a loss on time when the
clock falls more than 100 ms below zero. `--pgn FILE` writes the games, and
`--help` lists every option.

`--parallel N` runs up to N games at once, each with its own pair of engine
subprocesses, and defaults to 1. Opening assignment stays tied to the game
number and the `--seed` shuffle happens once before games start, so a fixed
depth match produces the same results whether it runs with `--parallel 1` or
`--parallel 4`. Per-game output lines and PGN entries are emitted in game
order even when games finish out of order. Ctrl-C cancels pending games and
closes the engine processes.

The summary reports games, wins, draws, losses, score percentage, and an Elo
difference from the logistic formula with a 400 scale. A 0% or 100% score has
no finite Elo estimate, and the summary says so. It also prints a Wilson
score confidence interval and the matching Elo confidence interval at
`--confidence LEVEL` (default 0.95), with the error margin in percentage
points and Elo. Intervals report `-inf` or `+inf` when an endpoint has no
finite Elo. Engine failures are listed after the summary.

## A/B helper

`tools/ab.py` runs the same harness as a fixed paired test between a candidate
and a baseline engine. Defaults are 110 games at depth 5, seed 11, the 55
built-in openings, and `--parallel` set to the smaller of 4 and the CPU count.
Each opening is played twice with colors swapped. Output and PGN options pass
through to `tools/match.py`, and the summary includes score and Elo confidence
intervals.

```bash
tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline
tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline \
  --games 40 --depth 6 --parallel 4
tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline \
  --movetime 100 --pgn /tmp/ab.pgn
```

`--candidate-option NAME=VALUE` and `--baseline-option NAME=VALUE` are
repeatable and pass through as `--a-option` and `--b-option`. Use `--movetime`
or `--tc` instead of `--depth` to change the search control.

## Tactics checker

`tools/tactics.py` runs 19 known tactical positions through a UCI engine. The
set covers mates in one and two, back-rank mates, forks, skewers, hanging
pieces, a pin, and promotion. Each position lists an expected move, and mate
or centipawn score checks where they apply.

```bash
tools/tactics.py --engine arsenic
tools/tactics.py --engine arsenic --depth 8
tools/tactics.py --engine stockfish --depth 12
tools/tactics.py --engine arsenic --movetime 500
tools/tactics.py --list
```

The engine argument accepts the same values as `tools/match.py`. Without
`--movetime` the checker searches to depth 8. It prints PASS or FAIL per
position with the returned move and score, then a summary line. The exit code
is 0 when all positions pass and 1 otherwise.

## Benchmark

`tools/bench.sh` builds the selected release binary when it is missing and
runs it against Stockfish at depth 2. Defaults are Arsenic, 10 games, and
150 ms per move.

```bash
tools/bench.sh
tools/bench.sh --engine=ratsbane --games=4 --movetime=100
tools/bench.sh --tc 5+0.05 --games 2
tools/bench.sh --pgn /tmp/bench.pgn
```

`--tc SEC+INC` replaces the default movetime and depth with UCI clocks for
both engines. Extra arguments are passed through to `tools/match.py`, so
`--parallel 4`, `--confidence 0.9`, and `--a-option Hash=32` work here too.

## Lichess bot

`tools/lichess.sh` runs the Lichess bot setup documented in the top-level
README.
