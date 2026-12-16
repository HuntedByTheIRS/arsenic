# Tools

## Match harness

`tools/match.py` runs a UCI match between two engines. It uses only the Python
standard library: a compact board handles legality, mate, stalemate,
threefold repetition, the fifty-move rule, insufficient material, and a move
limit. It sends `uci`, `isready`, `ucinewgame`, `position`, and `go`, and it
counts engine crashes, timeouts, and illegal moves as losses for the engine
that failed.

Engine arguments accept an executable path, `arsenic` or `ratsbane` (the
release binary under `build/`), or `stockfish` (from `STOCKFISH`, `PATH`, or
common install locations).

```bash
tools/match.py --a arsenic --b stockfish --games 10 --a-movetime 150 --b-depth 2
tools/match.py --a build/arsenic/arsenic --b build/ratsbane/ratsbane \
  --games 2 --a-movetime 100 --b-movetime 100
tools/match.py --list-openings
```

Colors alternate with A white on odd games. By default a set of built-in
openings is used; `--openings FILE` reads one opening per line (a UCI move
sequence, optionally prefixed by a name, or a FEN string), and `--seed N`
shuffles the order. Search controls are per engine: `--a-movetime` or
`--a-depth`, and `--b-movetime` or `--b-depth`. Stockfish defaults to depth 2
and other engines default to 200 ms per move. `--pgn FILE` writes the games,
and `--help` lists every option.

The summary reports games, wins, draws, losses, score percentage, and an Elo
difference from the logistic formula with a 400 scale. A 0% or 100% score has
no finite Elo estimate, and the summary says so.

## Benchmark

`tools/bench.sh` builds the selected release binary when it is missing and
runs it against Stockfish at depth 2. Defaults are Arsenic, 10 games, and
150 ms per move.

```bash
tools/bench.sh
tools/bench.sh --engine=ratsbane --games=4 --movetime=100
tools/bench.sh --pgn /tmp/bench.pgn
```

Extra arguments are passed through to `tools/match.py`.

## Lichess bot

`tools/lichess.sh` runs the Lichess bot setup documented in the top-level
README.
