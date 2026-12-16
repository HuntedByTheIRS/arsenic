<div align="center">

<img src="Arsenic_Logo.png" alt="Arsenic logo" width="220">

# Arsenic

**A two-engine chess project built on one shared C++23 core.**

[![Version](https://img.shields.io/badge/version-0.2.7-b4e61d?style=for-the-badge&labelColor=111111)](CHANGELOG.md)
[![Language](https://img.shields.io/badge/C%2B%2B-23-b4e61d?style=for-the-badge&labelColor=111111)](https://isocpp.org/)
[![Build](https://img.shields.io/badge/build-ninja-b4e61d?style=for-the-badge&labelColor=111111)](build.sh)
[![Milestone](https://img.shields.io/badge/milestone-0.2%20complete-b4e61d?style=for-the-badge&labelColor=111111)](ROADMAP.md)
[![License](https://img.shields.io/badge/license-BSD-b4e61d?style=for-the-badge&labelColor=111111)](LICENSE)

</div>

Arsenic is a chess engine project built around `libtrioxide`, a shared library for board state, move generation, search, evaluation, and UCI. Two engines sit on top of it and supply their own values:

| Engine       | Target                         | Style                                           |
| ------------ | ------------------------------ | ----------------------------------------------- |
| **Arsenic**  | Long time controls, high depth | Positional, fuller evaluation, stable clock use |
| **Ratsbane** | Blitz and bullet               | Lean values, fast decisions, tighter clock use  |

Both engines speak UCI and run on Linux. The build needs only bash, Ninja, and a C++23 compiler.

## Strength

Arsenic scored **8 wins, 12 draws, and 0 losses (70%, +147 Elo)** in a 20-game match at fixed depth 7 against Stockfish 19 limited to depth 2.

```
tools/match.py --a arsenic --b stockfish --games 20 --a-depth 7 --b-depth 2 --seed 11
```

That is the milestone 0.2 target, verified against the installed Stockfish 19 binary. The same harness also runs at fixed movetime through `tools/bench.sh`, between any two UCI engines, with opening book lines and PGN output.

## Features

- Alpha-beta search with principal variation search, aspiration windows, null-move pruning, late move reductions, check extensions, mate distance pruning, ordered quiescence with delta pruning, and repetition awareness.
- Move ordering with hash move, MVV-LVA captures, promotions, killer moves, and history heuristic.
- Transposition table with exact, lower, and upper bounds, depth-aware replacement, configurable size, and occupancy reporting.
- Tapered evaluation with pawn structure (doubled, isolated, passed), mobility, bishop pair, pawn shield, king attack pressure, and separate middlegame and endgame king tables.
- Magic bitboard sliding attacks, precomputed leaper tables, and perft coverage across standard test positions.
- Iterative deepening with time and node limits, cooperative stop, and pondering through `go ponder` and `ponderhit`.
- Per-engine time management with clock allocation from `wtime`, `btime`, `winc`, `binc`, `movestogo`, and `movetime`, plus a configurable move overhead.
- Full legal move generation, FEN parsing and writing, Zobrist hashing, and a UCI loop that answers `isready` during search.
- AddressSanitizer and UndefinedBehaviorSanitizer builds with one flag.
- Lichess bot launcher and a local match harness in `tools/`.

## Quick start

```bash
./build.sh --release --native
./build/arsenic/arsenic
```

The engine reads UCI from stdin:

```
uci
position startpos moves e2e4 e7e5
go movetime 1000
quit
```

Binaries land in `build/arsenic/arsenic` and `build/ratsbane/ratsbane`.

## UCI

Options advertised by both engines:

| Option          | Type  | Default                     | Notes                                                       |
| --------------- | ----- | --------------------------- | ----------------------------------------------------------- |
| `Hash`          | spin  | 16                          | Transposition table size in MB, 1 to 4096                   |
| `Move Overhead` | spin  | 30 (Arsenic), 10 (Ratsbane) | Milliseconds reserved for communication and process latency |
| `Ponder`        | check | false                       | Pondering support                                           |

Supported commands include `uci`, `isready`, `setoption`, `ucinewgame`, `position startpos|fen ... [moves ...]`, `stop`, `ponderhit`, `quit`, and `d` (prints the current FEN as `info string`).

`go` accepts `depth`, `nodes`, `movetime`, `wtime`, `btime`, `winc`, `binc`, `movestogo`, `infinite`, `ponder`, `searchmoves <moves...>`, and `perft <depth>`. Search `info` lines report `depth`, `score`, `seldepth`, `nodes`, `nps`, `hashfull`, and a principal variation. `bestmove` includes a `ponder` reply when one exists. `go perft` prints divide lines and a total node count.

## Build

`build.sh` generates `build/build.ninja` from the component `sub-build.sh` scripts, then runs Ninja. Debug is the default mode.

```bash
./build.sh                # debug build of everything
./build.sh --release      # release build
./build.sh --sanitizers   # AddressSanitizer + UndefinedBehaviorSanitizer
./build.sh --native       # add -march=native
./build.sh arsenic        # build only arsenic (and libtrioxide)
./build.sh ratsbane       # build only ratsbane (and libtrioxide)
./build.sh --check        # syntax and warning check only, builds nothing
./build.sh test           # build and run tests
./build.sh --check test   # check all code, then build and run tests
./build.sh -j8            # limit parallel jobs (also --jobs=8)
./build.sh clean          # remove build/
```

Flags combine: `./build.sh --release --native ratsbane`, `./build.sh --sanitizers test`. Use `EXTRA_CXXFLAGS` and `EXTRA_LDFLAGS` for one-off flags, and `CXX=clang++` to switch compilers.

## Match harness

`tools/match.py` runs UCI games between two engines using only the Python standard library. It handles legality, mate, stalemate, threefold repetition, the fifty-move rule, insufficient material, move limits, crashes, timeouts, and illegal moves, and it reports score and Elo.

```bash
tools/match.py --a arsenic --b stockfish --games 10 --a-movetime 150 --b-depth 2
tools/match.py --a arsenic --b ratsbane --games 2 --a-movetime 100 --b-movetime 100
tools/bench.sh --engine=arsenic --games 10 --movetime 150
```

See [tools/README.md](tools/README.md) for the full option list.

## Lichess bot

`tools/lichess.sh` downloads lichess-bot into `tools/lichess-bot`, installs its Python dependencies in a local virtual environment, builds the release binary if it is missing, writes `tools/lichess-config.yml` from `LICHESS_API_KEY`, and starts the bot. Use `--bot=arsenic` or `--bot=ratsbane` to pick the engine. `--setup-bot` checks the token account and upgrades it to a Lichess bot account after a confirmation prompt; the upgrade is irreversible. The generated config and downloaded repository stay out of git.

```bash
export LICHESS_API_KEY=...
tools/lichess.sh                 # Arsenic (default)
tools/lichess.sh --bot=ratsbane  # Ratsbane instead
tools/lichess.sh --setup         # prepare files and config without connecting
tools/lichess.sh --setup-bot     # upgrade the account, with confirmation
```

## Project layout

```
build.sh                 top-level build entry point
buildstd/                shell plumbing sourced by build.sh
libtrioxide/             shared core library
  include/trioxide/      public headers
  attack/ evaluation/    attack tables and tapered evaluation
  fen/ movegen/ perft/   FEN, move generation, perft verification
  position/ search/ tt/  board state, search, transposition table
  time/ uci/ util/       clock allocation, UCI protocol, helpers
  zobrist/ tests/        hashing and unit tests
engines/
  arsenic/               depth and long-time-control engine
  ratsbane/              blitz and bullet engine
tools/                   match harness, benchmark, lichess launcher
STYLEGUIDE.md            code and file conventions
ROADMAP.md               milestones and current progress
```

## Documentation

- [CHANGELOG.md](CHANGELOG.md): what changed in each release.
- [ROADMAP.md](ROADMAP.md): milestones, including the completed 0.2 target of beating Stockfish at depth 2.
- [STYLEGUIDE.md](STYLEGUIDE.md): naming, layout, and formatting rules.
- [CONTRIBUTING.md](CONTRIBUTING.md): build system rules and contribution workflow.
- [tools/README.md](tools/README.md): match harness, benchmark, and Lichess bot usage.

## License

BSD3. See [LICENSE](LICENSE).
