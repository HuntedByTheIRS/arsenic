<div align="center">

<img src="Arsenic_Logo.png" alt="Arsenic logo" width="220">

# Arsenic

**A two-engine chess project built on one shared C++23 core.**

[![Version](https://img.shields.io/badge/version-0.1.8-b4e61d?style=for-the-badge&labelColor=111111)](CHANGELOG.md)
[![Language](https://img.shields.io/badge/C%2B%2B-23-b4e61d?style=for-the-badge&labelColor=111111)](https://isocpp.org/)
[![Build](https://img.shields.io/badge/build-ninja-b4e61d?style=for-the-badge&labelColor=111111)](build.sh)
[![License](https://img.shields.io/badge/license-MIT-b4e61d?style=for-the-badge&labelColor=111111)](LICENSE)

</div>

Arsenic is a chess engine project built around `libtrioxide`, a shared library for board state, move generation, search, evaluation, and UCI. Two engines sit on top of it and supply their own values:

| Engine | Target | Style |
| --- | --- | --- |
| **Arsenic** | Long time controls, high depth | Positional, heavier placement weights |
| **Ratsbane** | Blitz and bullet | Lean values, fast decisions |

Both engines speak UCI and run on Linux. The build needs only bash, Ninja, and a C++23 compiler.

## Features

- Full legal move generation with perft coverage across standard test positions.
- Alpha-beta search with quiescence, iterative deepening, time and node limits, and cooperative stop.
- Asynchronous UCI loop: `isready` answers during search, `stop` returns a legal move, and `go ponder` waits for `ponderhit`.
- Clock allocation from `wtime`, `btime`, `winc`, `binc`, `movestogo`, and `movetime`.
- Zobrist hashing and FEN parsing and writing.
- AddressSanitizer and UndefinedBehaviorSanitizer builds with one flag.
- Lichess bot launcher included in `tools/`.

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
  attack/ bitboard/      attack maps, bitboard operations
  evaluation/            evaluation framework
  fen/ movegen/          FEN and move generation
  perft/ position/       perft verification and board state
  search/ time/ tt/      search, clock allocation, transposition table
  uci/ util/ zobrist/    UCI protocol, helpers, hashing
  tests/                 unit tests
engines/
  arsenic/               depth and long-time-control engine
  ratsbane/              blitz and bullet engine
tools/                   helper scripts
STYLEGUIDE.md            code and file conventions
ROADMAP.md               milestones and current progress
```

## Documentation

- [CHANGELOG.md](CHANGELOG.md): what changed in each release.
- [ROADMAP.md](ROADMAP.md): milestones, including the 0.2 target of beating Stockfish at depth 2.
- [STYLEGUIDE.md](STYLEGUIDE.md): naming, layout, and formatting rules.
- [CONTRIBUTING.md](CONTRIBUTING.md): build system rules and contribution workflow.

## License

MIT. See [LICENSE](LICENSE).
