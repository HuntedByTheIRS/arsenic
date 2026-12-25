<div align="center">

<img src="Arsenic_Logo.png" alt="Arsenic logo" width="220">

# Arsenic

**A post-modern competitive chess engine built on one shared C++23 core.**

[![Version](https://img.shields.io/badge/version-0.6.3-b4e61d?style=for-the-badge&labelColor=111111)](CHANGELOG.md)
[![Language](https://img.shields.io/badge/C%2B%2B-23-b4e61d?style=for-the-badge&labelColor=111111)](https://isocpp.org/)
[![Build](https://img.shields.io/badge/build-ninja-b4e61d?style=for-the-badge&labelColor=111111)](build.py)
[![Milestone](https://img.shields.io/badge/milestone-0.6%20in%20progress-b4e61d?style=for-the-badge&labelColor=111111)](ROADMAP.md)
[![License](https://img.shields.io/badge/license-BSD-b4e61d?style=for-the-badge&labelColor=111111)](LICENSE)

</div>

Arsenic is a post-modern competitive chess engine built around `libtrioxide`, a shared library for board state, move generation, search, evaluation, and UCI. It aims to compete at the highest engine level, and all improvements from here are focused on making it genuinely competitive against other engines. Two engines sit on top of the library and supply their own values:

| Engine       | Target                         | Style                                                            |
| ------------ | ------------------------------ | ---------------------------------------------------------------- |
| **Arsenic**  | Highest-level competitive play | Post-modern search and evaluation with NNUE and stable clock use |
| **Ratsbane** | Research and experiments       | Arsenic baseline plus runtime experimental scales                |

Both engines speak UCI. The build scripts run on Windows, macOS, and Linux with Python 3, Ninja, and a C++23 compiler. The NNUE network download and embedded source generation use the Python standard library, so no extra download tools are needed.

Ratsbane is the lab engine. It mirrors Arsenic's handcrafted evaluation baseline and layers experimental knobs on top, so an idea can be measured before Arsenic adopts it. Ratsbane does not use the embedded NNUE evaluation. Its defaults are deliberately untuned, and every knob is a UCI spin option for SPSA and A/B runs. See [engines/ratsbane/README.md](engines/ratsbane/README.md).

## At a glance

| Metric               | Value                                                                                                                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Peak search speed    | 4.66M NPS single-threaded and 35.6M NPS with 8 threads in a 1 s startpos search                                                                                                          |
| Average search speed | 4.37M NPS single-threaded and 30.7M NPS with 8 threads (`bench 8`, 12 positions; median of 3 runs)                                                                                         |
| Peak depth           | 15 plies single-threaded and 17 plies with 8 threads in a 1 s startpos search                                                                                                            |
| Estimated Elo        | About 2300 to 2400 rated on Lichess blitz and rapid. This is a rough estimate; see the [Arsenic_BOT profile](https://lichess.org/@/Arsenic_BOT) for a more current rating, which may lag |
| Latest Elo gain      | +136.0 Elo for the promoted TROXNNUE v5 network over the previous snapshot 811 network in 800 games at 10+0.1 STC (68.6%; 95% CI +118.7 to +153.8) and +168.4 Elo in 100 games at 60+0.6 LTC (72.5%; 95% CI +121.9 to +221.3)     |
| Current NNUE network | TROXNNUE v5, 512 hidden, 8 output buckets, 4 king buckets, 3,163,236 bytes, fine-tuned from the 42M-position v5 base on 9.3M teacher-labelled positions (official embedded network) |
| Multithreading       | `bench 8` runs in 0.30 s at 1 thread and 0.12 s at 8 threads (2.48x), reaching 17 plies instead of 15 in a 1 s startpos search                                                           |

## Strength

Against Stockfish 19 at fixed depth 5, Arsenic scored **72.0% (+164 Elo)** in 400 games against Stockfish depth 2, and **56.2% (+44 Elo)** in 200 games against Stockfish depth 3. With the promoted snapshot 811 network at depth 7, it scored **95.8% (+541 Elo)** over 200 games against Stockfish depth 2, **86.0% (+315 Elo)** over 200 games against Stockfish depth 4, and **58.0% (+56 Elo)** over 400 games against Stockfish depth 6. The promoted TROXNNUE v5 network scored **68.6% (+136.0 Elo)** over 800 games at 10+0.1 STC and **72.5% (+168.4 Elo)** over 100 games at 60+0.6 LTC against the previous snapshot 811 network. All matches used `tools/openings_random.txt`.

Ratsbane single-threaded `bench 12` runs at 3.05M NPS on the development machine with the cached evaluation, up from 2.87M in 0.3.9.

```
tools/match.py --a arsenic --b stockfish --games 400 --a-depth 5 --b-depth 2 --openings tools/openings_random.txt
tools/match.py --a arsenic --b stockfish --games 200 --a-depth 5 --b-depth 3 --openings tools/openings_random.txt
tools/match.py --a arsenic --b stockfish --games 200 --a-depth 7 --b-depth 2 --openings tools/openings_random.txt
tools/match.py --a arsenic --b stockfish --games 200 --a-depth 7 --b-depth 4 --openings tools/openings_random.txt
tools/match.py --a arsenic --b stockfish --games 400 --a-depth 7 --b-depth 6 --openings tools/openings_random.txt
```

The same harness runs fixed depth, movetime, or full clock time controls between any two UCI engines, with parallel games, confidence intervals, SPRT, and PGN output.

## Features

- Alpha-beta search with principal variation search, aspiration windows, null-move pruning, tuned late move reductions over quiet and noisy moves, late move pruning, futility and reverse futility pruning, improving and declining flags, ProbCut, singular extensions, check extensions, mate depth completion, mate distance pruning, SEE-ordered quiescence with delta pruning, and path and history repetition awareness.
- Staged move picking with hash move, MVV-LVA captures ranked by static exchange evaluation, promotions, killer moves, countermoves, and history heuristic.
- Thread-safe packed 4-way transposition table with exact, lower, and upper bounds, static evaluation, generation age, PV flag, depth-aware replacement, configurable size, and occupancy reporting.
- Lazy SMP parallel search through the `Threads` UCI option, with a shared transposition table, per-thread search state, and aggregated node counts.
- Tapered evaluation with material, piece-square tables, separate endgame king table, pawn structure, rook files, knight and bishop outposts, king attack stacking, attacker-count penalties, and shield, pawn-safe mobility, bishop pair, passed pawn king support, hanging piece penalties, tempo, and optional pawn storm, blockade, pawn island, king front, tapered tempo, and scale terms, with Arsenic weights and Ratsbane's experimental scales. An exact king-and-pawn-versus-king lookup table covers those endings, and cached pawn and tapered piece-square tables keep evaluation fast.
- Optional NNUE evaluation in Arsenic through the `EvalFile` string option. The quantized network format, feature extraction, dual-perspective SCReLU inference, and material output buckets live in libtrioxide. The v4 format supports hidden sizes up to 1024, search passes optional evaluator hooks so Arsenic keeps one accumulator state per ply, and the AVX2 dual output kernel uses the Lizard multiply form when output weights fit signed int8. Version 5 adds configurable mirrored king buckets with a per-bucket Finny accumulator cache for cheaper king bucket switches while keeping v4 load compatibility. `tools/nnue/bullet` is the Rust Bullet trainer for TROXNNUE v4 and v5 networks, `tools/nnue/bullet_export.py` exports its quantized checkpoint, and `tools/nnue/arsenic_nnue.py` generates self-play positions, downloads the public self-play dataset, inspects networks, and submits them to Trioxide Test for review. Official networks are served from `files.spectoria.dev/arsenic-nnue`; the build reads the expected SHA-256 from `manifest.json`, downloads `arsenic.nnue`, verifies it, and compiles it into Arsenic as the default evaluation. Training runs offline in contributor checkouts; Trioxide Test coordinates distributed self-play data collection for it.
- Prototype SCENT evaluation in `scent/`: concept-partitioned accumulators over piece-square, piece-count, and side-to-move features; handcrafted anchors with exact zero-residual initialization and the KPK override; bounded residuals with per-bucket bounds and active-bucket masks; an exact evaluation trace; a 16-bit lazy incremental accumulator stack with scalar, SSE4.1, AVX2, and NEON kernels; scaled-width template init; and a prototype anchor-based PyTorch trainer with mirror symmetrization and per-concept quantization drift reporting. Both engines load SCENT files through `EvalFile` by magic bytes, accept `EvalConceptMask` to disable named concepts, and answer `eval trace` with the ledger; Ratsbane defaults to `<empty>` and Arsenic keeps its embedded NNUE default.
- Prototype TACT evaluator in `tact/`: the successor foundation built on a shared dual-perspective trunk, versioned feature groups over piece-square, piece-count, side-to-move, and activity motifs, and linear readout heads that fold into one runtime head for exact additive trace with the same folded output shape as a dense NNUE. The v1 binary format has structural validation, a 2.92 MB file size cap, checksum, head names, and an optional monotone calibration table, with no anchors, clamps, or handcrafted snapshot on the eval path. HCE concept breakdown belongs in training pretraining, not runtime. The scalar reference library, CLI, row-diff incremental stack, C++ and CLI tests, golden-byte fixture, Python schema parity, and reference PyTorch trainer/exporter in `tact/experiments/` are implemented; SIMD kernels, king-bucket conditioning, and engine integration are planned. TACT v1 cannot load the embedded v5 network and has not been benchmarked in games against it.
- Trioxide Test in `ttest/`: a Flask web application with Jinja templates, account registration and admin approval, per-user worker keys, worker approval, an admin panel, SQLite storage, SPRT, lease-based chunk scheduling, commit builds, checksummed artifact downloads, GitHub PR webhooks and automatic promotion, an admin CLI, a cross-platform Python worker, and a distributed self-play dataset with public sharded downloads and contributor uploads.
- Check and pin aware legal move generation, inline magic and BMI2 PEXT attack lookup, precomputed leaper tables, inline Zobrist hashing, count-only perft leaf generation, and perft coverage across standard and deeper positions.
- Iterative deepening with time and node limits, soft and hard time budgets driven by best-move stability, score change, and root move node share, cooperative stop, pondering through `go ponder` and `ponderhit`, and 50-move and insufficient-material draw awareness.
- Per-engine time management with clock allocation from `wtime`, `btime`, `winc`, `binc`, `movestogo`, and `movetime`, plus a configurable move overhead and a short-increment horizon for fast games.
- Optional Polyglot opening book support through `OwnBook` and `BookFile`, disabled by default, with legal-move fallback to search on misses.
- Optional Lichess endgame tablebase probing through `UseTablebase`, `TablebaseURL`, `TablebaseMaxPieces`, and `TablebaseTimeout`, with mirror fallback and a low-clock guard.
- Shared evaluation context and static-evaluation cache, plus a staged move picker that picks the next scored move without sorting the whole bucket.
- Full FEN parsing and writing and a UCI loop that answers `isready` during search.
- AddressSanitizer and UndefinedBehaviorSanitizer builds with one flag, plus a GitHub Actions CI workflow.
- Lichess bot launcher and a matching, benchmark, tactics, and tuning toolset in `tools/`.

## Contribute self-play positions

Create an approved account at [Trioxide Test](https://ttest.spectoria.dev), download `selfplay_worker.py` from the [self-play page](https://ttest.spectoria.dev/selfplay), export your worker key as `TTEST_WORKER_KEY`, and run the worker in the background from an Arsenic checkout. It generates labeled positions with `datagen` and uploads them to the public dataset, which can be downloaded incrementally as compressed AXCP shards. See `ttest/README.md` and `tools/nnue/README.md` for prerequisites, service setup, and training commands.

## Quick start

```bash
python3 build.py --release --native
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

| Option               | Type   | Default                                                       | Notes                                                       |
| -------------------- | ------ | ------------------------------------------------------------- | ----------------------------------------------------------- |
| `Hash`               | spin   | 16                                                            | Transposition table size in MB, 1 to 4096                   |
| `Threads`            | spin   | 1                                                             | Search threads, 1 to 256                                    |
| `Move Overhead`      | spin   | 30                                                            | Milliseconds reserved for communication and process latency |
| `Ponder`             | check  | false                                                         | Pondering support                                           |
| `UCI_ShowWDL`        | check  | false                                                         | Include win/draw/loss permille in `info` lines              |
| `OwnBook`            | check  | false                                                         | Probe a Polyglot opening book before searching              |
| `BookFile`           | string | empty                                                         | Path to a Polyglot `.bin` opening book                      |
| `UseTablebase`       | check  | false                                                         | Probe Lichess endgame tablebases before searching           |
| `TablebaseURL`       | string | `https://tablebase.lichess.ovh,https://tablebase.lichess.org` | Comma-separated tablebase endpoints                         |
| `TablebaseMaxPieces` | spin   | 7                                                             | Probe positions with at most this many pieces, 2 to 7       |
| `TablebaseTimeout`   | spin   | 1200                                                          | Per-request timeout in milliseconds, 100 to 10000           |

Ratsbane also advertises the experimental spin options documented in [engines/ratsbane/README.md](engines/ratsbane/README.md). They cover the six evaluation scale knobs, plan guidance, the tuned profile selector, and the runtime search policy fields, and are intended for experiments and SPSA tuning, not for tournament defaults.

Arsenic also advertises `EvalFile` (string, default `<embedded>`). Arsenic starts with the official NNUE network compiled into the binary; `<embedded>` reloads that network, `<empty>` restores the handcrafted evaluation, and any other value loads a `.nnue` file produced by `tools/nnue/bullet_export.py` (TROXNNUE v4 or v5) or the older `arsenic_nnue.py` helper. See [tools/nnue/README.md](tools/nnue/README.md).

To use a Polyglot book, set `OwnBook` to true and point `BookFile` at a `.bin` file. Book hits play immediately and print `info string book move <uci>`; misses fall back to normal search.

To use endgame tablebases, set `UseTablebase` to true. Probes run before search for positions with at most `TablebaseMaxPieces` pieces, try each endpoint in `TablebaseURL` in order, and fall back to search on an error or timeout. A probe result prints `info string tablebase move <uci>` with category, dtz, dtm, and source.

Supported commands include `uci`, `isready`, `setoption`, `ucinewgame`, `position startpos|fen ... [moves ...]`, `stop`, `ponderhit`, `quit`, and `d` (prints the current FEN as `info string`).

`go` accepts `depth`, `nodes`, `movetime`, `wtime`, `btime`, `winc`, `binc`, `movestogo`, `infinite`, `ponder`, `mate <moves>`, `searchmoves <moves...>`, and `perft <depth>`. The `bench [depth]` command runs a fixed position suite and reports total time and NPS. Search `info` lines report `depth`, `score`, `seldepth`, `nodes`, `nps`, `hashfull`, and a principal variation, with optional `wdl <win> <draw> <loss>` permille when `UCI_ShowWDL` is enabled. `bestmove` includes a `ponder` reply when one exists. `go perft` prints divide lines and a total node count.

## Build

`build.py` generates `build/build.ninja` from the component `sub-build.py` scripts, then runs Ninja. Debug is the default mode. Builds that include Arsenic, datagen, or tests download the official NNUE network into `build/nnue/arsenic.nnue`, read the expected SHA-256 from `manifest.json`, verify the network, generate `build/nnue/embedded_network.cpp`, and link the bytes into the binary. The download and hashing use the Python standard library, and source generation runs `buildstd/gen_embedded_nnue.py`. Set `NNUE_FILE` to use a local network file instead, optionally with `NNUE_SHA256`; set `NNUE_SHA256` to pin a downloaded network, or `NNUE_URL`, `NNUE_MANIFEST_URL`, or `NNUE_BASE_URL` for another location. `python3 build.py --check` and Ratsbane-only builds skip the network download.

On Windows, substitute `python` for `python3` in these commands.

```bash
python3 build.py                # debug build of everything
python3 build.py --release      # release build
python3 build.py --sanitizers   # AddressSanitizer + UndefinedBehaviorSanitizer
python3 build.py --native       # add -march=native
python3 build.py --release --native --pgo  # profile-guided release build
python3 build.py arsenic        # build only arsenic (and libtrioxide)
python3 build.py ratsbane       # build only ratsbane (and libtrioxide)
python3 build.py datagen        # build the native NNUE self-play datagen tool
python3 build.py axcp           # build the AXCP position storage tool
python3 build.py scent          # build the SCENT evaluator CLI and library
python3 build.py tact           # build the TACT evaluator CLI and library
python3 build.py net            # download the public self-play dataset for NNUE training
python3 build.py --check        # syntax and warning check only, builds nothing
python3 build.py test           # build and run tests
python3 build.py --check test   # check all code, then build and run tests
python3 build.py -j8            # limit parallel jobs (also --jobs=8)
python3 build.py clean          # remove build/
```

Flags combine: `python3 build.py --release --native ratsbane`, `python3 build.py --sanitizers test`. `--pgo` trains on `bench 8` and perft positions, then rebuilds all targets with profile data. Use `EXTRA_CXXFLAGS` and `EXTRA_LDFLAGS` for one-off flags, and `CXX=clang++` to switch compilers.

`python3 build.py net` downloads the public Trioxide Test self-play dataset as a compressed AXCP dataset directory at `build/nnue/public-selfplay.axcp` plus `build/nnue/public-selfplay.manifest.json` and an incremental state file. It verifies each page, shard, and model SHA-256, downloads shards in parallel with 32 threads, appends only new shards on later runs, and needs only Python 3 with the standard library. Train directly from it with `arsenic-bullet --axcp build/nnue/public-selfplay.axcp`; the trainer's native loader decodes frames asynchronously in worker threads, prefetches through bounded queues, and shuffles through a bounded buffer. AXCP is the only stored and downloaded format; convert locally with `axcp bullet` or `axcp decode` when another tool needs those files. Set `NET_JOBS` to change the download thread count, `NET_OUT` or `NET_MANIFEST` for other paths, `NET_SERVER` for another server, `NET_INCREMENTAL=0` to rebuild the output from scratch, or `NET_ALLOW_EMPTY=1` to accept an empty dataset.

## Match harness

`tools/match.py` runs UCI games between two engines using only the Python standard library. It handles legality, mate, stalemate, threefold repetition, the fifty-move rule, insufficient material, move limits, crashes, timeouts, and illegal moves, and it reports score, Elo, confidence intervals, and optional SPRT decisions. Games can run in parallel, and engines can use fixed depth, movetime, or full UCI clock time controls.

`tools/ab.py` wraps the harness for paired candidate-versus-baseline tests. `tools/fastchess_ab.py` runs paired matches through fastchess when speed matters, `tools/openings_to_epd.py` converts opening suites to EPD for fastchess, `tools/spsa.py` drives config-based parameter tuning, `tools/gen_openings.py` builds deterministic random opening suites, `tools/tactics.py` checks tactical positions, `tools/bench.py` runs a Stockfish benchmark, `build/datagen/datagen` is the native C++ NNUE self-play datagen tool, and `tools/test_tools.py` exercises the tooling.

```bash
tools/match.py --a arsenic --b stockfish --games 100 --a-depth 5 --b-depth 2 --parallel 8 --openings tools/openings_random.txt
tools/fastchess_ab.py --candidate build/arsenic/arsenic --baseline build/ratsbane/ratsbane --rounds 100 --depth 5 --concurrency 8
tools/openings_to_epd.py --input tools/openings_random.txt --output /tmp/openings.epd
tools/tactics.py --engine build/arsenic/arsenic
tools/bench.py --engine=arsenic --games 10 --movetime 150
```

See [tools/README.md](tools/README.md) for the full option list.

## Lichess bot

`tools/lichess.py` downloads lichess-bot into `tools/lichess-bot`, installs its Python dependencies in a local virtual environment, builds the release binary if it is missing, writes `tools/lichess-config.yml` from `LICHESS_API_KEY`, and starts the bot. Use `--bot=arsenic` or `--bot=ratsbane` to pick the engine. Pass `--config PATH` to use your own lichess-bot config instead of generating one; the script leaves that file untouched and only needs `LICHESS_API_KEY` with `--setup-bot`. The generated config requests `Hash` 256 MB and `Threads` 8 from the engine, sets lichess-bot's clock reserve to 200 ms so bullet games keep their time, enables pondering on the opponent's clock, and enables `tools/arsenic_book.bin` through `OwnBook` and `BookFile`. Override the engine options with `LICHESS_HASH` and `LICHESS_THREADS`, set `LICHESS_MOVE_OVERHEAD` and `LICHESS_PONDER` to change the clock reserve or set `LICHESS_PONDER=0` to disable pondering, and set `LICHESS_BOOK` to another path or empty to override or disable the book. `--setup-bot` checks the token account and upgrades it to a Lichess bot account after a confirmation prompt; the upgrade is irreversible. The generated config and downloaded repository stay out of git.

```bash
export LICHESS_API_KEY=...
tools/lichess.py                 # Arsenic (default)
tools/lichess.py --bot=ratsbane  # experimental engine instead
tools/lichess.py --setup         # prepare files and config without connecting
tools/lichess.py --setup-bot     # upgrade the account, with confirmation
```

## Project layout

```
build.py                 top-level build entry point
buildstd/                Python build subsystems used by build.py
libtrioxide/             shared core library
  include/trioxide/      public headers
  attack/ book/          attack tables, Polyglot opening book
  evaluation/            tapered evaluation
  fen/ movegen/ perft/   FEN, move generation, perft verification
  nnue/                  quantized NNUE network format and inference
  tablebase/             Lichess endgame tablebase probing
  position/ search/ tt/  board state, search, transposition table
  time/ uci/ util/       clock allocation, UCI protocol, helpers
  zobrist/ tests/        hashing and unit tests
engines/
  arsenic/               depth and long-time-control engine
  ratsbane/              experimental research engine
axcp/                    AXCP position storage spec, library, CLI, model, and tests
scent/                   SCENT evaluation spec, evaluator library, CLI, trainer prototype, and tests
tact/                    TACT evaluation spec, library, CLI, format, and tests
tools/                   match harness, native NNUE datagen, benchmarks, tactics, NNUE helper, Bullet trainer, Lichess launcher
ttest/                   Trioxide Test web server, admin panel, worker, and CLI
.github/workflows/       CI workflow
STYLEGUIDE.md            code and file conventions
ROADMAP.md               milestones and current progress
```

## Documentation

- [CHANGELOG.md](CHANGELOG.md): what changed in each release.
- [ROADMAP.md](ROADMAP.md): milestones, including the completed 0.2 and 0.3 targets and the current 0.4 work.
- [STYLEGUIDE.md](STYLEGUIDE.md): naming, layout, and formatting rules.
- [CONTRIBUTING.md](CONTRIBUTING.md): build system rules and contribution workflow.
- [tact/README.md](tact/README.md): TACT evaluator overview, usage, and status.
- [tact/SPEC.md](tact/SPEC.md): TACT v1 binary format, feature groups, evaluation, trace, and calibration.
- [tools/README.md](tools/README.md): match harness, benchmarks, tactics, NNUE tooling, and Lichess bot usage.
- [ttest/README.md](ttest/README.md): Trioxide Test architecture, accounts, admin panel, worker setup, CLI, and deployment.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
