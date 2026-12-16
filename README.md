# Arsenic

Version: 0.1.8

Chess engine project with two engines sharing one low-level library:

- **libtrioxide** — core library (board, movegen, search, eval, UCI); engines plug in their own values.
- **Arsenic** — optimized for high-depth, long-time-control play.
- **Ratsbane** — optimized for blitz/bullet speed.

## Build

`build.sh` generates a Ninja file from the component `sub-build.sh` scripts, then runs Ninja. Debug is the default build mode.

```bash
./build.sh                # debug build of everything
./build.sh --release      # release build
./build.sh --sanitizers   # add AddressSanitizer + UndefinedBehaviorSanitizer
./build.sh --native       # add -march=native
./build.sh ratsbane       # build only ratsbane (and libtrioxide)
./build.sh arsenic        # build only arsenic (and libtrioxide)
./build.sh --check        # syntax/warning check only, builds nothing
./build.sh test           # build and run tests
./build.sh --check test   # check all code, then build and run tests
./build.sh -j8            # limit parallel jobs (also --jobs=8)
./build.sh clean          # remove build/
```

Flags combine: `./build.sh --release --native ratsbane`, `./build.sh --sanitizers test`. `-jN` and `--jobs=N` both pass the job count to Ninja.

Binaries land in `build/arsenic/arsenic` and `build/ratsbane/ratsbane`. `EXTRA_CXXFLAGS` / `EXTRA_LDFLAGS` still work for one-off flags, and `CXX=clang++` switches compilers.

## Lichess bot

`tools/lichess.sh` downloads lichess-bot into `tools/lichess-bot`, installs its Python dependencies in a local virtual environment, builds the engine release binary if it is missing, writes `tools/lichess-config.yml` from the `LICHESS_API_KEY` environment variable, and starts the bot. Use `--bot=arsenic` or `--bot=ratsbane` to select the engine. `--setup-bot` checks the token's account and upgrades it to a Lichess bot account after a confirmation prompt; the upgrade is irreversible. The generated config and the downloaded repository stay out of git.

```bash
export LICHESS_API_KEY=...
tools/lichess.sh              # Arsenic (default)
tools/lichess.sh --bot=ratsbane  # run Ratsbane instead
tools/lichess.sh --setup      # prepare files and config without connecting
tools/lichess.sh --setup-bot  # upgrade the account to a bot account, with confirmation
```
