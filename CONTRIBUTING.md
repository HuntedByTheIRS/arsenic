# Contributing to Arsenic

Arsenic is a chess engine project with two front ends sharing one core library:

- **libtrioxide** holds the low-level work: board, move generation, search, evaluation, UCI, and supporting structures.
- **Arsenic** is tuned for high depth and long time controls.
- **Ratsbane** is the lab engine for experiments on top of Arsenic's handcrafted evaluation baseline.

Both engines pass their own values into libtrioxide and use the results.

## Getting started

Requirements: bash, Ninja, a C++23 compiler (g++ or clang++), and python3. curl or wget is also needed to download the official NNUE network unless `NNUE_FILE` is set. CMake is not used.

```bash
./build.sh                # debug build (default)
./build.sh --release      # release build
./build.sh --sanitizers   # add ASan + UBSan
./build.sh --native       # optimize for the host CPU
./build.sh ratsbane       # build only ratsbane
./build.sh arsenic        # build only arsenic
./build.sh --check        # check for warnings/errors, build nothing
./build.sh test           # build and run tests
./build.sh --check test   # check code, then build and run tests
./build.sh -j8            # limit parallel jobs (also --jobs=8)
./build.sh clean          # remove build/
```

Flags combine in any order: `./build.sh --release --native ratsbane`, `./build.sh --sanitizers test`.

Other overrides:

```bash
CXX=clang++ ./build.sh
EXTRA_CXXFLAGS="-fno-exceptions" ./build.sh
```

Binaries are written to `build/arsenic/arsenic` and `build/ratsbane/ratsbane`.

## Repository layout

```
build.sh                 top-level build entry point
buildstd/                shell subsystems sourced by build.sh
libtrioxide/             shared library
  include/trioxide/      public headers
  bitboard/ fen/ move/   topic directories
  ...
  tests/                 unit tests
engines/
  arsenic/               Arsenic engine sources and tests
    include/arsenic/     Arsenic-specific headers
  ratsbane/              Ratsbane engine sources and tests
    include/ratsbane/    Ratsbane-specific headers
  sub-build.sh           emits Ninja rules for every engine
tools/                   NNUE tooling, match harness, book and opening generators
ttest/                   Trioxide Test Flask application, worker, CLI, and tests
STYLEGUIDE.md            code and file conventions
AGENTS.md                notes for automated agents
```

## NNUE training and Trioxide Test

`tools/nnue/bullet` trains TROXNNUE v4 networks with Bullet, `tools/nnue/bullet_export.py` converts the quantized checkpoint, `tools/nnue/validate.py` checks a network on held-out text data, and `tools/nnue/arsenic_nnue.py` inspects networks and submits them to Trioxide Test. A contribution path from a fresh checkout:

```bash
./build.sh --release --native arsenic datagen
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
(cd tools/nnue/bullet && cargo build --release)
build/datagen/datagen --out build/nnue/selfplay.txt \
  --games 3200 --depth 4 --label-depth 6 --positions-per-game 32 \
  --workers 16 --eval handcrafted --openings tools/openings_random.txt
~/.venvs/nnue/bin/python tools/nnue/bullet_data.py \
  build/nnue/selfplay.txt build/nnue/selfplay.bullet.txt
tools/nnue/bullet/target/release/arsenic-bullet convert \
  --input build/nnue/selfplay.bullet.txt --output build/nnue/selfplay.data
tools/nnue/bullet/target/release/arsenic-bullet shuffle \
  --input build/nnue/selfplay.data \
  --output build/nnue/selfplay.shuf.data --seed 1
tools/nnue/bullet/target/release/arsenic-bullet \
  --data build/nnue/selfplay.shuf.data --out-dir build/nnue/bullet \
  --net-id v4_512 --hidden 512 --superbatches 50 \
  --batch-size 16384 --batches-per-superbatch 6 \
  --lr 0.001 --final-lr 0.00001 --wdl 0.0 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/v4_512-50/quantised.bin build/nnue/v4_512.nnue \
  --hidden 512 --buckets 8 --eval-scale 400
```

The examples are a starting recipe from the 2026-12-21 tuning study: use the handcrafted evaluator for self-play until a trained network beats it, label sampled positions deeper than play, shuffle the data, keep `--wdl 0.0` with `--eval-scale 400`, and set `--batches-per-superbatch` to positions divided by 16384 so 10M to 20M training positions run in total. Train on hundreds of thousands to millions of positions for a useful candidate, check it with `validate.py` on held-out deep labels, then test it against the embedded network with `tools/match.py` before submitting. See `tools/nnue/README.md` for the full workflow and tuning tables, and `ttest/README.md` for account approval, submission review, and promotion. Builds for Ratsbane alone skip the NNUE network download; builds for Arsenic and tests prepare it from `manifest.json`.

You can also contribute self-play positions from your own machine: create an account at [Trioxide Test](https://ttest.spectoria.dev), open the [self-play page](https://ttest.spectoria.dev/selfplay), and run `selfplay_worker.py` in the background with a worker key exported as `TTEST_WORKER_KEY`. The public dataset grows from those contributions and can be downloaded incrementally in text or compact BulletFormat binary form.

## Build system rules

`build.sh` assembles `build/build.ninja` from the sub-builders, then runs Ninja. Source files are discovered automatically, so adding a `.cpp` file under `libtrioxide/` or `engines/<name>/src/` is enough to get it compiled.

`--check` runs every source through the compiler with `-Werror -fsyntax-only` and produces no objects or binaries. `--check test` additionally builds and runs the test binaries.

`-jN` and `--jobs=N` set the Ninja job count through `buildstd/jobs.sh`.

If a shell builder exceeds 300 lines, split the shell plumbing (flag parsing, shared helpers, repeated sequences) into a `buildstd/` subdirectory and leave the builder as a thin script that sources it. Subsystems such as job flag handling live there from the start. Do not introduce CMake or Meson.

## Making changes

- Add shared functionality to libtrioxide, not to one engine.
- Put engine-specific tuning and values in that engine's directory.
- Keep public headers under `libtrioxide/include/trioxide/` and include them as `"trioxide/...hpp"`. Engine headers go under `engines/<name>/include/<name>/`.
- Follow [STYLEGUIDE.md](STYLEGUIDE.md) for naming and formatting.
- Write tests for new behavior as a `*.cpp` file in the relevant `tests/` directory. Run them with `./build.sh test`.
- For move generation changes, include perft results for at least the starting position and a known tricky position, with the expected node counts.
- Keep the code warning-free under `-Wall -Wextra -Wpedantic`.

## Style

- C++23. Prefer standard library facilities over custom equivalents.
- Match the existing naming in the directory you are editing.
- Keep functions small enough to test directly.
- Do not mix unrelated refactoring into a feature or bugfix change.

## Commits

- Commit changes often, one logical change per commit.
- A series of commits does not have to compile at every step. Only the last commit in the chain must compile, unless it has a good reason not to.
- Write plain commit messages: say what changed and why. The writing rules in AGENTS.md apply.
- Record user-visible changes in `CHANGELOG.md`.

## Submitting changes

Describe what changed, why, and how you verified it (build modes, tests, perft counts, benchmark numbers for speed-sensitive work in Ratsbane). Keep pull requests focused on one change.

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
