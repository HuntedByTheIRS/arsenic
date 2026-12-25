# Contributing to Arsenic

Arsenic is a chess engine project with two front ends sharing one core library:

- **libtrioxide** holds the low-level work: board, move generation, search, evaluation, UCI, and supporting structures.
- **Arsenic** is tuned for high depth and long time controls.
- **Ratsbane** is the lab engine for experiments on top of Arsenic's handcrafted evaluation baseline.

Both engines pass their own values into libtrioxide and use the results.

## Getting started

Requirements: Python 3.9 or newer, Ninja, and a C++23 compiler (g++ or clang++). The build scripts run on Windows, macOS, and Linux. The NNUE network download and source generation use the Python standard library, so curl and wget are not required. CMake is not used.

On Windows, run `python` in place of `python3` in the commands below, and use the virtualenv's `Scripts` directory for `pip` and `python`.

```bash
python3 build.py                # debug build (default)
python3 build.py --release      # release build
python3 build.py --sanitizers   # add ASan + UBSan
python3 build.py --native       # optimize for the host CPU
python3 build.py ratsbane       # build only ratsbane
python3 build.py arsenic        # build only arsenic
python3 build.py axcp           # build only the AXCP position storage tool
python3 build.py tact           # build only the TACT evaluator CLI and library
python3 build.py --check        # check for warnings/errors, build nothing
python3 build.py test           # build and run tests
python3 build.py --check test   # check code, then build and run tests
python3 build.py -j8            # limit parallel jobs (also --jobs=8)
python3 build.py clean          # remove build/
```

Flags combine in any order: `python3 build.py --release --native ratsbane`, `python3 build.py --sanitizers test`.

Other overrides:

```bash
CXX=clang++ python3 build.py
EXTRA_CXXFLAGS="-fno-exceptions" python3 build.py
```

Binaries are written to `build/arsenic/arsenic` and `build/ratsbane/ratsbane`.

## Repository layout

```
build.py                 top-level build entry point
buildstd/                Python build subsystems used by build.py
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
  sub-build.py           emits Ninja rules for every engine
axcp/                    AXCP position storage spec, library, CLI, model, and tests
tact/                    TACT evaluator spec, library, CLI, format, and tests
tools/                   NNUE tooling, match harness, book and opening generators
ttest/                   Trioxide Test Flask application, worker, CLI, and tests
STYLEGUIDE.md            code and file conventions
AGENTS.md                notes for automated agents
```

## NNUE training and Trioxide Test

`tools/nnue/bullet` trains TROXNNUE v4 networks with Bullet, `tools/nnue/bullet_export.py` converts the quantized checkpoint, `tools/nnue/validate.py` checks a network on held-out text data, and `tools/nnue/arsenic_nnue.py` downloads the public dataset, inspects networks, and submits them to Trioxide Test. A contribution path from a fresh checkout using the AXCP public dataset:

```bash
python3 build.py --release --native arsenic
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
(cd tools/nnue/bullet && cargo build --release)
python3 build.py net
tools/nnue/bullet/target/release/arsenic-bullet \
  --axcp build/nnue/public-selfplay.axcp --out-dir build/nnue/bullet \
  --net-id v4_512 --hidden 512 --target-positions 330000000 \
  --batch-size 16384 \
  --lr 0.001 --final-lr 0.00001 --wdl 0.0 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/v4_512-10/quantised.bin build/nnue/v4_512.nnue \
  --hidden 512 --buckets 8 --eval-scale 400
```

`python3 build.py net` downloads the public self-play dataset as compressed AXCP shards at `build/nnue/public-selfplay.axcp` with `build/nnue/public-selfplay.manifest.json` and a state file, fetching only new shards on later runs with 32 parallel download threads; it needs only Python 3 with the standard library. The trainer loader decodes frames asynchronously, prefetches them through bounded queues, and shuffles through a bounded buffer before Bullet receives batches. Set `NET_JOBS` for a different thread count or `NET_SERVER` and `NET_OUT` for another server or path. AXCP is the only stored and downloaded format.

The examples use the tuned recipe: keep `--wdl 0.0` with `--eval-scale 400` and train for about 330M positions with `--target-positions 330000000` (10 superbatches on the 32.4M snapshot, 24 on the 13.9M v488 dataset). The promoted official network is the TROXNNUE v5 512-hidden four-king-bucket network, fine-tuned from the 42M-position v5 base on 9.3M curated teacher positions labeled by embedded v4 depth-6 search; it beat the previous snapshot 811 network by +136.0 Elo over 800 games at 10+0.1 STC and +168.4 Elo over 100 games at 60+0.6 LTC. The 24-epoch v488 network beat the earlier embedded network by +68.6 Elo over 200 depth-6 games. The previously promoted snapshot 811 network was the 10-superbatch v4 run, which scored 74.86 cp MAE on a fresh 16,864-position board-disjoint set against 78.87 for the v488 network and won 61.5% (+81.4 Elo, 95% CI +32.1 to +130.7) over 200 depth-6 games. The older 20,000-position validation set shared 82% of its normalized board keys with v488 and is not a clean held-out set; filter validation rows by board key, not FEN text, because different seeds reuse opening positions. Smaller pools peak around 10M to 20M training positions, so check held-out loss when the dataset changes. The public dataset uses handcrafted evaluation, depth 4 play, depth 6 labels, 32 positions per game, the 4096-line openings suite, and 20/1000 random legal moves after the opening; local `datagen` remains available for extra positions. Check a candidate with `validate.py` on held-out deep labels, then test it against the embedded network with `tools/match.py` before submitting. See `tools/nnue/README.md` for the full workflow and tuning tables, and `ttest/README.md` for account approval, submission review, and promotion. Builds for Ratsbane alone skip the NNUE network download; builds for Arsenic and tests prepare it from `manifest.json`.

You can also contribute self-play positions from your own machine: create an account at [Trioxide Test](https://ttest.spectoria.dev), open the [self-play page](https://ttest.spectoria.dev/selfplay), and run `selfplay_worker.py` in the background with a worker key exported as `TTEST_WORKER_KEY`. The public dataset grows from those contributions and is stored and downloaded only as compressed AXCP shards.

## Build system rules

`build.py` assembles `build/build.ninja` from the sub-builders, then runs Ninja. Source files are discovered automatically, so adding a `.cpp` file under `libtrioxide/` or `engines/<name>/src/` is enough to get it compiled.

`--check` runs every source through the compiler with `-Werror -fsyntax-only` and produces no objects or binaries. `--check test` additionally builds and runs the test binaries.

`-jN` and `--jobs=N` set the Ninja job count through `buildstd/jobs.py`.

If a builder script exceeds 300 lines, split the plumbing (flag parsing, shared helpers, repeated sequences) into a `buildstd/` module and leave the entry point thin. Subsystems such as job flag handling live there from the start. Keep build scripts cross-platform by using the Python standard library, `pathlib`, and `subprocess` instead of POSIX-only shell tools. Do not introduce CMake or Meson.

## Making changes

- Add shared functionality to libtrioxide, not to one engine.
- Put engine-specific tuning and values in that engine's directory.
- Keep public headers under `libtrioxide/include/trioxide/` and include them as `"trioxide/...hpp"`. Engine headers go under `engines/<name>/include/<name>/`.
- Follow [STYLEGUIDE.md](STYLEGUIDE.md) for naming and formatting.
- Write tests for new behavior as a `*.cpp` file in the relevant `tests/` directory. Run them with `python3 build.py test`.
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
