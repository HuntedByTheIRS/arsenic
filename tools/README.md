# Tools

The tools run on Windows, macOS, and Linux with Python 3.9 or newer. On Windows, use `python` in place of `python3` and the virtualenv's `Scripts` directory.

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

`tools/gen_openings.py` generates random legal opening lines from the start
position for `--openings`. It is deterministic for a given seed, plies, and
restriction, skips lines that end in checkmate or stalemate, and drops
duplicate move sequences and duplicate final positions.

```bash
tools/gen_openings.py --count 20 --plies 6 --seed 1
tools/gen_openings.py --count 10 --first-move e2e4,d2d4
tools/gen_openings.py --count 4096 --plies 6 --seed 20261216 \
  --out tools/openings_random.txt
```

`--count` defaults to 100, `--plies` to 6, and `--seed` to 1. `--first-move`
restricts White's first move to the listed UCI moves; repeat the option or
pass a comma-separated list. `--out FILE` writes to a file instead of standard
output. `tools/openings_random.txt` is the committed 4096-line suite generated
with `--count 4096 --plies 6 --seed 20261216`.

`tools/openings_to_epd.py` converts any opening file in the format above into
EPD for fastchess. Each opening is validated with the same board rules as
`tools/match.py` and becomes one final-position FEN line, in input order, with
no comments or extra fields. The output is deterministic for a given input.

```bash
tools/openings_to_epd.py --input tools/openings_random.txt --output /tmp/openings.epd
tools/openings_to_epd.py --input tools/openings.txt
```

`--output FILE` creates parent directories when needed and writes the FEN
lines to that file. Without `--output` the lines go to standard output. Named
move lines, plain move lines, `startpos moves ...` lines, and FEN lines are
accepted. Illegal moves, malformed FENs, missing files, and files with no
openings exit with status 1 and an `error:` message on standard error.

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

`--sprt ELO0 ELO1` enables early stopping with a logistic generalized SPRT
on per-game scores (win 1, draw 0.5, loss 0). It tests H0: Elo difference =
ELO0 against H1: Elo difference = ELO1 with `--alpha` (default 0.05) and
`--beta` (default 0.05). The summary prints the SPRT decision (accept H1,
accept H0, or continue), the evaluated game count, and the log-likelihood
ratio against its bounds. Without `--sprt`, match behavior and summary output
are unchanged. With `--parallel N`, the runner checks the decision after each
batch of completed games, stops scheduling new games once decided, aborts
in-flight games, and closes their engine processes. Those cancelled games are
excluded from the score summary.

```bash
tools/match.py --a arsenic --b stockfish --games 400 \
  --openings tools/openings_random.txt --sprt 0 10 --alpha 0.05 --beta 0.05
```

## Strength gate

`tools/gate.py` wraps `tools/match.py` as an acceptance gate for strength
changes. It runs a paired match, where each opening is played twice with colors
swapped, and turns the results into pentanomial pair statistics, a pentanomial
SPRT, Elo with confidence intervals, and an accept, reject, or continue
verdict. Only the Python standard library is required.

```bash
tools/gate.py --a build/arsenic/arsenic --b ladder:arsenic-previous \
  --preset stc --pairs 20 --report build/gate.json
tools/gate.py --a build/arsenic/arsenic --b ladder:stockfish-2400 \
  --preset ltc --pairs 10 --a-option EvalFile=build/nnue/v5.nnue
tools/gate.py --list-ladder
```

Presets set the time control, opening file, default pair count, and SPRT
bounds. The strict STC preset uses `10+0.1` with
`tools/openings_random.txt` and 100 pairs (200 games). The LTC confirmation
preset uses `60+0.6` with the same opening file and 50 pairs (100 games). Both
default to SPRT bounds `elo0=0` and `elo1=5`, `alpha=0.05`, and
`beta=0.05`. Override the time control with `--tc SEC+INC`, the opening file
with `--openings FILE`, the count with `--pairs N` or `--games N` (even and at
least 2), or the SPRT settings with `--elo0`, `--elo1`, `--alpha`, and
`--beta`. `--seed` defaults to 11 and `--parallel` defaults to 2, which keeps
a paired run at four engine processes. `--parallel 4` is available for larger
machines.

`--a-option NAME=VALUE` and `--b-option NAME=VALUE` are repeatable and pass
through to `tools/match.py`. Use them to set custom engine options, including a
network with `--a-option EvalFile=/absolute/path/to/net.nnue`. When an engine
is a ladder rung, rung options are applied first and command-line options
override any option with the same name.

`tools/ladder.json` names comparable-strength opponents. The
`arsenic-previous` rung is the previous-Arsenic baseline concept: it resolves
to `build/arsenic/arsenic` by default, and setting `ARSENIC_BASELINE` points it
at a saved prior release binary. The Stockfish rungs set
`UCI_LimitStrength=true` and `UCI_Elo` at 2000, 2200, 2400, and 2600. Only
Stockfish was present on the development machine, so no missing external
engine is listed. `--list-ladder` prints every rung with its resolved path or
a missing-binary reason and the environment override hint. A missing rung is
skipped with an `error:` message and a non-zero exit code; the gate never
installs engines.

The SPRT uses pentanomial pair outcomes with pair scores 0, 0.5, 1, 1.5, and 2
for A and pair probabilities derived from a shared drawElo parameter. The
default drawElo is computed from the match draw rate, and `--draw-elo ELO`
overrides it. The verdict follows this acceptance rule:

- Accept when the SPRT accepts H1 (`LLR >= upper`) or the score confidence
  interval lower bound is strictly above 0.5, which is positive Elo.
- Reject when the candidate is not accepted and the SPRT accepts H0
  (`LLR <= lower`) or the score confidence interval upper bound is strictly
  below 0.5, which is negative Elo.
- Continue when the SPRT lies between its bounds and the score interval
  includes 0.5. This verdict is inconclusive.

The score confidence interval uses the sample variance of the pentanomial pair
scores, with the Wilson interval as a fallback when there are fewer than two
pairs. The Elo point estimate and interval come from the logistic 400-scale
conversion of the score and its interval endpoints. `--report FILE` writes a
JSON report with the engine paths and options, the `match.py` command, game
results, pair counts, score and Elo intervals, SPRT values, verdict, and exit
code. The report defaults to `gate-report.json` in the working directory. The
human summary goes to standard output. Exit codes are 0 for accept,
1 for reject, 2 for continue, and 3 for a ladder, runner, or argument error.
The gate exits non-zero on reject and on inconclusive results.

## fastchess runner

`tools/fastchess_ab.py` wraps fastchess alpha for paired candidate and baseline
matches. It resolves engines like `tools/match.py`, builds the fastchess command
with `-engine` options, `-each depth` or `-each tc`, an EPD opening book, and
`-repeat` so each round plays the opening with colors swapped. Engine options
such as Hash, Threads, Move Overhead, and Ponder pass through as
`option.NAME=VALUE` tokens. Hash defaults to 16 MB per engine unless `--hash`
or an engine option sets it. fastchess runs in a temporary working directory so
its `config.json` does not land in the repository.

```bash
tools/fastchess_ab.py --candidate build/arsenic/arsenic \
  --baseline build/arsenic/arsenic --rounds 10 --depth 5 --concurrency 4
tools/fastchess_ab.py --candidate arsenic --baseline stockfish \
  --tc 5+0.05 --rounds 5 --openings tools/openings_random.txt --seed 7
tools/fastchess_ab.py --candidate arsenic --baseline /tmp/baseline \
  --rounds 20 --candidate-option Hash=64 --baseline-option Hash=64
```

`--openings FILE` accepts an EPD file or a `tools/match.py` opening file. Match
files are converted with `tools/openings_to_epd.py` into a temporary EPD that
is removed after the match. The default is `tools/openings_random.txt`.
`--seed N` sets fastchess `-srand` for opening order randomization, `--rounds
N` defaults to 10, and `--concurrency N` (alias `--parallel`) defaults to the
smaller of 4 and the CPU count. `--pgn FILE` writes games with append disabled,
and `--quiet` suppresses the fastchess output while keeping the parsed summary.

The summary reads the final fastchess block and reports games, candidate wins,
draws, baseline wins, score, and Elo difference with fastchess's reported +/-
margin. A 0% or 100% score has no finite Elo, so the summary prints n/a. When
fastchess is missing or exits non-zero, the wrapper exits non-zero with an
`error:` message. Set `FASTCHESS` or pass `--fastchess PATH` when fastchess is
not in PATH or `/usr/sbin`.

## SPSA tuner

`tools/spsa.py` tunes UCI spin options with bounded SPSA. The JSON config lists
each option with `name`, `min`, `current`, `max`, and `step`; an optional
`spsa` object holds `iterations`, `seed`, `a`, `c`, `alpha`, `gamma`, and `A`.
A bare list of parameter objects is also accepted. `step` sets the base
perturbation and update unit for that option. The perturbation schedule is
`c_k = c / k^gamma` and the update schedule is `a_k = a / (A + k)^alpha` for
1-based iteration `k`, with values clamped to `min` and `max` and rounded to
integers before they reach the engine.

```json
{
  "parameters": [
    {"name": "Move Overhead", "min": 0, "current": 30, "max": 200, "step": 5},
    {"name": "Hash", "min": 1, "current": 16, "max": 64, "step": 8}
  ],
  "spsa": {"iterations": 10, "seed": 1}
}
```

```bash
tools/spsa.py --config tuner.json --engine build/arsenic/arsenic \
  --baseline build/arsenic/arsenic --runner fastchess --rounds 10
tools/spsa.py --config tuner.json --engine build/arsenic/arsenic \
  --runner match --depth 5 --rounds 4 --iterations 5 --output best.json
```

`--runner fastchess` is the default and uses the same command builder and EPD
conversion as `tools/fastchess_ab.py`. `--runner match` runs `tools/match.py`
with `--games` set to twice `--rounds` and the same seed, options, and opening
file. Each iteration runs two matches against the fixed baseline, one for the
plus perturbation and one for the minus perturbation, after one initial
evaluation of `current`. When the baseline resolves to the same executable as
the candidate, the baseline keeps the initial `current` values fixed; with a
different baseline executable, pass any fixed options through
`--baseline-option`. `--candidate-option` sets fixed candidate options and
cannot duplicate a tuned parameter name.

Progress lines go to standard error unless `--quiet` is set. The result JSON is
written to `--output FILE` or printed to standard output. It contains
`best_parameters`, `best_score`, `best_stats`, `initial_parameters`,
`initial_score`, `final_parameters`, `iterations`, `evaluations`, `seed`,
`spsa`, and a `history` of evaluated points and updates. The best parameter set
is the highest scoring point actually evaluated.

## Opening book

`tools/arsenic_book.bin` is a compact Polyglot opening book for Arsenic. It
holds 1687 entries in Polyglot format (26992 bytes). The moves come from a
Stockfish depth 18 analysis of a curated opening tree from the start position
(1.e4, 1.d4, 1.Nf3, and 1.c4), keeping only moves within 10 cp of the best
move and branching two deep. The 400-position random-opening coverage tree is
skipped when the book is generated with `--openings none`, which keeps the
checked-in book small and the worst offered move loss at 23 cp on the 59-line
Stockfish sample. The Four Knights trap continuation after 5.Bc4 Bc5 6.Nxe5 is
excluded, and `--verify` rejects any book entry that matches a banned trap move.

Enable the book in UCI with the options the engine already advertises:

```bash
printf '%s\n' uci 'setoption name OwnBook value true' \
  'setoption name BookFile value tools/arsenic_book.bin' isready \
  'position startpos' 'go movetime 100' quit | build/arsenic/arsenic
```

`BookFile` is resolved relative to the engine process working directory, so an
absolute path is safer for fastchess or the Lichess bot. Book moves print
`info string book move <uci>` and skip the search. The options are off by
default. To run a fastchess match with the book only on the candidate:

```bash
tools/fastchess_ab.py --candidate build/arsenic/arsenic \
  --baseline build/arsenic/arsenic --rounds 200 --tc 1+0.01 \
  --candidate-option OwnBook=true \
  --candidate-option BookFile=/absolute/path/to/tools/arsenic_book.bin
```

`tools/gen_book.py` regenerates the binary. Generation needs Stockfish and the
Python standard library; verification and probing only read the binary.
`--depth` sets the Stockfish analysis depth (default 18), `--jobs` sets the
analysis worker count, `--openings` sets the coverage opening file, or
`none` to skip the coverage tree, `--openings-limit` caps that file (default
400, 0 uses every line), and `--cover-depth`, `--curated-depth`, `--branch`,
and `--margin` control the coverage tree and curated search. Matching
Stockfish version and depth reproduces the same entries.

```bash
tools/gen_book.py --stockfish /usr/local/bin/stockfish --openings none --jobs 12
tools/gen_book.py --verify tools/arsenic_book.bin
tools/gen_book.py --probe e2e4 e7e5 g1f3 b8c6
```

`--verify FILE` checks entry count, size, key ordering, duplicate keys, zero
weights, banned trap moves, and start-position moves. `--probe MOVE ...` plays
a UCI line from the start position and prints the book moves available at each
position before the move is played, or `miss` when the position is outside the
book.

Polyglot books such as Komodo's `.bin` file work directly with the UCI
`BookFile` option. Datagen also accepts them through `--openings` and samples
a weighted opening line for each game with `--book-plies N` (default 8), so
the self-play worker can use `--openings /path/to/book.bin` or
`ARSENIC_OPENINGS` without a text conversion.

## Search Prophet

`tools/search_prophet/collect.py` samples PGN positions and labels shallow versus deep search gaps. `tools/search_prophet/train.py` trains a small GPU model and exports `.sprp` weights for `trioxide::prophet::Model`. The data collector needs python-chess; see `tools/search_prophet/README.md` for the evaluation split and current validation numbers.

```bash
python tools/search_prophet/collect.py --pgn games.pgn --engine build/arsenic/arsenic --max-positions 4000 --out prophet.jsonl
python tools/search_prophet/train.py --input prophet.jsonl --out prophet.json
```

## Trioxide Test

Trioxide Test lives in its own top-level `ttest/` package. It is a Flask web application with account registration, administrator approval, worker keys, an admin panel, a worker API, and a cross-platform worker. The server stores commits, builds, tests, chunks, and SPRT results in SQLite, leases game chunks to approved workers, reports to GitHub pull requests, and can merge a passing PR automatically.

```bash
python3 ttest/cli.py create-user --username alice --password 'long-password'
python3 ttest/cli.py create --base main --candidate feature/nnue --time-control depth:5
python3 ttest/worker.py --server https://ttest.spectoria.dev --key WORKER_KEY --name my-device
```

See `ttest/README.md` for the web interface, registration and approval flow, admin panel, configuration, GitHub webhook setup, build uploads, security notes, and deployment.

## Native NNUE datagen

`build/datagen/datagen` is a C++ self-play generator linked directly against libtrioxide. It uses the embedded NNUE network by default, plays seeded games from the start position or an opening file, and writes quiet positions labeled with the white-relative search score and game result. `python3 build.py datagen` builds it, and `python3 build.py test` runs `tools/datagen/tests/datagen_test.cpp`.

```bash
python3 build.py --release --native datagen
build/datagen/datagen --out build/nnue/selfplay.txt --games 500 --depth 6 \
  --positions-per-game 64 --workers 8
build/datagen/datagen --out build/nnue/selfplay.txt --append \
  --games 100 --seed 7 --format bin
build/datagen/datagen --out build/nnue/selfplay.axcp --format axcp \
  --games 500 --depth 6 --positions-per-game 64 --workers 8
```

Text lines are `FEN | score | result`, where score is white-relative centipawns from the search and result is `1-0`, `0-1`, `1/2-1/2`, or a decimal average after deduplication. Positions are deduplicated by the first four FEN fields. Quiet filtering is on by default and drops positions where the side to move is in check or the selected move is a capture or promotion; `--no-filter-quiet` keeps them. Depth and node budgets use `--depth N` and `--nodes N`, and `--label-depth N`, `--label-nodes N`, and `--label-interval K` re-search sampled positions deeper for their labels while play keeps the cheaper budget. `--label-endgame-depth N` with `--label-endgame-pieces P` raises the label depth at or below P pieces, and leaving both unset keeps the existing output. Opening files accept the same named UCI move lines and FEN lines as `tools/match.py`; Polyglot `.bin` books are detected by extension or binary content, and `--book-plies N` (default 8) samples a weighted line from the start position for each game. Without `--openings`, use `--start-fen` or the start position. Games start with `--random-plies` deterministic random moves and sample from `--skip-plies` onward. `--random-move-permille N` adds controlled play diversity: after the random opening, each searched move is replaced by a uniformly random legal move with probability N/1000, while labels still use the deeper search and the default 0 keeps output identical. `--append` reads an existing output file and merges new positions before rewriting it atomically. The binary format starts with the `ARSD` magic, a version, a record count, and length-prefixed FEN plus score and result records. `--format axcp` treats `--out` as an AXCP dataset directory and streams compressed shards into it; existing datasets gain a new shard, and `--model`, `--frame-records`, `--shard-bytes`, and `--dedup none|frame|shard` configure encoding. See `axcp/README.md` for the AXCP layout and conversion options.

Each game derives its own seed from `--seed` and its game index, so results do not depend on worker scheduling. The transposition table is disabled by default (`--hash 0`) so games also stay identical across worker counts and resume segments; pass `--hash MB` to enable a shared table for faster deep searches. `--eval handcrafted` uses the classical evaluator instead of the embedded NNUE network, and `--net FILE` loads a TROXNNUE or SCENT network for `--eval nnue`. The handcrafted evaluator is much stronger than the embedded v1 network (it won 200 of 200 depth-7 games), so generate self-play training data with `--eval handcrafted` and a deep label search until a trained network beats it. Run `build/datagen/datagen --help` for the full option list, and prefer the `--release --native` build since debug is several times slower.

## NNUE tooling

`tools/nnue/bullet` is the Rust `arsenic-bullet` trainer built on Bullet. It trains TROXNNUE v4 dual-perspective SCReLU networks (`(768 -> hidden) x2 -> 1`) with eight material output buckets directly from AXCP datasets through a native loader that decodes frames asynchronously and prefetches through bounded queues; version 5 mirrored king-bucket networks are available with `--format v5 --king-buckets 8` or `16`. It still converts text and shuffles legacy BulletFormat files (`convert`, `shuffle`), and `axcp-export` decodes AXCP to BulletFormat for parity checks. `tools/nnue/bullet_export.py` writes the `.nnue` file. `tools/nnue/recipe.py` computes superbatch settings from an AXCP dataset position count and a target total training positions, which the trainer also accepts directly as `--target-positions N`. `tools/nnue/train_big.py` runs chunked self-play generation into AXCP shards, merges the shards, and trains directly from merged AXCP, then exports and inspects the network in a resumable background pipeline. `tools/nnue/validate.py` reports quantization-exact validation loss and centipawn error for a net on text data, `tools/nnue/check_overlap.py` compares validation board keys with a BulletFormat or AXCP dataset, and `tools/nnue/make_validation_set.py` rebuilds the frozen held-out set from `tools/nnue/val_deep.json`. `tools/nnue/arsenic_nnue.py` is the Python helper for self-play data, AXCP dataset downloads, inspection, and submission; its only dependency is NumPy.

```bash
python3 build.py axcp
(cd tools/nnue/bullet && cargo build --release)
python3 build.py --release --native datagen
build/datagen/datagen --format axcp --out build/nnue/selfplay.axcp \
  --games 3200 --depth 4 --label-depth 6 --positions-per-game 32 \
  --workers 16 --eval handcrafted --openings tools/openings_random.txt
tools/nnue/bullet/target/release/arsenic-bullet \
  --axcp build/nnue/selfplay.axcp --out-dir build/nnue/bullet \
  --net-id v4_512 --hidden 512 --superbatches 50 \
  --batch-size 16384 --batches-per-superbatch 6 \
  --lr 0.001 --final-lr 0.00001 \
  --wdl 0.0 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/v4_512-50/quantised.bin build/nnue/v4_512.nnue \
  --hidden 512 --buckets 8 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/validate.py \
  --net build/nnue/v4_512.nnue --data build/nnue/val_deep.txt
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/v4_512.nnue
```

The native AXCP loader accepts `--axcp-threads`, `--axcp-prefetch`, `--axcp-shuffle`, `--axcp-chunk`, and `--axcp-seed` to tune decode workers, bounded queued frames, bounded shuffle capacity, emitted chunk size, and shuffle seed. Legacy text data still converts with `bullet_data.py` plus `arsenic-bullet convert`, then shuffles with `arsenic-bullet shuffle` for `--data`; AXCP avoids those intermediate files and the separate shuffle pass. The Bullet crate needs Cargo and the CUDA toolkit for training; `--no-default-features` builds without CUDA for `convert`, `shuffle`, and `axcp-export`. Self-play filters out checks and tactical moves by default, `--write-scores` keeps white-relative search scores alongside real game results, and the tuned recipe uses `--wdl 0.0` and `--eval-scale 400`; WDL blends above 0 and the older 0.3 to 0.75 taper reduced held-out accuracy in the 2026-12-21 study. `bullet_data.py` accepts `FEN | probability`, `FEN | result`, or `FEN | score | result` lines and writes Bullet text; two-column static labels keep the trainer defaults (`--wdl 0.0`, `--eval-scale 271.5856`) and export on that scale. The trainer also supports a step schedule with `--lr-schedule step --lr-gamma 0.3 --lr-step N`, which prints the schedule and refuses a step whose last drop cannot apply. Hidden sizes up to 1024 are supported; tuning on up to 1.2M positions found 128 to 768 hidden units within about 1% cp MAE, 1024 no better, king buckets worse, so keep data volume and label depth ahead of widening layers. For public AXCP datasets, pass `--target-positions N` instead of choosing superbatches by hand; the trainer computes `--batches-per-superbatch` and `--superbatches` from the manifest position count with a 100-epoch ceiling, and `tools/nnue/recipe.py --dataset DIR --target-positions N` prints the same values first. `bullet_export.py` and the trainer warn when output weights reach or approach the `+-127` AVX2 fast-kernel limit, which happened at epoch 10 on snapshot 811. The 20-game self-play example is a smoke test. Validate a candidate with `tools/match.py` against the embedded network before submitting. For v5 training add `--format v5 --king-buckets 8` to the trainer and `--format v5 --king-buckets 8` to `bullet_export.py`. Self-play options, the input format, conversion, tuning tables, quantization constants, file layout, and `EvalFile` usage are documented in `tools/nnue/README.md`.

## NNUE submissions through Trioxide Test

Training runs offline in the contributor checkout. Contributors test the candidate with `tools/match.py` and submit the finished network to `POST /api/nnue/submit` with an active account worker key. The server validates TROXNNUE v1, v2, v4, and v5 files, normalizes metadata, and keeps pending submissions private; accepted networks are written to `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root is reserved for official releases. Administrators review submissions at `/admin/nnue`, filter by status, mark them accepted or rejected, and promote accepted networks after confirming both a match test and a passing `tools/tactics.py` gate through the submission review flow. Promotion writes the official network, versioned network, weights, and manifest, and prunes old versions. Published networks remain available under `files.spectoria.dev/arsenic-nnue`. Trioxide Test has no distributed NNUE trainer. See `ttest/README.md` for the review flow and configuration.

## Smoke tests

`tools/test_tools.py` runs standard-library tests for the opening generator,
the committed random suite, the EPD converter, SPRT decisions, parallel SPRT
early stopping and engine cleanup, the fastchess command builder, parser, and
fake-runner path, SPSA math, config validation, the mock-runner driver, and the
SPSA CLI with a fake fastchess, plus the normal match path without `--sprt`.
The strength gate tests cover presets, pentanomial statistics, SPRT decisions,
verdict rules, ladder loading and missing-binary skipping, option merging,
match output parsing, JSON report writing, and fake-engine accept, reject, and
continue paths. The tactics gate tests cover position validation, allowed and
forbidden move encoding, equal alternatives, EvalFile and option plumbing, and
CLI pass and fail exit codes.
`tools/nnue/test_nnue.py` covers the training recipe helper and the output
weight saturation checks in `bullet_export.py`.

```bash
python3 tools/test_tools.py
python3 tools/nnue/test_nnue.py
```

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

`tools/tactics.py` runs 28 tactical positions through a UCI engine. Nineteen
are mate, material, and promotion checks. Nine are loss-derived NNUE
regression positions taken from three Rudim losses (4dk7BLDt, HB6oQHDL, and
xjfxm6CC): the 12...c5, 14...Rdf8, and 7.Nxf7 blunders plus six
Stockfish-vs-Arsenic evaluation-disagreement positions. Stockfish 19 at depth
20 verified every gate position, with depth 12 and 18 checks for depth
stability. Each gate position lists `allowed` moves, the Stockfish best moves
and measured near-equal alternatives, and `forbidden` moves, the played
blunders and other moves Stockfish ranks clearly worse. The 12...c5 position
allows e6e5 and h7h6 and forbids c6c5.

```bash
tools/tactics.py --engine arsenic
tools/tactics.py --engine /path/to/arsenic --eval-file build/nnue/candidate.nnue --depth 12
tools/tactics.py --engine /path/to/arsenic --option EvalFile=build/nnue/candidate.nnue --option Hash=64 --depth 12
tools/tactics.py --engine stockfish --depth 12
tools/tactics.py --engine arsenic --movetime 500
tools/tactics.py --list
```

The engine argument accepts the same values as `tools/match.py`. Without
`--movetime` the checker searches to depth 8. `--option NAME=VALUE` is
repeatable and sends `setoption` after `uci` and before `isready`;
`--eval-file PATH` sets `EvalFile` to a TROXNNUE or SCENT network and rejects a missing
file. Both options appear in the engine header line. The checker validates
every FEN and checks that allowed and forbidden moves are legal and disjoint
before the engine starts. It prints PASS or FAIL per position with the
returned move, score, and allowed or forbidden move details, then a summary
line and a `Gate: PASS` or `Gate: FAIL` line. The exit code is 0 when every
position passes, 1 when any position fails, and 2 on an engine error. For
network promotion, run the tactics gate with the candidate network through
`--eval-file` alongside match evidence and require a passing gate before
promotion.

## Benchmark

`tools/bench.py` builds the selected release binary when it is missing and
runs it against Stockfish at depth 2. Defaults are Arsenic, 10 games, and
150 ms per move.

```bash
tools/bench.py
tools/bench.py --engine=ratsbane --games=4 --movetime=100
tools/bench.py --tc 5+0.05 --games 2
tools/bench.py --pgn /tmp/bench.pgn
```

`--tc SEC+INC` replaces the default movetime and depth with UCI clocks for
both engines. Extra arguments are passed through to `tools/match.py`, so
`--parallel 4`, `--confidence 0.9`, and `--a-option Hash=32` work here too.

## Lichess bot

`tools/lichess.py` runs the Lichess bot setup documented in the top-level
README. The generated config enables the verified opening book at
`tools/arsenic_book.bin` through `OwnBook` and `BookFile`. Set `LICHESS_BOOK`
to another path, or to an empty string to disable the book. The config also
enables Lichess endgame tablebase probing through `UseTablebase`; set
`LICHESS_TABLEBASE=0` to turn it off. It sets lichess-bot's `move_overhead` to
200 ms; `LICHESS_MOVE_OVERHEAD` overrides that value. Pondering is enabled by
default and `LICHESS_PONDER=0` disables it. Pass `--config PATH` to use an
existing lichess-bot config instead of generating one. The file is left
untouched, and `LICHESS_API_KEY` is only needed with `--setup-bot`.
