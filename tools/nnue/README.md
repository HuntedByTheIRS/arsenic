# NNUE tooling

Arsenic's NNUE pipeline has these parts:

- `tools/nnue/bullet` is the Rust `arsenic-bullet` trainer. It converts text data, shuffles BulletFormat data, and trains the dual-perspective SCReLU network with eight material output buckets using [Bullet](https://github.com/jw1912/bullet), then writes TROXNNUE v4 or v5 weights through `bullet_export.py`. Version 5 uses Bullet's `ChessBucketsMirrored` inputs. The learning rate schedule defaults to cosine decay and can be switched to a step schedule.
- `tools/nnue/bullet_data.py` converts text data to Bullet text and curates 32-byte BulletFormat `.data` records with board-key deduplication, clipped mate-label filtering, horizontal mirror augmentation, deterministic shuffling, and JSON statistics.
- `tools/nnue/arsenic_nnue.py` is the Python helper for generating self-play data, inspecting a network, and submitting a finished network to Trioxide Test.
- `tools/nnue/recipe.py` computes `--superbatches` and `--batches-per-superbatch` from an AXCP manifest or BulletFormat `.data` position count and a target total training positions. It also provides a measured `--profile low-data` target for small pools. The trainer accepts `--target-positions N` for the same calculation.
- `tools/nnue/validate.py` computes validation loss and centipawn error for a v4 or v5 network on text data. It runs the same integer inference as libtrioxide, so its scores match `trioxide::nnue` exactly, and reports nonmate losses alongside the all-position losses. For SCENT files it reproduces integer inference with anchors from the `scent` CLI and reports per-concept residual statistics, residual and term ablation deltas, phase slices, and an endgame slice.

`scent/SPEC.md` describes the proposed sum-of-concepts evaluator with named concept blocks, bounded residuals over handcrafted anchors, and an exact evaluation trace.

`trioxide::nnue` in libtrioxide loads TROXNNUE v1, v2, v4, and v5 files through `EvalFile`. Version 1 networks use the original absolute-color feature layout. Version 2 uses color-relative features with a single perspective. Version 4 uses Bullet's dual-perspective SCReLU layout with material output buckets. Version 5 adds configurable mirrored king buckets, with one feature-weight copy per king bucket per perspective and a Finny accumulator cache for cheap bucket switches.

## Setup

The Python helper needs Python 3 and NumPy:

```bash
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
```

On Windows, run `python` in place of `python3`; the virtualenv uses `~/.venvs/nnue/Scripts/python.exe` and `~/.venvs/nnue/Scripts/pip.exe`. `train_big.py` resolves that layout automatically.

Build the Bullet trainer. The crate pins Bullet revision `d8a6bee2654fa47c2ac826a5562d72287d703016` and enables CUDA by default, so training needs Cargo and a CUDA toolkit:

```bash
(cd tools/nnue/bullet && cargo build --release)
```

`--no-default-features` builds without CUDA and is enough for the `convert` subcommand. Standalone copies of the helper and its requirements are available at the raw GitHub URLs `https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/tools/nnue/arsenic_nnue.py` and `https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/tools/nnue/requirements.txt`.

## Generating self-play data

The native C++ generator `build/datagen/datagen` links against libtrioxide and writes the same `FEN | score | result` lines without UCI subprocesses:

```bash
python3 build.py --release --native datagen
build/datagen/datagen --out build/nnue/selfplay.txt \
  --games 3200 --depth 4 --label-depth 6 --positions-per-game 32 \
  --workers 16 --eval handcrafted --openings tools/openings_random.txt
```

It supports startpos or `--openings`, depth and node budgets, quiet filtering, deduplication, append merging, and text, binary, or AXCP output. Pass `--format axcp --out build/nnue/selfplay.axcp` to write compressed shards directly; the writer streams records into frames, seals shards as they fill, and appends new shards without rewriting old ones. `--frame-records`, `--shard-bytes`, `--dedup none|frame|shard`, and `--model FILE` tune the AXCP dataset. Pass `--random-move-permille N` to replace a searched play move with a uniformly random legal move with probability N/1000 for position diversity while labels still use the deeper search; the default 0 keeps output byte-identical. The server recipe uses the committed 4096-line openings suite with `--random-plies 8` and `--random-move-permille 20`. See `tools/README.md` for the full option list and binary format.

`tools/nnue/train_big.py` generates AXCP chunks, hardlinks their shards into `merged.axcp`, decodes the merged dataset to BulletFormat and curates it into `merged.curated.data`, and trains from the curated file with `--data`. Pass `--no-curate` to train directly from `merged.axcp` with the native `--axcp` loader. Existing text chunks under `data/chunk-*.txt` are packed into AXCP on the next run, and the decoded and curated files are reused on rerun.

Label quality and volume drive network strength more than width. The generator can play games with one search budget and relabel the sampled positions with a deeper one: `--label-depth N` and `--label-nodes N` re-search each sampled position for its label, and `--label-interval K` keeps one position every K plies. Play moves still use `--depth` and `--nodes`, so cheap shallow games can supply positions labeled with a much stronger search. `--label-endgame-depth N` with `--label-endgame-pieces P` applies the deeper depth only at or below P pieces; this adaptive option is off by default. `--net FILE` loads a TROXNNUE or SCENT network for `--eval nnue` instead of the embedded one, and `--eval handcrafted` uses the classical evaluator. The embedded v1 network is much weaker than the handcrafted evaluation, which won all 200 games of a depth-7 match against it, so generate self-play data with `--eval handcrafted` until a trained network is stronger.

Build the generator with `--release --native`. The default debug build is about five times slower, and generating millions of labels spends most of its time in play and label searches.

The Python helper remains available. Build the engine first, then generate positions from self-play:

```bash
python3 build.py --release --native arsenic
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic \
  --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64
```

A 20-game run at depth 4 is a smoke test with roughly 480 positions, not enough for a useful network. Serious runs need hundreds of thousands of positions. The engine plays both sides from randomized openings. By default each game begins with random legal moves (`--random-plies`, 8), skips the opening plies when sampling (`--skip-plies`, 8), samples positions evenly up to `--positions-per-game`, and labels each sampled position with the game result. Quiet filtering is on by default: positions where the side to move is in check, or where the selected move is a capture or promotion, are skipped. Pass `--no-filter-quiet` to keep them. `--write-scores` writes three columns (`FEN | score | result`) with the white-relative search score so training can blend search scores with game outcomes. `--openings FILE` reuses a named UCI move opening file such as `tools/openings_random.txt`, or a file with one FEN per line. Positions that repeat across games are merged by the first four FEN fields and the averaged result is written as `1-0`, `0-1`, `1/2-1/2`, or a decimal in `[0, 1]`. `--append` merges new positions into an existing output file. To generate in parallel, start several processes with different `--seed` values and output paths, then concatenate the files. Games that reach `--max-plies` without a result count as draws. Optional flags include `--start-fen`, `--resign-score` in centipawns with `--resign-plies` (disabled by default), `--threads`, `--hash`, `--option NAME=VALUE` for extra UCI options, `--seed`, and `--timeout` in seconds.

## Data format

Self-play output and `bullet_data.py` input use one position per line: a FEN, then `|`, a tab, or whitespace, then a game result (`1-0`, `0-1`, `1/2-1/2`, or a number from 0 to 1) or a white-relative probability. Blank lines and lines starting with `#` are ignored. Results are from White's point of view.

```text
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5
```

`bullet_data.py` converts each line to Bullet text (`FEN | score | result`). For two-column `FEN | probability` or `FEN | result` input, it converts the target to a white-relative centipawn score using the Arsenic WDL scale (`0.00368208`), clamps 0 and 1 targets near 2501 cp, and writes `0.5` in the result column for static score labels. Use `--eval-scale 271.5856` (the reciprocal of the WDL scale) and `--wdl 0.0` for that data. Three-column Bullet text input passes the score through and normalizes decimal result values to `1.0`, `0.5`, or `0.0`.

Two-column labels without search scores write a dummy `0.5` in the result column, so keep the default constant WDL blend of `0.0`. Scored game data from `--write-scores` also trains best with `--wdl 0.0` and `--eval-scale 400` in the 2026-12-21 tuning study: blending in the self-play result at 0.05 or higher hurt both the sigmoid loss and centipawn accuracy against held-out deep HCE labels, and the earlier 0.3 to 0.75 taper hurt more. Pass `--wdl F` alone for a constant blend if a mixed dataset calls for it, and keep the eval scale consistent across training, export, and evaluation.

AXCP datasets convert directly to BulletFormat without the intermediate text files:

```bash
build/axcp/axcp bullet --dataset build/nnue/selfplay.axcp \
  --output build/nnue/selfplay.data --shuffle-seed 1
```

`axcp bullet` writes the same 32-byte records as `bullet_data.py` followed by `arsenic-bullet convert`, handles two-column records with the same WDL-scale rule, and shuffles frame order and records within each frame in constant memory. AXCP shards store sequential self-play near 1.5 bytes per position and independent positions up to about 11 bytes per position until this training cache is built.

### Curating a BulletFormat training set

`bullet_data.py --curate` works on 32-byte BulletFormat `.data` files. It runs, in order, board-key deduplication, removal of labels at the `+/-10000` mate clip, horizontal mirror copies, and a deterministic shuffle:

```bash
~/.venvs/nnue/bin/python tools/nnue/bullet_data.py --curate \
  --dedup --drop-mates --mirror --shuffle-seed 1 \
  --stats build/nnue/curated.json \
  build/nnue/merged.data build/nnue/merged.curated.data
```

Deduplication keeps the first record for each side-to-move-normalized NNUE board key. Clipped mate labels are saturated sigmoid targets, and removing them improved nonmate centipawn MAE by 2 to 3.5 cp in the low-data study below. Horizontal mirroring doubles the effective positions for v4 because chess evaluation is left-right symmetric and BulletFormat records store no castling or en passant state. Version 5 input features already mirror files around the king, so pass `--mirror` only for v4. The trainer mirrors positions on the fly by default, so omit `--mirror` from curation and let the trainer handle it, or pass `--no-mirror-augment` to the trainer if the curated file already contains mirror copies. The shuffle seed makes the curated output reproducible, and `--stats` writes input and output counts, removed counts, and the output SHA-256.

## Training with Bullet

Pack labeled positions into AXCP, then train the v4 network directly from the dataset:

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic \
  --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64 --write-scores
build/axcp/axcp pack --input build/nnue/selfplay.txt \
  --dataset build/nnue/selfplay.axcp
tools/nnue/bullet/target/release/arsenic-bullet \
  --axcp build/nnue/selfplay.axcp \
  --out-dir build/nnue/bullet --net-id v4_512 \
  --hidden 512 --superbatches 50 \
  --batch-size 16384 --batches-per-superbatch 6 \
  --lr 0.001 --final-lr 0.00001 \
  --wdl 0.0 --eval-scale 400
```

The native AXCP loader decodes frames asynchronously in worker threads, prefetches frames through bounded channels, and passes records through a bounded shuffle buffer. `--axcp-threads N` sets decode workers (default: `--threads`), `--axcp-prefetch N` bounds queued frame jobs and decoded frames (default: 32), `--axcp-shuffle N` sets the shuffle buffer size in positions (default: 1,000,000), `--axcp-chunk N` sets the emitted chunk size (default: 65,536), and `--axcp-seed N` sets the shuffle seed (default: 20261222). Legacy BulletFormat `.data` files still work with `--data` after `arsenic-bullet convert` and `arsenic-bullet shuffle`; AXCP avoids the decompressed file and the separate shuffle pass.

The defaults are a 16384 batch size, per-batch cosine learning-rate decay from 0.001 to 0.00001 across the whole run, evaluation scale 271.5856, and a constant WDL blend of 0.0, which matches two-column probability or result labels converted by `bullet_data.py`. For scored game data from `--write-scores`, keep `--wdl 0.0` and pass `--eval-scale 400`, then export on that scale. The hidden layer defaults to 512 and the engine and trainer accept up to 1024. The 2026-12-21 tuning sweeps found 128 to 768 hidden units within about 1% cp MAE up to 1.2M positions, with 1024 no better, so widen only after benchmarking a much larger dataset. Output buckets stay at eight.

The trainer also defaults to a data-efficiency recipe for small pools: it mirrors half the loaded positions on the fly, uses an L1 probability loss on `|sigmoid(output) - target|`, clips training scores at 2000 cp, and scales Kaiming initial stdev by 0.5. On a fixed 17,772-position depth-6 validation set the new defaults cut cp MAE from 91.76 to 80.39 at 500k positions, 81.63 to 72.57 at 4M, and 77.89 to 68.39 at 13.885M; a 200-game depth-6 match gave +72.2 Elo (95% CI +23.2 to +121.3) at 500k and +33.1 Elo (CI -15.1 to +81.3) at 13.885M. `--no-mirror-augment`, `--loss-power 2`, `--score-clip 0`, and `--init-scale 1` restore the previous behavior. `--seed`, `--weight-decay`, `--beta1`, `--beta2`, `--min-weight`, `--max-weight`, and `--buckets 2..8` are also available; four output buckets improved validation at 4M and full data but scored 50% in short matches, so the default remains eight.

A superbatch is the unit the learning-rate schedule counts. Set `--batches-per-superbatch` to about the dataset size divided by 16384 so one superbatch is roughly one pass over the data, and choose `--superbatches` from the dataset size rather than a fixed total position cap. On snapshot 811 (32,438,586 positions, 1980 batches per superbatch), 10 superbatches train 324M positions; on dataset v488 (13,885,109 positions, 847 batches per superbatch), 24 superbatches train 333M positions. Small pools of 0.4M to 1.2M positions overfit past about 10M to 20M training positions, while the full public dataset improved through about 250M to 330M positions and then flattened.

For AXCP datasets or curated BulletFormat `.data` files, pass `--target-positions N` and let the trainer compute `--batches-per-superbatch` and `--superbatches` from the manifest position count or `.data` record count. Both values are rounded to the nearest batch or whole superbatch, and the default `--max-epochs 100` ceiling rejects a target that would train more than 100 passes over the dataset. `--target-positions` cannot be combined with explicit `--superbatches` or `--batches-per-superbatch`. `tools/nnue/recipe.py` prints the same values and trainer flags before a run, or as JSON with `--json`. For small pools, `--profile low-data` selects the measured target `min(330M, max(4M, 10 * N + 3.5M))` and rejects pools above 8M positions:

```bash
python3 tools/nnue/recipe.py \
  --dataset build/nnue/public-selfplay.axcp \
  --target-positions 330000000
python3 tools/nnue/recipe.py \
  --dataset build/nnue/merged.curated.data \
  --profile low-data
```

Check each candidate on a held-out deep-labeled set with `validate.py`, then compare it against the embedded network with a match. Do not trust training loss alone.

The step schedule is available with `--lr-schedule step --lr-gamma 0.3 --lr-step N`, which starts at `--lr` and multiplies by gamma every N superbatches. The trainer prints the schedule and refuses one whose last drop cannot apply before `--superbatches`; lower `--lr-step` when that happens. On the 2026-12-21 tuning datasets the earlier per-superbatch cosine and step landed within noise of each other, so cosine stays the default; cosine now decays every batch across all superbatches, so `--superbatches 1` still runs the full learning-rate schedule. `shuffle` reorders the 32-byte records in memory with a fixed seed and rejects inputs over 4 GB, which should be split first. Shuffling mattered most early in training and after short runs on tall, narrow data.

The promoted official network is the TROXNNUE v5 512-hidden network with four king buckets and the mirrored layout `0,0,1,1,0,0,1,1,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3`: 3,163,236 bytes, fine-tuned from the 42M-position v5 base on 9.3M curated teacher positions labeled by embedded v4 depth-6 search. It beat the previous snapshot 811 network by +132.9 Elo (95% CI +96.4 to +169.4) over 400 depth-8 games, +136.0 Elo (CI +118.7 to +153.8) over 800 games at 10+0.1 STC, and +168.4 Elo (CI +121.9 to +221.3) over 100 games at 60+0.6 LTC. The previous snapshot 811 network was the 10-superbatch v4 run: 512 hidden, eight output buckets, 803,904 bytes, trained on 32,438,586 positions, with validation loss 0.002017 and 74.86 cp MAE on the 16,864-position board-disjoint validation set against 78.87 for the prior v488 network, and won 61.5% (+81.4 Elo, 95% CI +32.1 to +130.7) over 200 depth-6 games.

The architecture is `(768 -> hidden) x2 -> 1` with shared feature weights across both perspectives, SCReLU activations, eight material output buckets, and quantization QA 255, QB 64, SCALE 400. The trainer uses AdamW, whose default clipping caps output weights at `[-127, 127]`, and the AVX2 fast kernel requires output weights in that signed int8 range. `bullet_export.py` prints the maximum, near-limit, at-limit, and above-limit output weight counts and warns when a weight reaches `+-127` or draws near it at `>= 120`. The trainer prints the same output weight check for each saved checkpoint after a run and warns with the first checkpoint that reached the limit, so use `--save-rate 1` on long runs if you want early warning. Stop or shorten the run when weights reach `+-127`; weights above that force the wide dual kernel, and one output weight reached 127 at epoch 10 on snapshot 811 and at epoch 30 on dataset v488. The trainer writes checkpoints under `build/nnue/bullet/<net-id>-<superbatch>/`. A small 512-hidden smoke run over 3.2M positions took 15.5 seconds on an RTX 5070 Ti at roughly 6.5M positions per second.

A 2026-12-21 width benchmark trained v4 networks with 512, 768, and 1024 hidden units on 1,039,874 depth-4 self-play positions with identical settings. In 400-game depth-7 matches, 1024 scored -12.2 Elo against 512 and -30.5 against 768; in 200-game 2+0.02 matches it scored -33.1 against 512 and +10.4 against 768, all with confidence intervals crossing zero. `bench 8` NPS fell from 3.40M to 2.89M to 2.59M. Keep the 1024 cap, prioritize training data before widening further, and use the tuning results below when choosing data and run settings.

Version 5 training is opt-in with `--format v5 --king-buckets 8` (or `4` to `16`). It switches Bullet to `ChessBucketsMirrored`, giving each perspective its own feature weights selected by that perspective's own king bucket. The default layout divides the 32 mirrored king slots uniformly; pass `--king-bucket-layout` with 32 comma-separated bucket ids to use a custom layout, matching the `--bucket-layout` passed to `bullet_export.py`. Splitting features into 8 or 16 king buckets starves each bucket on small datasets of a few million positions, so train v5 only once the dataset is large enough. `--init-weights FILE` loads a float weight file in Bullet's `weights.bin` layout before training; `make_v5_init.py` builds one from a v4 TROXNNUE network by horizontally symmetrising its feature rows and copying them into every king bucket, which gives v5 training a strong starting point. For example:

```bash
~/.venvs/nnue/bin/python tools/nnue/make_v5_init.py \
  --source build/nnue/v5/base.nnue --king-buckets 4 --output build/nnue/exp/init_v4_k4.bin
```

On pools near 10M positions, four king buckets with layout `0,0,1,1,0,0,1,1,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3` trained reliably, while 8 and 16 buckets lagged. The 4-bucket network reached about 4.24M NPS single-threaded in `bench 12` against 4.66M for the snapshot 811 v4 network, which is the cost of the larger v5 feature table. Teacher-labeled data was the larger strength lever: 2M positions labeled by the snapshot 811 v4 network at depth 6 matched the depth-8 strength of 42M HCE positions after v4-initialised training (`+0.0` Elo, 95% CI `-34.0` to `+34.0`, against `-116.2` Elo, CI `-152.1` to `-80.3` for a 2M HCE control), and fine-tuning the 42M-position v5 network for about 8.5 passes over 9.3M curated teacher positions at learning rate 0.0005 reached `+132.9` Elo (CI `+96.4` to `+169.4`) over 400 depth-8 games, `+136.0` Elo (CI `+118.7` to `+153.8`) over 800 games at 10+0.1 STC, and `+168.4` Elo (CI `+121.9` to `+221.3`) over 100 games at 60+0.6 LTC against the snapshot 811 v4 network.

## Checking a network on held-out data

`validate.py` runs a v4 or v5 network through the same integer inference as libtrioxide and compares it with white-relative `FEN | score | result` lines:

```bash
~/.venvs/nnue/bin/python tools/nnue/validate.py \
  --net build/nnue/v4_512.nnue \
  --data build/nnue/val_deep.txt
```

It reads the eval scale from the network header unless `--eval-scale` overrides it, and `--wdl` with optional `--wdl-end` matches the trainer's target blend. The report includes the sigmoid MSE (`loss`), the same loss on nonmate labels (`loss_nonmate`), the same losses with scores and predictions clipped to 2000 cp (`loss_clip2000`, `loss_clip2000_nonmate`), and centipawn error and correlation with mate scores excluded (`cp_mae_nonmate`, `cp_rmse_nonmate`, `corr_nonmate`). The clipped and nonmate metrics are the useful numbers across datasets because raw mate scores dominate the unclipped centipawn error and saturate the sigmoid loss. Use `loss_nonmate` when comparing runs that drop or keep clipped mate labels. Keep one held-out dataset fixed across runs, label it much deeper than the training labels, and compare every candidate against the same file.

Mate labels depend on where the text came from. Raw datagen text and AXCP decode keep scores near +/-30000, and the default `--mate-threshold 29000` excludes them from the cp metrics. BulletFormat records store an `int16` score and `axcp bullet` and Bullet's text parser clip labels at +/-10000 (`BULLET_SCORE_CLIP`), so text exported from BulletFormat records needs `--bullet-labels` (the same as `--mate-threshold 10000`). Without that flag those clamped mates look like ordinary 10000 cp labels and ruin the cp metrics. The report prints `mate_threshold`, `mate_labels`, and `clipped_10000` for every run, and notes on stderr when clamped labels are present without `--bullet-labels`. BulletFormat extra bytes stay zero and network files and `.data` records keep their existing layout.

Validation sets must be filtered by normalized NNUE board key, not exact FEN text. AXCP decode resets the move clocks, and a different self-play seed reproduces opening positions, so a raw 20,000-position FEN set shared 16,421 of its 19,984 unique board keys with dataset v488. `tools/nnue/check_overlap.py` compares the side-to-move normalized occupancy and packed piece nibbles, ignoring castling, en passant, and counters, against a BulletFormat `.data` file or an AXCP dataset:

```bash
~/.venvs/nnue/bin/python tools/nnue/check_overlap.py \
  --val build/nnue/val_deep.txt --data build/nnue/public-selfplay.data \
  --out build/nnue/val_deep_disjoint.txt
~/.venvs/nnue/bin/python tools/nnue/check_overlap.py \
  --val build/nnue/val_deep.txt --axcp build/nnue/public-selfplay.axcp \
  --stats build/nnue/overlap.json
```

AXCP targets are decoded to a temporary BulletFormat file with `build/axcp/axcp bullet` before scanning. The report prints input lines, unique board keys, duplicate lines, matched lines and keys, disjoint lines, and overlap fraction. `--out` writes the input lines whose board keys do not appear in the target and reports the SHA-256 of the filtered file.

The frozen validation set metadata lives in `tools/nnue/val_deep.json`. It records the recipe (600 handcrafted self-play games from seed 900001 at depth 4 play and depth 6 labels with 32 positions per game, 4096-line openings, and 20/1000 random moves), the snapshot 811 filter, and the 16,864-position checksum `c4ef80e410addee531cf01d1f932833ddb102ab5f98e5f1866fb524e9ecd0f61`. Rebuild it from a checkout with:

```bash
python3 build.py --release --native datagen
python3 build.py --release axcp
~/.venvs/nnue/bin/python tools/nnue/make_validation_set.py \
  --axcp build/nnue/public-selfplay.axcp --out build/nnue/val_deep.txt
```

The script runs datagen with the metadata recipe, removes the 1,854 lines whose board keys appear in snapshot 811, and fails if the filtered count or SHA-256 differs. The committed metadata and generator replace committing the 1.1 MB validation file; pass `--allow-mismatch` when filtering against a newer snapshot. Pass `--mirror-disjoint` with `--allow-mismatch` when training adds horizontal mirror copies, so held-out positions whose mirror appears in the training pool are removed too. The raw validation recipe shared 33 mirrored board keys with the 13,885,109-record public `.data` file and 11 with the merged small-pool `.data` file. The flag is off by default so the frozen checksum stays reproducible.

## Tuning results

Measurements from 2026-12-21 on an RTX 5070 Ti using HCE self-play data and a fixed 12,542-position validation set labeled with HCE at a 250,000 node budget. All networks are v4 512 hidden unless noted, trained with AdamW, cosine decay from 0.001 to 0.00001, batch 16384, `--wdl 0.0`, and `--eval-scale 400`, then validated on the same text file with `validate.py`.

Data generation used HCE self-play with shallow play and a deeper label search, plus deduplication and shuffling. The approach follows practices from Reckless's [nnue-training](https://github.com/reckless-technology/nnue-training) repository: play at a smaller search budget than the labels (their campaign plays at 20,000 nodes and labels every fourth ply at 220,000 nodes), deduplicate and shuffle the pool, use eval scale 400, and leave layer width and king buckets alone until the data volume is far larger (they report that mirroring and eight output heads only paid past about 1.4B positions).

Data volume at fixed recipe (play depth 4, label depth 6, 32 sampled positions per game, seeds 7001 and 8001):

| Positions | Copies | Loss | cp MAE nonmate | cp RMSE nonmate | corr nonmate |
| --- | --- | --- | --- | --- | --- |
| 18,820 | 696 passes | 0.01352 | 211.4 | 308.0 | 0.8838 |
| 99,547 | 50 passes | 0.00535 | 126.94 | 201.46 | 0.9497 |
| 393,590 | 20 passes | 0.00394 | 106.14 | 177.69 | 0.9603 |
| 1,145,248 | 15 passes | 0.00340 | 98.33 | 167.97 | 0.9645 |

Depth-6 matches against HCE (`EvalFile=<empty>`) show the same trend in playing strength: the 99,547-position network (256 hidden) scored 22.0% (-219.9 Elo, 95% CI -301.3 to -138.4) over 100 games, the 393,590-position network scored 50.5% (+3.5, CI -64.2 to +71.1) over 100 games, and the 1,145,248-position network scored 63.7% (+98.1, CI +62.7 to +133.4) over 400 games. HCE itself won 200 of 200 depth-7 games against the embedded v1 network, which is why the new datasets were generated with `--eval handcrafted`.

Label depth at fixed positions and seeds (loss, cp MAE, cp RMSE). The 18,820-position sets were trained for 1600 superbatch steps at one batch per superbatch; the 99,547-position sets for 50 epochs at six batches per superbatch.

| Label budget | 18,820 loss / MAE / RMSE | 99,547 loss / MAE / RMSE |
| --- | --- | --- |
| depth 4 | 0.01336 / 212.64 / 311.19 | 0.00530 / 128.59 / 207.90 |
| depth 6 | 0.01356 / 211.08 / 306.27 | 0.00535 / 126.94 / 201.46 |
| depth 8 | 0.01378 / 210.67 / 302.42 | 0.00550 / 128.19 / 200.17 |
| 60,000 nodes, depth 64 cap | 0.01347 / 209.25 / 302.46 | not measured |

Depth 6 gives most of the centipawn gain over depth 4 at a fraction of depth 8's generation cost, so depth 6 is the recommended default budget. Depth 8 costs roughly four times as much to generate as depth 6 for around 1% lower RMSE at 100k positions.

Width and king buckets. At 99,547 positions and 100 epochs, hidden sizes 128 to 512 all landed near 126 to 127 cp MAE and 198 to 201 cp RMSE, while 768 and 1024 were slightly worse and king-bucket networks were clearly starved:

| Network | Loss | cp MAE nonmate | cp RMSE nonmate |
| --- | --- | --- | --- |
| v4 128 | 0.005236 | 125.18 | 198.78 |
| v4 256 | 0.005325 | 126.09 | 197.91 |
| v4 512 | 0.005351 | 126.94 | 201.46 |
| v4 768 | 0.005531 | 127.80 | 200.57 |
| v4 1024 | 0.005646 | 129.72 | 201.61 |
| v5 8 king buckets | 0.007216 | 146.60 | 235.01 |
| v5 16 king buckets | 0.009600 | 170.62 | 271.97 |

At 1,145,248 positions the width stayed flat in cp MAE as well: 128, 256, 512, 768, and 1024 hidden units scored 98.7, 98.3, 98.3, 98.4, and 98.1 cp MAE with RMSE between 166.6 and 171.5. v5 with eight king buckets still trailed at 102.0 cp MAE and 172.4 cp RMSE. Keep v4 at 512 hidden and spend compute on data.

Other settings, measured on the 99,547-position pool unless noted:

- WDL blend: on 99,547 positions at 100 epochs, `--wdl 0.1` raised MAE to 133.85 and `--wdl 0.2` to 150.28 from 128.57 at 0.0. On 18,820 positions the 0.3 to 0.75 taper raised MAE to 308.34 from 211.09. Use 0.0 for self-play score labels.
- Eval scale: 400 gave 98.1 cp MAE at 1,145,248 positions and 126.9 at 99,547 positions; 271.5856 gave 101.2 and 130.0; 600 gave 134.7 at 99,547 positions. Keep 400 for scored data.
- Learning rate: 0.001 was best or tied on 100k to 1.2M pools; 0.002 was worse, and 0.0005 was slower to converge. Cosine and step schedules were within noise of each other at 100k and 1.2M.
- Batch size: 16384 and 32768 matched at equal total positions.
- Shuffle: shuffling improved early loss on the older sorted 1M pool (0.00398 against 0.00483 at 5 epochs, 0.00333 against 0.00368 at 20 epochs) and made little difference after convergence. Keep it as the standard step.
- Training length: 10M to 20M total positions was the sweet spot on 400k and 1.2M pools (20 to 30 epochs on 400k, 10 to 15 on 1.2M). 100k positions peaked around 50 to 100 epochs. Training longer raised validation loss. On the 13.9M-position public dataset validation kept improving through 24 epochs; see the public self-play section below.

## Low-data data curation

A 2026-12-22 study measured dataset curation on prefixes of `build/nnue/big/merged.shuf.data` (200k and 1M records), the full merged file (4,876,677 records), and `build/nnue/public-selfplay.shuf.data` (13,885,109 records). All runs were v4 512 hidden, batch 16384, cosine 0.001 to 0.00001, WDL 0.0, and eval scale 400. The held-out set was the raw `val_deep.json` recipe filtered by original and horizontal-mirror board keys against both `.data` pools, 17,695 positions. Curated datasets used `--dedup --drop-mates --mirror --shuffle-seed 1`. The merged pool had 698,802 duplicate board-key records (14.3%), the 1M prefix had 33,804 (3.4%), the 200k prefix had 1,442 (0.7%), and the public file had 31,718 (0.23%). Clipped mate labels made up 5.0% of the merged file and 4.5% of the public file.

| Pool | Training positions | Model | `loss_nonmate` | cp MAE nonmate | cp RMSE nonmate |
| --- | --- | --- | --- | --- | --- |
| 200k prefix | 3.93M | baseline | 0.003071 | 100.38 | 161.58 |
| 200k prefix | 4.15M | curated | 0.002769 | 93.83 | 155.38 |
| 200k prefix | 7.91M | curated | 0.002689 | 91.85 | 151.52 |
| 1M prefix | 11.99M | baseline | 0.002485 | 88.32 | 145.74 |
| 1M prefix | 12.85M | curated | 0.002314 | 83.63 | 142.04 |
| 1M prefix | 20.19M | curated | 0.002273 | 82.59 | 139.84 |
| merged | 39.06M | baseline | 0.002289 | 83.42 | 137.87 |
| merged | 39.73M | curated | 0.002083 | 78.24 | 133.74 |
| merged | 78.12M | baseline | 0.002344 | 84.44 | 138.73 |
| merged | 79.46M | curated | 0.002026 | 77.06 | 131.51 |
| public | 55.51M | baseline | 0.002076 | 78.55 | 132.44 |
| public | 52.95M | curated | 0.001992 | 76.32 | 132.19 |
| public | 333.05M | baseline | 0.002027 | 77.91 | 131.73 |
| public | 317.72M | curated | 0.001802 | 73.38 | 126.94 |

Fixed 200-game depth-6 matches on `tools/openings_random.txt` with seed 1 and `EvalFile` confirmed the direction. On the 200k prefix, curated at 4.15M beat baseline at 3.93M 55.5% (+38.4 Elo, 95% CI -9.9 to +86.7). On the 1M prefix, curated at 20.19M beat baseline at 11.99M 60.5% (+74.1 Elo, 95% CI +25.0 to +123.1). On the merged pool, curated at 79.46M beat baseline at 39.06M 59.5% (+66.8 Elo, 95% CI +17.9 to +115.7). On the public dataset, curated at 317.72M scored 52.5% against baseline at 333.05M (+17.4 Elo, 95% CI -30.7 to +65.4).

The default 16384 batch stayed best overall. Batches of 4096, 8192, and 32768 were neutral or worse across the 200k and 1M pools. Clipping all scores to +/-2000 or dropping nonmate scores at or above 2000 was neutral to slightly worse than dropping only the +/-10000 mate clip. Mirroring without deduplication or mate filtering already improved validation, and adding those stages improved it further.

## Training on the public self-play dataset

Trioxide Test publishes a continuously growing, deduplicated self-play dataset contributed by workers running `ttest/selfplay_worker.py`. From an Arsenic checkout, download the compressed AXCP dataset with:

```bash
python3 build.py net
```

`python3 build.py net` runs `tools/nnue/arsenic_nnue.py dataset --incremental --format axcp` and writes `build/nnue/public-selfplay.axcp`, `build/nnue/public-selfplay.manifest.json`, and `build/nnue/public-selfplay.axcp.state.json`. It needs only Python 3 with the standard library. The direct form is:

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py dataset \
  --server https://ttest.spectoria.dev \
  --incremental \
  --out build/nnue/public-selfplay.axcp \
  --manifest build/nnue/public-selfplay.manifest.json
build/axcp/axcp verify --dataset build/nnue/public-selfplay.axcp
```

The manifest lists `axcp_manifest_url`, per-batch `.axcp` shards, and the shared model file. AXCP stores sequential self-play near 1.5 bytes per position and independent positions up to about 11 bytes per position, keeps shards compressed and immutable, and never expands a text mirror. Rerunning fetches only new shards and model files, verifies each SHA-256, writes the local dataset manifest, and skips files already recorded in `OUT.state.json`. An interrupted download is retried or removed, never trusted. Train directly from the dataset:

```bash
tools/nnue/bullet/target/release/arsenic-bullet \
  --axcp build/nnue/public-selfplay.axcp \
  --out-dir build/nnue/bullet --net-id my-net \
  --hidden 512 --target-positions 330000000 \
  --batch-size 16384 \
  --lr 0.001 --final-lr 0.00001 \
  --wdl 0.0 --eval-scale 400
```

`--target-positions` uses the AXCP manifest position count to compute `--batches-per-superbatch` and `--superbatches`. On snapshot 811 (32,438,586 positions) the target of 330M gives 1980 batches per superbatch and 10 superbatches, 324M training positions. Run `tools/nnue/recipe.py --dataset build/nnue/public-selfplay.axcp --target-positions 330000000` to see the values before training, and raise `--max-epochs` only when a small dataset genuinely needs more than 100 passes.

Set `NET_OUT` or `NET_MANIFEST` for other paths, `NET_SERVER` for another server, `NET_JOBS` for the parallel shard thread count (default 32), or `NET_INCREMENTAL=0` to rebuild without a state file. AXCP is the only stored and downloaded format; `arsenic_nnue.py dataset` accepts no other `--format`. They refuse an empty dataset unless `--allow-empty` is passed. The recipe is handcrafted evaluation with depth 4 play, depth 6 labels, 32 positions per game, 4096-line openings suite, and 20/1000 random legal moves after the opening.

`build/axcp/axcp bullet --dataset build/nnue/public-selfplay.axcp --output FILE --shuffle-seed 1` remains available for exporting a sorted or shuffled BulletFormat file when another tool needs one, but training reads AXCP directly through the native loader.

The dataset updates as contributors upload new batches, so rerun the helper before a fresh training run and record the manifest version and shard hashes with the trained network.

A 2026-12-21 run on dataset v488 (13,885,109 unique positions, 488 shards) trained v4 512 hidden with batch 16384, 847 batches per superbatch, cosine 0.001 to 0.00001, WDL 0.0, eval scale 400, and shuffle seed 1. Validation on the 20,000-position depth-6 HCE set improved from loss 0.002655, cp MAE 79.84, and RMSE 135.37 at 1 epoch to 0.001670, 68.48, and 116.04 at 24 epochs (333M training positions). That set shares 16,421 of its 19,984 unique board keys (82.2%) with dataset v488, so those numbers are not a clean held-out result and the earlier claim of no board overlap is wrong. Filter validation rows by normalized board key, not exact FEN text: AXCP decode resets clocks, and a different seed still reproduces about 10% of opening positions. A fresh 600-game depth-6 HCE run with seed 900001 shared 9.9% of its board keys with snapshot 811, leaving 16,864 disjoint positions. On that set the promoted 24-epoch network scored loss 0.002246, cp MAE 78.87 (nonmate), cp RMSE 132.24, and correlation 0.9833. A v4 512 network trained on snapshot 811 (32,438,586 positions, 10 superbatches of 1980 batches, 324M training positions) scored loss 0.002017, cp MAE 74.86, cp RMSE 125.66, and correlation 0.9849, and beat the promoted network 61.5% (+81.4 Elo, 95% CI +32.1 to +130.7) over 200 depth-6 games on `tools/openings_random.txt` with seed 1. At 30 epochs on v488 max output weight reached 127 at loss 0.001631, cp MAE 68.10, and RMSE 115.30. In a 200-game depth-6 match on `tools/openings_random.txt`, the 24-epoch network scored 59.8% (+68.6 Elo, 95% CI +19.7 to +117.6) against the previous embedded network. The earlier 10M to 20M guidance came from 0.4M to 1.2M pools and under-trains the full public dataset. Scale superbatches with dataset size: 10 superbatches on snapshot 811 train about the same 330M positions as 24 on v488, and the snapshot 811 run left validation flat from epoch 8 to 10 while one output weight reached the 127 fast-kernel limit.

Snapshot 811 (2026-12-22) mixes 13,766,005 positions from the pre-diversity recipe in 486 shards with 18,672,581 positions from the current recipe in 324 shards. The old shards accepted 45.4% of sampled positions, with late batches near 18% to 20%, and the current recipe accepts about 92%. Training on the full snapshot beat a current-recipe-only run of equal compute (cp MAE 74.86 against 76.64 on the fresh set, and 64.62 against 68.67 on old-recipe positions), so keep the older shards at a fixed training budget. Depth-6 labels differ from depth-8 HCE labels by 33.3 cp MAE (53.3 cp with 2 to 12 pieces, 16.7 cp with 25 to 32 pieces), 5.38% of BulletFormat labels sit at the +/-10000 clip because mate scores are clamped there, and 70,735 board-level duplicate groups (0.44% of records) remain in snapshot 811 from batches collected before server self-play deduplication used the normalized NNUE board key; new submissions drop board-key duplicates within each batch and report the counts.

The promoted 512-hidden network beat the previous embedded 1024-hidden network in a 200-game depth-7 match at 59.2% (+65.0 Elo, 95% CI +16.2 to +113.9) and in 200 games at 2+0.02 at 67.2% (+125.0 Elo, 95% CI +73.9 to +176.1). Against Stockfish 19 at depth 4 over 200 depth-7 games, it scored 84.0% (+288.1 Elo, 95% CI +222.8 to +353.4), while the previous embedded network scored 77.8% (+217.3 Elo, 95% CI +159.7 to +275.0) in the same setup. `bench 8` single-thread median NPS was 3.71M for the 512-hidden network against 3.03M for the previous network (347 ms against 436 ms), and 8 threads reached 21.7M against 17.7M (178 ms against 202 ms). A 1 s startpos search reached depth 15 at 3.57M to 3.78M NPS against depth 14 at 3.01M to 3.14M for the previous network.

## Larger runs in the background

`tools/nnue/train_big.py` wraps the full recipe: chunked HCE self-play generation into AXCP, merging the chunks into `merged.axcp`, decoding and curating the merged data into `merged.curated.data`, training through the `--data` loader, export, and inspection. Its defaults generate 160,000 games (about 4.8M positions) in resumable 20,000-game chunks and train a 512-hidden v4 network for four epochs with depth 6 labels, `--wdl 0.0`, and `--eval-scale 400`. Curated training deduplicates by board key, drops clipped mate labels, and shuffles with seed 1; the trainer mirrors positions on the fly by default. It writes `merged.decoded.data`, `merged.curated.data`, and `merged.curated.json` under `build/nnue/big/`. Pass `--no-curate` to train directly from `merged.axcp` with the native AXCP loader. Finished chunks, the curated dataset, and an existing checkpoint are reused when the script is rerun, and all progress is written to `logs/train.log` from startup.

```bash
nohup python3 tools/nnue/train_big.py > build/nnue/big.log 2>&1 &
tail -f build/nnue/big/logs/train.log
```

On Windows, run `python tools/nnue/train_big.py` directly; `nice` is skipped and progress still goes to `logs/train.log`.

Use `--games`, `--workers`, `--hidden`, and `--epochs` to change the run, for example `--games 60000 --workers 8 --hidden 1024 --epochs 3`. Pass `--val path/to/val.txt` to run `validate.py` on the exported network. The finished file is written to `build/nnue/big/<net-id>.nnue`; match it against the embedded network with `tools/match.py` before submitting.

## Network-teacher self-play loop

`tools/nnue/teacher_loop.py` runs a network-as-teacher loop. Each iteration plays shallow self-play games with the current teacher network, labels sampled positions with a deeper search of the same network, decodes and curates the data, trains a fresh TROXNNUE v4 512-hidden network, exports it, validates both the teacher and the candidate on a no-overlap deep-labeled held-out set, runs the loss-derived `tools/tactics.py` gate against the candidate through `EvalFile`, and gates it against the teacher with an STC SPRT match. The candidate is promoted only when the tactics gate reports `Gate: PASS` with exit code 0 and the match gate accepts H1. A tactics failure keeps the previous teacher even when the match accepts; `--stop-on-gate-fail` ends the chain when either gate rejects the candidate.

The driver uses the established recipe: depth 4 play, depth 6 labels, 32 positions per game, `tools/openings_random.txt`, 8 random plies and 20/1000 random moves after the opening, AXCP output, dedup by board key, removal of the +/-10000 mate clip, shuffle with seed 1, and on-the-fly mirroring by the trainer. The trainer settings are v4, 512 hidden, 8 output buckets, batch 16384, cosine decay from 0.001 to 0.00001, eval scale 400, and WDL blend 0.0. The AXCP records store game results and the trainer supports `--wdl`, but the 2026-12-21 tuning study above measured that blending the result into self-play score labels at 0.05 or more raised held-out loss and cp error, so the loop keeps `--wdl 0.0`. Eval scale, learning rate, and WDL are command-line flags if later data calls for a different blend.

The pilot driver command, run from the repository root with the release binaries built:

```bash
~/.venvs/nnue/bin/python -u tools/nnue/teacher_loop.py \
  --work-dir /home/specter/arsenic/build/nnue/teacher/pilot \
  --base-net /home/specter/arsenic/build/nnue/arsenic.nnue \
  --games 6000 --workers 4 --depth 4 --label-depth 6 \
  --label-interval 1 --positions-per-game 32 --skip-plies 8 \
  --random-plies 8 --random-move-permille 20 --seed 20261222 \
  --openings /home/specter/arsenic/tools/openings_random.txt \
  --shuffle-seed 1 --profile low-data --hidden 512 --buckets 8 \
  --format v4 --batch-size 16384 --lr 0.001 --final-lr 0.00001 \
  --eval-scale 400 --wdl 0.0 --threads 4 \
  --val-metadata /home/specter/arsenic/tools/nnue/val_deep.json \
  --tc 5+0.05 --match-games 100 --match-parallel 2 \
  --engine-threads 1 --sprt 0 10 --alpha 0.05 --beta 0.05 \
  --match-seed 1 \
  --python /home/specter/.venvs/nnue/bin/python \
  --datagen build/datagen/datagen --axcp build/axcp/axcp \
  --bullet /home/specter/arsenic/tools/nnue/bullet/target/release/arsenic-bullet \
  --arsenic build/arsenic/arsenic
```

The recorded pilot ran in a separate git worktree sharing the main build outputs, so it passed the tool paths explicitly; the defaults resolve to the same locations in a normal checkout.

The driver writes each artifact under `WORK_DIR/iter_NNN/`: `generated.axcp`, `generated.data`, `curated.data`, `curation.json`, `recipe.json`, `bullet/<net-id>-<superbatches>/quantised.bin`, `candidate.nnue`, `val_deep_disjoint.txt`, `val_deep_stats.json`, `val_overlap.json`, `validate_base.log`, `validate_candidate.log`, `tactics.log`, `match.log`, and `iteration.json`. Every step also stores its exact subprocess command, wall time, and output in `step_<name>.json` and `<name>.log`, and `WORK_DIR/teacher_loop.json` holds the per-iteration record and final teacher path. `iteration.json` records the tactics gate command, log, pass/fail verdict, counts, and each failed position with its index, name, and detail. Rerunning with the same command reuses steps whose command, inputs, and outputs match, and `--force` discards the iteration directory.

The held-out set is rebuilt from the `tools/nnue/val_deep.json` recipe (600 games, seed 900001, depth 4 play and depth 6 HCE labels, 4096-line openings, 20/1000 random moves), then filtered by board key and horizontal mirror against the iteration's curated training pool with `make_validation_set.py --allow-mismatch --mirror-disjoint`, because the trainer mirrors positions on the fly. `check_overlap.py` verifies zero matched lines and the driver refuses a validation set with overlap unless `--allow-validation-overlap` is passed. A fixed set can be supplied with `--val FILE`; its overlap is still checked and recorded.

The training target comes from `recipe.py`. The default `--profile low-data` selects `min(330M, max(4M, 10 * N + 3.5M))` for pools up to 8M curated positions. For larger pools pass `--profile default --target-positions 330000000`, which matches the public-dataset recipe; `recipe.json` records the computed superbatches and batches per superbatch. The tactics gate uses `tools/tactics.py` with the candidate `--eval-file`; `--tactics-depth` defaults to 12, `--tactics-timeout` is the per-position bestmove timeout in seconds and defaults to 30, and `--tactics-tool PATH` overrides the gate script path. Pass `--iterations N` to run a chain of iterations; iteration seeds are `--seed + iteration`. `--stop-on-gate-fail` ends the chain when any gate rejects a candidate.

For a 100M+ position run, scale the generation workers to the available cores and use the default profile with the 330M training target:

```bash
~/.venvs/nnue/bin/python tools/nnue/teacher_loop.py \
  --work-dir build/nnue/teacher/scale100m \
  --base-net build/nnue/arsenic.nnue \
  --games 3400000 --workers 16 --depth 4 --label-depth 6 \
  --positions-per-game 32 --seed 20261222 \
  --profile default --target-positions 330000000 \
  --hidden 512 --buckets 8 --batch-size 16384 \
  --eval-scale 400 --wdl 0.0 --threads 8 \
  --tc 10+0.1 --match-games 400 --match-parallel 4 --engine-threads 1 \
  --sprt 0 10 --alpha 0.05 --beta 0.05
```

At the measured pilot rate of 380.2 positions per second with 4 workers and 31.4 positions per game, 3.4M games yields about 106.8M positions and takes about 19.5 hours of generation at 16 workers if throughput scales linearly. The decoded and curated BulletFormat files take 32 bytes per position each (about 3.2 GB at 100M), and curation holds the pool in memory, so plan for at least 32 GB RAM on the scaling machine or split the work across iterations and machines.

### Pilot iteration

A bounded pilot ran on 2026-12-22 on the RTX 5070 Ti host with 4 CPU workers, 4 GPU threads, and release binaries. It used `--wdl 0.0`, the measured choice from the earlier self-play tuning study. The candidate trained from scratch on 178k positions is much weaker than the base network trained on the 32.4M-position public dataset, so the gate rejected it and kept the base network. The pilot ran before the tactics gate was added; current runs also execute `tools/tactics.py --eval-file` on every candidate and require both gates to pass for promotion.

| Stage | Result |
| --- | --- |
| Generation | 6,000 games, 4 workers, 495.8 s (12.10 games/s, 380.2 positions/s), 189,017 sampled, 188,515 AXCP positions, 502 duplicates skipped |
| Decode and curation | 188,515 records decoded in 0.47 s; 178,201 curated in 0.14 s (4 duplicates removed, 10,310 mate labels removed) |
| Recipe and training | low-data target 5,282,010; 29 superbatches of 11 x 16,384 = 5,226,496 positions (29.33 passes); 1.55 s wall (3,361,134 positions/s), 29 checkpoints, max output weight 32 |
| Held-out set | 18,717 positions from the `val_deep.json` recipe, board-key and mirror disjoint; `check_overlap.py` matched 0 lines (18,714 unique board keys), sha256 `035372995688609d1c43741670d199cf6914b1bfaf268001b3871456e190cc3d` |
| Validation base | `loss_nonmate` 0.00176455, cp MAE nonmate 73.90, cp RMSE nonmate 125.06, corr nonmate 0.9845 |
| Validation candidate | `loss_nonmate` 0.00319088, cp MAE nonmate 117.92, cp RMSE nonmate 185.21, corr nonmate 0.9752 |
| Match gate candidate vs base | 100 games at 5+0.05, 17.0% (8 wins, 18 draws, 74 losses), -275.5 Elo (95% CI -365.1 to -185.8), SPRT continue after 100 games with LLR -1.94 (elo0=0, elo1=10), gate rejected, base kept |
| Total pilot wall time | 1320.43 s (22.01 min) |

The candidate network has sha256 `bdbf276cc41aa9919283a07ee3dd728e48b1ea132d6754bae6128b4d5bbe34a4` (v4, 512 hidden, 8 buckets, 803,904 bytes). The full record is in `build/nnue/teacher/pilot/teacher_loop.json` and `build/nnue/teacher/pilot/iter_000/iteration.json`, with each exact subprocess command in the step metadata files.

The loop tests use a fake runner and do not need a GPU or the Rust binaries:

```bash
~/.venvs/nnue/bin/python tools/nnue/tests/test_teacher_loop.py
```

## Exporting a network

`bullet_export.py` reads `quantised.bin` from a checkpoint and writes a checksummed TROXNNUE v4 file by default, or a v5 file with `--format v5`:

```bash
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/v4_512-100/quantised.bin \
  build/nnue/v4_512.nnue \
  --hidden 512 --buckets 8 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/v5_512-100/quantised.bin \
  build/nnue/v5_512.nnue \
  --hidden 512 --buckets 8 --format v5 --king-buckets 8 \
  --eval-scale 400
```

Use the same hidden size, bucket count, king bucket count, and eval scale as training. Bullet's `quantised.bin` pads the byte stream to a 64-byte boundary with a `"bullet"` marker; the exporter checks the expected weight count and ignores that padding. Pass `--bucket-layout` with 32 comma-separated bucket ids to write a custom mirrored layout; it must use every id from 0 to `king_buckets - 1`.

## Inspecting a network

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/v4_512.nnue
```

This validates the header and checksum and prints the format version, hidden size, output buckets, eval scale, king bucket count and layout for v5, file size, and SHA-256. Old TROXNNUE v1 and v2 networks remain inspectable and loadable; new training defaults to v4 and can emit v5 with `--format v5`.

## Testing before submitting

Validation loss depends on the training dataset and validation split, so it is not comparable across different submissions. Compare the candidate against the embedded network with a match at the same depth or time control:

```bash
python3 tools/match.py --a build/arsenic/arsenic --b build/arsenic/arsenic \
  --games 200 --a-depth 8 --b-depth 8 --openings tools/openings_random.txt \
  --a-option "EvalFile=<embedded>" \
  --b-option "EvalFile=build/nnue/my-net.nnue"
```

Pass the result to `submit --match-result "..."` so reviewers see it. Promotion from `/admin/nnue` asks the administrator to confirm both that the network was tested in a match and that the tactics gate passed. Run the gate with the candidate network before promotion:

```bash
python3 tools/tactics.py --engine build/arsenic/arsenic \
  --eval-file build/nnue/my-net.nnue --depth 12
```

Require exit code 0 and `Gate: PASS`; any forbidden-move failure or engine error blocks promotion.

## Submitting a network

Create an account and a worker key on Trioxide Test. The account must be active; pending accounts receive a 403 error until an administrator approves them. Submit the trained network. The server checks the TROXNNUE header and checksum, normalizes metadata into one schema (including format version, hidden size, output buckets, eval scale, run configuration, and match evidence), stores the submission privately, and queues it as pending for administrator review.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/v4_512.nnue \
  --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY \
  --match-result "200 games vs embedded, YOUR SCORE AND ELO"
```

`--key` defaults to the `TTEST_WORKER_KEY` environment variable. The upload goes to `POST /api/nnue/submit` as JSON with base64 encoded network bytes and metadata. The tool prints the review status URL, and "My NNUE submissions" on the account page shows each submission's status and reviewer note. Pending and rejected networks stay private. Accepted networks are published for review at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root holds official releases. Signed-in administrators review submissions at `/admin/nnue`, download the network for testing, open the potential copy, write an accept or reject note, and reopen decisions when needed. Accepted networks can be promoted from `/admin/nnue` after confirming both a match test and a passing `tools/tactics.py` gate; promotion writes a new official `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json` to the publish directory and local data directory, removes the potential copy, records the contributor and promoting administrator, and stores the match and tactics confirmation in the manifest `promotion_evidence` and audit log. Rejected and pending networks are removed from `potential/`. Trioxide Test has no distributed NNUE trainer; training runs offline in the contributor's checkout. The Trioxide Test validator accepts TROXNNUE v1, v2, v4, and v5 submissions; v5 submissions record their king bucket count and layout in submission and promotion metadata.

## File format

TROXNNUE is little-endian: an 8-byte `TROXNNUE` magic, then `uint32` header fields, weight arrays, and a trailing FNV-1a `uint32` checksum over everything before it. Version 1 has `format_version`, `inputs` (768), and `hidden`; version 2 adds color-relative features with the same three header fields; version 4 adds `output_buckets` and a Q8 fixed-point `eval_scale` after `hidden`; version 5 adds `king_buckets` and a 32-byte bucket layout table after `eval_scale`. The layout table is indexed by the 32-square horizontally mirrored half in rank-major order (`rank * 4 + min(file, 7 - file)`), and each entry is the bucket id for that square.

Version 4 stores `int16` feature weights in `[768][hidden]` row-major order at scale 255, `int16` feature biases at scale 255, `int16` output weights in `[output_buckets][2 * hidden]` order at scale 64 with the side-to-move half first, and `int32` output biases per bucket at scale `255 * 64`. Hidden sizes from 1 to 1024 are supported. Hidden activations are SCReLU (`clamp(x, 0, 255)` squared, then divided by 255), and output bucket selection uses Bullet's `MaterialCount<8>` mapping over the piece count. The evaluation sums both perspective accumulators in the output layer. When output weights fit in `[-127, 127]`, the AVX2 output kernel uses the Lizard SCReLU multiply form and keeps activations in 16-bit lanes; otherwise it falls back to 32-bit products accumulated in 64-bit. `eval_scale` is stored as Q8 (`eval_scale * 256`).

Version 5 uses a 64-byte header (version 4's 28 bytes, `uint32 king_buckets`, then the 32 layout bytes). Feature weights are `int16` in `[king_buckets * 768][hidden]` row-major order: perspective features use the perspective's own king square, mirror ranks for Black, horizontally mirror files when the king is on the f-h files, and select the weight copy for the king's bucket id from the layout table. Output weights, biases, activations, and output buckets are the same as version 4. The C++ evaluator keeps one Finny cache entry per perspective and (bucket, mirror side), storing the accumulator and board snapshot from the last refresh so a king bucket change only applies the cached board diff. King bucket counts from 1 to 16 and hidden sizes up to 1024 are supported. Version 5 files can also carry a custom layout as long as every bucket id in `0..king_buckets-1` appears in the table.

## Using the network

Arsenic binaries include the official network compiled into the executable. The build reads the expected SHA-256 from `https://files.spectoria.dev/arsenic-nnue/manifest.json`, downloads `arsenic.nnue`, verifies it against that hash, and embeds it, so no external file is required at runtime and a promoted network does not require editing a build pin. Set `NNUE_SHA256` to pin a specific hash or `NNUE_FILE=/path/to/net.nnue` to embed a local network instead of downloading. The default `EvalFile` value is `<embedded>`. Set a different value to test a local network:

```text
setoption name EvalFile value build/nnue/my-net.nnue
```

Setting `EvalFile` to `<embedded>` reloads the compiled network, and `<empty>` returns Arsenic to its handcrafted evaluation.
