# NNUE tooling

Arsenic's NNUE pipeline has two parts:

- `tools/nnue/bullet` is the Rust `arsenic-bullet` trainer. It trains the dual-perspective SCReLU network with eight material output buckets using [Bullet](https://github.com/jw1912/bullet) and writes TROXNNUE v4 or v5 weights through `bullet_export.py`. Version 5 uses Bullet's `ChessBucketsMirrored` inputs.
- `tools/nnue/arsenic_nnue.py` is the Python helper for generating self-play data, inspecting a network, and submitting a finished network to Trioxide Test.

`trioxide::nnue` in libtrioxide loads TROXNNUE v1, v2, v4, and v5 files through `EvalFile`. Version 1 networks use the original absolute-color feature layout. Version 2 uses color-relative features with a single perspective. Version 4 uses Bullet's dual-perspective SCReLU layout with material output buckets. Version 5 adds configurable mirrored king buckets, with one feature-weight copy per king bucket per perspective and a Finny accumulator cache for cheap bucket switches.

## Setup

The Python helper needs Python 3 and NumPy:

```bash
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
```

Build the Bullet trainer. The crate pins Bullet revision `d8a6bee2654fa47c2ac826a5562d72287d703016` and enables CUDA by default, so training needs Cargo and a CUDA toolkit:

```bash
(cd tools/nnue/bullet && cargo build --release)
```

`--no-default-features` builds without CUDA and is enough for the `convert` subcommand. The standalone helper scripts are also served by Trioxide Test at `/worker/arsenic_nnue.py` and `/worker/nnue_requirements.txt`.

## Generating self-play data

The native C++ generator `build/datagen/datagen` links against libtrioxide and writes the same `FEN | score | result` lines without UCI subprocesses:

```bash
./build.sh --release --native datagen
build/datagen/datagen --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64 --workers 8
```

It supports startpos or `--openings`, depth and node budgets, quiet filtering, deduplication, append merging, and text or binary output. See `tools/README.md` for the full option list and binary format.

The Python helper remains available. Build the engine first, then generate positions from self-play:

```bash
./build.sh --release --native arsenic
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

Two-column labels without search scores write a dummy `0.5` in the result column, so keep the default constant WDL blend of `0.0`. Scored game data with real outcomes can use a taper: pass `--wdl 0.3 --wdl-end 0.75` and `--eval-scale 400`, and use the same eval scale when exporting. Pass `--wdl F` alone for a constant blend. Keep the eval scale consistent across training, export, and evaluation.

## Training with Bullet

Convert the data to Bullet's binary format, then train the v4 network:

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic \
  --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64 --write-scores
~/.venvs/nnue/bin/python tools/nnue/bullet_data.py \
  build/nnue/selfplay.txt build/nnue/selfplay.bullet.txt
tools/nnue/bullet/target/release/arsenic-bullet convert \
  --input build/nnue/selfplay.bullet.txt \
  --output build/nnue/selfplay.data
tools/nnue/bullet/target/release/arsenic-bullet \
  --data build/nnue/selfplay.data \
  --out-dir build/nnue/bullet --net-id v4_512 \
  --hidden 512 --superbatches 100 \
  --batch-size 16384 --batches-per-superbatch 1000 \
  --lr 0.001 --final-lr 0.00001 \
  --wdl 0.3 --wdl-end 0.75 --eval-scale 400
```

The defaults are a 16384 batch size, cosine learning-rate decay from 0.001 to 0.00001, evaluation scale 271.5856, and a constant WDL blend of 0.0, which matches two-column probability or result labels converted by `bullet_data.py`. For scored game data from `--write-scores`, pass the taper explicitly and keep export on the same scale. The hidden layer defaults to 512, which suits datasets of a few million positions. The engine and trainer accept up to 1024, but benchmark 768 and 1024 in real matches at the target clock before moving up, since evaluation cost grows with hidden width. Output buckets stay at eight.

The architecture is `(768 -> hidden) x2 -> 1` with shared feature weights across both perspectives, SCReLU activations, eight material output buckets, and quantization QA 255, QB 64, SCALE 400. The trainer uses AdamW, whose default clipping keeps output weights inside `[-127, 127]`; the exporter warns when trained weights exceed that range because inference then uses the slower wide kernel. Set `batches-per-superbatch` to about the number of positions divided by the batch size; the trainer writes checkpoints under `build/nnue/bullet/<net-id>-<superbatch>/`. A small 512-hidden smoke run over 3.2M positions took 15.5 seconds on an RTX 5070 Ti at roughly 6.5M positions per second.

A 2026-12-21 width benchmark trained v4 networks with 512, 768, and 1024 hidden units on 1,039,874 depth-4 self-play positions with identical settings. In 400-game depth-7 matches, 1024 scored -12.2 Elo against 512 and -30.5 against 768; in 200-game 2+0.02 matches it scored -33.1 against 512 and +10.4 against 768, all with confidence intervals crossing zero. `bench 8` NPS fell from 3.40M to 2.89M to 2.59M. Keep the 1024 cap and prioritize training data and network quality before widening further.

Version 5 training is opt-in with `--format v5 --king-buckets 8` (or `16`). It switches Bullet to `ChessBucketsMirrored` with a uniform 32-entry bucket table, giving each perspective its own feature weights selected by that perspective's own king bucket. The default remains v4. Splitting features into 8 or 16 king buckets starves each bucket on small datasets of a few million positions, so train v5 only once the dataset is large enough. The trainer currently exposes uniform bucket layouts only; custom layouts can be supplied to the exporter with `--bucket-layout` when the matching checkpoint is produced.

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

Pass the result to `submit --match-result "..."` so reviewers see it. Promotion from `/admin/nnue` asks the administrator to confirm the network was tested in a match.

## Submitting a network

Create an account and a worker key on Trioxide Test. The account must be active; pending accounts receive a 403 error until an administrator approves them. Submit the trained network. The server checks the TROXNNUE header and checksum, normalizes metadata into one schema (including format version, hidden size, output buckets, eval scale, run configuration, and match evidence), stores the submission privately, and queues it as pending for administrator review.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/v4_512.nnue \
  --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY \
  --match-result "200 games vs embedded, YOUR SCORE AND ELO"
```

`--key` defaults to the `TTEST_WORKER_KEY` environment variable. The upload goes to `POST /api/nnue/submit` as JSON with base64 encoded network bytes and metadata. The tool prints the review status URL, and "My NNUE submissions" on the account page shows each submission's status and reviewer note. Pending and rejected networks stay private. Accepted networks are published for review at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root holds official releases. Signed-in administrators review submissions at `/admin/nnue`, download the network for testing, open the potential copy, write an accept or reject note, and reopen decisions when needed. Accepted networks can be promoted from `/admin/nnue` after confirming a match test; promotion writes a new official `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json` to the publish directory and local data directory, removes the potential copy, and records the contributor and promoting administrator. Rejected and pending networks are removed from `potential/`. Trioxide Test has no distributed NNUE trainer; training runs offline in the contributor's checkout. The Trioxide Test validator currently accepts TROXNNUE v1, v2, and v4 submissions; v5 networks load in Arsenic directly but server-side submission validation is not updated yet.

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
