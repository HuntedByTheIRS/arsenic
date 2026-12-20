# NNUE trainer

`arsenic_nnue.py` is the single offline tool for Arsenic's NNUE workflow. It has four commands:

- `selfplay` runs Arsenic against itself and writes self-play positions.
- `train` trains a quantized network on those positions on the GPU with CPU batch prefetch when CUDA is available, plus an optional CPU gradient split.
- `inspect` validates a `.nnue` file and prints its metadata.
- `submit` uploads a finished network to Trioxide Test for review.

The exported TROXNNUE v2 file is evaluated by `trioxide::nnue` in libtrioxide and loaded by Arsenic through `EvalFile`. Version 1 networks remain loadable with the original absolute-color feature layout. TROXNNUE v4 networks use Bullet's dual-perspective SCReLU layout with eight material output buckets, and Bullet training exports them through `tools/nnue/bullet_export.py`. `train.py` is a compatibility wrapper around the same tool for older commands.

## Setup

The tool needs Python 3, NumPy, and PyTorch. Install them in a virtual environment:

```bash
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
```

On CUDA machines, install the PyTorch build that matches your CUDA version before the requirements file, then verify it:

```bash
~/.venvs/nnue/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
~/.venvs/nnue/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use the CUDA wheel index that matches your driver from pytorch.org. Tested with torch 2.14.1+cu130 and numpy 2.5.5. When CUDA is unavailable, `train` warns and falls back to CPU; CPU only training also works with `--device cpu`. The standalone script and requirements file are also served by Trioxide Test at `/worker/arsenic_nnue.py` and `/worker/nnue_requirements.txt`.

## Generating self-play data

Build the engine first, then generate positions from self-play:

```bash
./build.sh --release --native arsenic
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic \
  --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64
```

A 20-game run at depth 4 is a smoke test with roughly 480 positions, not enough for a useful network. Serious runs need hundreds of thousands of positions. The engine plays both sides from randomized openings. By default each game begins with random legal moves (`--random-plies`, 8), skips the opening plies when sampling (`--skip-plies`, 8), samples positions evenly up to `--positions-per-game`, and labels each sampled position with the game result. `--openings FILE` reuses a named UCI move opening file such as `tools/openings_random.txt`, or a file with one FEN per line. Positions that repeat across games are merged by the first four FEN fields and the averaged result is written as `1-0`, `0-1`, `1/2-1/2`, or a decimal in `[0, 1]`. `--append` merges new positions into an existing output file. To generate in parallel, start several processes with different `--seed` values and output paths, then concatenate the files. Games that reach `--max-plies` without a result count as draws. Optional flags include `--start-fen`, `--resign-score` in centipawns with `--resign-plies` (disabled by default), `--threads`, `--hash`, `--option NAME=VALUE` for extra UCI options, `--seed`, and `--timeout` in seconds.

Raise `--games` and `--depth` for more and better data. A short smoke run is:

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic --out build/nnue/smoke.txt \
  --games 2 --depth 2 --max-plies 24 --skip-plies 4 \
  --random-plies 4 --positions-per-game 6 --threads 2
```

## Data format

Training input is one position per line: a FEN, then `|`, a tab, or whitespace, then the game result from White's point of view. Results can be `1-0`, `0-1`, `1/2-1/2`, or a number from 0 to 1. Blank lines and lines starting with `#` are ignored. Positions are encoded from the side to move, so results are flipped for Black-to-move lines.

```text
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5
```

## Training offline

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py train \
  --input build/nnue/selfplay.txt --out build/nnue/arsenic.nnue \
  --hidden 256 --epochs 20 --batch-size 1024
```

The trainer writes `arsenic.nnue` and a metadata sidecar `arsenic.nnue.json`. Use `--manifest PATH` to choose another sidecar path, `--notes TEXT` to record a short description, `--format-version 1|2` to choose the feature layout, and `--init-net NET.nnue` to warm-start a run from an existing TROXNNUE network of the same format version. When `--init-net` is used, its format version and hidden size replace the defaults. The sidecar records float and quantized validation loss, correlation, position count, epochs, batch size, learning rate, weight decay, seed, device, dataset and init network names, training time, throughput, and int16 saturation counts.

The model uses a sparse feature bag for the 768 inputs, matching the accumulator layout in libtrioxide, so each position only touches its active piece squares. On CUDA the default pipeline runs GPU training with a CPU thread preparing the next feature batch, which overlaps batch construction with GPU weight updates. `--cpu-fraction` above zero instead splits each batch between a GPU copy and a CPU copy of the model, runs both forward and backward passes concurrently, sums their gradients into a full-batch gradient, and steps a CPU master. Leave `--cpu-fraction` at zero for the fastest measured setup on the RTX 5070 Ti; CPU-only machines use `--device cpu`. Training uses AdamW with `--weight-decay` defaulting to 0, so regularization does not overwhelm the small WDL gradients at initialization.

Measured on the RTX 5070 Ti with hidden 256 and batch 4096, the default prefetched GPU path reached about 4.0M positions per second, versus about 3.0M with batch construction inside the loop. CPU-only training reached about 0.48M positions per second with four threads, and a 0.05 CPU gradient share reached about 2.3M positions per second because the CPU is much slower than the GPU and gradient exchange adds per-step overhead. `--threads` sets PyTorch CPU threads (four by default).

The export quantizes feature weights, biases, and output weights to int16 with scale 1024. Hidden activations clip to `[0, 127]` after shifting the accumulator right by 5, matching the trainer's `clamp(x, 0, 127 / 32)` activation. The script prints float validation loss, quantized validation loss, the correlation between float and quantized predictions, and the count of weights that saturated int16.

## Inspecting a network

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/arsenic.nnue
```

This validates the header and checksum and prints the hidden size, file size, SHA-256, and all manifest metrics when the sidecar exists.

## Bullet training

The `tools/nnue/bullet` crate trains TROXNNUE v4 networks with [Bullet](https://github.com/jw1912/bullet). The network is `(768 -> hidden) x2 -> 1` with SCReLU, shared feature weights across both perspectives, and eight material output buckets. Bullet trains these networks much faster than the Python trainer and exports a quantised checkpoint that `bullet_export.py` converts into TROXNNUE v4.

Build the trainer and Bullet's data converter:

```bash
(cd tools/nnue/bullet && cargo build --release)
(cd /path/to/bullet && cargo build --release -p bullet-utils)
```

Convert `FEN | probability` data to Bullet text, then to BulletFormat. The probability is white-relative and the score conversion uses the Arsenic WDL scale (`0.00368208`), so pass the reciprocal (`271.5856`) as `--eval-scale` to training and export:

```bash
python3 tools/nnue/bullet_data.py positions.txt build/nnue/positions.txt
bullet-utils convert --from text --input build/nnue/positions.txt --output build/nnue/positions.data
tools/nnue/bullet/target/release/arsenic-bullet \
  --data build/nnue/positions.data --out-dir build/nnue/bullet \
  --net-id v4_512 --hidden 512 --superbatches 100 \
  --batch-size 16384 --batches-per-superbatch 1000 \
  --lr 0.001 --final-lr 0.00001 --wdl 0.0 --eval-scale 271.5856
python3 tools/nnue/bullet_export.py \
  build/nnue/bullet/v4_512-100/quantised.bin build/nnue/v4_512.nnue \
  --hidden 512 --buckets 8 --eval-scale 271.5856
```

Bullet's text converter only accepts `1.0`, `0.5`, and `0.0` for the result field, and `bullet_data.py` normalizes decimal results to those tokens. Train with `--wdl 0.0` when the dataset contains static score labels; for scored or WDL game data, use a non-zero WDL blend and keep the eval scale consistent across training, export, and evaluation. The Bullet trainer pins revision `d8a6bee2654fa47c2ac826a5562d72287d703016`, enables CUDA by default, and builds without CUDA with `cargo build --release --no-default-features`.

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

Create an account and a worker key on Trioxide Test. The account must be active; pending accounts receive a 403 error until an administrator approves them. Submit the trained network and its manifest. The server checks the TROXNNUE header and checksum, stores the submission privately, and queues it as pending for administrator review. Submitted metadata is normalized into one schema on the server, so validation loss, quantized loss, run configuration, match evidence, dataset, init network, device, and SHA-256 are consistent across submissions.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/arsenic.nnue \
  --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY \
  --match-result "200 games vs embedded, YOUR SCORE AND ELO"
```

`--key` defaults to the `TTEST_WORKER_KEY` environment variable. The upload goes to `POST /api/nnue/submit` as JSON with base64 encoded network bytes and the manifest metadata. The tool prints the review status URL, and "My NNUE submissions" on the account page shows each submission's status and reviewer note. Pending and rejected networks stay private. Accepted networks are published for review at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root holds official releases. Signed-in administrators review submissions at `/admin/nnue`, download the network for testing, open the potential copy, write an accept or reject note, and reopen decisions when needed. Accepted networks can be promoted from `/admin/nnue` after confirming a match test; promotion writes a new official `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json` to the publish directory and local data directory, removes the potential copy, updates the manifest with validation and quantized loss, and records the contributor and promoting administrator. Rejected and pending networks are removed from `potential/`.

Distributed shard training through TTest is disabled by default. `ttest/nnue_worker.py` and the round coordinator remain in the repository for later use and turn on with `TTEST_NNUE_DISTRIBUTED=1`.

## File format

TROXNNUE is little-endian: an 8-byte `TROXNNUE` magic, then three `uint32` fields for format version, inputs (768), and hidden size, then `int16` feature weights in `[768][hidden]` row-major order, `int16` feature bias, `int16` output weights, an `int32` scaled output bias, and a trailing FNV-1a `uint32` checksum over everything before it. Version 1 uses absolute piece colors with mirrored squares for Black. Version 2 maps pieces to color-relative own and opponent types before mirroring squares for Black, so both colors share feature rows and train from twice the effective data. Version 4 extends the header with `output_buckets` and a Q8 fixed-point `eval_scale`, stores `[768][hidden]` feature weights at scale 255, stores `[output_buckets][2 * hidden]` output weights at scale 64 with the side-to-move half first, and stores `int32` output biases per bucket at scale `255 * 64`. Its hidden activation is SCReLU and output bucket selection matches Bullet's `MaterialCount` layout. `inspect` reports the file version for v1 and v2 networks; v4 networks are produced by `bullet_export.py`.

## Using the network

Arsenic binaries include the official network compiled into the executable. The build reads the expected SHA-256 from `https://files.spectoria.dev/arsenic-nnue/manifest.json`, downloads `arsenic.nnue`, verifies it against that hash, and embeds it, so no external file is required at runtime and a promoted network does not require editing a build pin. Set `NNUE_SHA256` to pin a specific hash or `NNUE_FILE=/path/to/net.nnue` to embed a local network instead of downloading. The default `EvalFile` value is `<embedded>`. Set a different value to test a local network:

```text
setoption name EvalFile value build/nnue/my-net.nnue
```

Setting `EvalFile` to `<embedded>` reloads the compiled network, and `<empty>` returns Arsenic to its handcrafted evaluation. To build with a local network instead of downloading, pass `NNUE_FILE=/path/to/net.nnue` to `./build.sh`.
