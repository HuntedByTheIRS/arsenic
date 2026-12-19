# NNUE trainer

`arsenic_nnue.py` is the single offline tool for Arsenic's NNUE workflow. It has four commands:

- `selfplay` runs Arsenic against itself and writes self-play positions.
- `train` trains a quantized network on those positions with the GPU and CPU together when CUDA is available.
- `inspect` validates a `.nnue` file and prints its metadata.
- `submit` uploads a finished network to Trioxide Test for review.

The exported TROXNNUE v1 file is evaluated by `trioxide::nnue` in libtrioxide and loaded by Arsenic through `EvalFile`. `train.py` is a compatibility wrapper around the same tool for older commands.

## Setup

The tool needs Python 3, NumPy, and PyTorch. Install them in a virtual environment:

```bash
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
```

On CUDA machines, install the PyTorch build that matches your CUDA version. CPU only training works with `--device cpu`.

## Generating self-play data

Build the engine first, then generate positions from self-play:

```bash
./build.sh --release --native arsenic
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic \
  --out build/nnue/selfplay.txt \
  --games 20 --depth 4 --max-plies 100 \
  --positions-per-game 24
```

The engine plays both sides from randomized openings. Each game starts with random legal moves (`--random-plies`, default 8), skips the opening plies when sampling (`--skip-plies`, default 8), samples positions evenly up to `--positions-per-game`, and labels each sampled position with the game result. Positions that repeat across games are merged by the first four FEN fields and the averaged result is written as `1-0`, `0-1`, `1/2-1/2`, or a decimal in `[0, 1]`. Games that reach `--max-plies` without a result count as draws. Optional flags include `--start-fen`, `--resign-score` in centipawns with `--resign-plies` (disabled by default), `--threads`, `--hash`, `--option NAME=VALUE` for extra UCI options, `--seed`, and `--timeout` in seconds.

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
  --hidden 256 --epochs 20 --batch-size 1024 \
  --cpu-fraction 0.05
```

The trainer writes `arsenic.nnue` and a metadata sidecar `arsenic.nnue.json`. Use `--manifest PATH` to choose another sidecar path, `--notes TEXT` to record a short description, and `--init-net NET.nnue` to warm-start a run from an existing TROXNNUE v1 network. When `--init-net` is used, the network's hidden size replaces the default hidden size. The sidecar records float and quantized validation loss, position count, epochs, batch size, learning rate, weight decay, device, dataset and init network names, training time, throughput, and int16 saturation counts.

The model uses a sparse feature bag for the 768 inputs, matching the accumulator layout in libtrioxide, so each position only touches its active piece squares. On CUDA the default pipeline runs GPU training with a CPU thread preparing the next feature batch, which overlaps batch construction with GPU weight updates. `--cpu-fraction` above zero instead splits each batch between a GPU copy and a CPU copy of the model, runs both forward and backward passes concurrently, sums their gradients into a full-batch gradient, and steps a CPU master. CPU-only machines use `--device cpu`.

Measured on the RTX 5070 Ti with hidden 256 and batch 4096, the prefetched GPU path reached about 4.0M positions per second, versus about 3.0M with batch construction inside the loop. CPU-only training reached about 0.48M positions per second with four threads, and a 0.05 CPU gradient share reached about 2.3M positions per second because the CPU is much slower than the GPU and gradient exchange adds per-step overhead. `--threads` sets PyTorch CPU threads (four by default).

The export quantizes feature weights, biases, and output weights to int16 with scale 1024. Hidden activations clip to `[0, 127]` after shifting the accumulator right by 5, matching the trainer's `clamp(x, 0, 127 / 32)` activation. The script prints float validation loss, quantized validation loss, the correlation between float and quantized predictions, and the count of weights that saturated int16.

## Inspecting a network

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/arsenic.nnue
```

This validates the header and checksum and prints the hidden size, file size, SHA-256, and manifest metrics when the sidecar exists.

## Submitting a network

Create an account and a worker key on Trioxide Test, then submit the trained network and its manifest. The server checks the TROXNNUE header and checksum and queues the network as pending for administrator review. Submitted metadata is normalized into one schema on the server, so `validation_loss`, `quantized_loss`, positions, epochs, dataset, init network, device, and SHA-256 are consistent across submissions.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/arsenic.nnue \
  --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY
```

`--key` defaults to the `TTEST_WORKER_KEY` environment variable. The upload goes to `POST /api/nnue/submit` as JSON with base64 encoded network bytes and the manifest metadata. Pending networks are published at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root holds official releases. Signed-in administrators review submissions at `/admin/nnue`, download the network for testing, open the potential copy, write an accept or reject note, and reopen decisions when needed. Accepted networks can be promoted from `/admin/nnue`; promotion writes a new official `arsenic.nnue`, `arsenic-v<N>.nnue`, float weights, and `manifest.json`, removes the potential copy, updates the manifest with validation and quantized loss, and records the contributor and promoting administrator. Rejected networks are removed from `potential/`.

Distributed shard training through TTest is disabled by default. `ttest/nnue_worker.py` and the round coordinator remain in the repository for later use and turn on with `TTEST_NNUE_DISTRIBUTED=1`.

## File format

TROXNNUE v1 is little-endian: an 8-byte `TROXNNUE` magic, then three `uint32` fields for format version (1), inputs (768), and hidden size, then `int16` feature weights in `[768][hidden]` row-major order, `int16` feature bias, `int16` output weights, an `int32` scaled output bias, and a trailing FNV-1a `uint32` checksum over everything before it.

## Using the network

Arsenic binaries include the official network compiled into the executable. The build downloads `https://files.spectoria.dev/arsenic-nnue/arsenic.nnue`, checks its pinned SHA-256, and embeds it, so no external file is required at runtime. The default `EvalFile` value is `<embedded>`. Set a different value to test a local network:

```text
setoption name EvalFile value build/nnue/my-net.nnue
```

Setting `EvalFile` to `<embedded>` reloads the compiled network, and `<empty>` returns Arsenic to its handcrafted evaluation. To build with a local network instead of downloading, pass `NNUE_FILE=/path/to/net.nnue` to `./build.sh`.
