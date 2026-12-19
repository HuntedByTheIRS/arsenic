# NNUE trainer

`arsenic_nnue.py` is the single offline tool for training and submitting Arsenic's NNUE networks. It trains the quantized network that `trioxide::nnue` evaluates and exports a `.nnue` file for Arsenic's `EvalFile` option. It needs Python 3, NumPy, and PyTorch. The local `~/.venvs/nnue` environment provides them. `train.py` is a compatibility wrapper around the same tool for older commands.

## Data

One position per line: a FEN, then `|`, a tab, or whitespace, then the game result from White's point of view. Results can be `1-0`, `0-1`, `1/2-1/2`, or a number from 0 to 1. Blank lines and lines starting with `#` are ignored. Positions are encoded from the side to move, so results are flipped for Black-to-move lines.

```text
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5
```

## Training offline

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py train \
  --input positions.txt --out build/nnue/arsenic.nnue \
  --hidden 256 --epochs 20 --batch-size 1024 \
  --cpu-fraction 0.05
```

The trainer writes `arsenic.nnue` and a metadata sidecar `arsenic.nnue.json`. Use `--manifest PATH` to choose another sidecar path, `--notes TEXT` to record a short description, and `--init-net NET.nnue` to warm-start a run from an existing TROXNNUE v1 network. When `--init-net` is used, the network's hidden size replaces the default hidden size.

The model uses a sparse feature bag for the 768 inputs, matching the accumulator layout in libtrioxide, so each position only touches its active piece squares. On CUDA the default pipeline runs GPU training with a CPU thread preparing the next feature batch, which overlaps batch construction with GPU weight updates. `--cpu-fraction` above zero instead splits each batch between a GPU copy and a CPU copy of the model, runs both forward and backward passes concurrently, sums their gradients into a full-batch gradient, and steps a CPU master. CPU-only machines use `--device cpu`.

Measured on the RTX 5070 Ti with hidden 256 and batch 4096, the prefetched GPU path reached about 4.0M positions per second, versus about 3.0M with batch construction inside the loop. CPU-only training reached about 0.48M positions per second with four threads, and a 0.05 CPU gradient share reached about 2.3M positions per second because the CPU is much slower than the GPU and gradient exchange adds per-step overhead. `--threads` sets PyTorch CPU threads (four by default), and `--device cpu` trains without CUDA.

The export quantizes feature weights, biases, and output weights to int16 with scale 1024. Hidden activations clip to `[0, 127]` after shifting the accumulator right by 5, matching the trainer's `clamp(x, 0, 127 / 32)` activation. The script prints float validation loss, quantized validation loss, the correlation between float and quantized predictions, and the count of weights that saturated int16.

## Inspecting a network

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/arsenic.nnue
```

This validates the header and checksum and prints the hidden size, file size, SHA-256, and manifest metrics when the sidecar exists.

## Submitting a network

Create an account and a worker key on Trioxide Test, then submit the trained network and its manifest. The server checks the TROXNNUE header and checksum and queues the network as pending for administrator review.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/arsenic.nnue \
  --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY
```

`--key` defaults to the `TTEST_WORKER_KEY` environment variable. The upload goes to `POST /api/nnue/submit` as JSON with base64 encoded network bytes and the manifest metadata. Pending networks are published at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, while the `arsenic-nnue` root holds official releases. Signed-in administrators review submissions at `/admin/nnue`, download the network for testing, open the potential copy, and mark it accepted or rejected. Rejected networks are removed from `potential/`. Distributed shard training through TTest is paused; `ttest/nnue_worker.py` and the round coordinator remain in the repository for later use.

## File format

TROXNNUE v1 is little-endian: an 8-byte `TROXNNUE` magic, then three `uint32` fields for format version (1), inputs (768), and hidden size, then `int16` feature weights in `[768][hidden]` row-major order, `int16` feature bias, `int16` output weights, an `int32` scaled output bias, and a trailing FNV-1a `uint32` checksum over everything before it.

## Using the network

Arsenic binaries include the official network compiled into the executable. The build downloads `https://files.spectoria.dev/arsenic-nnue/arsenic.nnue`, checks its pinned SHA-256, and embeds it, so no external file is required at runtime. The default `EvalFile` value is `<embedded>`. Set a different value to test a local network:

```text
setoption name EvalFile value build/nnue/my-net.nnue
```

Setting `EvalFile` to `<embedded>` reloads the compiled network, and `<empty>` returns Arsenic to its handcrafted evaluation. To build with a local network instead of downloading, pass `NNUE_FILE=/path/to/net.nnue` to `./build.sh`.
