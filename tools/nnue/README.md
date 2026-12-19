# NNUE trainer

`train.py` trains the quantized network that `trioxide::nnue` evaluates and exports a `.nnue` file for Arsenic's `EvalFile` option. It needs PyTorch with CUDA and NumPy; this machine's `~/.venvs/nnue` environment provides both.

## Data

One position per line: a FEN, then `|`, a tab, or whitespace, then the game result from White's point of view. Results can be `1-0`, `0-1`, `1/2-1/2`, or a number from 0 to 1. Blank lines and lines starting with `#` are ignored. Positions are encoded from the side to move, so results are flipped for Black-to-move lines.

```text
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5
```

## Training

```bash
~/.venvs/nnue/bin/python tools/nnue/train.py \
  --input positions.txt --out build/nnue/arsenic.nnue \
  --hidden 256 --epochs 20 --batch-size 1024
```

The model uses a sparse feature bag for the 768 inputs, matching the accumulator layout in libtrioxide, so each position only touches its active piece squares. On CUDA the default pipeline runs GPU training with a CPU thread preparing the next feature batch, which overlaps batch construction with GPU weight updates. `--cpu-fraction` above zero instead splits each batch between a GPU copy and a CPU copy of the model, runs both forward and backward passes concurrently, sums their gradients into a full-batch gradient, and steps a CPU master; the option is there for slower GPUs or wider networks where a CPU share can help.

Measured on the RTX 5070 Ti with hidden 256 and batch 4096, the prefetched GPU path reached about 4.0M positions per second, versus about 3.0M with batch construction inside the loop. CPU-only training reached about 0.48M positions per second with four threads, and a 0.05 CPU gradient share reached about 2.3M positions per second because the CPU is much slower than the GPU and gradient exchange adds per-step overhead. The default keeps the faster prefetched path; `--threads` sets PyTorch CPU threads (four by default), and `--device cpu` trains without CUDA.

The export quantizes feature weights, biases, and output weights to int16 with scale 1024. Hidden activations clip to `[0, 127]` after shifting the accumulator right by 5, matching the trainer's `clamp(x, 0, 127 / 32)` activation. The script prints float validation loss, quantized validation loss, the correlation between float and quantized predictions, and the count of weights that saturated int16.

## File format

TROXNNUE v1 is little-endian: an 8-byte `TROXNNUE` magic, then three `uint32` fields for format version (1), inputs (768), and hidden size, then `int16` feature weights in `[768][hidden]` row-major order, `int16` feature bias, `int16` output weights, an `int32` scaled output bias, and a trailing FNV-1a `uint32` checksum over everything before it.

## Using the network

```text
setoption name EvalFile value build/nnue/arsenic.nnue
```

Setting `EvalFile` to `<empty>` returns Arsenic to its handcrafted evaluation.

## Distributed training

`ttest/` can coordinate training across volunteers using `ttest/nnue_worker.py` and the functions added to this script. The server stores the dataset, assigns shards to approved trainers, averages returned float weights weighted by positions, exports TROXNNUE v1, and publishes `arsenic.nnue`, versioned networks, `weights-vN.npz`, and `manifest.json` under `files.spectoria.dev/arsenic-nnue` by default. See `ttest/README.md` for the page, admin controls, and worker commands.
