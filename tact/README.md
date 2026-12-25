# TACT evaluator

TACT is the successor to SCENT: a dense shared-trunk chess evaluator with named additive readout heads and versioned feature groups. The full format and evaluation rules are in [SPEC.md](SPEC.md).

The evaluator uses a dual-perspective sparse integer accumulator, SCReLU hidden activation, material output buckets, and linear readout heads. Export folds all head output weights into one runtime head, so the runtime output shape matches a dense NNUE while trace mode still reports the exact per-head raw terms. The current implementation is a scalar reference, not a SIMD leaf kernel. Feature groups own row ranges rather than hidden units. A handcrafted HCE breakdown is used as training-time pretraining supervision, not on the eval path. An optional monotone calibration table maps centipawn scores to win probability.

## Layout

- `include/tact/schema.hpp`: v1 constants, limits, extractor ids, quantization, bucket rule.
- `include/tact/format.hpp` and `src/format.cpp`: network struct, validation, binary codec, file IO.
- `include/tact/features.hpp` and `src/features.cpp`: active row extraction for piece-square, piece-count, side-to-move, and activity motifs.
- `include/tact/eval.hpp` and `src/eval.cpp`: stateless and incremental evaluation, trace, calibration.
- `src/main.cpp`: CLI.
- `trace_schema.py`: Python mirror of the schema.
- `tests/`: C++ codec, evaluation, and schema parity tests.

## Build and test

```bash
python3 build.py tact
python3 build.py test
```

The CLI is written to `build/tact/tact`.

## Usage

```bash
build/tact/tact init --out default.tact
build/tact/tact init --out multi.tact --hidden 64 --heads 3
build/tact/tact inspect --net default.tact
build/tact/tact trace --net default.tact "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
build/tact/tact eval --net default.tact "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
build/tact/tact schema
```

A zero network evaluates to zero. The reference PyTorch exporter and initial training results live in `tact/experiments/`; see `tact/experiments/TACT_RESULTS.md`. Scores are from the side-to-move perspective.

## Status

Implemented in v1: format v1 codec with structural validation, a 2.92 MB file size cap, and checksum, four v1 feature extractors, dual-perspective reference evaluation with content-fingerprint rebinding, exact additive head trace with folded runtime head, reference row-diff incremental stack, calibration table with validation, CLI including multi-head `init`, C++ tests, CLI and golden-byte tests, and Python schema parity.

Planned: engine-side export integration with a decided drift threshold, SIMD kernels and leaf benchmarks, king-bucket input conditioning, extra feature groups, truth or endgame heads, regime experts, and engine integration. A reference PyTorch exporter, QAT training harness, and initial results are in `tact/experiments/`. TACT v1 cannot load the embedded v5 TROXNNUE network and has no measured leaf speed or playing strength against it; it is a reference prototype, not a replacement yet.
