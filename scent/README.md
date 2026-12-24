# SCENT evaluation

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed Arsenic eval architecture. `scent/SPEC.md` is the design specification. This directory will hold the format specification, the libtrioxide-side SCENT code, the tooling, and tests as the work lands.

## Why

TROXNNUE predicts one scalar from a dense hidden layer that mixes every feature into every unit. That makes the evaluation hard to inspect and debug, makes strength depend on hundreds of millions of labeled positions, lets a teacher's blind spots pass to the student, and gives little return for extra width. The existing measurements behind those claims are in `tools/nnue/README.md` and `CHANGELOG.md`.

SCENT keeps the incremental integer accumulators, dual perspectives, SCReLU activations, quantized weights, and material output buckets. It replaces the single hidden layer with named concept blocks that own disjoint feature sets, and it puts each block's output next to a handcrafted anchor with a hard residual bound. The score is an exact sum of named terms.

## Specification status

The specification covers v1 and v2:

- v1: concept blocks over piece-square rows, piece-count features, and a side-to-move constant; exact handcrafted anchors with zero-residual initialization and an `endgame` concept for the KPK lookup override; bounded concept residuals; explicit named interactions; the `SCENT` file format with feature group table and per-bucket bounds; an exact evaluation trace; defined concept metrics and invariants; basic quantization checks with concept attribution; and the first trainer changes. Endgame health is a minor goal: endgame anchors are traced, per-concept validation is split by phase, and an endgame validation slice reports metrics without dedicated endgame modeling yet.
- v2: sparse bitboard motif features for pawn structure, king safety, activity, threats, and space; outcome calibration; dual-teacher disagreement abstention; truth-set bias profiles; active labeling; the residual analyzer that drives gated concept growth; a dedicated endgame target using endgame features, tablebase truth labels, per-bucket `active_buckets` concepts, and an endgame truth and match gate; and quantization-error control with per-concept float-to-quantized drift reports, quantization-aware training or export compensation, optional per-concept scales, and an export drift gate.

The v1 prototype is started. The handcrafted evaluator exposes an exact concept breakdown with the KPK override, and `scent/` holds a working SCENT format, block incremental evaluator with `push_root`, `push_child`, and `pop`, runtime SIMD kernels for dual output and row updates, per-bucket bounds and active-bucket masks, concept masking, `scent init`, `scent inspect`, `scent trace`, and `scent anchors` commands, plus library tests. Format validation pins the fixed v1 concept feature ranges, requires unique complete anchor masks, and caps `eval_scale_q8`; kernel tests run scalar, SSE4.1, AVX2, and NEON in one process including saturated hidden-1024 stress cases. `scent/scent_train.py` trains a template layout in PyTorch from lines produced by `scent anchors`, keeps the anchors fixed, fixes per-concept output biases at zero, bounds each concept residual, checks drift with export clipping and active buckets, and reads back its exported quantized SCENT file to verify every array. Both engines load SCENT files through `EvalFile` by magic bytes, expose `EvalConceptMask` (rejecting unknown names), and answer `eval trace`; Ratsbane defaults to `<empty>` and Arsenic keeps its embedded NNUE default. On 18,817 self-play positions from 600 handcrafted depth-4 games with depth-6 labels, the anchor-only validation cp MAE was 93.61 and the 12-epoch trained residual reached 75.17 (1,813 validation positions, 685 mate labels skipped); this is a pipeline check on a small sample, not a strength claim. The trainer reports per-concept float-to-quantized drift: on 512 validation positions the largest errors were 13.25 cp on pawns, 11.27 cp on material, and 11.15 cp on heavies, with mean signed drift between -0.95 and +0.67 cp. Measured on a release `--native` build: a 128-hidden dual output call takes 39.8 ns scalar, 19.8 ns SSE4.1, and 24.8 ns AVX2; parity tests cover scalar, SSE4.1, AVX2, and NEON; `TRIOXIDE_SIMD_ISA` forces an ISA. Arsenic `bench 6` with the default zero-residual SCENT file runs at 2.13M NPS against 4.77M for embedded TROXNNUE and 4.40M for handcrafted. Accumulator setup and row updates still dominate whole-eval cost, so batched row accumulation is the next speed step. The trainer requires PyTorch, installed separately; `tools/nnue/requirements.txt` lists only NumPy.

`scent/SPEC.md` is the source of truth for the format and the evaluation contract.

The trainer needs PyTorch (CUDA optional), which is not in `tools/nnue/requirements.txt`.

```bash
python3 build.py scent
build/scent/scent init --out build/scent/default.scent
build/scent/scent inspect --net build/scent/default.scent
build/scent/scent trace --net build/scent/default.scent \
  "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
build/scent/scent anchors --net build/scent/default.scent \
  --input build/nnue/selfplay.txt --output build/nnue/selfplay.anchors.txt
~/.venvs/nnue/bin/python scent/scent_train.py \
  --template build/scent/default.scent --data build/nnue/selfplay.anchors.txt \
  --out build/scent/candidate.scent --epochs 12
```
