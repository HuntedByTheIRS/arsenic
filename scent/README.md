# SCENT evaluation

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed Arsenic eval architecture. `scent/SPEC.md` is the design specification. This directory will hold the format specification, the libtrioxide-side SCENT code, the tooling, and tests as the work lands.

## Why

TROXNNUE predicts one scalar from a dense hidden layer that mixes every feature into every unit. That makes the evaluation hard to inspect and debug, makes strength depend on hundreds of millions of labeled positions, lets a teacher's blind spots pass to the student, and gives little return for extra width. The existing measurements behind those claims are in `tools/nnue/README.md` and `CHANGELOG.md`.

SCENT keeps the incremental integer accumulators, dual perspectives, SCReLU activations, quantized weights, and material output buckets. It replaces the single hidden layer with named concept blocks that own disjoint feature sets, and it puts each block's output next to a handcrafted anchor with a hard residual bound. The score is an exact sum of named terms.

## Specification status

The specification covers v1 and v2:

- v1: concept blocks over piece-square rows, piece-count features, and a side-to-move constant; exact handcrafted anchors with zero-residual initialization and an `endgame` concept for the KPK lookup override; bounded concept residuals; explicit named interactions; the `SCENT` file format with feature group table and per-bucket bounds; an exact evaluation trace; defined concept metrics and invariants; basic quantization checks with concept attribution; and the first trainer changes. Endgame health is a minor goal: endgame anchors are traced, per-concept validation is split by phase, and an endgame validation slice reports metrics without dedicated endgame modeling yet.
- v2: sparse bitboard motif features for pawn structure, king safety, activity, threats, and space; outcome calibration; dual-teacher disagreement abstention; truth-set bias profiles; active labeling; the residual analyzer that drives gated concept growth; a dedicated endgame target using endgame features, tablebase truth labels, per-bucket `active_buckets` concepts, and an endgame truth and match gate; and quantization-error control with per-concept float-to-quantized drift reports, quantization-aware training or export compensation, optional per-concept scales, and an export drift gate.

The v1 prototype is started. The handcrafted evaluator exposes an exact concept breakdown with the KPK override, and `scent/` holds a working SCENT format, block incremental evaluator with `push_root`, `push_child`, and `pop`, runtime SIMD kernels for dual output and row updates, per-bucket bounds and active-bucket masks, concept masking, `scent init`, `inspect`, `trace`, `anchors`, `audit`, and `diff` commands, plus library tests. Format validation pins the fixed v1 concept feature ranges, requires unique complete anchor masks, and caps `eval_scale_q8`; kernel tests run scalar, SSE4.1, AVX2, and NEON in one process including saturated hidden-1024 stress cases. `scent/scent_train.py` trains a template layout in PyTorch from lines produced by `scent anchors`, keeps the anchors fixed, applies the template `eval_scale_permille`, fixes per-concept output biases at zero, bounds each concept residual, checks drift with export clipping and active buckets, and reads back its exported quantized SCENT file to verify every array. Both engines load SCENT files through `EvalFile` using the shared libtrioxide file sniffer, expose `EvalConceptMask` (rejecting unknown names), and answer `eval trace`; datagen also accepts SCENT networks, Ratsbane defaults to `<empty>`, and Arsenic keeps its embedded NNUE default. `tools/nnue/validate.py` recognizes SCENT files, reproduces integer inference with the `scent` CLI anchors, and reports per-concept residual statistics, residual and term ablation deltas, phase slices, and an endgame slice. `scent audit` checks the material, symmetry, king shield, passed-pawn, tempo, and KPK invariants per concept.

On 18,817 self-play positions from 600 handcrafted depth-4 games with depth-6 labels (1,813 validation positions, 685 mate labels skipped), the anchor-only validation cp MAE was 93.61 and the 12-epoch trained residual reached 75.17 in the float trainer and 75.31 after quantization, against 100.97 for the v4 512 control and 104.12 for the embedded v5 network on the same positions. The endgame slice (311 positions) was 96.08 cp MAE for SCENT, 112.74 for v4 512, and 162.12 for v5. `scent audit` passes on the zero-residual network and fails symmetry on the trained network (max mirrored residual delta 75 cp). The tactics gate fails at 20 of 28 for the trained network and 21 of 28 for anchor-only SCENT. A warm release `--native` leaf benchmark over 6 positions measured handcrafted 88.2 ns, breakdown 75.4 ns, SCENT zero 716.0 ns, trained 712.4 ns, SCENT without anchors 623.4 ns, embedded v5 716.7 ns, and v4 512 968.7 ns; Arsenic `bench 6` reached 2.04M NPS with SCENT against 4.60M for v4 512, below the 90 percent NPS gate. The trainer reports per-concept float-to-quantized drift: on 512 validation positions the largest errors were 13.25 cp on pawns, 11.27 cp on material, and 11.15 cp on heavies, with mean signed drift between -0.95 and +0.67 cp. These numbers are a first small-sample gate run, not a strength claim.

Measured on a release `--native` build: a 128-hidden dual output call takes 39.8 ns scalar, 19.8 ns SSE4.1, and 24.8 ns AVX2; parity tests cover scalar, SSE4.1, AVX2, and NEON; `TRIOXIDE_SIMD_ISA` forces an ISA. Accumulator setup and anchor computation still dominate whole-eval cost, so batched row accumulation and anchor caching are the next speed steps.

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
build/scent/scent audit --net build/scent/candidate.scent
build/scent/scent diff --net-a build/scent/default.scent \
  --net-b build/scent/candidate.scent --data build/nnue/selfplay.anchors.txt
~/.venvs/nnue/bin/python tools/nnue/validate.py \
  --net build/scent/candidate.scent --data build/nnue/selfplay.anchors.txt
```
