# SCENT evaluation

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed Arsenic eval architecture. `scent/SPEC.md` is the design specification. This directory will hold the format specification, the libtrioxide-side SCENT code, the tooling, and tests as the work lands.

## Why

TROXNNUE predicts one scalar from a dense hidden layer that mixes every feature into every unit. That makes the evaluation hard to inspect and debug, makes strength depend on hundreds of millions of labeled positions, lets a teacher's blind spots pass to the student, and gives little return for extra width. The existing measurements behind those claims are in `tools/nnue/README.md` and `CHANGELOG.md`.

SCENT keeps the incremental integer accumulators, dual perspectives, SCReLU activations, quantized weights, and material output buckets. It replaces the single hidden layer with named concept blocks that own disjoint feature sets, and it puts each block's output next to a handcrafted anchor with a hard residual bound. The score is an exact sum of named terms.

## Specification status

The specification covers v1 and v2:

- v1: concept blocks over piece-square rows, piece-count features, and a side-to-move constant; exact handcrafted anchors with zero-residual initialization and an `endgame` concept for the KPK lookup override; bounded concept residuals; explicit named interactions; the `SCENT` file format with feature group table and per-bucket bounds; an exact evaluation trace; defined concept metrics and invariants; basic quantization checks with concept attribution; and the first trainer changes. Endgame health is a minor goal: endgame anchors are traced, per-concept validation is split by phase, and an endgame validation slice reports metrics without dedicated endgame modeling yet.
- v2: sparse bitboard motif features for pawn structure, king safety, activity, threats, and space; outcome calibration; dual-teacher disagreement abstention; truth-set bias profiles; active labeling; the residual analyzer that drives gated concept growth; a dedicated endgame target using endgame features, tablebase truth labels, per-bucket `active_buckets` concepts, and an endgame truth and match gate; and quantization-error control with per-concept float-to-quantized drift reports, quantization-aware training or export compensation, optional per-concept scales, and an export drift gate.

The v1 prototype is working. The handcrafted evaluator exposes an exact concept breakdown with the KPK override, and `scent/` holds a working SCENT format, block incremental evaluator with `push_root`, `push_child`, and `pop`, runtime SIMD kernels for dual output and row updates in scalar, SSE4.1, AVX2, and NEON, per-bucket bounds and active-bucket masks, concept masking, `scent init`, `inspect`, `trace`, `anchors`, `audit`, and `diff` commands, plus library tests. Format validation pins the fixed v1 concept feature ranges, requires unique complete anchor masks, and caps `eval_scale_q8`; kernel tests run scalar, SSE4.1, AVX2, and NEON in one process including saturated hidden-1024 stress cases. `scent/scent_train.py` trains a template layout in PyTorch from lines produced by `scent anchors`, keeps the anchors fixed, applies the template `eval_scale_permille`, fixes per-concept output biases at zero, bounds each concept residual, symmetrizes mirror feature rows during training, checks drift with export clipping and active buckets, and reads back its exported quantized SCENT file to verify every array. `scent init --hidden-percent N` builds scaled-width zero-residual templates for width sweeps. Both engines load SCENT files through `EvalFile` using the shared libtrioxide file sniffer, expose `EvalConceptMask` (rejecting unknown names), and answer `eval trace`; datagen also accepts SCENT networks, Ratsbane defaults to `<empty>`, and Arsenic keeps its embedded NNUE default. `tools/nnue/validate.py` recognizes SCENT files, reproduces integer inference with the `scent` CLI anchors, and reports per-concept residual statistics, residual and term ablation deltas, phase slices, and an endgame slice. `scent audit` checks the material, symmetry, king shield, passed-pawn, tempo, and KPK invariants per concept; the trained networks now pass symmetry with a zero mirror delta.

Gate run on two depth-4 handcrafted self-play pools with depth-6 labels. Pool A had 4000 games and 125,329 unique positions (120,883 nonmate; 108,795 train and 12,088 validation). Pool B had 8000 games and 250,615 unique positions (241,880 nonmate; 217,692 train and 24,188 validation). A fresh 600-game pool C supplied 18,740 validation positions (18,055 nonmate; 2,886 endgame positions, 2,799 nonmate). On pool C nonmate cp MAE: anchor-only 94.00, SCENT trained on A's 108,795 positions 82.99, SCENT trained on B's 217,692 positions 81.01, v4 512 control trained on A's labels 102.80, and v4 512 control trained on B's labels 88.46. The endgame slice on pool C was 119.00 cp MAE for SCENT B against 122.07 for v4 B, and 122.36 for SCENT A against 136.51 for v4 A. The equal-label margin at the 108k budget is 19.8 cp in SCENT's favor, and SCENT trained on 108k labels also beats v4 trained on 217k labels by 5.5 cp. Quantized drift on validation for SCENT B was largest on material (mean +0.945 cp, max 9.005 cp, 4.9% saturated) and pawns (mean +0.031 cp, max 7.363 cp); tempo drift was zero.

Width sweep on pool A's 16-epoch runs gave validation cp MAE 80.31 at 128 hidden, 80.03 at 256, 79.56 at 384, 79.27 at 512, 79.13 at 768, and 78.80 at 1024. Eight times the width bought 1.51 cp, so width returns are small and shrinking in practical terms.

Matches against the equal-label v4 512 control: SCENT A scored 63.2% over 200 depth-4 games (+94.3 Elo, 95% CI +44.6 to +144.1) and 63.5% over 100 depth-6 games (+96.2 Elo, 95% CI +25.9 to +166.4). SCENT B scored 59.0% over 200 depth-4 games (+63.2 Elo), 55.5% over 100 depth-6 games (+38.4 Elo), and 41.8% over 200 2+0.02 games (-57.9 Elo, 95% CI -106.5 to -9.2), where its lower NPS costs time control. The tactics suite fails at 22 of 28 for SCENT A and B and v4 controls at depth 8, and a 1024-hidden SCENT reached 24 of 28; the gate needs all 28. SCENT A reached 24 of 28 at depth 12 against 18 of 28 for embedded v5.

Leaf timing on a release `--native` build over six positions: handcrafted 101.6 ns, breakdown 72.2 ns, SCENT zero 677.1 ns, SCENT trained 674.6 ns, SCENT without anchors 622.8 ns, v4 512 control 975.1 ns, and embedded v5 724.6 ns. The residual block without anchors is 0.64 times the v4 control leaf, so residual overhead meets the parity gate. On a sequential 20-ply search-path benchmark the lazy 16-bit stack measured 236.4 ns full SCENT, 146.6 ns without anchors, and 42.3 ns stack-only, against 102.5 ns for v4 and 93.2 ns for v5. That is a 28 percent cut from the earlier 327 ns stack. Arsenic `bench 6` reached 2.99M NPS for anchor-only SCENT and 3.05M for SCENT B, up from 2.04M, against 4.77M for v4 512 and 4.32M for embedded v5. The old 90 percent NPS bar is still not met even though the residual leaf parity gate is.

Measured on a release `--native` build: a 128-hidden dual output call takes 39.8 ns scalar, 19.8 ns SSE4.1, and 24.8 ns AVX2; parity tests cover scalar, SSE4.1, AVX2, and NEON; `TRIOXIDE_SIMD_ISA` forces an ISA. Anchor computation is the largest remaining hot-path item, and anchor caching remains the next speed step.

`scent/SPEC.md` is the source of truth for the format and the evaluation contract.

The trainer needs PyTorch (CUDA optional), which is not in `tools/nnue/requirements.txt`.

```bash
python3 build.py scent
build/scent/scent init --out build/scent/default.scent
build/scent/scent init --out build/scent/width256.scent --hidden-percent 50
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
