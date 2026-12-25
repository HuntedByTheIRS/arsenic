# TACT initial experiments

These runs use the same AXCP depth-6 HCE selfplay anchors as the SCENT redesign experiments: 213,073 nonmate validation positions, deterministic training subsets selected from the legacy `train.npz` order, dense 512-hidden dual-perspective SCReLU networks, 8 material output buckets, eval scale 400, batch 4096, 40 epochs, cosine learning rate 2e-3 to 1e-4, and weight decay 0.5. Values are validation centipawn MAE.

Two model layouts were trained:

- TACT v1: 901 rows. The side-to-move row 900 is active only in the moving perspective, matching `tact/src/features.cpp`.
- TACT v2: 909 rows. Adds the eight activity-motif rows 901..908.

Naive export means training without quantization awareness, then exporting with the SPEC integer contract (`feature * 255`, `output * 64`, output bias in raw units). QAT means the same export grid is simulated in the training forward pass with straight-through rounding for features, feature bias, output weights, and output bias. `grid drift` compares the exported integer score to the float forward with weights snapped to the same grid; `raw drift` compares it to the continuous float weights.

## Deployed integer MAE

Each cell is `int MAE (seed)` for the exported TACTNET evaluated with integer arithmetic on validation.

| layout | labels | non-QAT seed 0 | QAT seed 0 | QAT seed 1 | QAT seed 2 | QAT 3-seed mean |
| --- | --- | --- | --- | --- | --- | --- |
| v1 | 100k | 102.76 | 100.02 | 100.34 | 100.15 | 100.17 |
| v2 | 100k | 104.45 | 101.25 | 100.48 | 100.66 | 100.80 |
| v1 | 250k | 89.45 | 86.79 | 86.85 | 86.36 | 86.67 |
| v2 | 250k | 89.85 | 87.19 | 86.67 | 87.07 | 86.98 |

The legacy float dense controls from the committed SCENT redesign runs are 101.54 at 100k and 88.32 at 250k. They were not exported or QAT-trained, so these are design baselines rather than matched deployment controls.

QAT improved deployed MAE by 2.74 cp at v1 100k, 3.20 cp at v2 100k, 2.66 cp at v1 250k, and 2.66 cp at v2 250k against naive export. The integer export grid mismatch against the snapped-grid float forward is 0.50 cp MAE; the continuous-weight drift is 8.5 to 16.2 cp MAE, showing that the deployment grid, not integer accumulation, is the dominant quantization error.

TACT v2 (activity motifs) did not improve validation MAE. It was 0.63 cp worse at 100k and 0.31 cp worse at 250k across three seeds, with per-seed spread up to 0.4 cp at 100k and about 0.3 cp at 250k. The eight activity rows need a stronger feature definition before they earn their cost.

## Concept heads

A QAT v1 100k run with eight additive head weights and auxiliary HCE-head supervision `aux_weight=0.5` reached 105.58 cp deployed MAE, 5.56 cp worse than the same-seed single-head QAT run (100.02) and 5.41 cp worse than the three-seed single-head mean. Per-concept validation MAE was 18.3 material, 30.5 pawns, 9.4 minors, 10.5 heavies, 15.1 king, 12.4 activity, 5.0 tempo, and 4.8 endgame. The eight exported heads fold into one runtime output head; C++ `tact trace` reports each raw term and `tact eval` matches the Python integer simulation exactly on the sampled positions. This schedule applied auxiliary loss from the first epoch; pretraining the heads before score fine-tuning remains to be tested.

## Export and C++ verification

- Exported v1 100k QAT `.tact` is 940,204 bytes with 3 feature groups, 901 input rows, 512 hidden, one head; v2 is 948,412 bytes with 4 groups and 909 rows; the eight-head v1 file is 1,055,284 bytes.
- `check_tactnet.py` compared 16 v1 positions, 16 v2 positions, and 8 eight-head positions against `build/tact/tact eval`; all matched exactly.
- `tact inspect` and `tact trace` loaded and reported the exported networks.
- No saturation occurred in feature weights, feature bias, output weights, or output bias in these runs.
- Export-weight rescaling tests showed the fixed scales (`*255`, `*64`) near-optimal for this training regime; multiplying feature weights by 0.25 to 3 and dividing output weights by the square made raw drift 12.4 cp into 59 to 415 cp.

## Reproduce

The dataset and npz files live under `build/scent/exp` and `build/tact/exp` and are not committed. Build the TACT v2 subset npz and run QAT with the NNUE virtualenv:

```bash
~/.venvs/nnue/bin/python tact/experiments/prep_tact.py \
  --input build/scent/exp/train.anchors.txt \
  --output build/tact/exp/train100k_tact_v2.npz \
  --layout v2 --select-legacy build/scent/exp/train.npz --limit 100000
~/.venvs/nnue/bin/python tact/experiments/tact_exp.py \
  --layout v2 --train-npz build/tact/exp/train100k_tact_v2.npz \
  --val-npz build/tact/exp/val_tact_v2.npz \
  --epochs 40 --hidden 512 --weight-decay 0.5 --qat --seed 0 \
  --tag tact_v2_100k_e40_qat
```

Validate an exported network against the C++ evaluator:

```bash
~/.venvs/nnue/bin/python tact/experiments/check_tactnet.py \
  --net build/tact/exp/tact_v1_100k_e40_qat.tact \
  --npz build/scent/exp/val.npz --fens build/tact/exp/val_fens.txt \
  --layout v1 --limit 16
```

The selected run JSONs are in `tact/experiments/tact_runs/`; exported `.tact` files and `.weights.npz` checkpoints are in `build/tact/exp/`.

## Next experiments

1. Loop the 900k and 3.3M label budgets with QAT and compare against the existing NNUE control on the same validation set.
2. Match the legacy layout under QAT to separate the side-to-move fix from quantization-aware training.
3. Test concept-head pretraining then QAT score fine-tuning instead of applying auxiliary loss from epoch one.
4. Add pawn structure, king safety, threat, and mobility feature groups, and decide whether king buckets belong in format v2 before engine integration.
5. Quantization-aware training with integer accumulator simulation, then fold the output head and benchmark C++ leaf speed against the embedded v5 network.
