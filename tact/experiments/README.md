# TACT design experiments

These are the training experiments that motivated TACT. They predate the TACT side-to-move fix and use the 901-row SCENT feature layout with the tempo row active in both perspectives, so they are design evidence rather than a TACT training run. The run JSON files are copied from `.omh/scent-redesign/runs/`.

## Data and tools

The dataset came from the public AXCP selfplay dataset. Download shards 000001 through 000064 for training and 000800 through 000803 for validation from `https://files.spectoria.dev/arsenic-dataset/axcp/shards/`, plus the model file named by the AXCP manifest as `model.axcpm`. Decode shards with `build/axcp/axcp decode --shard FILE --model tact/experiments/model.axcpm --out FILE`.

Run the remaining commands from `tact/experiments` so the relative paths match the scripts. Generate HCE anchors with the SCENT CLI:

```bash
../../build/scent/scent init --out default.scent
../../build/scent/scent anchors --net default.scent \
  --input train_raw.txt --output train.anchors.txt
../../build/scent/scent anchors --net default.scent \
  --input val_raw.txt --output val.anchors.txt
```

Then build the compact numpy arrays and run the experiment driver with the NNUE virtualenv that has NumPy and PyTorch:

```bash
~/.venvs/nnue/bin/python prep.py
~/.venvs/nnue/bin/python exp.py --arch dense --hidden 512 \
  --labels 250000 --epochs 40 --weight-decay 0.5 --tag dense_250k
```

`prep.py` reads `train.anchors.txt` and `val.anchors.txt` from this directory and writes `train.npz` and `val.npz`. `exp.py` reads those files and writes run JSONs to `runs/`. `--labels 0` uses the full 3.29M set; all full runs used `--labels 0`. Raw data, decoded text, and numpy arrays are not committed.

## Key results

These values are from the committed run JSONs. Labels are depth-6 HCE selfplay positions; validation is 213,073 nonmate positions; values are validation cp MAE.

| labels | epochs | dense wd0.5 | HCE pretrain | anchors residual wd0.5 | disjoint anchors 4x wd0.5 |
| --- | --- | --- | --- | --- | --- |
| 100k | 40 | 101.54 (3-seed mean 101.49) | 94.51 (3-seed mean 94.22) | 93.93 | 91.54 |
| 250k | 40 | 88.32 | 87.39 | 85.94 | 89.66 |
| 900k | 20 | 80.33 | 80.06 | 78.61 | 87.87 |
| 3.29M | 20 | 73.75 | 73.79 | 72.28 | not run |

Weight decay moved dense at 250k from 98.20 at 0 to 95.06 at 0.1 and 88.32 at 0.5. At 900k it moved dense from 85.47 at 0 to 83.27 at 0.1 and 80.33 at 0.5. Soft ownership at 250k reached 87.27 with weight decay 0.5 and penalty 0.15, then lost at 900k with 84.66 against 80.33. A phase mixture tied dense at 88.32 at 250k and 80.09 against 80.33 at 900k. Width 1024 reached 73.58 against 74.21 for 512 at 3.29M and 10 epochs.

One committed run points against the pretraining summary: `dense_aux_pre4_full3.3m_e14.json` reached 73.46, lower than the 73.75 dense 20-epoch run and the 74.21 dense 10-epoch run. The epoch counts differ, so it may be noise, but it is not hidden.

Caveats: only the 100k comparisons have three seeds. The 250k, 900k, and 3.29M comparisons are single-seed, so differences under about 1 cp are within seed noise. The `best` metric in `exp.py` is the minimum validation cp MAE over epochs on the same validation set, no best checkpoint is saved, and the pretraining runs differ from the dense control in parameter count and learning-rate schedule as well as auxiliary supervision.

## Calibration check

`calibration.py` reads `val.npz`, filters draws, fits `p = sigmoid(slope * score / 400 + intercept)` on the first half of decisive positions by Newton iterations, and reports held-out second-half metrics:

```bash
~/.venvs/nnue/bin/python calibration.py --npz val.npz
```

Current output: teacher fixed logloss 0.3911 and Brier 0.1248, fitted slope 2.2220 with logloss 0.3463 and Brier 0.1136; anchor sum fixed logloss 0.4213 and Brier 0.1352, fitted slope 2.2717 with logloss 0.3733 and Brier 0.1235. The fixed scale 400 is under-confident on this set and the fitted slope depends on the split and draw filter.

## TACT layout experiments

`prep_tact.py`, `tact_exp.py`, `tact_export.py`, `eval_tactnet.py`, `check_tactnet.py`, and `quant_scale.py` train and export TACT v1 and v2 layouts and verify exported TACTNET files against the C++ evaluator. Initial results, including QAT versus naive export and the v1 versus v2 comparison, are in [TACT_RESULTS.md](TACT_RESULTS.md); selected run JSONs are in `tact_runs/`.
