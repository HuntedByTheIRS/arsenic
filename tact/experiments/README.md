# TACT design experiments

These are the training experiments that motivated TACT. They predate the TACT side-to-move fix and use the 901-row SCENT feature layout with the tempo row active in both perspectives, so they are design evidence rather than a TACT training run. The run JSON files are copied from `.omh/scent-redesign/runs/`.

## Data and tools

The dataset came from the public AXCP selfplay dataset. Download shards 000001 through 000064 for training and 000800 through 000803 for validation from `https://files.spectoria.dev/arsenic-dataset/axcp/shards/`, plus the model file from the AXCP manifest. Decode them with `build/axcp/axcp decode --shard FILE --model MODEL --out FILE`.

Generate HCE anchors with the SCENT CLI:

```bash
build/scent/scent init --out build/scent/default.scent
build/scent/scent anchors --net build/scent/default.scent \
  --input train_raw.txt --output train.anchors.txt
build/scent/scent anchors --net build/scent/default.scent \
  --input val_raw.txt --output val.anchors.txt
```

Then build the compact numpy arrays and run the experiment driver with the NNUE virtualenv that has NumPy and PyTorch:

```bash
~/.venvs/nnue/bin/python tact/experiments/prep.py
~/.venvs/nnue/bin/python tact/experiments/exp.py --arch dense --hidden 512 \
  --labels 250000 --epochs 40 --weight-decay 0.5 --tag dense_250k
```

`prep.py` reads `train.anchors.txt` and `val.anchors.txt` from this directory and writes `train.npz` and `val.npz`. `exp.py` reads those files and writes run JSONs to `runs/`. Raw data, decoded text, and numpy arrays are not committed.

## Key results

These values are from the committed run JSONs. Labels are depth-6 HCE selfplay positions; validation is 213,073 nonmate positions; values are validation cp MAE.

| labels | epochs | dense wd0.5 | HCE pretrain | anchors residual wd0.5 | disjoint anchors 4x wd0.5 |
| --- | --- | --- | --- | --- | --- |
| 100k | 40 | 101.54 (3-seed mean 101.49) | 94.51 (3-seed mean 94.22) | 93.93 | 91.54 |
| 250k | 40 | 88.32 | 87.39 | 85.94 | 89.66 |
| 900k | 20 | 80.33 | 80.06 | 78.61 | 87.87 |
| 3.29M | 20 | 73.75 | 73.79 | 72.28 | not run |

Weight decay moved dense at 250k from 98.20 at 0 to 95.06 at 0.1 and 88.32 at 0.5. At 900k it moved dense from 85.47 at 0 to 83.27 at 0.1 and 80.33 at 0.5. Soft ownership at 250k reached 87.27 with weight decay 0.5 and penalty 0.15, then lost at 900k with 84.66 against 80.33. A phase mixture tied dense at 88.32 at 250k and 80.09 against 80.33 at 900k. Width 1024 reached 73.58 against 74.21 for 512 at 3.29M and 10 epochs.

The calibration check used `val.npz` scores and outcomes with a two-parameter logistic fit on one half and evaluation on the other half. Fixed scale 400 gave logloss 0.4766 and Brier 0.1029 for teacher scores; the fitted map gave 0.4697 and 0.1007 with slope 1.35. For the HCE anchor sum the fitted slope was 1.47 with logloss 0.4850 against 0.4951 fixed.
