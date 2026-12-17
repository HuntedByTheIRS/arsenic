# Search Prophet

Search Prophet predicts when a shallow alpha-beta score is likely to move a lot under a deeper search. The model does not replace the evaluation function. A future Ratsbane integration will use the prediction to decide which nodes get more search or a plan option bonus.

## Files

- `features.py` extracts 30 cheap side-to-move features with python-chess. The C++ extractor in `libtrioxide/prophet/prophet.cpp` mirrors the same order. `libtrioxide/tests/prophet_test.cpp` checks both extractors against start position and Kiwipete values.
- `collect.py` samples positions from PGN files and runs an engine at two depths to label score volatility. Records are JSONL with features, shallow score, deep score, and a critical flag.
- `train.py` trains a small GPU MLP. It exports the JSON metrics file and a `.sprp` runtime weight file that `trioxide::prophet::Model` loads without PyTorch.

## Prototype run

The first run sampled 2,000 positions from a fastchess PGN, shallow depth 4, deep depth 8, critical at a 150 cp gap. Critical rate was 7.6%. An 80 epoch MLP reached validation Pearson 0.307, AUC 0.769, and MAE 54.2 cp against a 55.6 cp constant baseline. Those numbers come from 1,600 training records and 400 validation records, so the model is still weak. More data and a better split by game are the next steps.

Example commands:

```sh
python tools/search_prophet/collect.py --pgn games.pgn --engine build/arsenic/arsenic --max-positions 2000 --out data.jsonl
python tools/search_prophet/train.py --input data.jsonl --out model.json
```

The C++ runtime was checked against the Python model on three positions. Predictions matched to five decimal places.
