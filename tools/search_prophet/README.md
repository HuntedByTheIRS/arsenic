# Search Prophet

Search Prophet predicts when a shallow alpha-beta score is likely to move a lot under a deeper search. The model does not replace the evaluation function. A future Ratsbane integration will use the prediction to decide which nodes get more search or a plan option bonus.

## Files

- `features.py` extracts 30 cheap side-to-move features with python-chess. The C++ extractor in `libtrioxide/prophet/prophet.cpp` mirrors the same order. `libtrioxide/tests/prophet_test.cpp` checks both extractors against start position and Kiwipete values.
- `collect.py` samples positions from PGN files and runs an engine at two depths to label score volatility. Records are JSONL with features, shallow score, deep score, and a critical flag.
- `train.py` trains a small GPU MLP. It exports the JSON metrics file and a `.sprp` runtime weight file that `trioxide::prophet::Model` loads without PyTorch.

## Prototype run

The grouped run sampled 4,000 positions from 115 fastchess games, shallow depth 4, deep depth 8, critical at a 150 cp gap. Critical rate was 7.7%. With a game-level split, an 80 epoch MLP reached validation Pearson 0.231, AUC 0.755, and MAE 52.1 cp against a 53.3 cp constant baseline on 802 validation records. A random-split run looked better at Pearson 0.307 and AUC 0.769, which showed how much nearby plies from the same game leak across the split. The grouped numbers are the ones to trust. The signal is modest, and the model still overfits after about 20 epochs.

Example commands:

```sh
python tools/search_prophet/collect.py --pgn games.pgn --engine build/arsenic/arsenic --max-positions 2000 --out data.jsonl
python tools/search_prophet/train.py --input data.jsonl --out model.json
```

The C++ runtime was checked against the Python model on three positions. Predictions matched to five decimal places.
