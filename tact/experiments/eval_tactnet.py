#!/usr/bin/env python3
"""Evaluate an exported TACTNET file on a validation npz using integer math."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tact_exp import Data, quantized_scores
from tact_export import read_tactnet


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--layout", choices=["v1", "v2"], required=True)
    args = parser.parse_args()
    q = read_tactnet(args.net)
    if q["layout"] != args.layout:
        raise SystemExit(f"net layout {q['layout']} != {args.layout}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Data(args.npz, None, args.layout, device)
    scores = quantized_scores(q, data).astype(np.float64)
    target = data.scores.cpu().numpy().astype(np.float64)
    diff = np.abs(scores - target)
    end_mask = data.meta[:, 0].cpu().numpy() <= 12
    print(
        f"{args.net.name}: n={data.n} int_mae={diff.mean():.3f} "
        f"rmse={np.sqrt(np.mean(diff * diff)):.2f} "
        f"endgame_mae={diff[end_mask].mean() if end_mask.any() else 0:.2f} "
        f"max={diff.max():.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
