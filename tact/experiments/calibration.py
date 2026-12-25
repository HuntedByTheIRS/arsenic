#!/usr/bin/env python3
"""Fit logistic calibration on held-out outcomes and report fixed vs fitted loss."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def logloss(probability: np.ndarray, outcome: np.ndarray) -> float:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(
        -np.mean(
            outcome * np.log(clipped) + (1.0 - outcome) * np.log(1.0 - clipped)
        )
    )


def brier(probability: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((probability - outcome) ** 2))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def fit_logistic(score: np.ndarray, outcome: np.ndarray) -> tuple[float, float]:
    """Fit p = sigmoid(slope * score / 400 + intercept) by Newton iterations."""
    x = score.astype(np.float64) / 400.0
    design = np.stack([x, np.ones_like(x)], axis=1)
    weights = np.zeros(2, dtype=np.float64)
    for _ in range(60):
        p = sigmoid(design @ weights)
        gradient = design.T @ (p - outcome)
        curvature = design.T @ (design * (p * (1.0 - p))[:, None])
        step = np.linalg.solve(curvature + 1e-9 * np.eye(2), gradient)
        weights -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(weights[0]), float(weights[1])


def report(name: str, score: np.ndarray, outcome: np.ndarray) -> None:
    fixed = sigmoid(score.astype(np.float64) / 400.0)
    half = score.size // 2
    slope, intercept = fit_logistic(score[:half], outcome[:half])
    fitted = sigmoid(slope * score[half:].astype(np.float64) / 400.0 + intercept)
    print(f"{name}: slope={slope:.4f} intercept={intercept:.4f}")
    print(
        f"{name}: fixed logloss={logloss(fixed[half:], outcome[half:]):.4f} "
        f"brier={brier(fixed[half:], outcome[half:]):.4f}"
    )
    print(
        f"{name}: fitted logloss={logloss(fitted, outcome[half:]):.4f} "
        f"brier={brier(fitted, outcome[half:]):.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path(__file__).resolve().parent / "val.npz",
    )
    args = parser.parse_args()
    if not args.npz.is_file():
        print(f"missing {args.npz}; run prep.py first", file=sys.stderr)
        return 1
    data = np.load(args.npz)
    scores_all = data["scores"].astype(np.float64)
    outcomes_all = data["results"].astype(np.float64)
    anchors_all = data["anchors"].astype(np.float64)
    # White-relative labels; draws carry no win/loss signal for this fit.
    decisive = outcomes_all != 0
    scores = scores_all[decisive]
    outcomes = outcomes_all[decisive]
    anchors = anchors_all[decisive]
    win = (outcomes > 0).astype(np.float64)
    report("teacher", scores, win)
    anchor_sum = anchors[:, :8].sum(axis=1)
    report("anchor_sum", anchor_sum, win)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
