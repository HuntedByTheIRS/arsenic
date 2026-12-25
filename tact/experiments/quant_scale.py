#!/usr/bin/env python3
"""Measure quantized score drift for equivalent weight rescale factors."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tact_exp import Data, DenseNet, float_stm_scores, quantized_scores
from tact_export import quantize_for_export


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--layout", choices=["v1", "v2"], required=True)
    parser.add_argument("--scales", type=str, default="0.25,0.5,0.75,1,1.5,2")
    args = parser.parse_args()
    state = {k: torch.from_numpy(v).cuda() for k, v in np.load(args.weights).items()}
    data = Data(args.val_npz, None, args.layout, "cuda")
    model = DenseNet(data.input_rows, int(state["fb"].shape[0]), 1).cuda()
    model.load_state_dict(state)
    float_scores = float_stm_scores(model, data)
    raw = np.load(args.weights)
    fw = raw["fw"][:data.input_rows].astype(np.float64)
    fb = raw["fb"].astype(np.float64)
    ow = np.transpose(raw["out_w"].astype(np.float64), (1, 0, 2, 3))
    ob = np.transpose(raw["out_b"].astype(np.float64), (1, 0))
    for scale_text in args.scales.split(","):
        scale = float(scale_text)
        fw_s = fw * scale
        fb_s = fb * scale
        ow_s = ow / (scale * scale)
        q = quantize_for_export(fw_s, fb_s, ow_s, ob, args.layout)
        int_scores = quantized_scores(q, data).astype(np.float64)
        diff = np.abs(int_scores - float_scores)
        print(
            f"scale={scale:.3f} mae={diff.mean():.3f} "
            f"p99={np.percentile(diff, 99):.2f} max={diff.max():.2f} "
            f"within1={np.mean(diff <= 1.0):.4f} "
            f"sat_fw={q['saturation']['feature_weights']} "
            f"sat_ow={q['saturation']['output_weights']} "
            f"fw_max={q['feature_weight_abs_max']} "
            f"ow_max={q['output_weight_abs_max']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
