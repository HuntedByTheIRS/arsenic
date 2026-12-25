#!/usr/bin/env python3
"""Compare Python quantized TACT scores with the C++ CLI on sample positions."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tact_export import read_tactnet
from tact_exp import quantized_scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--fens", type=Path, required=True)
    parser.add_argument("--layout", choices=["v1", "v2"], required=True)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--binary", type=Path, default=Path("build/tact/tact"))
    args = parser.parse_args()
    q = read_tactnet(args.net)
    if q["layout"] != args.layout:
        raise SystemExit(f"net layout {q['layout']} != {args.layout}")
    data = np.load(args.npz)
    idx_stm = data["idx_stm"][: args.limit].astype(np.int64)
    idx_ntm = data["idx_ntm"][: args.limit].astype(np.int64)
    pad = 901 if args.layout == "v1" else 909
    if args.layout == "v1":
        idx_ntm[idx_ntm == 900] = pad
    fens = args.fens.read_text().splitlines()[: args.limit]
    if len(fens) != len(idx_stm):
        raise SystemExit(f"only {len(fens)} FENs for {len(idx_stm)} rows")
    data_view = SimpleNamespace(
        n=len(idx_stm),
        pad=pad,
        idx_stm=torch.from_numpy(idx_stm),
        idx_ntm=torch.from_numpy(idx_ntm),
        bucket=torch.from_numpy(data["meta"][: args.limit, 1].astype(np.int64)),
        device="cpu",
    )
    scores = quantized_scores(q, data_view, batch_size=args.limit)
    mismatches = 0
    for index, fen in enumerate(fens):
        result = subprocess.run(
            [str(args.binary), "eval", "--net", str(args.net), fen],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(f"cli eval failed for {fen}: {result.stderr}")
        cpp_score = int(result.stdout.strip())
        if cpp_score != int(scores[index]):
            mismatches += 1
            print(
                f"mismatch {index}: python={int(scores[index])} cpp={cpp_score} fen={fen}"
            )
    print(
        f"checked {len(fens)} positions, mismatches {mismatches}, "
        f"sample={int(scores[0]) if len(scores) else 0}"
    )
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
