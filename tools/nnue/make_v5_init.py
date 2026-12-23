#!/usr/bin/env python3
"""Create a Bullet v5 weight init file from a v4 TROXNNUE network.

The v5 input table is stored in mirrored-king coordinates, while v4 rows are
absolute squares, so the v4 feature rows are horizontally symmetrised before
being replicated across king buckets.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arsenic_nnue as an  # noqa: E402


def write_entry(handle, ident: str, values: np.ndarray) -> None:
    array = np.ascontiguousarray(values, dtype="<f4").ravel()
    handle.write(ident.encode() + b"\n")
    handle.write(struct.pack("<Q", array.size))
    handle.write(array.tobytes())


def build_init_weights(weights: dict[str, np.ndarray], king_buckets: int, symmetrise: bool = True) -> dict[str, np.ndarray]:
    feature = weights["feature_weights"]
    if feature.shape[0] != 768:
        raise SystemExit("source feature shape mismatch")
    hidden = feature.shape[1]
    rows = feature.reshape(12, 64, hidden).copy()
    if symmetrise:
        mirrored = rows.copy()
        for file_index in range(8):
            mirrored[:, file_index, :] = rows[:, file_index ^ 7, :]
        rows = 0.5 * (rows + mirrored)
    combined = np.tile(rows.reshape(768, hidden), (king_buckets, 1))

    output_weights = weights["output_weights"]
    if output_weights.shape != (8, 2 * hidden):
        raise SystemExit(f"unexpected output weight shape {output_weights.shape}")
    return {
        "l0b": weights["feature_bias"],
        "l0w": combined,
        "l1b": weights["output_biases"],
        "l1w": output_weights.T.reshape(-1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--king-buckets", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-symmetrise", action="store_true")
    args = parser.parse_args()

    data = Path(args.source).read_bytes()
    info = an.network_info(data)
    if info["version"] != 4:
        raise SystemExit("source must be a TROXNNUE v4 network")
    weights = an.parse_nnue_weights(data)
    entries = build_init_weights(weights, args.king_buckets, not args.no_symmetrise)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        for ident, values in entries.items():
            write_entry(handle, ident, values)
    print(
        f"wrote {out}: king_buckets={args.king_buckets} hidden={weights['feature_weights'].shape[1]} "
        f"symmetrise={not args.no_symmetrise} l0w={entries['l0w'].shape} l1w={entries['l1w'].shape}"
    )


if __name__ == "__main__":
    main()
