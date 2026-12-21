#!/usr/bin/env python3
"""Convert a quantised Bullet network into a TROXNNUE v4 network."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path
import sys

MAGIC = b"TROXNNUE"
FMT_VERSION = 4
INPUTS = 768
QA = 255
QB = 64
K_MAX_OUTPUT_BUCKETS = 8


def fnv1a(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def read_i16(data: bytes, offset: int, count: int) -> tuple[list[int], int]:
    values = list(struct.unpack_from(f"<{count}h", data, offset))
    return values, offset + count * 2


def convert(
    source: Path,
    output: Path,
    hidden: int,
    buckets: int,
    eval_scale: float,
) -> None:
    if hidden <= 0 or hidden > 1024:
        raise SystemExit(f"hidden size {hidden} is outside 1..1024")
    if buckets <= 0 or buckets > K_MAX_OUTPUT_BUCKETS:
        raise SystemExit(
            f"output buckets {buckets} is outside 1..{K_MAX_OUTPUT_BUCKETS}"
        )
    if eval_scale <= 0:
        raise SystemExit("eval scale must be positive")

    raw = source.read_bytes()
    weight_bytes = (
        INPUTS * hidden * 2
        + hidden * 2
        + buckets * 2 * hidden * 2
        + buckets * 2
    )
    padded = (weight_bytes + 63) // 64 * 64
    if len(raw) != padded:
        raise SystemExit(
            f"{source}: expected {padded} bytes ({weight_bytes} padded to 64), "
            f"got {len(raw)}"
        )
    padding = raw[weight_bytes:]
    expected_padding = bytes(b"bullet"[i % 6] for i in range(len(padding)))
    if padding != expected_padding:
        raise SystemExit(
            f"{source}: padding does not match Bullet's 64-byte padding"
        )

    offset = 0
    feature_weights, offset = read_i16(raw, offset, INPUTS * hidden)
    feature_bias, offset = read_i16(raw, offset, hidden)
    output_weights, offset = read_i16(raw, offset, buckets * 2 * hidden)
    output_biases_i16, offset = read_i16(raw, offset, buckets)
    if offset != weight_bytes:
        raise SystemExit("internal conversion size mismatch")
    output_biases = [int(value) for value in output_biases_i16]
    max_output_weight = max((abs(value) for value in output_weights), default=0)
    if max_output_weight > 127:
        print(
            "warning: output weights exceed +-127; "
            "inference will use the wide dual kernel",
            file=sys.stderr,
        )
    scale_q8 = int(round(eval_scale * 256.0))

    out = bytearray(MAGIC)
    out += struct.pack("<IIIII", FMT_VERSION, INPUTS, hidden, buckets, scale_q8)
    out += struct.pack(f"<{len(feature_weights)}h", *feature_weights)
    out += struct.pack(f"<{len(feature_bias)}h", *feature_bias)
    out += struct.pack(f"<{len(output_weights)}h", *output_weights)
    out += struct.pack(f"<{len(output_biases)}i", *output_biases)
    checksum = fnv1a(bytes(out))
    out += struct.pack("<I", checksum)
    output.write_bytes(out)

    print(
        f"wrote {output} ({len(out)} bytes): hidden={hidden} buckets={buckets} "
        f"eval_scale={eval_scale} (q8={scale_q8}) "
        f"max_output_weight={max_output_weight} "
        f"sha256={hashlib.sha256(out).hexdigest()} checksum={checksum:08x}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Bullet quantised.bin")
    parser.add_argument("output", type=Path, help="output TROXNNUE v4 file")
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument(
        "--eval-scale",
        type=float,
        default=400.0,
        help="Bullet training eval scale (default: 400)",
    )
    args = parser.parse_args()
    convert(args.source, args.output, args.hidden, args.buckets, args.eval_scale)


if __name__ == "__main__":
    main()
