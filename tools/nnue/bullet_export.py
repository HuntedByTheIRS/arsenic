#!/usr/bin/env python3
"""Convert a quantised Bullet network into a TROXNNUE v4 or v5 network."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path
import sys

MAGIC = b"TROXNNUE"
FMT_VERSION_V4 = 4
FMT_VERSION_V5 = 5
INPUTS = 768
QA = 255
QB = 64
K_MAX_OUTPUT_BUCKETS = 8
K_MAX_KING_BUCKETS = 16
K_KING_BUCKET_LAYOUT_SIZE = 32
FAST_KERNEL_OUTPUT_WEIGHT_LIMIT = 127
OUTPUT_WEIGHT_APPROACH_THRESHOLD = 120


def output_weight_stats(output_weights: list[int]) -> dict[str, int]:
    max_abs = max((abs(value) for value in output_weights), default=0)
    at_limit = sum(
        1 for value in output_weights if abs(value) == FAST_KERNEL_OUTPUT_WEIGHT_LIMIT
    )
    near_limit = sum(
        1
        for value in output_weights
        if abs(value) >= OUTPUT_WEIGHT_APPROACH_THRESHOLD
    )
    above_limit = sum(
        1
        for value in output_weights
        if abs(value) > FAST_KERNEL_OUTPUT_WEIGHT_LIMIT
    )
    return {
        "max_abs": max_abs,
        "at_limit": at_limit,
        "near_limit": near_limit,
        "above_limit": above_limit,
    }


def output_weight_warning(stats: dict[str, int]) -> str | None:
    max_abs = stats["max_abs"]
    if stats["above_limit"] > 0:
        return (
            f"warning: output weights exceed +-127 ({stats['above_limit']} weight(s) "
            f"above the fast-kernel limit, max abs {max_abs}); inference will use "
            "the wide dual kernel"
        )
    if stats["at_limit"] > 0:
        return (
            f"warning: output weights reached the +-127 fast-kernel limit "
            f"({stats['at_limit']} weight(s) at the limit, max abs {max_abs}); "
            "further training will exceed it and switch inference to the wide "
            "dual kernel"
        )
    if stats["near_limit"] > 0:
        return (
            f"warning: output weights approaching the +-127 fast-kernel limit "
            f"({stats['near_limit']} weight(s) at or above "
            f"{OUTPUT_WEIGHT_APPROACH_THRESHOLD}, max abs {max_abs}); consider "
            "fewer training positions"
        )
    return None


def fnv1a(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def read_i16(data: bytes, offset: int, count: int) -> tuple[list[int], int]:
    values = list(struct.unpack_from(f"<{count}h", data, offset))
    return values, offset + count * 2


def uniform_king_bucket_layout(king_buckets: int) -> list[int]:
    return [
        index * king_buckets // K_KING_BUCKET_LAYOUT_SIZE
        for index in range(K_KING_BUCKET_LAYOUT_SIZE)
    ]


def parse_king_bucket_layout(spec: str, king_buckets: int) -> list[int]:
    try:
        layout = [int(part.strip()) for part in spec.split(",")]
    except ValueError as error:
        raise SystemExit(f"invalid bucket layout: {error}") from error
    if len(layout) != K_KING_BUCKET_LAYOUT_SIZE:
        raise SystemExit(
            f"bucket layout needs {K_KING_BUCKET_LAYOUT_SIZE} entries, "
            f"got {len(layout)}"
        )
    validate_king_bucket_layout(layout, king_buckets)
    return layout


def validate_king_bucket_layout(layout: list[int], king_buckets: int) -> None:
    if not 0 < king_buckets <= K_MAX_KING_BUCKETS:
        raise SystemExit(
            f"king buckets {king_buckets} is outside 1..{K_MAX_KING_BUCKETS}"
        )
    if any(bucket < 0 or bucket >= king_buckets for bucket in layout):
        raise SystemExit("bucket layout entries must be in 0..king_buckets-1")
    if set(layout) != set(range(king_buckets)):
        raise SystemExit("bucket layout must use every king bucket")


def convert(
    source: Path,
    output: Path,
    hidden: int,
    buckets: int,
    eval_scale: float,
    *,
    format_version: int = FMT_VERSION_V4,
    king_buckets: int | None = None,
    bucket_layout: list[int] | None = None,
) -> None:
    if hidden <= 0 or hidden > 1024:
        raise SystemExit(f"hidden size {hidden} is outside 1..1024")
    if buckets <= 0 or buckets > K_MAX_OUTPUT_BUCKETS:
        raise SystemExit(
            f"output buckets {buckets} is outside 1..{K_MAX_OUTPUT_BUCKETS}"
        )
    if eval_scale <= 0:
        raise SystemExit("eval scale must be positive")
    if format_version == FMT_VERSION_V4:
        if king_buckets not in (None, 1) or bucket_layout is not None:
            raise SystemExit("king buckets require --format v5")
        feature_buckets = 1
        layout = None
    elif format_version == FMT_VERSION_V5:
        if king_buckets is None:
            king_buckets = 8
        validate_king_bucket_layout(
            bucket_layout
            if bucket_layout is not None
            else uniform_king_bucket_layout(king_buckets),
            king_buckets,
        )
        layout = (
            bucket_layout
            if bucket_layout is not None
            else uniform_king_bucket_layout(king_buckets)
        )
        feature_buckets = king_buckets
    else:
        raise SystemExit(f"unsupported format version {format_version}")

    raw = source.read_bytes()
    weight_bytes = (
        INPUTS * feature_buckets * hidden * 2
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
    feature_weights, offset = read_i16(
        raw, offset, INPUTS * feature_buckets * hidden
    )
    feature_bias, offset = read_i16(raw, offset, hidden)
    output_weights, offset = read_i16(raw, offset, buckets * 2 * hidden)
    output_biases_i16, offset = read_i16(raw, offset, buckets)
    if offset != weight_bytes:
        raise SystemExit("internal conversion size mismatch")
    output_biases = [int(value) for value in output_biases_i16]
    stats = output_weight_stats(output_weights)
    warning = output_weight_warning(stats)
    if warning is not None:
        print(warning, file=sys.stderr)
    scale_q8 = int(round(eval_scale * 256.0))

    out = bytearray(MAGIC)
    if format_version == FMT_VERSION_V5:
        assert king_buckets is not None and layout is not None
        out += struct.pack(
            "<IIIIII",
            FMT_VERSION_V5,
            INPUTS,
            hidden,
            buckets,
            scale_q8,
            king_buckets,
        )
        out += bytes(layout)
    else:
        out += struct.pack(
            "<IIIII", FMT_VERSION_V4, INPUTS, hidden, buckets, scale_q8
        )
    out += struct.pack(f"<{len(feature_weights)}h", *feature_weights)
    out += struct.pack(f"<{len(feature_bias)}h", *feature_bias)
    out += struct.pack(f"<{len(output_weights)}h", *output_weights)
    out += struct.pack(f"<{len(output_biases)}i", *output_biases)
    checksum = fnv1a(bytes(out))
    out += struct.pack("<I", checksum)
    output.write_bytes(out)

    layout_info = ""
    if format_version == FMT_VERSION_V5:
        layout_info = (
            f" king_buckets={king_buckets} "
            f"king_bucket_layout={','.join(str(value) for value in layout)}"
        )
    print(
        f"wrote {output} ({len(out)} bytes): format=v{format_version} "
        f"hidden={hidden} buckets={buckets}{layout_info} "
        f"eval_scale={eval_scale} (q8={scale_q8}) "
        f"max_output_weight={stats['max_abs']} "
        f"output_weight_near_limit={stats['near_limit']} "
        f"output_weight_at_limit={stats['at_limit']} "
        f"output_weight_above_limit={stats['above_limit']} "
        f"sha256={hashlib.sha256(out).hexdigest()} checksum={checksum:08x}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Bullet quantised.bin")
    parser.add_argument("output", type=Path, help="output TROXNNUE file")
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument(
        "--format",
        choices=("v4", "v5"),
        default="v4",
        help="output TROXNNUE format version (default: v4)",
    )
    parser.add_argument(
        "--king-buckets",
        type=int,
        default=None,
        help="v5 mirrored king buckets (default: 8 with --format v5)",
    )
    parser.add_argument(
        "--bucket-layout",
        default=None,
        help="v5 comma-separated 32-entry king bucket layout",
    )
    parser.add_argument(
        "--eval-scale",
        type=float,
        default=400.0,
        help="Bullet training eval scale (default: 400)",
    )
    args = parser.parse_args()
    format_version = (
        FMT_VERSION_V5 if args.format == "v5" else FMT_VERSION_V4
    )
    layout = None
    if args.bucket_layout is not None:
        if format_version != FMT_VERSION_V5:
            raise SystemExit("--bucket-layout requires --format v5")
        if args.king_buckets is None:
            raise SystemExit("--bucket-layout requires --king-buckets")
        layout = parse_king_bucket_layout(args.bucket_layout, args.king_buckets)
    convert(
        args.source,
        args.output,
        args.hidden,
        args.buckets,
        args.eval_scale,
        format_version=format_version,
        king_buckets=args.king_buckets,
        bucket_layout=layout,
    )


if __name__ == "__main__":
    main()
