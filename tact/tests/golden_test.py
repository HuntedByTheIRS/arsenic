#!/usr/bin/env python3
"""Verify TACTNET v1 bytes against an independent encoder of SPEC.md."""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

binary = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/tact/tact")
if not binary.is_file():
    raise SystemExit(f"missing tact binary: {binary}")


def fnv1a(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def expected_network(layout: str, hidden: int) -> bytes:
    groups = [
        (1, 1, 0, 768),
        (2, 1, 768, 132),
        (3, 1, 900, 1),
    ]
    input_rows = 901
    if layout == "v2":
        groups.append((4, 1, 901, 8))
        input_rows = 909
    if layout not in ("v1", "v2"):
        raise ValueError(layout)
    header = struct.pack(
        "<8s10I4I",
        b"TACTNET\0",
        1,          # format_version
        0,          # flags
        102400,     # eval_scale_q8
        8,          # output_buckets
        hidden,
        input_rows,
        len(groups),
        1,          # head_count
        0,          # calibration_count
        1,          # bucket_rule
        0, 0, 0, 0,
    )
    assert len(header) == 64
    body = bytearray(header)
    for group in groups:
        body += struct.pack("<4I", *group)
    head_name = b"score".ljust(16, b"\0")
    body += head_name + struct.pack("<2I", 0, 0)
    body += b"\0" * (input_rows * hidden * 2)          # feature_weights
    body += b"\0" * (hidden * 2)                       # feature_bias
    body += b"\0" * (1 * 8 * 2 * hidden * 2)          # output_weights
    body += b"\0" * (1 * 8 * 4)                       # output_bias
    body += struct.pack("<I", fnv1a(bytes(body)))
    return bytes(body)


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    for layout, hidden in (("v1", 1), ("v2", 3)):
        path = root / f"{layout}_{hidden}.tact"
        result = subprocess.run(
            [str(binary), "init", "--out", str(path), "--layout", layout,
             "--hidden", str(hidden)],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"init failed for {layout}/{hidden}: {result.stderr}"
            )
        actual = path.read_bytes()
        expected = expected_network(layout, hidden)
        if actual != expected:
            for index, (left, right) in enumerate(zip(actual, expected)):
                if left != right:
                    raise SystemExit(
                        f"{layout}/{hidden} byte {index}: got {left}, "
                        f"expected {right}"
                    )
            raise SystemExit(
                f"{layout}/{hidden} size {len(actual)} != {len(expected)}"
            )

print("tact golden_test passed")
