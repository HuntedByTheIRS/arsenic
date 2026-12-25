#!/usr/bin/env python3
"""Export float TACT dense weights to a TACTNET v1 binary.

Follows the quantization contract in tact/SPEC.md:
  feature_weights = round(w * 255) saturating int16
  feature_bias    = round(b * 255) saturating int16
  output_weights  = round(w * 64) saturating int16
  output_bias     = round(b * 255 * 255 * 64) saturating int32
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_schema import (
    ACTIVITY_FEATURE_GROUPS,
    BASE_FEATURE_GROUPS,
    CHECKSUM_BYTES,
    FORMAT_VERSION,
    MAGIC,
    MAX_HEAD_NAME,
    QUANT_ACTIVATION,
    QUANT_OUTPUT,
    BUCKET_RULE_PIECE_COUNT,
    DEFAULT_EVAL_SCALE_Q8,
    FEATURE_GROUP_BYTES,
    HEAD_BYTES,
    CALIBRATION_POINT_BYTES,
)

CONCEPT_HEADS = [
    "material", "pawns", "minors", "heavies",
    "king", "activity", "tempo", "endgame",
]


def round_half_away(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def saturate(values, low: int, high: int):
    values = np.asarray(values, dtype=np.int64)
    clipped = np.clip(values, low, high)
    return clipped, int(np.sum(clipped != values))


def fnv1a(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def quantize_for_export(feature_weights, feature_bias, output_weights,
                        output_bias, layout: str):
    groups = BASE_FEATURE_GROUPS if layout == "v1" else ACTIVITY_FEATURE_GROUPS
    feature_weights = np.asarray(feature_weights, dtype=np.float64)
    feature_bias = np.asarray(feature_bias, dtype=np.float64)
    output_weights = np.asarray(output_weights, dtype=np.float64)
    output_bias = np.asarray(output_bias, dtype=np.float64)
    input_rows = int(feature_weights.shape[0])
    hidden = int(feature_weights.shape[1])
    expected_rows = 901 if layout == "v1" else 909
    if input_rows != expected_rows:
        raise ValueError(f"layout {layout} needs {expected_rows} rows, got {input_rows}")
    if feature_bias.shape != (hidden,):
        raise ValueError("feature bias shape mismatch")
    if output_weights.ndim != 4 or output_weights.shape[1:] != (8, 2, hidden):
        raise ValueError("output weight shape must be [heads, 8, 2, hidden]")
    if output_bias.shape != (output_weights.shape[0], 8):
        raise ValueError("output bias shape mismatch")
    fw_raw = round_half_away(feature_weights * QUANT_ACTIVATION)
    fb_raw = round_half_away(feature_bias * QUANT_ACTIVATION)
    ow_raw = round_half_away(output_weights * QUANT_OUTPUT)
    ob_raw = round_half_away(
        output_bias * QUANT_ACTIVATION * QUANT_ACTIVATION * QUANT_OUTPUT
    )
    fw_q, fw_sat = saturate(fw_raw, -32768, 32767)
    fb_q, fb_sat = saturate(fb_raw, -32768, 32767)
    ow_q, ow_sat = saturate(ow_raw, -32768, 32767)
    ob_q, ob_sat = saturate(ob_raw, -2147483648, 2147483647)
    fw_q = fw_q.astype(np.int16)
    fb_q = fb_q.astype(np.int16)
    ow_q = ow_q.astype(np.int16)
    ob_q = ob_q.astype(np.int32)
    return {
        "layout": layout,
        "input_rows": input_rows,
        "hidden": hidden,
        "heads": int(output_weights.shape[0]),
        "groups": groups,
        "fw_q": fw_q,
        "fb_q": fb_q,
        "ow_q": ow_q,
        "ob_q": ob_q,
        "saturation": {
            "feature_weights": fw_sat,
            "feature_bias": fb_sat,
            "output_weights": ow_sat,
            "output_bias": ob_sat,
        },
        "feature_weight_abs_max": int(np.max(np.abs(fw_raw))) if fw_raw.size else 0,
        "output_weight_abs_max": int(np.max(np.abs(ow_raw))) if ow_raw.size else 0,
        "output_bias_abs_max": int(np.max(np.abs(ob_raw))) if ob_raw.size else 0,
    }


def serialize_quantized(q, head_names=None, calibration=None,
                        eval_scale_q8: int = DEFAULT_EVAL_SCALE_Q8) -> bytes:
    layout = q["layout"]
    hidden = q["hidden"]
    input_rows = q["input_rows"]
    heads = q["heads"]
    groups = q["groups"]
    if head_names is None:
        head_names = ["score"] if heads == 1 else [
            CONCEPT_HEADS[i] if i < len(CONCEPT_HEADS) else f"head{i}"
            for i in range(heads)
        ]
    if len(head_names) != heads:
        raise ValueError("head name count mismatch")
    calibration = calibration or []
    header = struct.pack(
        "<8s10I4I",
        MAGIC,
        FORMAT_VERSION,
        0,
        eval_scale_q8,
        8,
        hidden,
        input_rows,
        len(groups),
        heads,
        len(calibration),
        BUCKET_RULE_PIECE_COUNT,
        0, 0, 0, 0,
    )
    if len(header) != 64:
        raise AssertionError("header must be 64 bytes")
    body = bytearray(header)
    for group in groups:
        body += struct.pack(
            "<4I",
            group["extractor_id"],
            group["extractor_version"],
            group["row_offset"],
            group["row_count"],
        )
    for name in head_names:
        encoded = name.encode("ascii")
        if len(encoded) >= MAX_HEAD_NAME:
            raise ValueError(f"head name too long: {name}")
        body += encoded.ljust(MAX_HEAD_NAME, b"\0")
        body += struct.pack("<2I", 0, 0)
    for score, permille in calibration:
        body += struct.pack("<iHH", int(score), int(permille), 0)
    body += np.ascontiguousarray(q["fw_q"], dtype="<i2").tobytes()
    body += np.ascontiguousarray(q["fb_q"], dtype="<i2").tobytes()
    body += np.ascontiguousarray(q["ow_q"], dtype="<i2").tobytes()
    body += np.ascontiguousarray(q["ob_q"], dtype="<i4").tobytes()
    body += struct.pack("<I", fnv1a(bytes(body)))
    return bytes(body)


def write_tactnet(path: Path, q, head_names=None, calibration=None,
                  eval_scale_q8: int = DEFAULT_EVAL_SCALE_Q8) -> None:
    path.write_bytes(
        serialize_quantized(q, head_names, calibration, eval_scale_q8)
    )


def export_model_state(path: Path, state: dict, layout: str,
                       head_names=None, drop_pad: bool = True) -> dict:
    fw = np.asarray(state["fw"])
    if drop_pad:
        fw = fw[:901 if layout == "v1" else 909]
    fb = np.asarray(state["fb"])
    out_w = np.asarray(state["out_w"])  # [buckets, heads, 2, hidden]
    out_b = np.asarray(state["out_b"])  # [buckets, heads]
    # Reorder to TACT [head][bucket][perspective][unit] and [head][bucket].
    ow = np.transpose(out_w, (1, 0, 2, 3))
    ob = np.transpose(out_b, (1, 0))
    q = quantize_for_export(fw, fb, ow, ob, layout)
    write_tactnet(path, q, head_names=head_names)
    return q


def read_tactnet(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 68:
        raise ValueError("file too short")
    magic, version, flags, eval_scale, buckets, hidden, input_rows, group_count, head_count, calibration_count, bucket_rule, r0, r1, r2, r3 = struct.unpack_from(
        "<8s10I4I", data, 0
    )
    if magic != MAGIC or version != FORMAT_VERSION or flags != 0:
        raise ValueError("bad header")
    if bucket_rule != BUCKET_RULE_PIECE_COUNT:
        raise ValueError("bad bucket rule")
    if (r0, r1, r2, r3) != (0, 0, 0, 0):
        raise ValueError("nonzero reserved fields")
    offset = 64
    groups = []
    for _ in range(group_count):
        extractor_id, extractor_version, row_offset, row_count = struct.unpack_from(
            "<4I", data, offset
        )
        offset += 16
        groups.append({
            "extractor_id": extractor_id,
            "extractor_version": extractor_version,
            "row_offset": row_offset,
            "row_count": row_count,
        })
    offset += head_count * 24
    offset += calibration_count * 8
    feature_count = input_rows * hidden
    output_count = head_count * buckets * 2 * hidden
    bias_count = head_count * buckets
    expected = (
        offset
        + feature_count * 2
        + hidden * 2
        + output_count * 2
        + bias_count * 4
        + CHECKSUM_BYTES
    )
    if len(data) != expected:
        raise ValueError(f"size mismatch {len(data)} != {expected}")
    stored = struct.unpack_from("<I", data, len(data) - 4)[0]
    if stored != fnv1a(data[:-4]):
        raise ValueError("checksum mismatch")
    fw_q = np.frombuffer(data, dtype="<i2", count=feature_count, offset=offset).reshape(input_rows, hidden).copy()
    offset += feature_count * 2
    fb_q = np.frombuffer(data, dtype="<i2", count=hidden, offset=offset).copy()
    offset += hidden * 2
    ow_q = np.frombuffer(data, dtype="<i2", count=output_count, offset=offset).reshape(head_count, buckets, 2, hidden).copy()
    offset += output_count * 2
    ob_q = np.frombuffer(data, dtype="<i4", count=bias_count, offset=offset).reshape(head_count, buckets).copy()
    layout = "v2" if input_rows == 909 else "v1"
    return {
        "layout": layout,
        "input_rows": input_rows,
        "hidden": hidden,
        "heads": head_count,
        "groups": groups,
        "fw_q": fw_q,
        "fb_q": fb_q,
        "ow_q": ow_q,
        "ob_q": ob_q,
        "eval_scale_q8": eval_scale,
        "output_buckets": buckets,
    }
