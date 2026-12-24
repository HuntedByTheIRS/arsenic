#!/usr/bin/env python3
"""Prototype trainer for SCENT v1 networks.

Reads lines produced by ``scent anchors``:

    FEN | score | result <TAB> a0,a1,a2,a3,a4,a5,a6,a7,kpk_override

The eight anchor values are white-relative centipawns matching the
template network anchor snapshot.  The trainer keeps the concept block
layout and bounds from a template SCENT file, trains one block per
concept with SCReLU inside the fixed anchor frame, and exports a
quantized SCENT file with the same anchor table.

This is a prototype for measuring the SCENT idea, not a match-strength
recipe yet.  Default training uses sigmoid L1 loss at the network eval
scale, matching the current TROXNNUE trainer convention.

Requirements: PyTorch (CUDA optional; not in tools/nnue/requirements.txt).
The template anchor snapshot's eval_scale_permille is read from the file and
applied to the final score the same way the engine applies it.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"SCENTNN\0"
from scent_schema import (
    EXTRACTOR_ACTIVITY_MOTIFS,
    INPUT_COUNT,
    MAX_ACTIVE_ROWS,
    OUTPUT_DENOMINATOR,
    PIECE_TYPE,
    QA,
    QB,
    active_rows as schema_active_rows,
    piece_square_row,
)                                                                                    
from scent_drift import drift_gate_violations                                     


def fnv1a(data: bytes | bytearray) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


class Template:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.raw = bytearray(path.read_bytes())
        if len(self.raw) < 52 or bytes(self.raw[:8]) != MAGIC:
            raise SystemExit(f"{path}: not a SCENT v2 network")
        self.template_hash = fnv1a(bytes(self.raw))
        self.header = struct.unpack_from("<10I", self.raw, 8)
        (
            self.format_version,
            self.flags,
            self.eval_scale_q8,
            self.output_buckets,
            self.input_count,
            self.anchor_schema_version,
            self.calibration_count,
            self.group_count,
            self.concept_count,
            self.interaction_count,
        ) = self.header
        if self.format_version != 2:
            raise SystemExit(f"{path}: unsupported format version {self.format_version}")
        if self.interaction_count != 0 or self.calibration_count != 0:
            raise SystemExit(f"{path}: prototype trainer expects no interactions or calibration")
        expected = struct.unpack_from("<I", self.raw, len(self.raw) - 4)[0]
        actual = fnv1a(self.raw[:-4])
        if actual != expected:
            raise SystemExit(f"{path}: checksum mismatch")
        self.eval_scale = self.eval_scale_q8 / 256.0
        offset = 8 + 40
        self.groups = []
        for _ in range(self.group_count):
            group = struct.unpack_from("<4I", self.raw, offset)
            offset += 16
            self.groups.append(group)
        self.with_activity = any(
            group[0] == EXTRACTOR_ACTIVITY_MOTIFS for group in self.groups
        )
        self.concepts = []
        offset += 0
        for index in range(self.concept_count):
            name_raw = bytes(self.raw[offset : offset + 16])
            name = name_raw.split(b"\0", 1)[0].decode("ascii", errors="strict")
            offset += 16
            hidden, row_offset, row_count, active_buckets, anchor_mask, invariant_mask = (
                struct.unpack_from("<6I", self.raw, offset)
            )
            offset += 24
            bounds_offset = offset
            bounds = list(
                struct.unpack_from(f"<{self.output_buckets}i", self.raw, offset)
            )
            offset += 4 * self.output_buckets
            output_bias_offset = offset
            output_bias = struct.unpack_from(
                f"<{self.output_buckets}i", self.raw, offset
            )
            offset += 4 * self.output_buckets
            feature_bias_offset = offset
            feature_bias = np.frombuffer(
                self.raw, dtype="<i2", count=hidden, offset=offset
            ).copy()
            offset += 2 * hidden
            feature_weights_offset = offset
            feature_weights = np.frombuffer(
                self.raw,
                dtype="<i2",
                count=row_count * hidden,
                offset=offset,
            ).astype(np.int32).reshape(row_count, hidden)
            offset += 2 * row_count * hidden
            output_weights_offset = offset
            output_weights = np.frombuffer(
                self.raw,
                dtype="<i2",
                count=self.output_buckets * 2 * hidden,
                offset=offset,
            ).astype(np.int32).reshape(self.output_buckets, 2 * hidden)
            offset += 2 * self.output_buckets * 2 * hidden
            self.concepts.append(
                {
                    "index": index,
                    "name": name,
                    "hidden": hidden,
                    "row_offset": row_offset,
                    "row_count": row_count,
                    "active_buckets": active_buckets,
                    "anchor_mask": anchor_mask,
                    "invariant_mask": invariant_mask,
                    "bounds": bounds,
                    "output_bias": np.asarray(output_bias, dtype=np.int32),
                    "feature_bias": feature_bias,
                    "feature_weights": feature_weights,
                    "output_weights": output_weights,
                    "bounds_offset": bounds_offset,
                    "output_bias_offset": output_bias_offset,
                    "feature_bias_offset": feature_bias_offset,
                    "feature_weights_offset": feature_weights_offset,
                    "output_weights_offset": output_weights_offset,
                }
            )
        self.data_end = offset
        if len(self.raw) < self.data_end + 12:
            raise SystemExit(f"{path}: truncated anchor snapshot metadata")
        eval_scale_offset, self.anchor_snapshot_size = struct.unpack_from(
            "<II", self.raw, len(self.raw) - 12
        )
        if self.data_end + self.anchor_snapshot_size != len(self.raw) - 12:
            raise SystemExit(f"{path}: anchor snapshot size mismatch")
        if eval_scale_offset > self.anchor_snapshot_size or self.anchor_snapshot_size - eval_scale_offset < 4:
            raise SystemExit(f"{path}: anchor scale offset out of range")
        self.anchor_eval_scale_permille = struct.unpack_from(
            "<i", self.raw, self.data_end + eval_scale_offset
        )[0]
        self.total_hidden = sum(block["hidden"] for block in self.concepts)
        self.hidden_offsets = []
        running = 0
        for block in self.concepts:
            self.hidden_offsets.append(running)
            running += block["hidden"]

    def anchor_slot(self, block: dict) -> int | None:
        mask = block["anchor_mask"]
        if mask == 0:
            return None
        for slot in range(8):
            if mask & (1 << slot):
                return slot
        raise SystemExit(f"concept {block['name']} has an invalid anchor mask")

    def has_weights(self) -> bool:
        return any(
            block["hidden"] > 0
            and (
                np.any(block["feature_weights"] != 0)
                or np.any(block["feature_bias"] != 0)
                or np.any(block["output_weights"] != 0)
                or np.any(block["output_bias"] != 0)
            )
            for block in self.concepts
        )

    def quantized_blocks(self, model: "ScentModel") -> dict[int, dict]:
        weights = model.weights_cpu()
        blocks: dict[int, dict] = {}
        for index, block in enumerate(self.concepts):
            hidden = block["hidden"]
            if hidden == 0:
                continue
            off = block["row_offset"]
            count = block["row_count"]
            concept_offset = self.hidden_offsets[index]
            feature_weights = np.rint(
                weights["feature_weights"][
                    off : off + count, concept_offset : concept_offset + hidden
                ]
                * QA
            )
            feature_weights = np.clip(feature_weights, -32768, 32767).astype("<i2")
            feature_bias = np.rint(
                weights["feature_bias"][concept_offset : concept_offset + hidden] * QA
            )
            feature_bias = np.clip(feature_bias, -32768, 32767).astype("<i2")
            output_weights = np.rint(
                weights["output_weights"][index].reshape(
                    self.output_buckets, 2 * hidden
                )
                * QB
            )
            output_weights = np.clip(output_weights, -32768, 32767).astype("<i2")
            output_bias = np.rint(weights["output_bias"][index] * QA * QB)
            output_bias = np.clip(
                output_bias, -2147483648, 2147483647
            ).astype("<i4")
            blocks[index] = {
                "feature_bias": feature_bias,
                "feature_weights": feature_weights,
                "output_bias": output_bias,
                "output_weights": output_weights,
            }
        return blocks

    def export(self, model: "ScentModel", path: Path) -> None:
        data = bytearray(self.raw)
        for index, arrays in self.quantized_blocks(model).items():
            block = self.concepts[index]
            hidden = block["hidden"]
            count = block["row_count"]
            data[
                block["feature_bias_offset"] : block["feature_bias_offset"]
                + 2 * hidden
            ] = arrays["feature_bias"].tobytes()
            data[
                block["feature_weights_offset"] : block["feature_weights_offset"]
                + 2 * count * hidden
            ] = arrays["feature_weights"].tobytes()
            data[
                block["output_bias_offset"] : block["output_bias_offset"]
                + 4 * self.output_buckets
            ] = arrays["output_bias"].tobytes()
            data[
                block["output_weights_offset"] : block["output_weights_offset"]
                + 2 * self.output_buckets * 2 * hidden
            ] = arrays["output_weights"].tobytes()
        checksum = fnv1a(data[:-4])
        struct.pack_into("<I", data, len(data) - 4, checksum)
        path.write_bytes(data)

    def verify_export(self, model: "ScentModel", path: Path) -> Template:
        exported = Template(path)
        if exported.header != self.header or exported.total_hidden != self.total_hidden:
            raise SystemExit(f"{path}: exported header does not match template")
        expected = self.quantized_blocks(model)
        for index, arrays in expected.items():
            block = exported.concepts[index]
            checks = (
                ("feature_bias", np.int16),
                ("feature_weights", np.int32),
                ("output_bias", np.int32),
                ("output_weights", np.int32),
            )
            for name, dtype in checks:
                if not np.array_equal(arrays[name].astype(dtype), block[name]):
                    raise SystemExit(
                        f"{path}: exported {block['name']} {name} does not match"
                    )
        return exported


def parse_fen(fen: str) -> tuple[list[tuple[int, str]], bool]:
    fields = fen.split()
    if not fields:
        raise ValueError("empty FEN")
    board = fields[0]
    pieces: list[tuple[int, str]] = []
    rank = 7
    file = 0
    for char in board:
        if char == "/":
            rank -= 1
            file = 0
        elif char.isdigit():
            file += int(char)
        else:
            if char not in "pnbrqkPNBRQK":
                raise ValueError(f"bad piece {char}")
            pieces.append((rank * 8 + file, char))
            file += 1
    white_to_move = len(fields) < 2 or fields[1] != "b"
    return pieces, white_to_move


def active_rows(
    pieces: list[tuple[int, str]], perspective_white: bool, with_activity: bool = False
) -> list[int]:
    return schema_active_rows(pieces, perspective_white, with_activity)


def output_bucket(pieces_count: int, buckets: int) -> int:
    if buckets <= 1:
        return 0
    if buckets == 2:
        bucket = (pieces_count - 2) // 16
    elif buckets == 3:
        bucket = (pieces_count - 2) // 11
    elif buckets == 4:
        bucket = (pieces_count - 2) // 8
    elif buckets == 5:
        bucket = (pieces_count - 2) // 7
    elif buckets in (6, 7):
        bucket = (pieces_count - 2) // 6
    elif buckets == 8:
        bucket = (pieces_count - 2) // 4
    else:
        divisor = (32 + buckets - 1) // buckets
        bucket = (pieces_count - 2) // divisor
    return max(0, min(buckets - 1, bucket))


class Dataset:
    def __init__(
        self,
        path: Path,
        template: Template,
        mate_threshold: float,
        limit: int | None,
        piece_square_only: bool = False,
    ) -> None:
        self.anchor_slots = [template.anchor_slot(block) for block in template.concepts]
        self.idx_stm: list[list[int]] = []
        self.idx_ntm: list[list[int]] = []
        self.anchors: list[list[float]] = []
        self.scores: list[float] = []
        self.signs: list[float] = []
        self.buckets: list[int] = []
        self.kpk: list[bool] = []
        self.fens: list[str] = []
        skipped_mate = 0
        skipped_bad = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\n")
                if not line.strip():
                    continue
                stripped = line.lstrip()
                if stripped.startswith("# SCENT_ANCHORS"):
                    fields = stripped.split()
                    if len(fields) < 3 or fields[1] != "SCENT_ANCHORS" or fields[2] != "1":
                        raise SystemExit(f"{path}:{line_number}: unsupported anchor header version")
                    values = {}
                    for field in fields[3:]:
                        if "=" in field:
                            key, value = field.split("=", 1)
                            values[key] = value
                    try:
                        header_hash = int(values["template"])
                        header_flags = int(values["flags"], 0)
                        header_schema = int(values["anchor_schema"], 0)
                    except (KeyError, ValueError) as error:
                        raise SystemExit(f"{path}:{line_number}: malformed anchor header") from error
                    if header_hash != template.template_hash:
                        raise SystemExit(f"{path}:{line_number}: anchors were generated for a different template")
                    if header_flags != template.flags or header_schema != template.anchor_schema_version:
                        raise SystemExit(f"{path}:{line_number}: anchors flags or schema do not match template")
                    continue
                if stripped.startswith("#"):
                    continue
                if limit is not None and len(self.fens) >= limit:
                    break
                if "\t" not in line:
                    raise SystemExit(f"{path}:{line_number}: missing anchor column")
                base, anchor_part = line.rsplit("\t", 1)
                parts = base.split("|")
                if len(parts) < 2:
                    raise SystemExit(f"{path}:{line_number}: expected FEN | score")
                fen = parts[0].strip()
                try:
                    score = float(int(parts[1].strip()))
                except ValueError as error:
                    raise SystemExit(
                        f"{path}:{line_number}: expected an integer centipawn score; "
                        "convert probability or result datasets before training"
                    ) from error
                if abs(score) >= mate_threshold:
                    skipped_mate += 1
                    continue
                anchor_values = [float(value) for value in anchor_part.split(",")]
                if len(anchor_values) != 9:
                    raise SystemExit(
                        f"{path}:{line_number}: expected 8 anchors plus kpk flag"
                    )
                try:
                    pieces, white_to_move = parse_fen(fen)
                except ValueError as error:
                    raise SystemExit(f"{path}:{line_number}: {error}") from error
                rows_stm = active_rows(pieces, white_to_move, template.with_activity)
                rows_ntm = active_rows(pieces, not white_to_move, template.with_activity)
                if piece_square_only:
                    rows_stm = [row for row in rows_stm if row < 768]
                    rows_ntm = [row for row in rows_ntm if row < 768]
                if len(rows_stm) > MAX_ACTIVE_ROWS or len(rows_ntm) > MAX_ACTIVE_ROWS:
                    skipped_bad += 1
                    continue
                self.fens.append(fen)
                self.idx_stm.append(rows_stm)
                self.idx_ntm.append(rows_ntm)
                self.anchors.append(anchor_values[:8])
                self.scores.append(score)
                self.signs.append(1.0 if white_to_move else -1.0)
                self.buckets.append(
                    output_bucket(len(pieces), template.output_buckets)
                )
                self.kpk.append(bool(anchor_values[8]))
        self.skipped_mate = skipped_mate
        self.skipped_bad = skipped_bad
        print(
            f"loaded {len(self.fens)} positions from {path} "
            f"(skipped {skipped_mate} mates, {skipped_bad} oversized)"
        )

    def build(self, template: Template) -> None:
        max_rows = max(max(len(rows) for rows in self.idx_stm), max(len(rows) for rows in self.idx_ntm))
        pad = template.input_count
        count = len(self.fens)
        self.stm = np.full((count, max_rows), pad, dtype=np.int32)
        self.ntm = np.full((count, max_rows), pad, dtype=np.int32)
        for index, (rows_stm, rows_ntm) in enumerate(zip(self.idx_stm, self.idx_ntm)):
            self.stm[index, : len(rows_stm)] = rows_stm
            self.ntm[index, : len(rows_ntm)] = rows_ntm
        self.anchor_tensor = np.asarray(self.anchors, dtype=np.float32)
        self.score_tensor = np.asarray(self.scores, dtype=np.float32)
        self.sign_tensor = np.asarray(self.signs, dtype=np.float32)
        self.bucket_tensor = np.asarray(self.buckets, dtype=np.int64)
        self.kpk_tensor = np.asarray(self.kpk, dtype=bool)
        self.idx_stm = []
        self.idx_ntm = []
        self.anchors = []
        self.scores = []
        self.signs = []
        self.buckets = []
        self.kpk = []


class TacticalDataset:
    def __init__(
        self,
        path: Path,
        template: Template,
        mate_threshold: float,
    ) -> None:
        self.template = template
        best_stm: list[list[int]] = []
        best_ntm: list[list[int]] = []
        best_anchors: list[list[float]] = []
        best_signs: list[float] = []
        best_buckets: list[int] = []
        best_kpk: list[bool] = []
        other_stm: list[list[int]] = []
        other_ntm: list[list[int]] = []
        other_anchors: list[list[float]] = []
        other_signs: list[float] = []
        other_buckets: list[int] = []
        other_kpk: list[bool] = []
        margins: list[float] = []
        root_signs: list[float] = []

        def encode(fen: str, anchor_text: str):
            values = [float(value) for value in anchor_text.split(",")]
            if len(values) != 9:
                raise SystemExit(f"{path}: expected 9 anchors in a tactical pair")
            pieces, white_to_move = parse_fen(fen)
            if len(pieces) == 0:
                return None
            rows_stm = active_rows(pieces, white_to_move, template.with_activity)
            rows_ntm = active_rows(pieces, not white_to_move, template.with_activity)
            if len(rows_stm) > MAX_ACTIVE_ROWS or len(rows_ntm) > MAX_ACTIVE_ROWS:
                return None
            return (
                rows_stm,
                rows_ntm,
                values[:8],
                1.0 if white_to_move else -1.0,
                output_bucket(len(pieces), template.output_buckets),
                bool(values[8]),
                white_to_move,
            )

        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 6:
                    raise SystemExit(
                        f"{path}:{line_number}: expected 6 tab-separated fields"
                    )
                best_fen, other_fen, sign_text, margin_text, best_anchor, other_anchor = parts[:6]
                try:
                    root_sign = float(sign_text)
                    margin = float(margin_text)
                except ValueError as error:
                    raise SystemExit(
                        f"{path}:{line_number}: bad tactical margin or sign"
                    ) from error
                best = encode(best_fen.strip(), best_anchor.strip())
                other = encode(other_fen.strip(), other_anchor.strip())
                if best is None or other is None or abs(margin) >= mate_threshold:
                    continue
                if best[6] != other[6]:
                    raise SystemExit(
                        f"{path}:{line_number}: tactical children must share a side to move"
                    )
                if root_sign not in (1.0, -1.0) or root_sign != -best[3]:
                    raise SystemExit(
                        f"{path}:{line_number}: tactical root sign does not match child side"
                    )
                best_stm.append(best[0])
                best_ntm.append(best[1])
                best_anchors.append(best[2])
                best_signs.append(best[3])
                best_buckets.append(best[4])
                best_kpk.append(best[5])
                other_stm.append(other[0])
                other_ntm.append(other[1])
                other_anchors.append(other[2])
                other_signs.append(other[3])
                other_buckets.append(other[4])
                other_kpk.append(other[5])
                margins.append(float(margin))
                root_signs.append(root_sign)

        self.count = len(margins)
        if self.count == 0:
            self.best_stm = self.best_ntm = self.other_stm = self.other_ntm = np.zeros((0, 1), dtype=np.int32)
        else:
            max_rows = max(
                max(len(rows) for rows in best_stm + other_stm),
                max(len(rows) for rows in best_ntm + other_ntm),
            )
            pad = template.input_count
            def pack(rows_list: list[list[int]]) -> np.ndarray:
                array = np.full((len(rows_list), max_rows), pad, dtype=np.int32)
                for index, rows in enumerate(rows_list):
                    array[index, : len(rows)] = rows
                return array
            self.best_stm = pack(best_stm)
            self.best_ntm = pack(best_ntm)
            self.other_stm = pack(other_stm)
            self.other_ntm = pack(other_ntm)
        self.best_anchors = np.asarray(best_anchors, dtype=np.float32).reshape(-1, 8)
        self.best_signs = np.asarray(best_signs, dtype=np.float32)
        self.best_buckets = np.asarray(best_buckets, dtype=np.int64)
        self.best_kpk = np.asarray(best_kpk, dtype=bool)
        self.other_anchors = np.asarray(other_anchors, dtype=np.float32).reshape(-1, 8)
        self.other_signs = np.asarray(other_signs, dtype=np.float32)
        self.other_buckets = np.asarray(other_buckets, dtype=np.int64)
        self.other_kpk = np.asarray(other_kpk, dtype=bool)
        self.margins = np.asarray(margins, dtype=np.float32)
        self.root_signs = np.asarray(root_signs, dtype=np.float32)


class ScentModel(nn.Module):
    def __init__(
        self,
        template: Template,
        seed: int,
        init_scale: float,
        train_output_bias: bool = False,
    ) -> None:
        super().__init__()
        self.template = template
        self.total_hidden = template.total_hidden
        self.eval_scale = template.eval_scale
        self.eval_scale_permille = template.anchor_eval_scale_permille
        self.anchors_enabled = bool(template.flags & 1)
        self.kpk_override_enabled = bool(template.flags & 2)
        generator = torch.Generator().manual_seed(seed)
        rows = template.input_count + 1
        mask = torch.zeros(rows, template.total_hidden)
        for index, block in enumerate(template.concepts):
            hidden = block["hidden"]
            if hidden == 0:
                continue
            start = block["row_offset"]
            stop = start + block["row_count"]
            offset = template.hidden_offsets[index]
            mask[start:stop, offset : offset + hidden] = 1.0
        self.register_buffer("mask", mask)
        self.embed_raw = nn.Parameter(torch.zeros(rows, template.total_hidden))
        self.feature_bias = nn.Parameter(torch.zeros(template.total_hidden))
        self.out_w = nn.ParameterList()
        self.out_b = nn.ParameterList()
        for block in template.concepts:
            hidden = block["hidden"]
            self.out_w.append(
                nn.Parameter(
                    torch.zeros(template.output_buckets, 2, hidden)
                    if hidden > 0
                    else torch.zeros(0)
                )
            )
            self.out_b.append(
                nn.Parameter(
                    torch.zeros(template.output_buckets),
                    requires_grad=train_output_bias,
                )
            )
        if template.has_weights():
            self.load_template_weights()
            print("initialized from template weights")
        else:
            with torch.no_grad():
                noise = torch.randn(rows, template.total_hidden, generator=generator)
                self.embed_raw.copy_(noise * init_scale * mask)
            print(
                f"random feature init scale={init_scale}, zero output weights "
                "(zero residual at start)"
            )
        self.symmetrize()

    def load_template_weights(self) -> None:
        template = self.template
        with torch.no_grad():
            for index, block in enumerate(template.concepts):
                hidden = block["hidden"]
                if hidden == 0:
                    continue
                offset = template.hidden_offsets[index]
                start = block["row_offset"]
                count = block["row_count"]
                self.embed_raw[
                    start : start + count, offset : offset + hidden
                ].copy_(
                    torch.from_numpy(
                        block["feature_weights"].astype(np.float32) / QA
                    )
                )
                self.feature_bias[offset : offset + hidden].copy_(
                    torch.from_numpy(block["feature_bias"].astype(np.float32) / QA)
                )
                self.out_w[index].copy_(
                    torch.from_numpy(
                        block["output_weights"]
                        .astype(np.float32)
                        .reshape(template.output_buckets, 2, hidden)
                        / QB
                    )
                )
                # v1 fixes concept output biases at zero. A shared bias gradient
                # makes every per-concept bias train identically and breaks
                # attribution; anchors already carry constant offsets.
                self.out_b[index].zero_()

    def forward(
        self,
        idx_stm: torch.Tensor,
        idx_ntm: torch.Tensor,
        anchors: torch.Tensor,
        sign: torch.Tensor,
        bucket: torch.Tensor,
        kpk: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        template = self.template
        weights = self.embed_raw * self.mask
        batch = idx_stm.shape[0]
        x_stm = torch.zeros(
            (batch, template.input_count + 1), device=weights.device, dtype=weights.dtype
        )
        x_ntm = torch.zeros_like(x_stm)
        x_stm.scatter_(1, idx_stm, 1.0)
        x_ntm.scatter_(1, idx_ntm, 1.0)
        acc_stm = x_stm @ weights + self.feature_bias
        acc_ntm = x_ntm @ weights + self.feature_bias
        anchor_total = torch.zeros(batch, device=weights.device)
        residual_terms: dict[str, torch.Tensor] = {}
        residual_total = torch.zeros(batch, device=weights.device)
        for index, block in enumerate(template.concepts):
            slot = template.anchor_slot(block)
            if slot is not None and self.anchors_enabled:
                anchor_total = anchor_total + anchors[:, slot]
            hidden = block["hidden"]
            if hidden == 0:
                continue
            offset = template.hidden_offsets[index]
            act_stm = torch.clamp(acc_stm[:, offset : offset + hidden], 0.0, 1.0).square()
            act_ntm = torch.clamp(acc_ntm[:, offset : offset + hidden], 0.0, 1.0).square()
            weight = self.out_w[index][bucket]  # batch x 2 x hidden
            dot = (act_stm * weight[:, 0]).sum(dim=1) + (
                act_ntm * weight[:, 1]
            ).sum(dim=1)
            residual = self.eval_scale * (dot + self.out_b[index][bucket])
            bounds = torch.as_tensor(
                block["bounds"], device=weights.device, dtype=weights.dtype
            )[bucket]
            residual = torch.clamp(residual, -bounds, bounds)
            active = torch.as_tensor(
                [(block["active_buckets"] >> int(value)) & 1 for value in bucket.cpu()],
                device=weights.device,
                dtype=weights.dtype,
            )
            residual = residual * active
            if self.kpk_override_enabled:
                residual = residual * (~kpk).to(weights.dtype)
            residual_terms[block["name"]] = residual
            residual_total = residual_total + residual
        pre_scale = anchor_total + sign * residual_total
        if self.anchors_enabled and self.eval_scale_permille != 0 and self.eval_scale_permille != 1000:
            scaled = pre_scale * (self.eval_scale_permille / 1000.0)
            white_eval = torch.where(kpk, pre_scale, scaled) if self.kpk_override_enabled else scaled
        else:
            white_eval = pre_scale
        return white_eval, residual_terms

    def weights_cpu(self) -> dict:
        with torch.no_grad():
            weights = (self.embed_raw * self.mask).detach().cpu().numpy()
            return {
                "feature_weights": weights[: self.template.input_count],
                "feature_bias": self.feature_bias.detach().cpu().numpy(),
                "output_weights": [
                    parameter.detach().cpu().numpy()
                    for parameter in self.out_w
                ],
                "output_bias": [
                    parameter.detach().cpu().numpy()
                    for parameter in self.out_b
                ],
            }

    def apply_mask(self) -> None:
        with torch.no_grad():
            self.embed_raw.mul_(self.mask)

    def symmetrize(self) -> None:
        # Average horizontal mirror pairs within each 64-square piece block so
        # the learned residual is file-symmetric at integer precision.
        with torch.no_grad():
            if self.total_hidden == 0:
                return
            board = self.embed_raw[:768].view(12, 8, 8, self.total_hidden)
            board.copy_((board + board.flip(2)) * 0.5)
            self.embed_raw.mul_(self.mask)
            for index, block in enumerate(self.template.concepts):
                if block["hidden"] == 0:
                    continue
                self.out_w[index].mul_(1.0)
                self.out_b[index].mul_(1.0)


def trunc_div(values: torch.Tensor, divisor: int) -> torch.Tensor:
    positive = values >= 0
    return torch.where(positive, values // divisor, -((-values) // divisor))


def export_paired_symmetric(
    template: Template,
    model: "ScentModel",
    paired_template_path: Path,
    out_path: Path,
) -> None:
    """Fold mirror pairs into a doubled hidden concept for exact symmetry."""
    target = Template(paired_template_path)
    if (
        target.format_version != template.format_version
        or target.flags != template.flags
        or target.eval_scale_q8 != template.eval_scale_q8
        or target.output_buckets != template.output_buckets
        or target.input_count != template.input_count
        or target.anchor_schema_version != template.anchor_schema_version
        or target.anchor_eval_scale_permille != template.anchor_eval_scale_permille
    ):
        raise SystemExit(f"{paired_template_path}: paired template metadata differs")
    source_active = [
        (index, block)
        for index, block in enumerate(template.concepts)
        if block["hidden"] > 0
    ]
    target_active = [
        (index, block)
        for index, block in enumerate(target.concepts)
        if block["hidden"] > 0
    ]
    if len(source_active) != 1 or len(target_active) != 1:
        raise SystemExit("paired export expects one active concept per layout")
    source_index, source_block = source_active[0]
    target_index, target_block = target_active[0]
    if (
        source_block["name"] != target_block["name"]
        or source_block["row_offset"] != target_block["row_offset"]
        or source_block["row_count"] != target_block["row_count"]
        or target_block["hidden"] != 2 * source_block["hidden"]
        or source_block["row_offset"] != 0
    ):
        raise SystemExit("paired export expects a doubled global concept")
    hidden = source_block["hidden"]
    target_hidden = target_block["hidden"]
    rows = source_block["row_count"]
    mirror = np.arange(rows, dtype=np.int64)
    for row in range(min(768, rows)):
        mirror[row] = (row // 64) * 64 + ((row % 64) ^ 7)
    weights = model.weights_cpu()
    source_offset = template.hidden_offsets[source_index]
    feature_weights = np.clip(
        np.rint(
            weights["feature_weights"][
                source_block["row_offset"] : source_block["row_offset"] + rows,
                source_offset : source_offset + hidden,
            ]
            * QA
        ),
        -32768,
        32767,
    ).astype("<i2")
    paired_features = np.zeros((rows, target_hidden), dtype="<i2")
    paired_features[:, :hidden] = feature_weights
    paired_features[:, hidden:] = feature_weights[mirror, :]
    feature_bias = np.clip(
        np.rint(weights["feature_bias"][source_offset : source_offset + hidden] * QA),
        -32768,
        32767,
    ).astype("<i2")
    paired_bias = np.concatenate([feature_bias, feature_bias])
    output_weights = weights["output_weights"][source_index]
    half = np.clip(
        np.rint(output_weights * 0.5 * QB), -32768, 32767
    ).astype("<i2")
    paired_outputs = np.zeros(
        (target.output_buckets, 2, target_hidden), dtype="<i2"
    )
    paired_outputs[:, :, :hidden] = half
    paired_outputs[:, :, hidden:] = half
    output_bias = np.clip(
        np.rint(weights["output_bias"][source_index] * QA * QB),
        -2147483648,
        2147483647,
    ).astype("<i4")
    data = bytearray(target.raw)
    block = target_block
    data[
        block["feature_bias_offset"] : block["feature_bias_offset"] + 2 * target_hidden
    ] = paired_bias.tobytes()
    data[
        block["feature_weights_offset"] : block["feature_weights_offset"]
        + 2 * rows * target_hidden
    ] = paired_features.tobytes()
    data[
        block["output_bias_offset"] : block["output_bias_offset"]
        + 4 * target.output_buckets
    ] = output_bias.tobytes()
    data[
        block["output_weights_offset"] : block["output_weights_offset"]
        + 2 * target.output_buckets * 2 * target_hidden
    ] = paired_outputs.reshape(target.output_buckets, 2 * target_hidden).tobytes()
    struct.pack_into("<I", data, len(data) - 4, fnv1a(data[:-4]))
    out_path.write_bytes(data)
    Template(out_path)


def quantized_drift(
    template: Template,
    model: ScentModel,
    dataset: Dataset,
    validation_indices: np.ndarray,
    limit: int,
) -> dict:
    """Compare float and integer residual per concept on validation positions."""
    indices = validation_indices[:limit]
    if len(indices) == 0:
        return {}
    weights = model.weights_cpu()
    feature_weights_q = np.zeros(
        (template.input_count + 1, template.total_hidden), dtype=np.int64
    )
    feature_bias_q = np.zeros(template.total_hidden, dtype=np.int64)
    output_weights_q = []
    output_bias_q = []
    for index, block in enumerate(template.concepts):
        hidden = block["hidden"]
        if hidden == 0:
            output_weights_q.append(None)
            output_bias_q.append(None)
            continue
        offset = template.hidden_offsets[index]
        start = block["row_offset"]
        count = block["row_count"]
        feature_weights_q[start : start + count, offset : offset + hidden] = np.clip(
            np.rint(
                weights["feature_weights"][
                    start : start + count, offset : offset + hidden
                ]
                * QA
            ),
            -32768,
            32767,
        ).astype(np.int64)
        feature_bias_q[offset : offset + hidden] = np.clip(
            np.rint(weights["feature_bias"][offset : offset + hidden] * QA),
            -32768,
            32767,
        ).astype(np.int64)
        output_weights_q.append(
            np.clip(
                np.rint(
                    weights["output_weights"][index].reshape(
                        template.output_buckets, 2, hidden
                    )
                    * QB
                ),
                -32768,
                32767,
            ).astype(np.int64)
        )
        output_bias_q.append(
            np.clip(
                np.rint(weights["output_bias"][index] * QA * QB),
                -2147483648,
                2147483647,
            ).astype(np.int64)
        )
    device = next(model.parameters()).device
    idx_stm = torch.from_numpy(dataset.stm[indices].astype(np.int64))
    idx_ntm = torch.from_numpy(dataset.ntm[indices].astype(np.int64))
    anchors = torch.from_numpy(dataset.anchor_tensor[indices])
    sign = torch.from_numpy(dataset.sign_tensor[indices])
    bucket = torch.from_numpy(dataset.bucket_tensor[indices])
    kpk = torch.from_numpy(dataset.kpk_tensor[indices])
    with torch.no_grad():
        _, float_terms = model(
            idx_stm.to(device=device),
            idx_ntm.to(device=device),
            anchors.to(device=device),
            sign.to(device=device),
            bucket.to(device=device),
            kpk.to(device=device),
        )
    batch = len(indices)
    x_stm = torch.zeros((batch, template.input_count + 1), dtype=torch.int64)
    x_ntm = torch.zeros_like(x_stm)
    x_stm.scatter_(1, idx_stm, 1)
    x_ntm.scatter_(1, idx_ntm, 1)
    fw = torch.from_numpy(feature_weights_q)
    fb = torch.from_numpy(feature_bias_q)
    acc_stm = x_stm @ fw + fb
    acc_ntm = x_ntm @ fw + fb
    report = {}
    for index, block in enumerate(template.concepts):
        hidden = block["hidden"]
        if hidden == 0:
            continue
        offset = template.hidden_offsets[index]
        act_stm = torch.clamp(acc_stm[:, offset : offset + hidden], 0, 255).square()
        act_ntm = torch.clamp(acc_ntm[:, offset : offset + hidden], 0, 255).square()
        ow = torch.from_numpy(output_weights_q[index])
        chosen = ow[bucket]
        total = (act_stm * chosen[:, 0]).sum(dim=1) + (act_ntm * chosen[:, 1]).sum(dim=1)
        total = trunc_div(total, 255)
        total = total + torch.from_numpy(output_bias_q[index])[bucket]
        total = total * template.eval_scale_q8
        total = trunc_div(total, OUTPUT_DENOMINATOR)
        bounds = torch.tensor(block["bounds"], dtype=torch.int64)[bucket]
        quant = torch.clamp(total, -bounds, bounds).to(torch.float32)
        active = torch.tensor(
            [(block["active_buckets"] >> int(value)) & 1 for value in bucket],
            dtype=torch.float32,
        )
        quant = quant * active
        if model.kpk_override_enabled:
            quant = quant * (~kpk).to(torch.float32)
        float_value = float_terms[block["name"]].detach().cpu()
        drift = quant - float_value
        bound_values = torch.tensor(block["bounds"], dtype=torch.float32)[bucket]
        saturated = float_value.abs() >= bound_values - 1e-3
        per_bucket = {}
        for value in sorted({int(item) for item in bucket.tolist()}):
            mask = bucket == value
            if not bool(mask.any()):
                continue
            bucket_drift = drift[mask]
            per_bucket[str(value)] = {
                "count": int(mask.sum().item()),
                "mean_signed_cp": round(float(bucket_drift.mean().item()), 4),
                "max_abs_cp": round(float(bucket_drift.abs().max().item()), 4),
                "saturated_fraction": round(float(saturated[mask].float().mean().item()), 4),
            }
        report[block["name"]] = {
            "mean_signed_cp": round(float(drift.mean().item()), 4),
            "max_abs_cp": round(float(drift.abs().max().item()), 4),
            "saturated_fraction": round(float(saturated.float().mean().item()), 4),
            "buckets": per_bucket,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--final-lr", type=float, default=None,
                        help="final learning rate for cosine decay (default lr/100)")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"),
                        default="constant")
    parser.add_argument("--no-symmetrize", action="store_false",
                        dest="symmetrize",
                        help="skip horizontal mirror averaging after each step")
    parser.add_argument("--train-output-bias", action="store_true",
                        help="allow per-bucket output biases to train")
    parser.add_argument("--mirror-augment", action="store_true",
                        help="randomly mirror half the rows in each training batch")
    parser.add_argument("--piece-square-only", action="store_true",
                        help="drop count and tempo rows from training inputs")
    parser.add_argument("--paired-template", type=Path, default=None,
                        help="template with doubled global hidden for symmetric export")
    parser.add_argument("--paired-out", type=Path, default=None,
                        help="output path for the folded symmetric network")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--init-scale", type=float, default=0.1)
    parser.add_argument("--score-clip", type=float, default=2000.0)
    parser.add_argument("--mate-threshold", type=float, default=29000.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--drift-samples", type=int, default=512)
    parser.add_argument("--drift-gate", action="store_true",
                        help="refuse to export when per-concept drift exceeds thresholds")
    parser.add_argument("--drift-gate-mean-cp", type=float, default=2.0)
    parser.add_argument("--drift-gate-max-cp", type=float, default=20.0)
    parser.add_argument("--drift-gate-saturated", type=float, default=0.1)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--tactics", type=Path, default=None,
                        help="optional tactical pair file for hinge loss")
    parser.add_argument("--tactics-weight", type=float, default=0.0,
                        help="weight of tactical hinge loss")
    parser.add_argument("--checkpoint-metric", choices=("auto", "mae", "hinge"),
                        default="auto",
                        help="validation metric used to keep the best checkpoint")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    template = Template(args.template)
    print(
        f"template {args.template}: {template.concept_count} concepts, "
        f"{template.total_hidden} hidden, scale {template.eval_scale:g}, "
        f"buckets {template.output_buckets}"
    )
    dataset = Dataset(
        args.data,
        template,
        args.mate_threshold,
        args.limit,
        piece_square_only=args.piece_square_only,
    )
    dataset.build(template)
    count = len(dataset.fens)
    if count == 0:
        raise SystemExit("no training positions")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(count)
    val_count = max(1, int(round(count * args.val_fraction)))
    val_indices = order[:val_count]
    train_indices = order[val_count:]
    print(
        f"split: {len(train_indices)} train, {len(val_indices)} validation, "
        f"device={args.device}"
    )
    device = torch.device(args.device)
    model = ScentModel(template, args.seed, args.init_scale, args.train_output_bias).to(device)
    if args.piece_square_only:
        with torch.no_grad():
            model.embed_raw[768:].zero_()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    stm_t = torch.from_numpy(dataset.stm)
    ntm_t = torch.from_numpy(dataset.ntm)
    anchors_t = torch.from_numpy(dataset.anchor_tensor)
    scores_t = torch.from_numpy(dataset.score_tensor)
    sign_t = torch.from_numpy(dataset.sign_tensor)
    bucket_t = torch.from_numpy(dataset.bucket_tensor)
    kpk_t = torch.from_numpy(dataset.kpk_tensor)

    tactical = None
    tactical_tensors = None
    if args.tactics is not None and args.tactics_weight > 0.0:
        tactical = TacticalDataset(args.tactics, template, args.mate_threshold)
        print(f"loaded {tactical.count} tactical pairs from {args.tactics}")
        tactical_tensors = {
            "best_stm": torch.from_numpy(tactical.best_stm),
            "best_ntm": torch.from_numpy(tactical.best_ntm),
            "best_anchors": torch.from_numpy(tactical.best_anchors),
            "best_signs": torch.from_numpy(tactical.best_signs),
            "best_buckets": torch.from_numpy(tactical.best_buckets),
            "best_kpk": torch.from_numpy(tactical.best_kpk),
            "other_stm": torch.from_numpy(tactical.other_stm),
            "other_ntm": torch.from_numpy(tactical.other_ntm),
            "other_anchors": torch.from_numpy(tactical.other_anchors),
            "other_signs": torch.from_numpy(tactical.other_signs),
            "other_buckets": torch.from_numpy(tactical.other_buckets),
            "other_kpk": torch.from_numpy(tactical.other_kpk),
            "margins": torch.from_numpy(tactical.margins),
            "root_signs": torch.from_numpy(tactical.root_signs),
        }

    mirror_rows = np.arange(template.input_count + 1, dtype=np.int64)
    for row in range(min(768, template.input_count)):
        mirror_rows[row] = (row // 64) * 64 + ((row % 64) ^ 7)
    mirror_table = torch.from_numpy(mirror_rows)

    def batch_tensors(indices: np.ndarray, augment: bool = False):
        idx = torch.from_numpy(indices.astype(np.int64))
        idx_stm = stm_t[idx].to(device=device, dtype=torch.long)
        idx_ntm = ntm_t[idx].to(device=device, dtype=torch.long)
        if augment and args.mirror_augment:
            table = mirror_table.to(device)
            mask = torch.rand(idx_stm.shape[0], device=device) < 0.5
            if bool(mask.any()):
                idx_stm = torch.where(mask[:, None], table[idx_stm], idx_stm)
                idx_ntm = torch.where(mask[:, None], table[idx_ntm], idx_ntm)
        return (
            idx_stm,
            idx_ntm,
            anchors_t[idx].to(device=device, dtype=torch.float32),
            sign_t[idx].to(device=device, dtype=torch.float32),
            bucket_t[idx].to(device=device, dtype=torch.long),
            kpk_t[idx].to(device=device, dtype=torch.bool),
            torch.clamp(scores_t[idx], -args.score_clip, args.score_clip).to(
                device=device, dtype=torch.float32
            ),
            scores_t[idx].to(device=device, dtype=torch.float32),
        )

    def tactical_batch(indices: np.ndarray):
        idx = torch.from_numpy(indices.astype(np.int64))
        data = tactical_tensors
        return (
            data["best_stm"][idx].to(device=device, dtype=torch.long),
            data["best_ntm"][idx].to(device=device, dtype=torch.long),
            data["best_anchors"][idx].to(device=device, dtype=torch.float32),
            data["best_signs"][idx].to(device=device, dtype=torch.float32),
            data["best_buckets"][idx].to(device=device, dtype=torch.long),
            data["best_kpk"][idx].to(device=device, dtype=torch.bool),
            data["other_stm"][idx].to(device=device, dtype=torch.long),
            data["other_ntm"][idx].to(device=device, dtype=torch.long),
            data["other_anchors"][idx].to(device=device, dtype=torch.float32),
            data["other_signs"][idx].to(device=device, dtype=torch.float32),
            data["other_buckets"][idx].to(device=device, dtype=torch.long),
            data["other_kpk"][idx].to(device=device, dtype=torch.bool),
            data["margins"][idx].to(device=device, dtype=torch.float32),
            data["root_signs"][idx].to(device=device, dtype=torch.float32),
        )

    def evaluate(indices: np.ndarray) -> tuple[float, float]:
        model.eval()
        losses = []
        maes = []
        with torch.no_grad():
            for start in range(0, len(indices), args.batch_size):
                batch_indices = indices[start : start + args.batch_size]
                (
                    idx_stm,
                    idx_ntm,
                    anchors,
                    sign,
                    bucket,
                    kpk,
                    clipped_scores,
                    raw_scores,
                ) = batch_tensors(batch_indices)
                prediction, _ = model(idx_stm, idx_ntm, anchors, sign, bucket, kpk)
                target = torch.sigmoid(clipped_scores / template.eval_scale)
                predicted = torch.sigmoid(prediction / template.eval_scale)
                losses.append(torch.abs(predicted - target).sum().item())
                maes.append(torch.abs(prediction - raw_scores).sum().item())
        total = len(indices)
        return sum(losses) / total, sum(maes) / total

    def evaluate_tactical() -> tuple[float, float]:
        if tactical_tensors is None or tactical.count == 0:
            return 0.0, 0.0
        model.eval()
        total_hinge = 0.0
        total_margin = 0.0
        total = 0
        limit = min(tactical.count, 512)
        with torch.no_grad():
            for start in range(0, limit, args.batch_size):
                batch_indices = np.arange(start, min(start + args.batch_size, limit))
                (
                    best_stm,
                    best_ntm,
                    best_anchors,
                    best_signs,
                    best_buckets,
                    best_kpk,
                    other_stm,
                    other_ntm,
                    other_anchors,
                    other_signs,
                    other_buckets,
                    other_kpk,
                    margins,
                    root_signs,
                ) = tactical_batch(batch_indices)
                pred_best, _ = model(
                    best_stm, best_ntm, best_anchors, best_signs,
                    best_buckets, best_kpk,
                )
                pred_other, _ = model(
                    other_stm, other_ntm, other_anchors, other_signs,
                    other_buckets, other_kpk,
                )
                desired = root_signs * (pred_best - pred_other)
                total_hinge += torch.clamp(margins - desired, min=0.0).sum().item()
                total_margin += desired.sum().item()
                total += len(batch_indices)
        if total == 0:
            return 0.0, 0.0
        return total_hinge / total, total_margin / total

    initial_loss, initial_mae = evaluate(val_indices)
    checkpoint_metric = args.checkpoint_metric
    if checkpoint_metric == "auto":
        checkpoint_metric = (
            "hinge" if tactical_tensors is not None and tactical.count > 0 else "mae"
        )
    if checkpoint_metric == "hinge" and (tactical_tensors is None or tactical.count == 0):
        print("checkpoint metric hinge requested without tactics; using mae")
        checkpoint_metric = "mae"
    initial_hinge, initial_margin = (
        evaluate_tactical() if checkpoint_metric == "hinge" else (0.0, 0.0)
    )
    print(
        f"initial validation loss={initial_loss:.6f} cp_mae={initial_mae:.2f}"
        + (
            f" hinge={initial_hinge:.2f} margin={initial_margin:.2f}"
            if checkpoint_metric == "hinge"
            else ""
        )
    )
    best_mae = initial_mae
    best_hinge = initial_hinge
    best_key = best_hinge if checkpoint_metric == "hinge" else best_mae
    best_state = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    metrics = {
        "template": str(args.template),
        "data": str(args.data),
        "positions": count,
        "train_positions": len(train_indices),
        "validation_positions": len(val_indices),
        "initial_validation_loss": initial_loss,
        "initial_validation_cp_mae": initial_mae,
        "initial_validation_hinge": initial_hinge,
        "checkpoint_metric": checkpoint_metric,
        "epochs": [],
        "quantization_drift": {},
    }
    started = time.time()
    steps_per_epoch = max(
        1, (len(train_indices) + args.batch_size - 1) // args.batch_size
    )
    total_steps = max(1, args.epochs * steps_per_epoch)
    step = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_indices = rng.permutation(train_indices)
        total_loss = 0.0
        total_hinge = 0.0
        batches = 0
        for start in range(0, len(epoch_indices), args.batch_size):
            batch_indices = epoch_indices[start : start + args.batch_size]
            if len(batch_indices) < 2:
                continue
            if args.lr_schedule == "cosine":
                final_lr = args.final_lr if args.final_lr is not None else args.lr * 0.01
                fraction = min(1.0, step / max(1, total_steps - 1))
                learning_rate = final_lr + 0.5 * (args.lr - final_lr) * (
                    1.0 + math.cos(math.pi * fraction)
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
            step += 1
            (
                idx_stm,
                idx_ntm,
                anchors,
                sign,
                bucket,
                kpk,
                clipped_scores,
                _,
            ) = batch_tensors(batch_indices, augment=True)
            prediction, _ = model(idx_stm, idx_ntm, anchors, sign, bucket, kpk)
            target = torch.sigmoid(clipped_scores / template.eval_scale)
            predicted = torch.sigmoid(prediction / template.eval_scale)
            loss = torch.abs(predicted - target).mean()
            hinge_value = 0.0
            if tactical_tensors is not None and tactical.count > 0:
                tactic_indices = rng.integers(
                    0, tactical.count, size=min(args.batch_size, tactical.count)
                )
                (
                    best_stm,
                    best_ntm,
                    best_anchors,
                    best_signs,
                    best_buckets,
                    best_kpk,
                    other_stm,
                    other_ntm,
                    other_anchors,
                    other_signs,
                    other_buckets,
                    other_kpk,
                    margins,
                    root_signs,
                ) = tactical_batch(tactic_indices)
                pred_best, _ = model(
                    best_stm, best_ntm, best_anchors, best_signs,
                    best_buckets, best_kpk,
                )
                pred_other, _ = model(
                    other_stm, other_ntm, other_anchors, other_signs,
                    other_buckets, other_kpk,
                )
                desired = root_signs * (pred_best - pred_other)
                hinge = torch.clamp(margins - desired, min=0.0).mean()
                loss = loss + args.tactics_weight * hinge
                hinge_value = hinge.item()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.apply_mask()
            if args.symmetrize:
                model.symmetrize()
            total_loss += loss.item()
            total_hinge += hinge_value
            batches += 1
        val_loss, val_mae = evaluate(val_indices)
        val_hinge, val_margin = (
            evaluate_tactical() if checkpoint_metric == "hinge" else (0.0, 0.0)
        )
        elapsed = time.time() - started
        print(
            f"epoch {epoch + 1}/{args.epochs}: train_loss={total_loss / max(batches, 1):.6f} "
            f"val_loss={val_loss:.6f} val_cp_mae={val_mae:.2f} elapsed={elapsed:.1f}s"
            + (
                f" hinge={total_hinge / max(batches, 1):.2f}"
                if tactical_tensors is not None
                else ""
            )
            + (
                f" val_hinge={val_hinge:.2f} val_margin={val_margin:.2f}"
                if checkpoint_metric == "hinge"
                else ""
            )
        )
        metrics["epochs"].append(
            {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(batches, 1),
                "train_hinge": total_hinge / max(batches, 1),
                "validation_loss": val_loss,
                "validation_cp_mae": val_mae,
                "validation_hinge": val_hinge,
                "validation_margin": val_margin,
                "elapsed_s": elapsed,
            }
        )
        key = val_hinge if checkpoint_metric == "hinge" else val_mae
        if key < best_key:
            best_key = key
            best_mae = val_mae
            best_hinge = val_hinge
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
            }
    for name, parameter in model.named_parameters():
        parameter.data.copy_(best_state[name].to(device))
    model.eval()
    drift = quantized_drift(template, model, dataset, val_indices, args.drift_samples)
    drift_gate = {
        "enabled": bool(args.drift_gate),
        "thresholds": {
            "mean_cp": args.drift_gate_mean_cp,
            "max_cp": args.drift_gate_max_cp,
            "saturated_fraction": args.drift_gate_saturated,
        },
        "passed": None,
        "violations": [],
    }
    if drift:
        print("quantization drift on validation sample:")
        for name, values in drift.items():
            print(
                f"  {name}: mean={values['mean_signed_cp']:+.3f} cp "
                f"max={values['max_abs_cp']:.3f} cp "
                f"saturated={values['saturated_fraction']:.3f}"
            )
        metrics["quantization_drift"] = drift
    if args.drift_gate:
        if not drift:
            violations = [{
                "concept": "all",
                "metric": "validation_sample",
                "value": 0,
                "threshold": args.drift_samples,
            }]
        else:
            violations = drift_gate_violations(
                drift,
                args.drift_gate_mean_cp,
                args.drift_gate_max_cp,
                args.drift_gate_saturated,
            )
        drift_gate["passed"] = not violations
        drift_gate["violations"] = violations
        if violations:
            print("quantization drift gate failed; export rejected:")
            for violation in violations:
                print(
                    f"  {violation['concept']} {violation['metric']}="
                    f"{violation['value']:.4f} exceeds {violation['threshold']:.4f}"
                )
            metrics["drift_gate"] = drift_gate
            metrics["best_validation_cp_mae"] = best_mae
            metrics["best_validation_hinge"] = best_hinge
            metrics["best_checkpoint_metric"] = best_key
            if args.metrics is not None:
                args.metrics.write_text(json.dumps(metrics, indent=2))
            return 1
        print("quantization drift gate passed")
    metrics["drift_gate"] = drift_gate
    template.export(model, args.out)
    template.verify_export(model, args.out)
    metrics["output"] = str(args.out)
    if args.paired_template is not None or args.paired_out is not None:
        if args.paired_template is None or args.paired_out is None:
            raise SystemExit("--paired-template and --paired-out must be used together")
        export_paired_symmetric(template, model, args.paired_template, args.paired_out)
        metrics["paired_output"] = str(args.paired_out)
        print(f"wrote folded symmetric network {args.paired_out}")
    metrics["best_validation_cp_mae"] = best_mae
    metrics["best_validation_hinge"] = best_hinge
    metrics["best_checkpoint_metric"] = best_key
    print(
        f"wrote {args.out} (readback verified) "
        f"best_cp_mae={best_mae:.2f} best_hinge={best_hinge:.2f}"
    )
    if args.metrics is not None:
        args.metrics.write_text(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
