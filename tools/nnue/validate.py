#!/usr/bin/env python3
"""Compute validation loss for a TROXNNUE v4/v5 or SCENT network on text data.

For TROXNNUE the network runs the same integer inference as libtrioxide, so
the reported score matches the engine.  For SCENT files validate.py uses the
scent CLI for handcrafted anchors and reports concept residual statistics,
ablation deltas, and phase and endgame slices.  Scores still match the C++
integer inference.  The default loss is the trainer's sigmoid mean squared
error with the network's own eval scale, which makes runs trained on the
same data comparable.

Input lines are ``FEN | score | result`` where score is white-relative
centipawns and result is an optional game result.  With ``--wdl`` the target
blends sigmoid(score / scale) with the game result, matching Bullet's target.

Mate labels are excluded from the centipawn error and correlation metrics.
Raw datagen and AXCP text stores mate scores near +/-30000, so the default
``--mate-threshold 29000`` matches that text.  BulletFormat records clip scores
at +/-10000 (``BULLET_SCORE_CLIP`` in AXCP and Bullet's parser), so pass
``--bullet-labels`` (equivalent to ``--mate-threshold 10000``) when the text
came from BulletFormat records.  The report always prints ``clipped_10000`` so
clamped labels are visible even when the wrong threshold was chosen.
"""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SCENT_DIR = str(_ROOT / "scent")
if _SCENT_DIR not in sys.path:
    sys.path.insert(0, _SCENT_DIR)
from scent_schema import (  # noqa: E402
    EXTRACTOR_ACTIVITY_MOTIFS,
    MAX_ACTIVE_ROWS,
    OUTPUT_DENOMINATOR,
    PIECE_TYPE as SCENT_PIECE_TYPE,
    active_rows as schema_active_rows,
)

from labels import (
    BULLET_SCORE_CLIP,
    clipped_label_count,
    resolve_mate_threshold,
)

MAGIC = b"TROXNNUE"
INPUTS = 768
QB = 64
ACT_LIMIT = 255


def _fnv1a(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value

PIECE_INDEX = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}


class Network:
    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) < 8 or raw[:8] != MAGIC:
            raise SystemExit(f"{path}: not a TROXNNUE file")
        version = struct.unpack_from("<I", raw, 8)[0]
        if version not in (4, 5):
            raise SystemExit(
                f"{path}: only v4 and v5 networks are evaluated (got v{version})"
            )
        inputs, hidden, buckets, scale_q8 = struct.unpack_from(
            "<IIII", raw, 12
        )
        offset = 28
        layout: np.ndarray | None = None
        if version == 5:
            king_buckets = struct.unpack_from("<I", raw, 28)[0]
            layout = np.frombuffer(raw, dtype=np.uint8, count=32, offset=32)
            offset = 64
        else:
            king_buckets = 1
        if inputs != INPUTS:
            raise SystemExit(f"{path}: unexpected input count {inputs}")
        self.version = version
        self.hidden = hidden
        self.buckets = buckets
        self.eval_scale = scale_q8 / 256.0
        self.king_buckets = king_buckets
        self.layout = layout
        count = INPUTS * king_buckets * hidden
        self.features = np.frombuffer(
            raw, dtype=np.int16, count=count, offset=offset
        ).astype(np.int32).reshape(king_buckets * INPUTS, hidden)
        offset += count * 2
        self.feature_bias = np.frombuffer(
            raw, dtype=np.int16, count=hidden, offset=offset
        ).astype(np.int32)
        offset += hidden * 2
        self.output_weights = np.frombuffer(
            raw, dtype=np.int16, count=buckets * 2 * hidden, offset=offset
        ).astype(np.int32).reshape(buckets, 2 * hidden)
        offset += buckets * 2 * hidden * 2
        self.output_bias = np.frombuffer(
            raw, dtype=np.int32, count=buckets, offset=offset
        ).astype(np.int64)

    def _king_context(self, perspective_white: bool, king: int) -> tuple[int, int]:
        if self.version != 5:
            return 0, 0
        assert self.layout is not None
        relative = king if perspective_white else king ^ 56
        file = relative & 7
        rank = relative >> 3
        flip = 7 if file > 3 else 0
        bucket = int(self.layout[rank * 4 + min(file, 7 - file)])
        return bucket, flip

    def evaluate(self, fens: list[str]) -> np.ndarray:
        count = len(fens)
        hidden = self.hidden
        acc_white = np.tile(self.feature_bias, (count, 1))
        acc_black = np.tile(self.feature_bias, (count, 1))
        pieces_count = np.zeros(count, dtype=np.int64)
        white_to_move = np.zeros(count, dtype=bool)
        for row, fen in enumerate(fens):
            fields = fen.split()
            board = fields[0]
            white_to_move[row] = len(fields) < 2 or fields[1] == "w"
            pieces: list[tuple[int, int]] = []
            white_king = 0
            black_king = 0
            rank = 7
            file = 0
            for char in board:
                if char == "/":
                    rank -= 1
                    file = 0
                elif char.isdigit():
                    file += int(char)
                else:
                    square = rank * 8 + file
                    piece = PIECE_INDEX[char]
                    pieces.append((square, piece))
                    if char == "K":
                        white_king = square
                    elif char == "k":
                        black_king = square
                    file += 1
            pieces_count[row] = len(pieces)
            white_bucket, white_flip = self._king_context(True, white_king)
            black_bucket, black_flip = self._king_context(False, black_king)
            white_base = white_bucket * INPUTS
            black_base = black_bucket * INPUTS
            for square, piece in pieces:
                white_square = square ^ white_flip
                relative_black = square ^ 56
                black_square = relative_black ^ black_flip
                flipped = piece + 6 if piece < 6 else piece - 6
                acc_white[row] += self.features[white_base + piece * 64 + white_square]
                acc_black[row] += self.features[black_base + flipped * 64 + black_square]
        stm = np.where(white_to_move[:, None], acc_white, acc_black)
        ntm = np.where(white_to_move[:, None], acc_black, acc_white)
        stm = np.clip(stm, 0, ACT_LIMIT).astype(np.int64)
        ntm = np.clip(ntm, 0, ACT_LIMIT).astype(np.int64)
        stm = stm * stm
        ntm = ntm * ntm
        divisor = (32 + self.buckets - 1) // self.buckets
        bucket = np.clip((pieces_count - 2) // divisor, 0, self.buckets - 1)
        weights = self.output_weights[bucket]
        total = (stm * weights[:, :hidden]).sum(axis=1)
        total += (ntm * weights[:, hidden:]).sum(axis=1)
        total = _trunc_div(total, ACT_LIMIT)
        total += self.output_bias[bucket]
        total *= int(round(self.eval_scale * 256.0))
        total = _trunc_div(total, ACT_LIMIT * QB * 256)
        return total


def _trunc_div(values: np.ndarray, divisor: int) -> np.ndarray:
    return np.where(values >= 0, values // divisor, -((-values) // divisor))


SCENT_MAGIC = b"SCENTNN\0"


def scent_parse_fen(fen: str) -> tuple[list[tuple[int, str]], bool]:
    fields = fen.split()
    pieces: list[tuple[int, str]] = []
    rank = 7
    file = 0
    for char in fields[0]:
        if char == "/":
            rank -= 1
            file = 0
        elif char.isdigit():
            file += int(char)
        else:
            pieces.append((rank * 8 + file, char))
            file += 1
    white_to_move = len(fields) < 2 or fields[1] != "b"
    return pieces, white_to_move


def scent_active_rows(
    pieces: list[tuple[int, str]],
    perspective_white: bool,
    with_activity: bool = False,
) -> list[int]:
    return schema_active_rows(pieces, perspective_white, with_activity)


def scent_output_bucket(pieces_count: int, buckets: int) -> int:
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


class ScentNetwork:
    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) < 52 or raw[:8] != SCENT_MAGIC:
            raise SystemExit(f"{path}: not a SCENT file")
        (
            self.format_version,
            self.flags,
            self.eval_scale_q8,
            self.output_buckets,
            self.input_count,
            self.anchor_schema_version,
            calibration_count,
            group_count,
            concept_count,
            interaction_count,
        ) = struct.unpack_from("<10I", raw, 8)
        if self.format_version != 2:
            raise SystemExit(
                f"{path}: unsupported SCENT format version {self.format_version}"
            )
        if interaction_count != 0 or calibration_count != 0:
            raise SystemExit(f"{path}: unsupported SCENT interactions or calibration")
        self.template_hash = _fnv1a(raw)
        self.eval_scale = self.eval_scale_q8 / 256.0
        self.hidden = 0
        self.buckets = self.output_buckets
        self.feature_groups = [
            struct.unpack_from("<4I", raw, 8 + 40 + 16 * index)
            for index in range(group_count)
        ]
        self.with_activity = any(
            group[0] == EXTRACTOR_ACTIVITY_MOTIFS for group in self.feature_groups
        )
        offset = 8 + 40 + 16 * group_count
        self.anchor_slots = []
        self.concepts = []
        for _ in range(concept_count):
            name = raw[offset : offset + 16].split(b"\0", 1)[0].decode("ascii")
            offset += 16
            hidden, row_offset, row_count, active, anchor_mask, invariant = (
                struct.unpack_from("<6I", raw, offset)
            )
            offset += 24
            bounds = np.frombuffer(raw, dtype="<i4", count=self.output_buckets, offset=offset).copy()
            offset += 4 * self.output_buckets
            output_bias = np.frombuffer(
                raw, dtype="<i4", count=self.output_buckets, offset=offset
            ).astype(np.int64)
            offset += 4 * self.output_buckets
            feature_bias = np.frombuffer(
                raw, dtype="<i2", count=hidden, offset=offset
            ).astype(np.int64)
            offset += 2 * hidden
            feature_weights = np.frombuffer(
                raw, dtype="<i2", count=row_count * hidden, offset=offset
            ).astype(np.int64).reshape(row_count, hidden)
            offset += 2 * row_count * hidden
            output_weights = np.frombuffer(
                raw,
                dtype="<i2",
                count=self.output_buckets * 2 * hidden,
                offset=offset,
            ).astype(np.int64).reshape(self.output_buckets, 2, hidden)
            offset += 2 * self.output_buckets * 2 * hidden
            slot = None
            if anchor_mask:
                for bit in range(8):
                    if anchor_mask & (1 << bit):
                        slot = bit
                        break
            self.anchor_slots.append(slot)
            self.concepts.append(
                {
                    "name": name,
                    "hidden": hidden,
                    "row_offset": row_offset,
                    "row_count": row_count,
                    "active_buckets": active,
                    "bounds": bounds,
                    "output_bias": output_bias,
                    "feature_bias": feature_bias,
                    "feature_weights": feature_weights,
                    "output_weights": output_weights,
                }
            )
            self.hidden += hidden
        self.data_end = offset
        if len(raw) < self.data_end + 12:
            raise SystemExit(f"{path}: truncated anchor snapshot metadata")
        eval_scale_offset, self.anchor_snapshot_size = struct.unpack_from(
            "<II", raw, len(raw) - 12
        )
        if self.data_end + self.anchor_snapshot_size != len(raw) - 12:
            raise SystemExit(f"{path}: anchor snapshot size mismatch")
        if eval_scale_offset > self.anchor_snapshot_size or self.anchor_snapshot_size - eval_scale_offset < 4:
            raise SystemExit(f"{path}: anchor scale offset out of range")
        self.eval_scale_permille = struct.unpack_from(
            "<i", raw, self.data_end + eval_scale_offset
        )[0]
        self.anchors_enabled = bool(self.flags & 1)
        self.kpk_override_enabled = bool(self.flags & 2)

    def evaluate(
        self, fens: list[str], anchors: np.ndarray, kpk: np.ndarray
    ) -> dict:
        count = len(fens)
        pieces_list = []
        white_to_move = np.zeros(count, dtype=bool)
        pieces_count = np.zeros(count, dtype=np.int64)
        buckets = np.zeros(count, dtype=np.int64)
        signs = np.zeros(count, dtype=np.int64)
        for index, fen in enumerate(fens):
            pieces, white = scent_parse_fen(fen)
            pieces_list.append(pieces)
            white_to_move[index] = white
            pieces_count[index] = len(pieces)
            buckets[index] = scent_output_bucket(len(pieces), self.output_buckets)
            signs[index] = 1 if white else -1
        max_rows = MAX_ACTIVE_ROWS
        idx_stm = np.full((count, max_rows), self.input_count, dtype=np.int64)
        idx_ntm = np.full((count, max_rows), self.input_count, dtype=np.int64)
        for index, (pieces, white) in enumerate(zip(pieces_list, white_to_move)):
            rows_stm = scent_active_rows(pieces, bool(white), self.with_activity)
            rows_ntm = scent_active_rows(pieces, not bool(white), self.with_activity)
            idx_stm[index, : len(rows_stm)] = rows_stm
            idx_ntm[index, : len(rows_ntm)] = rows_ntm
        residual_terms: dict[str, np.ndarray] = {}
        anchor_terms: dict[str, np.ndarray] = {}
        residual_total = np.zeros(count, dtype=np.float64)
        anchor_total = np.zeros(count, dtype=np.float64)
        batch_size = 2048
        raw_total = np.zeros(count, dtype=np.float64)
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            batch = stop - start
            x_stm = np.zeros((batch, self.input_count + 1), dtype=np.float64)
            x_ntm = np.zeros_like(x_stm)
            for row in range(batch):
                x_stm[row, idx_stm[start + row]] = 1.0
                x_ntm[row, idx_ntm[start + row]] = 1.0
            bucket_batch = buckets[start:stop]
            kpk_batch = kpk[start:stop]
            sign_batch = signs[start:stop]
            anchor_batch = anchors[start:stop].astype(np.float64)
            for c_index, concept in enumerate(self.concepts):
                slot = self.anchor_slots[c_index]
                if slot is not None and self.anchors_enabled:
                    anchor_terms.setdefault(concept["name"], np.zeros(count))[start:stop] = anchor_batch[:, slot]
                    anchor_total[start:stop] += anchor_batch[:, slot]
                else:
                    anchor_terms.setdefault(concept["name"], np.zeros(count))[start:stop] = 0.0
                hidden = concept["hidden"]
                if hidden == 0:
                    residual_terms.setdefault(concept["name"], np.zeros(count))
                    continue
                off = concept["row_offset"]
                rc = concept["row_count"]
                weights = concept["feature_weights"]
                bias = concept["feature_bias"]
                acc_stm = x_stm[:, off : off + rc] @ weights + bias
                acc_ntm = x_ntm[:, off : off + rc] @ weights + bias
                act_stm = np.clip(acc_stm, 0, 255) ** 2
                act_ntm = np.clip(acc_ntm, 0, 255) ** 2
                chosen = concept["output_weights"][bucket_batch]
                total = (act_stm * chosen[:, 0]).sum(axis=1) + (
                    act_ntm * chosen[:, 1]
                ).sum(axis=1)
                total = _trunc_div(total.astype(np.int64), 255)
                total = total + concept["output_bias"][bucket_batch]
                total = total * self.eval_scale_q8
                total = _trunc_div(total, OUTPUT_DENOMINATOR)
                bounds = concept["bounds"][bucket_batch].astype(np.int64)
                total = np.clip(total, -bounds, bounds)
                active = ((concept["active_buckets"] >> bucket_batch) & 1).astype(np.int64)
                total = total * active
                if self.kpk_override_enabled:
                    total = np.where(kpk_batch, 0, total)
                residual_stm = total.astype(np.float64)
                residual_white = residual_stm * sign_batch
                residual_terms.setdefault(concept["name"], np.zeros(count))[start:stop] = residual_white
                residual_total[start:stop] += residual_white
        pre_scale_white = anchor_total + residual_total
        if self.anchors_enabled and self.eval_scale_permille not in (0, 1000):
            scaled = np.trunc(pre_scale_white * self.eval_scale_permille / 1000.0)
            score = (
                np.where(kpk, pre_scale_white, scaled)
                if self.kpk_override_enabled
                else scaled
            )
        else:
            score = pre_scale_white
        return {
            "score": score,
            "pre_scale": pre_scale_white,
            "anchors": anchor_terms,
            "residuals": residual_terms,
            "buckets": buckets,
            "kpk": kpk,
            "signs": signs,
            "white_to_move": white_to_move,
        }

    def score_from_pre(self, pre_scale: np.ndarray, kpk: np.ndarray) -> np.ndarray:
        if self.anchors_enabled and self.eval_scale_permille not in (0, 1000):
            scaled = np.trunc(pre_scale * self.eval_scale_permille / 1000.0)
            return (
                np.where(kpk, pre_scale, scaled)
                if self.kpk_override_enabled
                else scaled
            )
        return pre_scale


def scent_anchors_for_data(
    net_path: Path, fens: list[str], scent_cli: Path, network: ScentNetwork | None = None
) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        input_path = temp / "fens.txt"
        output_path = temp / "anchors.txt"
        input_path.write_text("\n".join(fens) + "\n", encoding="utf-8")
        command = [
            str(scent_cli),
            "anchors",
            "--net",
            str(net_path),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(
                f"scent anchors failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        anchors = []
        kpk = []
        header_seen = False
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# SCENT_ANCHORS"):
                fields = line.split()
                if len(fields) < 3 or fields[1] != "SCENT_ANCHORS" or fields[2] != "1":
                    raise SystemExit("scent anchors returned an unsupported header")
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
                    raise SystemExit("scent anchors returned a malformed header") from error
                if network is not None:
                    if header_hash != network.template_hash:
                        raise SystemExit("scent anchors used a different template")
                    if header_flags != network.flags or header_schema != network.anchor_schema_version:
                        raise SystemExit("scent anchors flags or schema do not match the network")
                header_seen = True
                continue
            if "	" not in line:
                continue
            values = [int(value) for value in line.rsplit("	", 1)[1].split(",")]
            anchors.append(values[:8])
            kpk.append(bool(values[8]))
        if not header_seen:
            raise SystemExit("scent anchors returned no identity header")
        if len(anchors) != len(fens):
            raise SystemExit("scent anchors returned a different position count")
        return np.asarray(anchors, dtype=np.int64), np.asarray(kpk, dtype=bool)


def scent_phase(fen: str) -> str:
    pieces, _ = scent_parse_fen(fen)
    counts = [0] * 6
    for _, piece in pieces:
        counts[SCENT_PIECE_TYPE[piece.lower()]] += 1
    phase_score = counts[1] + counts[2] + 2 * counts[3] + 4 * counts[4]
    if phase_score <= 4:
        return "endgame"
    if phase_score <= 10:
        return "middlegame"
    return "opening"


def scent_concept_table(
    label: str,
    indices: np.ndarray,
    fens: list[str],
    scores: np.ndarray,
    network: ScentNetwork,
    evaluated: dict,
    scale: float,
    mate_threshold: float,
) -> None:
    if len(indices) == 0:
        return
    score = evaluated["score"][indices]
    pre = evaluated["pre_scale"][indices]
    kpk = evaluated["kpk"][indices]
    base_mae = float(np.mean(np.abs(score - scores[indices])))
    base_loss = float(
        np.mean((sigmoid(score / scale) - sigmoid(scores[indices] / scale)) ** 2)
    )
    print(
        f"SCENT concepts [{label}, n={len(indices)}, "
        f"cp_mae={base_mae:.2f}, loss={base_loss:.6f}]:"
    )
    print(
        f"{'concept':<14}{'mean_res':>10}{'std_res':>10}{'max_abs':>10}"
        f"{'sat%':>8}{'dMAE_res':>11}{'dLoss_res':>11}{'dMAE_term':>11}{'dLoss_term':>11}"
    )
    for concept in network.concepts:
        name = concept["name"]
        residual = evaluated["residuals"][name][indices]
        anchors = evaluated["anchors"][name][indices]
        term = anchors + residual
        bound = concept["bounds"][evaluated["buckets"][indices]]
        saturated = (
            float(np.mean(np.abs(residual) >= bound - 1e-9))
            if len(residual) and concept["hidden"] > 0
            else 0.0
        )
        def masked_metrics(remove: np.ndarray) -> tuple[float, float]:
            masked_pre = pre - remove
            masked_score = network.score_from_pre(masked_pre, kpk)
            mae = float(np.mean(np.abs(masked_score - scores[indices])))
            loss = float(
                np.mean(
                    (
                        sigmoid(masked_score / scale)
                        - sigmoid(scores[indices] / scale)
                    )
                    ** 2
                )
            )
            # Positive means masking the concept made the metric worse, so
            # the concept helped.
            return mae - base_mae, loss - base_loss
        dmae_res, dloss_res = masked_metrics(residual)
        dmae_term, dloss_term = masked_metrics(term)
        print(
            f"{name:<14}{np.mean(residual):>10.2f}{np.std(residual):>10.2f}"
            f"{np.max(np.abs(residual)):>10.2f}{100.0 * saturated:>7.2f}%"
            f"{dmae_res:>11.2f}{dloss_res:>11.5f}{dmae_term:>11.2f}{dloss_term:>11.5f}"
        )


def run_scent_validation(args, mate_threshold: int) -> None:
    network = ScentNetwork(args.net)
    scale = args.eval_scale if args.eval_scale is not None else network.eval_scale
    fens, scores, results = load_data(args.data, args.limit)
    if not fens:
        raise SystemExit("no positions loaded")
    root = Path(__file__).resolve().parents[2]
    scent_cli = Path(args.scent_cli) if args.scent_cli else root / "build" / "scent" / ("scent.exe" if sys.platform == "win32" else "scent")
    if not scent_cli.is_file():
        raise SystemExit(
            f"SCENT validation needs the scent CLI at {scent_cli}; build it with python3 build.py scent or pass --scent-cli"
        )
    anchors, kpk = scent_anchors_for_data(args.net, fens, scent_cli, network)
    evaluated = network.evaluate(fens, anchors, kpk)
    predictions = evaluated["score"].astype(np.float64)
    blend = np.full(len(fens), args.wdl)
    if args.wdl_end is not None:
        blend = np.linspace(args.wdl, args.wdl_end, len(fens))
    target = blend * results + (1.0 - blend) * sigmoid(scores / scale)
    predicted = sigmoid(predictions / scale)
    mse = float(np.mean((predicted - target) ** 2))
    nonmate = np.abs(scores) < mate_threshold
    nonmate_count = int(np.count_nonzero(nonmate))
    if nonmate_count:
        nonmate_mse = float(np.mean((predicted[nonmate] - target[nonmate]) ** 2))
        error = predictions - scores
        cp_mae_nonmate = float(np.mean(np.abs(error[nonmate])))
        cp_rmse_nonmate = math.sqrt(float(np.mean(error[nonmate] ** 2)))
        corr = (
            float(np.corrcoef(predictions[nonmate], scores[nonmate])[0, 1])
            if nonmate_count > 1
            and np.std(predictions[nonmate]) > 0
            and np.std(scores[nonmate]) > 0
            else float("nan")
        )
    else:
        nonmate_mse = float("nan")
        cp_mae_nonmate = float("nan")
        cp_rmse_nonmate = float("nan")
        corr = float("nan")
    print(
        f"SCENT positions={len(fens)} hidden={network.hidden} buckets={network.buckets} "
        f"eval_scale={scale:g} wdl={args.wdl:g}"
        + (f"..{args.wdl_end:g}" if args.wdl_end is not None else "")
    )
    print(
        f"loss={mse:.8f} loss_nonmate={nonmate_mse:.8f} "
        f"cp_mae={np.mean(np.abs(predictions - scores)):.2f} "
        f"cp_mae_nonmate={cp_mae_nonmate:.2f} "
        f"cp_rmse_nonmate={cp_rmse_nonmate:.2f} corr_nonmate={corr:.4f} "
        f"mate_threshold={mate_threshold} mate_labels={len(fens) - nonmate_count}"
    )
    if nonmate_count == 0:
        return
    all_indices = np.where(nonmate)[0]
    scent_concept_table(
        "all", all_indices, fens, scores, network, evaluated, scale, mate_threshold
    )
    phases = np.array([scent_phase(fen) for fen in fens])
    for phase in ("opening", "middlegame", "endgame"):
        indices = np.where((phases == phase) & nonmate)[0]
        if len(indices):
            scent_concept_table(
                phase,
                indices,
                fens,
                scores,
                network,
                evaluated,
                scale,
                mate_threshold,
            )
    piece_counts = np.array(
        [len(scent_parse_fen(fen)[0]) for fen in fens], dtype=np.int64
    )
    endgame_indices = np.where(
        ((phases == "endgame") | (piece_counts <= 8)) & nonmate
    )[0]
    if len(endgame_indices) and len(endgame_indices) != np.count_nonzero(phases == "endgame"):
        scent_concept_table(
            "endgame+low_material",
            endgame_indices,
            fens,
            scores,
            network,
            evaluated,
            scale,
            mate_threshold,
        )


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def load_data(path: Path, limit: int | None) -> tuple[list[str], np.ndarray, np.ndarray]:
    fens: list[str] = []
    scores: list[float] = []
    results: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split("|")]
            if len(parts) < 2:
                raise SystemExit(f"{path}:{line_number}: expected FEN | score")
            fen = parts[0]
            try:
                score = float(parts[1])
            except ValueError as error:
                raise SystemExit(f"{path}:{line_number}: bad score") from error
            result = 0.5
            if len(parts) >= 3:
                token = parts[2].split("\t", 1)[0].strip()
                if token in ("1-0", "win"):
                    result = 1.0
                elif token in ("0-1", "loss"):
                    result = 0.0
                elif token in ("1/2-1/2", "draw"):
                    result = 0.5
                else:
                    try:
                        result = float(token)
                    except ValueError as error:
                        raise SystemExit(f"{path}:{line_number}: bad result") from error
            fens.append(fen)
            scores.append(score)
            results.append(result)
            if limit is not None and len(fens) >= limit:
                break
    return fens, np.array(scores, dtype=np.float64), np.array(results, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--wdl", type=float, default=0.0)
    parser.add_argument("--wdl-end", type=float, default=None)
    parser.add_argument("--eval-scale", type=float, default=None)
    parser.add_argument(
        "--mate-threshold",
        type=int,
        default=None,
        help="abs(score) >= N counts as a mate label (default 29000; use "
        "10000 for BulletFormat-derived text)",
    )
    parser.add_argument(
        "--bullet-labels",
        action="store_true",
        help="labels come from BulletFormat records clipped at +/-10000",
    )
    parser.add_argument(
        "--scent-cli",
        type=Path,
        default=None,
        help="path to the scent CLI for SCENT anchor extraction",
    )
    args = parser.parse_args()
    try:
        mate_threshold = resolve_mate_threshold(
            args.mate_threshold, args.bullet_labels
        )
    except ValueError as error:
        parser.error(str(error))

    with args.net.open("rb") as handle:
        magic = handle.read(8)
    if magic == SCENT_MAGIC:
        run_scent_validation(args, mate_threshold)
        return

    network = Network(args.net)
    scale = args.eval_scale if args.eval_scale is not None else network.eval_scale
    fens, scores, results = load_data(args.data, args.limit)
    if not fens:
        raise SystemExit("no positions loaded")
    predictions = network.evaluate(fens).astype(np.float64)
    white_to_move = np.array([fen.split()[1] == "w" for fen in fens])
    # Data text is white-relative; the network scores from the side to move.
    predictions = np.where(white_to_move, predictions, -predictions)
    blend = np.full(len(fens), args.wdl)
    if args.wdl_end is not None:
        blend = np.linspace(args.wdl, args.wdl_end, len(fens))
    target = blend * results + (1.0 - blend) * sigmoid(scores / scale)
    predicted = sigmoid(predictions / scale)
    mse = float(np.mean((predicted - target) ** 2))
    clip = 2000.0
    clipped_scores = np.clip(scores, -clip, clip)
    clipped_predictions = np.clip(predictions, -clip, clip)
    clipped_target = blend * results + (1.0 - blend) * sigmoid(
        clipped_scores / scale
    )
    clipped_mse = float(
        np.mean((sigmoid(clipped_predictions / scale) - clipped_target) ** 2)
    )
    nonmate = np.abs(scores) < mate_threshold
    nonmate_count = int(np.count_nonzero(nonmate))
    if nonmate_count:
        nonmate_mse = float(np.mean((predicted[nonmate] - target[nonmate]) ** 2))
        clipped_nonmate_mse = float(
            np.mean(
                (
                    sigmoid(clipped_predictions[nonmate] / scale)
                    - clipped_target[nonmate]
                )
                ** 2
            )
        )
    else:
        nonmate_mse = float("nan")
        clipped_nonmate_mse = float("nan")
    mate_labels = len(fens) - nonmate_count
    clipped_10000 = clipped_label_count(scores.tolist())
    if clipped_10000 and mate_threshold > BULLET_SCORE_CLIP:
        print(
            f"note: {clipped_10000} labels sit at +/-{BULLET_SCORE_CLIP}; "
            "pass --bullet-labels if this text came from BulletFormat records",
            file=sys.stderr,
        )
    error = predictions - scores
    if nonmate_count:
        nonmate_error = error[nonmate]
        cp_mae_nonmate = float(np.mean(np.abs(nonmate_error)))
        cp_rmse_nonmate = math.sqrt(float(np.mean(nonmate_error ** 2)))
        if nonmate_count > 1 and np.std(predictions[nonmate]) > 0 and np.std(
            scores[nonmate]
        ) > 0:
            corr_nonmate = float(np.corrcoef(predictions[nonmate], scores[nonmate])[0, 1])
        else:
            corr_nonmate = float("nan")
    else:
        cp_mae_nonmate = float("nan")
        cp_rmse_nonmate = float("nan")
        corr_nonmate = float("nan")
    print(
        f"positions={len(fens)} hidden={network.hidden} buckets={network.buckets} "
        f"eval_scale={scale:g} wdl={args.wdl:g}"
        + (f"..{args.wdl_end:g}" if args.wdl_end is not None else "")
    )
    print(
        f"loss={mse:.8f} loss_nonmate={nonmate_mse:.8f} "
        f"loss_clip{int(clip)}={clipped_mse:.8f} "
        f"loss_clip{int(clip)}_nonmate={clipped_nonmate_mse:.8f} "
        f"cp_mae={np.mean(np.abs(error)):.2f} "
        f"cp_mae_nonmate={cp_mae_nonmate:.2f} "
        f"cp_rmse_nonmate={cp_rmse_nonmate:.2f} "
        f"corr_nonmate={corr_nonmate:.4f} "
        f"mate_threshold={mate_threshold} mate_labels={mate_labels} "
        f"clipped_10000={clipped_10000}"
    )


if __name__ == "__main__":
    main()
