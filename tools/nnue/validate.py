#!/usr/bin/env python3
"""Compute validation loss for a TROXNNUE v4 or v5 network on text data.

The network runs the same integer inference as libtrioxide, so the reported
score is the quantized centipawn evaluation the engine would return.  The
default loss is the trainer's sigmoid mean squared error with the network's
own eval scale, which makes runs trained on the same data comparable.

Input lines are ``FEN | score | result`` where score is white-relative
centipawns and result is an optional game result.  With ``--wdl`` the target
blends sigmoid(score / scale) with the game result, matching Bullet's target.

Mate labels are excluded from the centipawn error and correlation metrics.
Raw datagen and ARSP text stores mate scores near +/-30000, so the default
``--mate-threshold 29000`` matches that text.  BulletFormat records clip scores
at +/-10000 (``BULLET_SCORE_CLIP`` in ARSP and Bullet's parser), so pass
``--bullet-labels`` (equivalent to ``--mate-threshold 10000``) when the text
came from BulletFormat records.  The report always prints ``clipped_10000`` so
clamped labels are visible even when the wrong threshold was chosen.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

from labels import (
    BULLET_SCORE_CLIP,
    clipped_label_count,
    resolve_mate_threshold,
)

MAGIC = b"TROXNNUE"
INPUTS = 768
QB = 64
ACT_LIMIT = 255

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
                token = parts[2]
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
    args = parser.parse_args()
    try:
        mate_threshold = resolve_mate_threshold(
            args.mate_threshold, args.bullet_labels
        )
    except ValueError as error:
        parser.error(str(error))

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
