"""Dataset quality metrics for submitted self-play batches.

The accumulator is fed one validated position at a time while the server
parses a submission. It keeps only numeric counters and compact histograms so
large batches do not retain extra FEN-derived state beyond the existing
submission buffer.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from typing import Any

QUALITY_VERSION = 1
EVAL_SCALE = 400.0
CLIP_THRESHOLD = 10000
SCORE_ABS_THRESHOLDS = (100, 200, 400, 800, 1600, 3200, 10000)
SCORE_EDGES = (
    -32000, -10000, -3000, -1000, -400, -100,
    100, 400, 1000, 3000, 10000, 32001,
)
PERCENTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
PIECE_VALUES = {
    "P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0,
    "p": 100, "n": 320, "b": 330, "r": 500, "q": 900, "k": 0,
}


class QualityAccumulator:
    """Collects score, result, calibration, piece, and duplicate metrics."""

    def __init__(
        self,
        eval_scale: float = EVAL_SCALE,
        clip_threshold: int = CLIP_THRESHOLD,
    ) -> None:
        self.eval_scale = float(eval_scale)
        self.clip_threshold = int(clip_threshold)
        self.positions = 0
        self.score_sum = 0
        self.abs_score_sum = 0
        self.score_sq_sum = 0
        self.score_min = 0
        self.score_max = 0
        self.score_counts: dict[int, int] = {}
        self.abs_threshold_counts = [0] * len(SCORE_ABS_THRESHOLDS)
        self.score_histogram = [0] * (len(SCORE_EDGES) - 1)
        self.clip_count = 0
        self.clip_positive = 0
        self.clip_negative = 0
        self.white_wins = 0
        self.black_wins = 0
        self.draws = 0
        self.numeric_results = 0
        self.result_sum = 0.0
        self.brier_sum = 0.0
        self.log_loss_sum = 0.0
        self.pred_sum = 0.0
        self.pieces_histogram = [0] * 33
        self.piece_min = 33
        self.piece_max = 0
        self.material_total_sum = 0
        self.material_diff_sum = 0
        self.abs_material_diff_sum = 0
        self.material_min = 0
        self.material_max = 0
        self.material_histogram: dict[int, int] = {}
        self.boards: dict[int, tuple[int, float, int]] = {}
        self.duplicate_records = 0
        self.duplicate_groups = 0
        self.conflict_groups = 0

    def add(
        self,
        score: int,
        result_kind: str,
        result_value: float,
        board_key: str,
        pieces: int,
        material_total: int,
        material_diff: int,
    ) -> None:
        if self.positions == 0:
            self.score_min = score
            self.score_max = score
            self.piece_min = pieces
            self.piece_max = pieces
            self.material_min = material_total
            self.material_max = material_total
        else:
            if score < self.score_min:
                self.score_min = score
            if score > self.score_max:
                self.score_max = score
            if pieces < self.piece_min:
                self.piece_min = pieces
            if pieces > self.piece_max:
                self.piece_max = pieces
            if material_total < self.material_min:
                self.material_min = material_total
            if material_total > self.material_max:
                self.material_max = material_total
        self.positions += 1

        self.score_sum += score
        absolute = abs(score)
        self.abs_score_sum += absolute
        self.score_sq_sum += score * score
        self.score_counts[score] = self.score_counts.get(score, 0) + 1
        for index, threshold in enumerate(SCORE_ABS_THRESHOLDS):
            if absolute >= threshold:
                self.abs_threshold_counts[index] += 1
        self.score_histogram[bisect_right(SCORE_EDGES, score) - 1] += 1
        if absolute >= self.clip_threshold:
            self.clip_count += 1
            if score > 0:
                self.clip_positive += 1
            else:
                self.clip_negative += 1

        if result_kind == "white_win":
            self.white_wins += 1
        elif result_kind == "black_win":
            self.black_wins += 1
        elif result_kind == "draw":
            self.draws += 1
        else:
            self.numeric_results += 1
        result = float(result_value)
        self.result_sum += result
        expected = 1.0 / (1.0 + math.exp(-score / self.eval_scale))
        self.pred_sum += expected
        self.brier_sum += (expected - result) ** 2
        clipped = min(max(expected, 1e-9), 1.0 - 1e-9)
        self.log_loss_sum -= (
            result * math.log(clipped) + (1.0 - result) * math.log(1.0 - clipped)
        )

        if 0 <= pieces < len(self.pieces_histogram):
            self.pieces_histogram[pieces] += 1
        self.material_total_sum += material_total
        self.material_diff_sum += material_diff
        self.abs_material_diff_sum += abs(material_diff)
        self.material_histogram[material_total] = (
            self.material_histogram.get(material_total, 0) + 1
        )

        board_hash = hash(board_key)
        previous = self.boards.get(board_hash)
        if previous is None:
            self.boards[board_hash] = (score, result, 0)
            return
        self.duplicate_records += 1
        previous_score, previous_result, state = previous
        differs = score != previous_score or result != previous_result
        if differs:
            if state == 0:
                self.duplicate_groups += 1
            if state != 2:
                self.conflict_groups += 1
                self.boards[board_hash] = (previous_score, previous_result, 2)
        elif state == 0:
            self.duplicate_groups += 1
            self.boards[board_hash] = (previous_score, previous_result, 1)

    def _percentiles(self) -> dict[str, int]:
        if self.positions == 0:
            return {}
        ordered = sorted(self.score_counts.items())
        result: dict[str, int] = {}
        for percentile in PERCENTILES:
            rank = max(1, math.ceil(percentile * self.positions))
            cumulative = 0
            value = ordered[-1][0]
            for score, count in ordered:
                cumulative += count
                if cumulative >= rank:
                    value = score
                    break
            result[f"p{int(percentile * 100):02d}"] = int(value)
        return result

    def summary(self, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
        positions = self.positions
        if positions == 0:
            summary: dict[str, Any] = {
                "version": QUALITY_VERSION,
                "batch_count": 1,
                "positions": 0,
                "eval_scale": self.eval_scale,
            }
            if provenance:
                summary["provenance"] = provenance
            return summary
        score = {
            "sum": int(self.score_sum),
            "abs_sum": int(self.abs_score_sum),
            "sq_sum": int(self.score_sq_sum),
            "min": int(self.score_min),
            "max": int(self.score_max),
            "mean": self.score_sum / positions,
            "abs_mean": self.abs_score_sum / positions,
            "std": math.sqrt(
                max(0.0, self.score_sq_sum / positions
                    - (self.score_sum / positions) ** 2)
            ),
            "thresholds": {
                str(threshold): self.abs_threshold_counts[index]
                for index, threshold in enumerate(SCORE_ABS_THRESHOLDS)
            },
            "threshold_rates": {
                str(threshold): self.abs_threshold_counts[index] / positions
                for index, threshold in enumerate(SCORE_ABS_THRESHOLDS)
            },
            "percentiles": self._percentiles(),
            "histogram": {
                "edges": list(SCORE_EDGES),
                "counts": list(self.score_histogram),
            },
        }
        results = {
            "white_win": self.white_wins,
            "black_win": self.black_wins,
            "draw": self.draws,
            "numeric": self.numeric_results,
            "rates": {
                "white_win": self.white_wins / positions,
                "black_win": self.black_wins / positions,
                "draw": self.draws / positions,
                "numeric": self.numeric_results / positions,
            },
            "result_sum": self.result_sum,
            "mean": self.result_sum / positions,
        }
        pieces = {
            "mean": sum(i * count for i, count in enumerate(self.pieces_histogram))
            / positions,
            "min": int(self.piece_min),
            "max": int(self.piece_max),
            "histogram": list(self.pieces_histogram),
            "le16_rate": sum(self.pieces_histogram[:17]) / positions,
            "ge28_rate": sum(self.pieces_histogram[28:]) / positions,
        }
        material = {
            "total_sum": int(self.material_total_sum),
            "diff_sum": int(self.material_diff_sum),
            "abs_diff_sum": int(self.abs_material_diff_sum),
            "mean_total": self.material_total_sum / positions,
            "diff_mean": self.material_diff_sum / positions,
            "abs_diff_mean": self.abs_material_diff_sum / positions,
            "min_total": int(self.material_min),
            "max_total": int(self.material_max),
            "histogram_total": {
                str(key): count
                for key, count in sorted(self.material_histogram.items())
            },
        }
        boards = {
            "unique_boards": len(self.boards),
            "duplicate_records": self.duplicate_records,
            "duplicate_groups": self.duplicate_groups,
            "conflict_groups": self.conflict_groups,
            "duplicate_rate": self.duplicate_records / positions,
            "conflict_rate": self.conflict_groups / positions,
        }
        summary = {
            "version": QUALITY_VERSION,
            "batch_count": 1,
            "positions": positions,
            "eval_scale": self.eval_scale,
            "score": score,
            "clip": {
                "threshold": self.clip_threshold,
                "count": self.clip_count,
                "positive": self.clip_positive,
                "negative": self.clip_negative,
                "rate": self.clip_count / positions,
                "raw_max_abs": max(abs(self.score_min), abs(self.score_max)),
            },
            "results": results,
            "calibration": {
                "eval_scale": self.eval_scale,
                "brier_sum": self.brier_sum,
                "log_loss_sum": self.log_loss_sum,
                "pred_sum": self.pred_sum,
                "result_sum": self.result_sum,
                "brier": self.brier_sum / positions,
                "log_loss": self.log_loss_sum / positions,
                "predicted_mean": self.pred_sum / positions,
                "result_mean": self.result_sum / positions,
                "samples": positions,
            },
            "pieces": pieces,
            "material": material,
            "board_duplicates": boards,
        }
        if provenance:
            summary["provenance"] = provenance
        return summary


def parse_quality_json(raw: str | None) -> dict[str, Any]:
    """Return a stored quality object, or an empty dict when absent/corrupt."""
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _integer(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return default


def merge_quality_summaries(
    first: dict[str, Any] | None, second: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge two quality summaries into an aggregate summary."""
    left = first if isinstance(first, dict) else {}
    right = second if isinstance(second, dict) else {}
    if not left:
        return dict(right)
    if not right:
        return dict(left)
    positions = _integer(left.get("positions")) + _integer(right.get("positions"))
    if positions <= 0:
        return {}
    batch_count = _integer(left.get("batch_count")) + _integer(right.get("batch_count"))

    lscore = _dict(left.get("score"))
    rscore = _dict(right.get("score"))
    score_sum = _integer(lscore.get("sum")) + _integer(rscore.get("sum"))
    abs_sum = _integer(lscore.get("abs_sum")) + _integer(rscore.get("abs_sum"))
    sq_sum = _integer(lscore.get("sq_sum")) + _integer(rscore.get("sq_sum"))
    lthresh = _dict(lscore.get("thresholds"))
    rthresh = _dict(rscore.get("thresholds"))
    thresholds: dict[str, int] = {}
    for threshold in SCORE_ABS_THRESHOLDS:
        key = str(threshold)
        thresholds[key] = _integer(lthresh.get(key)) + _integer(rthresh.get(key))
    lhist = _dict(lscore.get("histogram"))
    rhist = _dict(rscore.get("histogram"))
    lcounts = _list(lhist.get("counts"))
    rcounts = _list(rhist.get("counts"))
    bins = len(SCORE_EDGES) - 1
    hist_counts = [
        (_integer(lcounts[i]) if i < len(lcounts) else 0)
        + (_integer(rcounts[i]) if i < len(rcounts) else 0)
        for i in range(bins)
    ]
    min_candidates = [
        _integer(part.get("min"))
        for part in (lscore, rscore) if _integer(part.get("min")) != 0
    ]
    max_candidates = [
        _integer(part.get("max"))
        for part in (lscore, rscore) if _integer(part.get("max")) != 0
    ]
    score_min = min(min_candidates) if min_candidates else 0
    score_max = max(max_candidates) if max_candidates else 0
    mean_score = score_sum / positions
    score = {
        "sum": score_sum,
        "abs_sum": abs_sum,
        "sq_sum": sq_sum,
        "min": score_min,
        "max": score_max,
        "mean": mean_score,
        "abs_mean": abs_sum / positions,
        "std": math.sqrt(max(0.0, sq_sum / positions - mean_score ** 2)),
        "thresholds": thresholds,
        "threshold_rates": {
            key: count / positions for key, count in thresholds.items()
        },
        "histogram": {"edges": list(SCORE_EDGES), "counts": hist_counts},
    }

    lclip = _dict(left.get("clip"))
    rclip = _dict(right.get("clip"))
    clip_count = _integer(lclip.get("count")) + _integer(rclip.get("count"))
    clip = {
        "threshold": CLIP_THRESHOLD,
        "count": clip_count,
        "positive": _integer(lclip.get("positive")) + _integer(rclip.get("positive")),
        "negative": _integer(lclip.get("negative")) + _integer(rclip.get("negative")),
        "rate": clip_count / positions,
        "raw_max_abs": max(
            _integer(lclip.get("raw_max_abs")),
            _integer(rclip.get("raw_max_abs")),
        ),
    }

    lres = _dict(left.get("results"))
    rres = _dict(right.get("results"))
    white_win = _integer(lres.get("white_win")) + _integer(rres.get("white_win"))
    black_win = _integer(lres.get("black_win")) + _integer(rres.get("black_win"))
    draw = _integer(lres.get("draw")) + _integer(rres.get("draw"))
    numeric = _integer(lres.get("numeric")) + _integer(rres.get("numeric"))
    result_sum = _number(lres.get("result_sum")) + _number(rres.get("result_sum"))
    results = {
        "white_win": white_win,
        "black_win": black_win,
        "draw": draw,
        "numeric": numeric,
        "rates": {
            "white_win": white_win / positions,
            "black_win": black_win / positions,
            "draw": draw / positions,
            "numeric": numeric / positions,
        },
        "result_sum": result_sum,
        "mean": result_sum / positions,
    }

    lcal = _dict(left.get("calibration"))
    rcal = _dict(right.get("calibration"))
    brier_sum = _number(lcal.get("brier_sum")) + _number(rcal.get("brier_sum"))
    log_loss_sum = _number(lcal.get("log_loss_sum")) + _number(rcal.get("log_loss_sum"))
    pred_sum = _number(lcal.get("pred_sum")) + _number(rcal.get("pred_sum"))
    calibration = {
        "eval_scale": EVAL_SCALE,
        "brier_sum": brier_sum,
        "log_loss_sum": log_loss_sum,
        "pred_sum": pred_sum,
        "result_sum": result_sum,
        "brier": brier_sum / positions,
        "log_loss": log_loss_sum / positions,
        "predicted_mean": pred_sum / positions,
        "result_mean": result_sum / positions,
        "samples": positions,
    }

    lpieces = _dict(left.get("pieces"))
    rpieces = _dict(right.get("pieces"))
    lph = _list(lpieces.get("histogram"))
    rph = _list(rpieces.get("histogram"))
    pieces_hist = [
        (_integer(lph[i]) if i < len(lph) else 0)
        + (_integer(rph[i]) if i < len(rph) else 0)
        for i in range(33)
    ]
    piece_min_candidates = [
        _integer(part.get("min"))
        for part in (lpieces, rpieces) if _integer(part.get("min")) > 0
    ]
    piece_max_candidates = [
        _integer(part.get("max"))
        for part in (lpieces, rpieces) if _integer(part.get("max")) > 0
    ]
    pieces = {
        "mean": sum(i * count for i, count in enumerate(pieces_hist)) / positions,
        "min": min(piece_min_candidates) if piece_min_candidates else 0,
        "max": max(piece_max_candidates) if piece_max_candidates else 0,
        "histogram": pieces_hist,
        "le16_rate": sum(pieces_hist[:17]) / positions,
        "ge28_rate": sum(pieces_hist[28:]) / positions,
    }

    lmat = _dict(left.get("material"))
    rmat = _dict(right.get("material"))
    material_total_sum = (
        _integer(lmat.get("total_sum")) + _integer(rmat.get("total_sum"))
    )
    material_diff_sum = _integer(lmat.get("diff_sum")) + _integer(rmat.get("diff_sum"))
    abs_material_diff_sum = (
        _integer(lmat.get("abs_diff_sum")) + _integer(rmat.get("abs_diff_sum"))
    )
    material_hist: dict[str, int] = {}
    for part in (lmat.get("histogram_total"), rmat.get("histogram_total")):
        if isinstance(part, dict):
            for key, count in part.items():
                material_hist[str(key)] = material_hist.get(str(key), 0) + _integer(count)
    material_min_candidates = [
        _integer(part.get("min_total"))
        for part in (lmat, rmat) if _integer(part.get("min_total")) > 0
    ]
    material_max_candidates = [
        _integer(part.get("max_total"))
        for part in (lmat, rmat) if _integer(part.get("max_total")) > 0
    ]
    material = {
        "total_sum": material_total_sum,
        "diff_sum": material_diff_sum,
        "abs_diff_sum": abs_material_diff_sum,
        "mean_total": material_total_sum / positions,
        "diff_mean": material_diff_sum / positions,
        "abs_diff_mean": abs_material_diff_sum / positions,
        "min_total": min(material_min_candidates) if material_min_candidates else 0,
        "max_total": max(material_max_candidates) if material_max_candidates else 0,
        "histogram_total": dict(sorted(
            material_hist.items(), key=lambda item: int(item[0]) if item[0].lstrip("-").isdigit() else 0
        )),
    }

    lboards = _dict(left.get("board_duplicates"))
    rboards = _dict(right.get("board_duplicates"))
    duplicate_records = (
        _integer(lboards.get("duplicate_records"))
        + _integer(rboards.get("duplicate_records"))
    )
    duplicate_groups = (
        _integer(lboards.get("duplicate_groups"))
        + _integer(rboards.get("duplicate_groups"))
    )
    conflict_groups = (
        _integer(lboards.get("conflict_groups"))
        + _integer(rboards.get("conflict_groups"))
    )
    boards = {
        "unique_boards": positions - duplicate_records,
        "duplicate_records": duplicate_records,
        "duplicate_groups": duplicate_groups,
        "conflict_groups": conflict_groups,
        "duplicate_rate": duplicate_records / positions,
        "conflict_rate": conflict_groups / positions,
    }

    return {
        "version": QUALITY_VERSION,
        "batch_count": batch_count,
        "positions": positions,
        "eval_scale": EVAL_SCALE,
        "score": score,
        "clip": clip,
        "results": results,
        "calibration": calibration,
        "pieces": pieces,
        "material": material,
        "board_duplicates": boards,
    }


def compact_quality_summary(summary: dict[str, Any] | None) -> dict[str, Any]:
    """Build the small manifest/status projection of an aggregate summary."""
    if not summary or _integer(summary.get("positions")) <= 0:
        return {"covered_batches": 0, "covered_positions": 0}
    positions = _integer(summary.get("positions"))
    score = _dict(summary.get("score"))
    results = _dict(summary.get("results"))
    calibration = _dict(summary.get("calibration"))
    pieces = _dict(summary.get("pieces"))
    material = _dict(summary.get("material"))
    boards = _dict(summary.get("board_duplicates"))
    clip = _dict(summary.get("clip"))
    return {
        "covered_batches": _integer(summary.get("batch_count")),
        "covered_positions": positions,
        "eval_scale": EVAL_SCALE,
        "score_mean": _number(score.get("mean")),
        "score_abs_mean": _number(score.get("abs_mean")),
        "clip_threshold": CLIP_THRESHOLD,
        "clip_rate": _number(clip.get("rate")),
        "brier": _number(calibration.get("brier")),
        "log_loss": _number(calibration.get("log_loss")),
        "result_rates": {
            "white_win": _number(_dict(results.get("rates")).get("white_win")),
            "black_win": _number(_dict(results.get("rates")).get("black_win")),
            "draw": _number(_dict(results.get("rates")).get("draw")),
            "numeric": _number(_dict(results.get("rates")).get("numeric")),
        },
        "piece_mean": _number(pieces.get("mean")),
        "pieces_le16_rate": _number(pieces.get("le16_rate")),
        "material_mean_total": _number(material.get("mean_total")),
        "board_duplicate_rate": _number(boards.get("duplicate_rate")),
        "board_conflict_rate": _number(boards.get("conflict_rate")),
    }
