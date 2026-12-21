"""SPRT math and presentation helpers for Trioxide Test."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Iterable

PAIR_SCORES = (0.0, 0.5, 1.0, 1.5, 2.0)
PAIR_KEYS = ("0", "0.5", "1", "1.5", "2")
PAIR_LABELS = ("0-2", "0.5-1.5", "1-1", "1.5-0.5", "2-0")


def logistic_expected_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def elo_from_score(score_fraction: float) -> float | None:
    if score_fraction <= 0.0 or score_fraction >= 1.0:
        return None
    return 400.0 * math.log10(score_fraction / (1.0 - score_fraction))


def score_fraction(wins: int, draws: int, games: int) -> float:
    if games <= 0:
        return 0.0
    return (wins + 0.5 * draws) / games


def normalize_pair_counts(raw: Any) -> list[int]:
    """Validate pentanomial pair counts ordered 0, 0.5, 1, 1.5, 2."""
    if isinstance(raw, dict):
        values: list[Any] = []
        for key in PAIR_KEYS:
            values.append(raw.get(key, 0))
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        raise ValueError("pair results must be a list of five counts or an object")
    if len(values) != 5:
        raise ValueError("pair results must have five counts (0, 0.5, 1, 1.5, 2)")
    counts: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            else:
                raise ValueError("pair result counts must be integers")
        if value < 0:
            raise ValueError("pair result counts cannot be negative")
        counts.append(int(value))
    return counts


def pair_results_from_scores(scores: Iterable[float]) -> list[int]:
    counts = [0, 0, 0, 0, 0]
    for score in scores:
        value = float(score)
        if value not in PAIR_SCORES:
            raise ValueError("pair score must be one of 0, 0.5, 1, 1.5, 2")
        counts[PAIR_SCORES.index(value)] += 1
    return counts


def pentanomial_state(
    pair_counts: Iterable[int], confidence: float = 0.95
) -> dict[str, Any]:
    """WDL pair statistics with pentanomial variance and logistic Elo error."""
    counts = normalize_pair_counts(list(pair_counts))
    pairs = sum(counts)
    games = pairs * 2
    if pairs <= 0:
        return {
            "pair_counts": counts,
            "pair_labels": list(PAIR_LABELS),
            "pairs": 0,
            "games": 0,
            "pair_score_total": 0.0,
            "score": 0.0,
            "score_pct": 0.0,
            "mean_pair_score": 0.0,
            "variance": 0.0,
            "stderr": 0.0,
            "elo": None,
            "elo_error": None,
            "elo_ci_low": None,
            "elo_ci_high": None,
            "confidence": float(confidence),
        }
    total = sum(counts[index] * PAIR_SCORES[index] for index in range(5))
    mean_pair = total / pairs
    score = mean_pair / 2.0
    if pairs > 1:
        squared = sum(
            counts[index] * (PAIR_SCORES[index] - mean_pair) ** 2
            for index in range(5)
        )
        variance = squared / (pairs - 1)
    else:
        variance = 0.0
    stderr_pair = math.sqrt(variance / pairs)
    stderr_score = stderr_pair / 2.0
    elo = elo_from_score(score)
    elo_error: float | None = None
    elo_low: float | None = None
    elo_high: float | None = None
    if elo is not None:
        derivative = 400.0 / (math.log(10.0) * score * (1.0 - score))
        elo_error = derivative * stderr_score
        z = NormalDist().inv_cdf(0.5 + float(confidence) / 2.0)
        low_score = score - z * stderr_score
        high_score = score + z * stderr_score
        elo_low = elo_from_score(low_score) if low_score > 0.0 else None
        elo_high = elo_from_score(high_score) if high_score < 1.0 else None
    return {
        "pair_counts": counts,
        "pair_labels": list(PAIR_LABELS),
        "pairs": pairs,
        "games": games,
        "pair_score_total": total,
        "score": score,
        "score_pct": score * 100.0,
        "mean_pair_score": mean_pair,
        "variance": variance,
        "stderr": stderr_score,
        "elo": elo,
        "elo_error": elo_error,
        "elo_ci_low": elo_low,
        "elo_ci_high": elo_high,
        "confidence": float(confidence),
    }


def sprt_bounds(sprt_config: dict[str, Any]) -> tuple[float, float, float, float]:
    elo0 = float(sprt_config["elo0"])
    elo1 = float(sprt_config["elo1"])
    alpha = float(sprt_config["alpha"])
    beta = float(sprt_config["beta"])
    return elo0, elo1, alpha, beta


def sprt_state(
    sprt_config: dict[str, Any], wins: int, draws: int, losses: int,
    pair_counts: Any = None,
) -> dict[str, Any]:
    elo0, elo1, alpha, beta = sprt_bounds(sprt_config)
    p0 = logistic_expected_score(elo0)
    p1 = logistic_expected_score(elo1)
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    win_term = math.log(p1 / p0)
    loss_term = math.log((1.0 - p1) / (1.0 - p0))
    llr = (
        wins * win_term
        + draws * 0.5 * (win_term + loss_term)
        + losses * loss_term
    )
    if llr >= upper:
        decision = "accept_h1"
    elif llr <= lower:
        decision = "accept_h0"
    else:
        decision = "continue"
    games = wins + draws + losses
    pct = score_fraction(wins, draws, games)
    result = {
        "llr": llr,
        "lower": lower,
        "upper": upper,
        "decision": decision,
        "games": games,
        "score": pct,
        "score_pct": pct * 100.0,
        "elo": elo_from_score(pct),
        "elo0": elo0,
        "elo1": elo1,
        "alpha": alpha,
        "beta": beta,
    }
    if pair_counts is not None:
        try:
            result["pentanomial"] = pentanomial_state(pair_counts)
        except ValueError:
            result["pentanomial"] = None
    return result


def sprt_progress(state: dict[str, Any]) -> float:
    lower = float(state["lower"])
    upper = float(state["upper"])
    span = max(upper - lower, 1e-9)
    return max(0.0, min(100.0, (float(state["llr"]) - lower) / span * 100.0))


def llr_history(
    chunks: Iterable[dict[str, Any]], sprt_config: dict[str, Any]
) -> list[dict[str, Any]]:
    done = [
        chunk for chunk in chunks
        if chunk.get("status") == "done" and int(chunk.get("games", 0)) > 0
    ]
    done.sort(key=lambda item: (item.get("finished_at") or 0.0, item.get("id") or 0))
    wins = draws = losses = 0
    series: list[dict[str, Any]] = []
    for chunk in done:
        wins += int(chunk.get("candidate_wins", 0))
        draws += int(chunk.get("draws", 0))
        losses += int(chunk.get("baseline_wins", 0))
        state = sprt_state(sprt_config, wins, draws, losses)
        series.append(
            {
                "games": wins + draws + losses,
                "llr": state["llr"],
                "chunk_id": chunk.get("id"),
            }
        )
    return series


def hardware_normalized_metrics(
    nodes: int, elapsed_ms: int, cpu_count: int = 1, bench_nps: int = 0
) -> dict[str, Any]:
    """Compute NPS and per-core normalized throughput for a chunk or run."""
    if nodes <= 0 or elapsed_ms <= 0:
        return {
            "nps": None,
            "nps_per_core": None,
            "bench_factor": None,
            "cpu_count": max(1, int(cpu_count or 1)),
        }
    nps = nodes * 1000.0 / elapsed_ms
    cores = max(1, int(cpu_count or 1))
    per_core = nps / cores
    factor = nps / bench_nps if bench_nps and bench_nps > 0 else None
    return {
        "nps": nps,
        "nps_per_core": per_core,
        "bench_factor": factor,
        "cpu_count": cores,
    }


def elo_progression(
    chunks: Iterable[dict[str, Any]], sprt_config: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Cumulative Elo by chunk, using pentanomial variance when available."""
    del sprt_config
    done = [
        chunk for chunk in chunks
        if chunk.get("status") == "done" and int(chunk.get("games", 0)) > 0
    ]
    done.sort(key=lambda item: (item.get("finished_at") or 0.0, item.get("id") or 0))
    wins = draws = losses = 0
    pair_totals = [0, 0, 0, 0, 0]
    pairs_complete = True
    series: list[dict[str, Any]] = []
    for chunk in done:
        wins += int(chunk.get("candidate_wins", 0))
        draws += int(chunk.get("draws", 0))
        losses += int(chunk.get("baseline_wins", 0))
        raw = chunk.get("pair_counts")
        if raw:
            try:
                counts = normalize_pair_counts(raw)
                for index in range(5):
                    pair_totals[index] += counts[index]
            except ValueError:
                pairs_complete = False
        else:
            pairs_complete = False
        games = wins + draws + losses
        if pairs_complete and sum(pair_totals) * 2 == games:
            state = pentanomial_state(pair_totals)
            elo = state["elo"]
            low = state["elo_ci_low"]
            high = state["elo_ci_high"]
            method = "pentanomial"
        else:
            pct = score_fraction(wins, draws, games)
            elo = elo_from_score(pct)
            low = high = None
            method = "wdl"
        series.append(
            {
                "games": games,
                "elo": elo,
                "elo_low": low,
                "elo_high": high,
                "method": method,
                "chunk_id": chunk.get("id"),
            }
        )
    return series


def elo_chart(series: list[dict[str, Any]]) -> dict[str, Any]:
    width = 720.0
    height = 180.0
    pad = 18.0
    values = [float(point["elo"]) for point in series if point.get("elo") is not None]
    if not values:
        values = [0.0]
    lo = min(min(values), 0.0)
    hi = max(max(values), 0.0)
    if hi - lo < 10.0:
        lo -= 5.0
        hi += 5.0
    margin = 0.1 * (hi - lo)
    lo -= margin
    hi += margin

    def to_y(value: float) -> float:
        return pad + (hi - value) / (hi - lo) * (height - 2 * pad)

    def to_x(index: int, count: int) -> float:
        if count <= 1:
            return width / 2.0
        return pad + index / (count - 1) * (width - 2 * pad)

    points = []
    for index, point in enumerate(series):
        if point.get("elo") is None:
            continue
        points.append(f"{to_x(index, len(series)):.1f},{to_y(float(point['elo'])):.1f}")
    return {
        "width": int(width),
        "height": int(height),
        "points": " ".join(points),
        "zero_y": round(to_y(0.0), 1),
        "has_data": bool(points),
        "min_elo": round(lo + margin, 1),
        "max_elo": round(hi - margin, 1),
    }


def llr_chart(series: list[dict[str, Any]], state: dict[str, Any]) -> dict[str, Any]:
    width = 720.0
    height = 180.0
    pad = 18.0
    lower = float(state["lower"])
    upper = float(state["upper"])
    values = [float(point["llr"]) for point in series]
    lo = min([lower - 0.15 * abs(upper - lower)] + values)
    hi = max([upper + 0.15 * abs(upper - lower)] + values)
    if hi - lo < 1e-6:
        hi = lo + 1.0

    def to_y(value: float) -> float:
        return pad + (hi - value) / (hi - lo) * (height - 2 * pad)

    def to_x(index: int, count: int) -> float:
        if count <= 1:
            return width / 2.0
        return pad + index / (count - 1) * (width - 2 * pad)

    points = []
    for index, point in enumerate(series):
        points.append(f"{to_x(index, len(series)):.1f},{to_y(float(point['llr'])):.1f}")
    return {
        "width": int(width),
        "height": int(height),
        "points": " ".join(points),
        "upper_y": round(to_y(upper), 1),
        "lower_y": round(to_y(lower), 1),
        "zero_y": round(to_y(0.0), 1),
        "has_data": bool(series),
    }
