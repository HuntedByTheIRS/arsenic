"""SPRT math and presentation helpers for Trioxide Test."""

from __future__ import annotations

import math
from typing import Any, Iterable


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


def sprt_bounds(sprt_config: dict[str, Any]) -> tuple[float, float, float, float]:
    elo0 = float(sprt_config["elo0"])
    elo1 = float(sprt_config["elo1"])
    alpha = float(sprt_config["alpha"])
    beta = float(sprt_config["beta"])
    return elo0, elo1, alpha, beta


def sprt_state(
    sprt_config: dict[str, Any], wins: int, draws: int, losses: int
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
    return {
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
