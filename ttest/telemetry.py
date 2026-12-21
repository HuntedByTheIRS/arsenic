"""Parsing and comparison helpers for engine benchstats telemetry."""

from __future__ import annotations

import re
from typing import Any

COUNTER_KEYS = (
    "nodes",
    "quiescence_nodes",
    "tt_probes",
    "tt_hits",
    "tt_cutoffs",
    "cutoffs",
    "first_move_cutoffs",
    "null_move_attempts",
    "null_move_successes",
    "reverse_futility_attempts",
    "reverse_futility_successes",
    "probcut_attempts",
    "probcut_successes",
    "late_move_pruning_attempts",
    "late_move_pruning_successes",
    "futility_attempts",
    "futility_successes",
    "lmr_reductions",
    "lmr_researches",
    "qsearch_stand_pat_cutoffs",
    "qsearch_delta_prunes",
    "singular_attempts",
    "singular_successes",
)

RATE_KEYS = (
    "tt_hit_rate",
    "cutoff_rate",
    "first_move_cutoff_rate",
    "null_move_success_rate",
    "reverse_futility_success_rate",
    "probcut_success_rate",
    "late_move_pruning_success_rate",
    "futility_success_rate",
    "singular_success_rate",
    "lmr_research_rate",
)

POSITION_RE = re.compile(
    r"^info string benchstats (\d+)/(\d+) depth (\d+) (.*)$"
)
SUMMARY_RE = re.compile(
    r"^info string benchstats summary positions (\d+) depth (\d+) (.*)$"
)


def _parse_counters(text: str) -> dict[str, int]:
    tokens = text.split()
    if len(tokens) % 2 != 0:
        raise ValueError("benchstat counters must be key value pairs")
    counters: dict[str, int] = {}
    for index in range(0, len(tokens), 2):
        key = tokens[index]
        try:
            value = int(tokens[index + 1])
        except ValueError as error:
            raise ValueError(f"invalid benchstat value for {key}") from error
        counters[key] = value
    return counters


def parse_benchstats(text: str) -> dict[str, Any]:
    """Parse `benchstats` output into per-position and summary counters."""
    positions: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        summary_match = SUMMARY_RE.match(line)
        if summary_match:
            summary = {
                "positions": int(summary_match.group(1)),
                "depth": int(summary_match.group(2)),
                "counters": _parse_counters(summary_match.group(3)),
            }
            continue
        position_match = POSITION_RE.match(line)
        if position_match:
            positions.append(
                {
                    "index": int(position_match.group(1)),
                    "total": int(position_match.group(2)),
                    "depth": int(position_match.group(3)),
                    "counters": _parse_counters(position_match.group(4)),
                }
            )
    if summary is None:
        raise ValueError("benchstats summary line was not found")
    return {
        "summary": summary,
        "positions": positions,
        "positions_count": len(positions),
        "depth": int(summary["depth"]),
    }


def normalize_summary(raw: Any) -> dict[str, int]:
    if isinstance(raw, dict) and "counters" in raw and isinstance(raw["counters"], dict):
        raw = raw["counters"]
    if isinstance(raw, dict) and "summary" in raw and isinstance(raw["summary"], dict):
        raw = raw["summary"]
        if "counters" in raw and isinstance(raw["counters"], dict):
            raw = raw["counters"]
    if not isinstance(raw, dict):
        raise ValueError("telemetry summary must be an object of counters")
    result: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(value, bool):
            raise ValueError(f"telemetry counter {key} must be an integer")
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"telemetry counter {key} must be an integer") from error
        if number < 0:
            raise ValueError(f"telemetry counter {key} cannot be negative")
        result[str(key)] = number
    if not result:
        raise ValueError("telemetry summary is empty")
    return result


def telemetry_rates(counters: dict[str, Any]) -> dict[str, float | None]:
    def ratio(numerator: str, denominator: str) -> float | None:
        top = int(counters.get(numerator, 0))
        bottom = int(counters.get(denominator, 0))
        if bottom <= 0:
            return None
        return top / bottom

    return {
        "tt_hit_rate": ratio("tt_hits", "tt_probes"),
        "cutoff_rate": ratio("cutoffs", "nodes"),
        "first_move_cutoff_rate": ratio("first_move_cutoffs", "cutoffs"),
        "null_move_success_rate": ratio(
            "null_move_successes", "null_move_attempts"
        ),
        "reverse_futility_success_rate": ratio(
            "reverse_futility_successes", "reverse_futility_attempts"
        ),
        "probcut_success_rate": ratio("probcut_successes", "probcut_attempts"),
        "late_move_pruning_success_rate": ratio(
            "late_move_pruning_successes", "late_move_pruning_attempts"
        ),
        "futility_success_rate": ratio("futility_successes", "futility_attempts"),
        "singular_success_rate": ratio(
            "singular_successes", "singular_attempts"
        ),
        "lmr_research_rate": ratio("lmr_researches", "lmr_reductions"),
    }


def compare_telemetry(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    base = normalize_summary(baseline)
    cand = normalize_summary(candidate)
    counters: dict[str, dict[str, Any]] = {}
    for key in sorted(set(base) | set(cand)):
        base_value = base.get(key)
        cand_value = cand.get(key)
        delta = (
            cand_value - base_value
            if base_value is not None and cand_value is not None
            else None
        )
        pct = (
            delta / base_value * 100.0
            if delta is not None and base_value not in (None, 0)
            else None
        )
        counters[key] = {
            "baseline": base_value,
            "candidate": cand_value,
            "delta": delta,
            "pct": pct,
        }
    base_rates = telemetry_rates(base)
    cand_rates = telemetry_rates(cand)
    rates: dict[str, dict[str, Any]] = {}
    for key in RATE_KEYS:
        base_value = base_rates.get(key)
        cand_value = cand_rates.get(key)
        rates[key] = {
            "baseline": base_value,
            "candidate": cand_value,
            "delta": (
                cand_value - base_value
                if base_value is not None and cand_value is not None
                else None
            ),
        }
    return {
        "baseline": base,
        "candidate": cand,
        "counters": counters,
        "rates": rates,
    }
