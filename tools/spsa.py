#!/usr/bin/env python3
"""Config-driven SPSA tuner for UCI spin options.

Reads a JSON config defining spin options with name, min, current, max, and
step, then runs bounded SPSA optimization against a baseline engine through
fastchess or tools/match.py. Each iteration perturbs the current parameter
vector in both directions and evaluates both points against the fixed
baseline. The best evaluated parameter set is written as JSON.

The SPSA math is pure Python and independent of the match runner. An option's
step sets its base perturbation and update unit in engine option units. The
schedules are c_k = c / k^gamma for perturbation and a_k = a / (A + k)^alpha
for updates, with 1-based iteration k. Values stay clamped to min and max and
are rounded to integers when passed to the engine.

Only the Python standard library is required.

Config schema:
  {
    "parameters": [
      {"name": "Move Overhead", "min": 0, "current": 30, "max": 200, "step": 5},
      {"name": "Hash", "min": 1, "current": 16, "max": 128, "step": 8}
    ],
    "spsa": {
      "iterations": 20,
      "seed": 1,
      "a": 2.0,
      "c": 1.0,
      "alpha": 0.602,
      "gamma": 0.101,
      "A": 0.0
    }
  }

A bare list of parameter objects is also accepted. The spsa block is optional
and each field in it has a default. The candidate receives the tuned values;
when the baseline resolves to the same executable it keeps the initial
current values fixed, otherwise baseline options come from --baseline-option.

Examples:
  tools/spsa.py --config tuner.json --engine build/arsenic/arsenic \\
      --baseline build/arsenic/arsenic --runner fastchess --rounds 10
  tools/spsa.py --config tuner.json --engine build/arsenic/arsenic \\
      --runner match --depth 5 --rounds 4 --iterations 5 --output best.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastchess_ab  # noqa: E402
import match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
DEFAULT_ITERATIONS = 10
DEFAULT_SEED = 1
DEFAULT_A = 2.0
DEFAULT_C = 1.0
DEFAULT_ALPHA = 0.602
DEFAULT_GAMMA = 0.101
DEFAULT_A_OFFSET = 0.0
DEFAULT_ROUNDS = 10
DEFAULT_MATCH_SEED = 11
DEFAULT_DEPTH = 5
DEFAULT_OPENINGS = ROOT / "tools" / "openings_random.txt"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Parameter:
    name: str
    minimum: int
    current: int
    maximum: int
    step: int


@dataclass(frozen=True)
class SpsaSettings:
    a: float = DEFAULT_A
    c: float = DEFAULT_C
    alpha: float = DEFAULT_ALPHA
    gamma: float = DEFAULT_GAMMA
    A: float = DEFAULT_A_OFFSET
    iterations: int = DEFAULT_ITERATIONS
    seed: int = DEFAULT_SEED


# ---------------------------------------------------------------------------
# Pure SPSA math
# ---------------------------------------------------------------------------


def clamp(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        raise ValueError("lower bound is greater than upper bound")
    return max(lower, min(upper, value))


def sample_deltas(count: int, rng: random.Random) -> list[int]:
    if count < 1:
        raise ValueError("delta count must be at least 1")
    return [rng.choice((-1, 1)) for _ in range(count)]


def schedules(
    iteration: int,
    *,
    a: float = DEFAULT_A,
    c: float = DEFAULT_C,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    A: float = DEFAULT_A_OFFSET,
) -> tuple[float, float]:
    """Return (a_k, c_k) for 1-based iteration k."""
    if iteration < 1:
        raise ValueError("iteration must be at least 1")
    for name, value in (("a", a), ("c", c), ("alpha", alpha), ("gamma", gamma), ("A", A)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if a <= 0 or c <= 0:
        raise ValueError("a and c must be positive")
    if alpha < 0 or gamma < 0:
        raise ValueError("alpha and gamma must be non-negative")
    if A < 0:
        raise ValueError("A must be non-negative")
    if A + iteration <= 0:
        raise ValueError("A + iteration must be positive")
    c_k = c / (iteration ** gamma)
    a_k = a / ((A + iteration) ** alpha)
    return a_k, c_k


def propose_points(
    theta: list[float],
    deltas: list[int],
    c_k: float,
    scales: list[float],
    lower: list[float],
    upper: list[float],
) -> tuple[list[float], list[float]]:
    if c_k <= 0:
        raise ValueError("c_k must be positive")
    lengths = {len(theta), len(deltas), len(scales), len(lower), len(upper)}
    if len(lengths) != 1:
        raise ValueError("SPSA vectors must have the same length")
    plus: list[float] = []
    minus: list[float] = []
    for value, delta, scale, lo, hi in zip(theta, deltas, scales, lower, upper):
        if delta not in (-1, 1):
            raise ValueError("deltas must be -1 or 1")
        if scale <= 0:
            raise ValueError("scales must be positive")
        if lo > hi:
            raise ValueError("lower bound is greater than upper bound")
        offset = c_k * scale * delta
        plus.append(clamp(value + offset, lo, hi))
        minus.append(clamp(value - offset, lo, hi))
    return plus, minus


def estimate_gradient(
    j_plus: float,
    j_minus: float,
    deltas: list[int],
    c_k: float,
) -> list[float]:
    if c_k <= 0:
        raise ValueError("c_k must be positive")
    if not deltas:
        raise ValueError("deltas must not be empty")
    difference = j_plus - j_minus
    return [difference * delta / (2.0 * c_k) for delta in deltas]


def update_parameters(
    theta: list[float],
    gradient: list[float],
    a_k: float,
    scales: list[float],
    lower: list[float],
    upper: list[float],
    active: list[bool] | None = None,
) -> list[float]:
    lengths = {len(theta), len(gradient), len(scales), len(lower), len(upper)}
    if active is not None:
        lengths.add(len(active))
    if len(lengths) != 1:
        raise ValueError("SPSA vectors must have the same length")
    if a_k < 0:
        raise ValueError("a_k must be non-negative")
    result: list[float] = []
    for index, (value, grad, scale, lo, hi) in enumerate(
        zip(theta, gradient, scales, lower, upper)
    ):
        if lo > hi:
            raise ValueError("lower bound is greater than upper bound")
        if active is not None and not active[index]:
            result.append(value)
        else:
            result.append(clamp(value + a_k * scale * grad, lo, hi))
    return result


def spsa_iteration(
    theta: list[float],
    deltas: list[int],
    j_plus: float,
    j_minus: float,
    iteration: int,
    parameters: list[Parameter],
    settings: SpsaSettings,
) -> tuple[list[float], dict[str, Any]]:
    """Return the updated theta and the math details for one SPSA step."""
    a_k, c_k = schedules(
        iteration,
        a=settings.a,
        c=settings.c,
        alpha=settings.alpha,
        gamma=settings.gamma,
        A=settings.A,
    )
    scales = [float(parameter.step) for parameter in parameters]
    lower = [float(parameter.minimum) for parameter in parameters]
    upper = [float(parameter.maximum) for parameter in parameters]
    plus, minus = propose_points(theta, deltas, c_k, scales, lower, upper)
    gradient = estimate_gradient(j_plus, j_minus, deltas, c_k)
    active = [plus[i] != minus[i] for i in range(len(theta))]
    updated = update_parameters(
        theta, gradient, a_k, scales, lower, upper, active=active
    )
    details = {
        "a_k": a_k,
        "c_k": c_k,
        "gradient": {
            parameter.name: gradient[i] for i, parameter in enumerate(parameters)
        },
    }
    return updated, details


def options_from_theta(
    theta: list[float],
    parameters: list[Parameter],
) -> dict[str, int]:
    if len(theta) != len(parameters):
        raise ValueError("theta and parameters must have the same length")
    options: dict[str, int] = {}
    for value, parameter in zip(theta, parameters):
        rounded = int(round(value))
        rounded = max(parameter.minimum, min(parameter.maximum, rounded))
        options[parameter.name] = rounded
    return options


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def _as_int(value: Any, where: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{where} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ConfigError(f"{where} must be an integer, got {value!r}")


def _as_float(value: Any, where: str, *, positive: bool = False,
              non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{where} must be finite")
    if positive and number <= 0:
        raise ConfigError(f"{where} must be positive")
    if non_negative and number < 0:
        raise ConfigError(f"{where} must be non-negative")
    return number


def parse_parameters(data: Any) -> list[Parameter]:
    if isinstance(data, dict):
        if "parameters" not in data:
            raise ConfigError(
                "config must be a list of parameters or an object with a "
                "'parameters' list"
            )
        raw_parameters = data["parameters"]
    elif isinstance(data, list):
        raw_parameters = data
    else:
        raise ConfigError(
            "config must be a list of parameters or an object with a "
            "'parameters' list"
        )
    if not isinstance(raw_parameters, list) or not raw_parameters:
        raise ConfigError("config must define at least one parameter")
    parameters: list[Parameter] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_parameters):
        where = f"parameter {index + 1}"
        if not isinstance(item, dict):
            raise ConfigError(f"{where} must be an object")
        missing = [
            key for key in ("name", "min", "current", "max", "step")
            if key not in item
        ]
        if missing:
            raise ConfigError(
                f"{where} is missing {', '.join(missing)}"
            )
        raw_name = item["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ConfigError(f"{where} name must be a non-empty string")
        name = raw_name.strip()
        if "=" in name or "\n" in name or "\r" in name:
            raise ConfigError(f"{where} name is invalid: {raw_name!r}")
        key = name.lower()
        if key in seen:
            raise ConfigError(f"duplicate parameter name: {name!r}")
        seen.add(key)
        minimum = _as_int(item["min"], f"parameter {name!r} min")
        current = _as_int(item["current"], f"parameter {name!r} current")
        maximum = _as_int(item["max"], f"parameter {name!r} max")
        step = _as_int(item["step"], f"parameter {name!r} step")
        if minimum >= maximum:
            raise ConfigError(
                f"parameter {name!r}: min must be less than max"
            )
        if not minimum <= current <= maximum:
            raise ConfigError(
                f"parameter {name!r}: current {current} is outside "
                f"[{minimum}, {maximum}]"
            )
        if step <= 0:
            raise ConfigError(f"parameter {name!r}: step must be positive")
        parameters.append(Parameter(name, minimum, current, maximum, step))
    return parameters


def parse_settings(data: Any) -> SpsaSettings:
    if isinstance(data, list):
        data = {}
    if not isinstance(data, dict):
        raise ConfigError("config must be an object or a list of parameters")
    raw_spsa = data.get("spsa", {})
    if not isinstance(raw_spsa, dict):
        raise ConfigError("'spsa' must be an object")
    allowed = {"a", "c", "alpha", "gamma", "A", "iterations", "seed"}
    unknown = sorted(set(raw_spsa) - allowed)
    if unknown:
        raise ConfigError(f"unknown spsa setting(s): {', '.join(unknown)}")
    merged: dict[str, Any] = {}
    for field in ("iterations", "seed"):
        if field in data:
            merged[field] = data[field]
    merged.update(raw_spsa)
    a = _as_float(merged.get("a", DEFAULT_A), "spsa a", positive=True)
    c = _as_float(merged.get("c", DEFAULT_C), "spsa c", positive=True)
    alpha = _as_float(
        merged.get("alpha", DEFAULT_ALPHA), "spsa alpha", non_negative=True
    )
    gamma = _as_float(
        merged.get("gamma", DEFAULT_GAMMA), "spsa gamma", non_negative=True
    )
    a_offset = _as_float(
        merged.get("A", DEFAULT_A_OFFSET), "spsa A", non_negative=True
    )
    iterations = _as_int(
        merged.get("iterations", DEFAULT_ITERATIONS), "spsa iterations"
    )
    if iterations < 1:
        raise ConfigError("spsa iterations must be at least 1")
    seed = _as_int(merged.get("seed", DEFAULT_SEED), "spsa seed")
    if seed < 0:
        raise ConfigError("spsa seed must be non-negative")
    return SpsaSettings(
        a=a,
        c=c,
        alpha=alpha,
        gamma=gamma,
        A=a_offset,
        iterations=iterations,
        seed=seed,
    )


def load_config(path: str) -> tuple[list[Parameter], SpsaSettings]:
    try:
        raw_text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    parameters = parse_parameters(data)
    settings = parse_settings(data)
    return parameters, settings


# ---------------------------------------------------------------------------
# Evaluation helpers and SPSA driver
# ---------------------------------------------------------------------------


def _evaluation_details(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        if "score" not in raw:
            raise ValueError("evaluator result object must include 'score'")
        score = raw["score"]
        info = dict(raw)
    else:
        score = raw
        info = {}
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"evaluator score must be a number, got {score!r}")
    value = float(score)
    if not math.isfinite(value) or value < -1e-9 or value > 1.0 + 1e-9:
        raise ValueError(f"evaluator score must be between 0 and 1, got {value!r}")
    info["score"] = value
    return info


def _history_entry(
    iteration: int,
    kind: str,
    options: dict[str, int],
    info: dict[str, Any],
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "iteration": iteration,
        "kind": kind,
        "score": info["score"],
        "parameters": dict(options),
    }
    for key in ("games", "wins", "losses", "draws", "elo", "elo_margin", "points"):
        if key in info and info[key] is not None:
            entry[key] = info[key]
    return entry


def _format_options(options: dict[str, int]) -> str:
    return ", ".join(f"{name}={value}" for name, value in options.items())


def _log_line(log: Callable[[str], None] | None, text: str) -> None:
    if log is not None:
        log(text)


def run_spsa(
    parameters: list[Parameter],
    evaluator: Callable[[dict[str, int]], Any],
    settings: SpsaSettings,
    *,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if not parameters:
        raise ConfigError("at least one parameter is required")
    theta = [float(parameter.current) for parameter in parameters]
    cache: dict[tuple[tuple[str, int], ...], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    def evaluate(point: list[float]) -> tuple[dict[str, int], dict[str, Any]]:
        options = options_from_theta(point, parameters)
        key = tuple((parameter.name, options[parameter.name]) for parameter in parameters)
        if key not in cache:
            info = _evaluation_details(evaluator(options))
            cache[key] = info
        return options, cache[key]

    initial_options, initial_info = evaluate(theta)
    history.append(
        _history_entry(0, "initial", initial_options, initial_info)
    )
    best_score = initial_info["score"]
    best_options = dict(initial_options)
    best_info = initial_info
    _log_line(
        log,
        f"initial: score {initial_info['score']:.4f} "
        f"({_format_options(initial_options)})",
    )

    rng = random.Random(settings.seed)
    scales = [float(parameter.step) for parameter in parameters]
    lower = [float(parameter.minimum) for parameter in parameters]
    upper = [float(parameter.maximum) for parameter in parameters]

    for iteration in range(1, settings.iterations + 1):
        a_k, c_k = schedules(
            iteration,
            a=settings.a,
            c=settings.c,
            alpha=settings.alpha,
            gamma=settings.gamma,
            A=settings.A,
        )
        deltas = sample_deltas(len(parameters), rng)
        plus_theta, minus_theta = propose_points(
            theta, deltas, c_k, scales, lower, upper
        )
        plus_options, plus_info = evaluate(plus_theta)
        minus_options, minus_info = evaluate(minus_theta)
        history.append(
            _history_entry(iteration, "plus", plus_options, plus_info)
        )
        history.append(
            _history_entry(iteration, "minus", minus_options, minus_info)
        )
        for options, info in ((plus_options, plus_info), (minus_options, minus_info)):
            if info["score"] > best_score:
                best_score = info["score"]
                best_options = dict(options)
                best_info = info
        updated, details = spsa_iteration(
            theta,
            deltas,
            plus_info["score"],
            minus_info["score"],
            iteration,
            parameters,
            settings,
        )
        theta = updated
        update_options = options_from_theta(theta, parameters)
        history.append({
            "iteration": iteration,
            "kind": "update",
            "parameters": update_options,
            "a_k": details["a_k"],
            "c_k": details["c_k"],
            "deltas": {
                parameter.name: deltas[i]
                for i, parameter in enumerate(parameters)
            },
            "gradient": details["gradient"],
        })
        _log_line(
            log,
            f"iteration {iteration}/{settings.iterations}: "
            f"plus {plus_info['score']:.4f}, minus {minus_info['score']:.4f}, "
            f"next ({_format_options(update_options)})",
        )

    best_stats: dict[str, Any] = {}
    for key in ("games", "wins", "losses", "draws", "elo", "elo_margin", "points"):
        if key in best_info and best_info[key] is not None:
            best_stats[key] = best_info[key]
    return {
        "best_parameters": best_options,
        "best_score": best_score,
        "best_stats": best_stats,
        "initial_parameters": initial_options,
        "initial_score": initial_info["score"],
        "final_parameters": options_from_theta(theta, parameters),
        "iterations": settings.iterations,
        "evaluations": len(cache),
        "seed": settings.seed,
        "spsa": {
            "a": settings.a,
            "c": settings.c,
            "alpha": settings.alpha,
            "gamma": settings.gamma,
            "A": settings.A,
        },
        "history": history,
    }


# ---------------------------------------------------------------------------
# Runner evaluators
# ---------------------------------------------------------------------------


def resolve_engine_spec(arg: str) -> match.EngineSpec:
    try:
        return match.resolve_engine(arg)
    except SystemExit as exc:
        message = str(exc)
        if message.startswith("error: "):
            message = message[len("error: "):]
        raise ConfigError(message) from exc


def _same_engine_path(first: str, second: str) -> bool:
    try:
        return os.path.realpath(first) == os.path.realpath(second)
    except OSError:
        return False


def _merge_options(
    base: list[tuple[str, str]],
    extra: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    order: list[str] = []
    values: dict[str, tuple[str, str]] = {}
    for name, value in base + extra:
        key = name.lower()
        if key not in values:
            order.append(key)
        values[key] = (name, value)
    return [values[key] for key in order]


def check_option_conflicts(
    parameters: list[Parameter],
    candidate_options: list[tuple[str, str]],
) -> None:
    tuned = {parameter.name.lower() for parameter in parameters}
    for name, _ in candidate_options:
        if name.lower() in tuned:
            raise ConfigError(
                f"candidate option {name!r} conflicts with a tuned parameter"
            )


def make_engine_pair(
    parameters: list[Parameter],
    candidate_spec: match.EngineSpec,
    baseline_spec: match.EngineSpec,
    candidate_extra: list[tuple[str, str]],
    baseline_extra: list[tuple[str, str]],
) -> tuple[Callable[[dict[str, int]], tuple[list[tuple[str, str]], list[tuple[str, str]]]], Callable[[], None]]:
    check_option_conflicts(parameters, candidate_extra)
    validated_candidate_extra = fastchess_ab.normalize_options(
        candidate_extra, default_hash=None
    )
    validated_baseline_extra = fastchess_ab.normalize_options(
        baseline_extra, default_hash=None
    )
    anchor: list[tuple[str, str]] = []
    if _same_engine_path(candidate_spec.path, baseline_spec.path):
        anchor = [
            (parameter.name, str(parameter.current))
            for parameter in parameters
        ]
    baseline_base = _merge_options(anchor, validated_baseline_extra)
    baseline_name = baseline_spec.label
    candidate_name = candidate_spec.label
    if candidate_name == baseline_name:
        candidate_name, baseline_name = fastchess_ab.unique_engine_names(
            candidate_name, baseline_name
        )

    def build_options(
        options: dict[str, int],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        tuned = [
            (parameter.name, str(options[parameter.name]))
            for parameter in parameters
        ]
        candidate_options = fastchess_ab.normalize_options(
            tuned + validated_candidate_extra, default_hash=fastchess_ab.DEFAULT_HASH
        )
        base_options = fastchess_ab.normalize_options(
            baseline_base, default_hash=fastchess_ab.DEFAULT_HASH
        )
        return candidate_options, base_options

    return build_options, lambda: None


def make_fastchess_evaluator(
    parameters: list[Parameter],
    candidate_spec: match.EngineSpec,
    baseline_spec: match.EngineSpec,
    candidate_extra: list[tuple[str, str]],
    baseline_extra: list[tuple[str, str]],
    *,
    fastchess_path: str | None,
    control: str,
    rounds: int,
    concurrency: int,
    openings: str,
    match_seed: int,
) -> tuple[Callable[[dict[str, int]], dict[str, Any]], Callable[[], None]]:
    fastchess_ab.validate_rounds(rounds)
    fastchess_ab.validate_concurrency(concurrency)
    fastchess_ab.validate_seed(match_seed)
    build_options, _ = make_engine_pair(
        parameters,
        candidate_spec,
        baseline_spec,
        candidate_extra,
        baseline_extra,
    )
    binary = fastchess_ab.resolve_fastchess(fastchess_path)
    epd_path, cleanup_path = fastchess_ab.prepare_openings(openings)
    candidate_name, baseline_name = fastchess_ab.unique_engine_names(
        candidate_spec.label, baseline_spec.label
    )

    def evaluate(options: dict[str, int]) -> dict[str, Any]:
        candidate_options, baseline_options = build_options(options)
        candidate = fastchess_ab.EngineConfig(
            path=candidate_spec.path,
            name=candidate_name,
            options=tuple(candidate_options),
        )
        baseline = fastchess_ab.EngineConfig(
            path=baseline_spec.path,
            name=baseline_name,
            options=tuple(baseline_options),
        )
        command = fastchess_ab.build_command(
            fastchess=binary,
            candidate=candidate,
            baseline=baseline,
            control=control,
            rounds=rounds,
            concurrency=concurrency,
            seed=match_seed,
            epd_path=epd_path,
        )
        proc = fastchess_ab.run_fastchess(command)
        if proc.returncode != 0:
            tail = "\n".join(
                (proc.stderr or proc.stdout).strip().splitlines()[-5:]
            )
            raise fastchess_ab.RunnerError(
                f"fastchess exited with status {proc.returncode}"
                + (f"; last lines:\n{tail}" if tail else "")
            )
        result = fastchess_ab.parse_fastchess_output(
            proc.stdout + "\n" + proc.stderr
        )
        return {
            "score": result.score,
            "points": result.points,
            "games": result.games,
            "wins": result.wins,
            "losses": result.losses,
            "draws": result.draws,
            "elo": result.elo,
            "elo_margin": result.elo_margin,
        }

    def cleanup() -> None:
        fastchess_ab.cleanup_openings(cleanup_path)

    return evaluate, cleanup


_MATCH_GAMES_RE = re.compile(r"^Games:\s*(\d+)", re.MULTILINE)
_MATCH_SCORE_RE = re.compile(
    r"^Score \([^)]*\):\s*([0-9]+(?:\.[0-9]+)?)/(\d+)\s*\(([0-9]+(?:\.[0-9]+)?)%\)",
    re.MULTILINE,
)
_MATCH_WDL_RE = re.compile(
    r"^[^\n]*wins:\s*(\d+),\s*draws:\s*(\d+),\s*[^\n]*wins:\s*(\d+)",
    re.MULTILINE,
)
_MATCH_ELO_RE = re.compile(
    r"^Elo difference \([^)]*\):\s*([+-]?(?:\d+(?:\.\d+)?|inf|nan))",
    re.MULTILINE,
)


def parse_match_output(text: str) -> dict[str, Any]:
    score_matches = list(_MATCH_SCORE_RE.finditer(text))
    if not score_matches:
        tail = "\n".join(text.strip().splitlines()[-5:])
        raise ConfigError(
            "could not parse a match.py summary from output"
            + (f"; last lines:\n{tail}" if tail else "")
        )
    score_match = score_matches[-1]
    points = float(score_match.group(1))
    games = int(score_match.group(2))
    score_pct = float(score_match.group(3))
    if games < 1:
        raise ConfigError("match.py summary reported zero games")
    if points < -1e-9 or points > games + 1e-9:
        raise ConfigError(f"match.py summary points out of range: {points}")
    games_matches = list(_MATCH_GAMES_RE.finditer(text))
    if games_matches:
        reported_games = int(games_matches[-1].group(1))
        if reported_games != games:
            raise ConfigError(
                f"match.py summary games mismatch: {reported_games} vs {games}"
            )
    result: dict[str, Any] = {
        "score": points / games,
        "points": points,
        "games": games,
        "score_pct": score_pct,
    }
    wdl_matches = list(_MATCH_WDL_RE.finditer(text))
    if wdl_matches:
        wins = int(wdl_matches[-1].group(1))
        draws = int(wdl_matches[-1].group(2))
        losses = int(wdl_matches[-1].group(3))
        if wins + draws + losses == games:
            result.update({"wins": wins, "losses": losses, "draws": draws})
    elo_matches = list(_MATCH_ELO_RE.finditer(text))
    if elo_matches:
        try:
            elo = float(elo_matches[-1].group(1))
        except ValueError:
            elo = None
        if elo is not None and math.isfinite(elo):
            result["elo"] = elo
    return result


def validate_match_openings(path: str) -> None:
    if not Path(path).expanduser().is_file():
        raise ConfigError(f"opening file not found: {path}")
    try:
        entries = match.load_openings(path, None)
        if not entries:
            raise match.OpeningError(f"opening file {path}: no openings")
        for entry in entries:
            match.prepare_opening(entry)
    except match.OpeningError as exc:
        raise ConfigError(str(exc)) from exc


def make_match_evaluator(
    parameters: list[Parameter],
    candidate_spec: match.EngineSpec,
    baseline_spec: match.EngineSpec,
    candidate_extra: list[tuple[str, str]],
    baseline_extra: list[tuple[str, str]],
    *,
    control_depth: int | None,
    control_tc: str | None,
    rounds: int,
    concurrency: int,
    openings: str,
    match_seed: int,
) -> tuple[Callable[[dict[str, int]], dict[str, Any]], Callable[[], None]]:
    fastchess_ab.validate_rounds(rounds)
    fastchess_ab.validate_concurrency(concurrency)
    fastchess_ab.validate_seed(match_seed)
    validate_match_openings(openings)
    build_options, _ = make_engine_pair(
        parameters,
        candidate_spec,
        baseline_spec,
        candidate_extra,
        baseline_extra,
    )
    games = rounds * 2

    def evaluate(options: dict[str, int]) -> dict[str, Any]:
        candidate_options, baseline_options = build_options(options)
        command = [
            sys.executable,
            str(TOOLS / "match.py"),
            "--a",
            candidate_spec.path,
            "--b",
            baseline_spec.path,
            "--games",
            str(games),
            "--seed",
            str(match_seed),
            "--parallel",
            str(concurrency),
            "--openings",
            str(Path(openings).expanduser().resolve()),
            "--quiet",
        ]
        if control_tc is not None:
            command.extend(["--a-tc", control_tc, "--b-tc", control_tc])
        else:
            depth = control_depth if control_depth is not None else DEFAULT_DEPTH
            command.extend([
                "--a-depth", str(depth), "--b-depth", str(depth),
            ])
        for name, value in candidate_options:
            command.extend(["--a-option", f"{name}={value}"])
        for name, value in baseline_options:
            command.extend(["--b-option", f"{name}={value}"])
        try:
            proc = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
        except OSError as exc:
            raise fastchess_ab.RunnerError(
                f"failed to run match.py: {exc}"
            ) from exc
        if proc.returncode != 0:
            tail = "\n".join(
                (proc.stderr or proc.stdout).strip().splitlines()[-5:]
            )
            raise fastchess_ab.RunnerError(
                f"match.py exited with status {proc.returncode}"
                + (f"; last lines:\n{tail}" if tail else "")
            )
        return parse_match_output(proc.stdout + "\n" + proc.stderr)

    return evaluate, lambda: None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spsa.py",
        description=(
            "Tune UCI spin options with bounded SPSA against a baseline "
            "engine using fastchess or tools/match.py."
        ),
        epilog=(
            "Config fields per parameter: name, min, current, max, step. "
            "Optional top-level spsa object fields: iterations, seed, a, c, "
            "alpha, gamma, A.\n\n"
            "Examples:\n"
            "  tools/spsa.py --config tuner.json --engine build/arsenic/arsenic "
            "--runner fastchess --rounds 10\n"
            "  tools/spsa.py --config tuner.json --engine build/arsenic/arsenic "
            "--runner match --depth 5 --rounds 4 --iterations 5 "
            "--output best.json\n\n"
            "Each iteration runs two matches, one for the plus perturbation "
            "and one for the minus perturbation; the initial point is "
            "evaluated once first. Progress goes to standard error, and the "
            "best parameter JSON goes to --output or standard output."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="FILE",
        help="JSON config with spin parameter definitions",
    )
    parser.add_argument(
        "--engine",
        required=True,
        metavar="ENGINE",
        help="candidate engine: path, arsenic, ratsbane, or stockfish",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        metavar="ENGINE",
        help="baseline engine (default: same as --engine)",
    )
    parser.add_argument(
        "--runner",
        choices=("fastchess", "match"),
        default="fastchess",
        help="match runner to use (default: fastchess)",
    )
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--depth",
        type=int,
        default=None,
        metavar="N",
        help=f"search depth for both engines in plies (default: {DEFAULT_DEPTH})",
    )
    control.add_argument(
        "--tc",
        default=None,
        metavar="SEC+INC",
        help="clock time control for both engines, for example 5+0.05",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        metavar="N",
        help=(
            "rounds per match; each round plays both colors so one match is "
            f"2N games (default: {DEFAULT_ROUNDS})"
        ),
    )
    parser.add_argument(
        "--concurrency",
        "--parallel",
        dest="concurrency",
        type=int,
        default=fastchess_ab.default_concurrency(),
        metavar="N",
        help=(
            "games to run concurrently per match "
            f"(default: {fastchess_ab.default_concurrency()})"
        ),
    )
    parser.add_argument(
        "--openings",
        default=str(DEFAULT_OPENINGS),
        metavar="FILE",
        help=(
            "opening file or EPD; fastchess converts match files automatically "
            f"(default: {DEFAULT_OPENINGS})"
        ),
    )
    parser.add_argument(
        "--match-seed",
        type=int,
        default=DEFAULT_MATCH_SEED,
        metavar="N",
        help=f"opening seed for each match (default: {DEFAULT_MATCH_SEED})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="override SPSA perturbation seed from the config",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        metavar="N",
        help="override SPSA iteration count from the config",
    )
    parser.add_argument(
        "--candidate-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="fixed UCI option for the candidate engine (repeatable)",
    )
    parser.add_argument(
        "--baseline-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="fixed UCI option for the baseline engine (repeatable)",
    )
    parser.add_argument(
        "--fastchess",
        default=None,
        metavar="PATH",
        help="path to the fastchess binary when --runner fastchess is used",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="write the best parameter JSON to FILE instead of standard output",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress progress lines on standard error",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cleanup: Callable[[], None] = lambda: None
    try:
        parameters, settings = load_config(args.config)
        if args.iterations is not None:
            if args.iterations < 1:
                raise ConfigError("iterations must be at least 1")
            settings = dataclasses.replace(settings, iterations=args.iterations)
        if args.seed is not None:
            if args.seed < 0:
                raise ConfigError("seed must be non-negative")
            settings = dataclasses.replace(settings, seed=args.seed)
        candidate_spec = resolve_engine_spec(args.engine)
        baseline_arg = args.baseline if args.baseline is not None else args.engine
        baseline_spec = resolve_engine_spec(baseline_arg)
        if args.depth is None and args.tc is None:
            control = fastchess_ab.format_control(DEFAULT_DEPTH, None)
            control_depth: int | None = DEFAULT_DEPTH
            control_tc: str | None = None
        else:
            control = fastchess_ab.format_control(args.depth, args.tc)
            control_depth = args.depth
            control_tc = args.tc
        fastchess_ab.validate_rounds(args.rounds)
        fastchess_ab.validate_concurrency(args.concurrency)
        fastchess_ab.validate_seed(args.match_seed)
        candidate_extra = [
            fastchess_ab.parse_option(option) for option in args.candidate_option
        ]
        baseline_extra = [
            fastchess_ab.parse_option(option) for option in args.baseline_option
        ]
        if args.runner == "fastchess":
            evaluator, cleanup = make_fastchess_evaluator(
                parameters,
                candidate_spec,
                baseline_spec,
                candidate_extra,
                baseline_extra,
                fastchess_path=args.fastchess,
                control=control,
                rounds=args.rounds,
                concurrency=args.concurrency,
                openings=args.openings,
                match_seed=args.match_seed,
            )
        else:
            evaluator, cleanup = make_match_evaluator(
                parameters,
                candidate_spec,
                baseline_spec,
                candidate_extra,
                baseline_extra,
                control_depth=control_depth,
                control_tc=control_tc,
                rounds=args.rounds,
                concurrency=args.concurrency,
                openings=args.openings,
                match_seed=args.match_seed,
            )
        log = None if args.quiet else (
            lambda text: print(text, file=sys.stderr, flush=True)
        )
        result = run_spsa(parameters, evaluator, settings, log=log)
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            output_path = Path(args.output)
            try:
                if output_path.parent and not output_path.parent.exists():
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(text, encoding="utf-8")
            except OSError as exc:
                raise ConfigError(
                    f"cannot write output {args.output}: {exc}"
                ) from exc
            print(
                f"Best score: {result['best_score']:.4f} "
                f"({result['best_parameters']})"
            )
            print(f"Wrote best parameters to {args.output}")
        else:
            sys.stdout.write(text)
        return 0
    except (ConfigError, fastchess_ab.RunnerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    finally:
        cleanup()


if __name__ == "__main__":
    sys.exit(main())
