#!/usr/bin/env python3
"""Reusable STC/LTC SPRT strength gate built on tools/match.py.

The gate runs a paired match (each opening is played twice with colors
swapped), parses each game result, and reports pentanomial pair statistics,
a pentanomial SPRT, and Elo with confidence intervals. The verdict is accept,
reject, or continue. Accept uses the SPRT upper bound or a confidence interval
whose lower endpoint is above zero. Reject uses the SPRT lower bound or a
confidence interval whose upper endpoint is at or below zero. Anything else
is continue. The process exits 0 on accept, 1 on reject, 2 on continue, and 3
on a runner, ladder, or argument error.

Only the Python standard library is required. Everything is delegated to
tools/match.py, including engine resolution and clock management.

Examples:
  tools/gate.py --a build/arsenic/arsenic --b ladder:arsenic-previous \\
      --preset stc --pairs 20 --report build/gate.json
  tools/gate.py --a build/arsenic/arsenic --b ladder:stockfish-2400 \\
      --preset ltc --pairs 10 --a-option EvalFile=build/nnue/v5.nnue
  tools/gate.py --list-ladder
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import match  # noqa: E402

DEFAULT_LADDER = TOOLS / "ladder.json"

PRESETS = {
    "stc": {
        "tc": "10+0.1",
        "pairs": 100,
        "openings": str(TOOLS / "openings_random.txt"),
        "elo0": 0.0,
        "elo1": 5.0,
    },
    "ltc": {
        "tc": "60+0.6",
        "pairs": 50,
        "openings": str(TOOLS / "openings_random.txt"),
        "elo0": 0.0,
        "elo1": 5.0,
    },
}

ACCEPT = 0
REJECT = 1
CONTINUE = 2
ERROR = 3

EXIT_CODES = {"accept": ACCEPT, "reject": REJECT, "continue": CONTINUE}

PAIR_LABELS = ("0-2", "0.5-1.5", "1-1", "1.5-0.5", "2-0")
PAIR_SCORES = (0.0, 0.5, 1.0, 1.5, 2.0)

GAME_LINE = re.compile(r"^game\s+(\d+):.*\|\s*(1-0|0-1|1/2-1/2)\s")


class GateError(Exception):
    pass


# ---------------------------------------------------------------------------
# Engine ladder
# ---------------------------------------------------------------------------


def load_ladder(path: str | os.PathLike | None = None) -> dict:
    ladder_path = Path(path) if path is not None else DEFAULT_LADDER
    try:
        text = ladder_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateError(f"cannot read ladder file {ladder_path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GateError(f"invalid JSON in ladder file {ladder_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("rungs"), list):
        raise GateError(f"ladder file {ladder_path} must have a 'rungs' list")
    seen = set()
    for index, rung in enumerate(data["rungs"]):
        if not isinstance(rung, dict):
            raise GateError(f"ladder rung {index} is not an object")
        name = rung.get("name")
        engine = rung.get("engine")
        if not isinstance(name, str) or not name.strip():
            raise GateError(f"ladder rung {index} is missing a name")
        if name in seen:
            raise GateError(f"duplicate ladder rung name: {name}")
        if not isinstance(engine, str) or not engine.strip():
            raise GateError(f"ladder rung {name} is missing an engine")
        options = rung.get("options")
        if options is not None and not isinstance(options, dict):
            raise GateError(f"ladder rung {name} options must be an object")
        if options:
            for key, value in options.items():
                if not isinstance(key, str) or not key.strip():
                    raise GateError(f"ladder rung {name} has an empty option name")
                if not isinstance(value, (str, int, float, bool)):
                    raise GateError(
                        f"ladder rung {name} option {key} must be a scalar"
                    )
        seen.add(name)
    return data


def find_rung(ladder: dict, name: str) -> dict:
    for rung in ladder["rungs"]:
        if rung["name"] == name:
            return rung
    names = ", ".join(rung["name"] for rung in ladder["rungs"]) or "(none)"
    raise GateError(f"unknown ladder rung {name!r}; available rungs: {names}")


def rung_engine_arg(rung: dict) -> str:
    env_name = rung.get("env")
    if isinstance(env_name, str) and env_name:
        override = os.environ.get(env_name)
        if override:
            return override
    return str(rung["engine"])


def probe_engine(spec: str) -> tuple[bool, str | None, str | None]:
    try:
        resolved = match.resolve_engine(spec)
    except SystemExit as exc:
        return False, None, str(exc)
    return True, resolved.path, None


def rung_status(rung: dict) -> dict:
    engine_arg = rung_engine_arg(rung)
    present, path, error = probe_engine(engine_arg)
    env_name = rung.get("env")
    return {
        "name": rung["name"],
        "kind": rung.get("kind", "custom"),
        "engine": engine_arg,
        "env": env_name if isinstance(env_name, str) else None,
        "present": present,
        "path": path,
        "error": error,
        "description": rung.get("description", ""),
    }


def list_ladder_text(ladder: dict) -> str:
    lines = ["Opponent ladder:"]
    for rung in ladder["rungs"]:
        status = rung_status(rung)
        if status["present"]:
            detail = status["path"]
        else:
            detail = f"missing ({status['error']})"
            if status["env"]:
                detail += f"; set {status['env']} to override"
        lines.append(f"  {status['name']}: {detail}")
        if status["description"]:
            lines.append(f"    {status['description']}")
    return "\n".join(lines)


def parse_option_text(text: str) -> tuple[str, str]:
    try:
        return match.parse_option(text)
    except SystemExit as exc:
        raise GateError(str(exc)) from exc


def merge_options(
    base_options: list[tuple[str, str]] | dict,
    extra_options: list[str],
) -> list[tuple[str, str]]:
    merged: dict[str, tuple[str, str]] = {}
    if isinstance(base_options, dict):
        base_pairs = [
            (str(name), str(value).lower() if isinstance(value, bool) else str(value))
            for name, value in base_options.items()
        ]
    else:
        base_pairs = list(base_options)
    for name, value in base_pairs:
        merged[name.lower()] = (name, value)
    for text in extra_options:
        name, value = parse_option_text(text)
        merged[name.lower()] = (name, value)
    return [merged[key] for key in sorted(merged)]


def resolve_side(
    spec: str,
    ladder: dict,
    cli_options: list[str],
    role: str,
) -> dict:
    if spec.startswith("ladder:"):
        rung_name = spec[len("ladder:") :]
        rung = find_rung(ladder, rung_name)
        engine_spec = rung_engine_arg(rung)
        present, path, error = probe_engine(engine_spec)
        if not present:
            detail = error or "binary not found"
            raise GateError(
                f"ladder rung {rung_name!r} skipped for {role}: {detail}; "
                "the gate never installs engines"
            )
        options = merge_options(rung.get("options", {}) or {}, cli_options)
        return {
            "spec": spec,
            "ladder_rung": rung_name,
            "kind": rung.get("kind", "custom"),
            "engine": engine_spec,
            "path": path,
            "options": options,
            "description": rung.get("description", ""),
        }
    present, path, error = probe_engine(spec)
    if not present:
        raise GateError(error or f"engine not found: {spec}")
    options = merge_options([], cli_options)
    return {
        "spec": spec,
        "ladder_rung": None,
        "kind": "custom",
        "engine": spec,
        "path": path,
        "options": options,
        "description": "",
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def game_score(winner: str | None) -> float:
    if winner == "A":
        return 1.0
    if winner == "B":
        return 0.0
    return 0.5


def parse_match_results(output: str) -> list[dict]:
    results = []
    for line in output.splitlines():
        found = GAME_LINE.match(line)
        if found is None:
            continue
        game_no = int(found.group(1))
        pgn_result = found.group(2)
        if pgn_result == "1/2-1/2":
            winner = None
        elif pgn_result == "1-0":
            winner = "A" if game_no % 2 == 1 else "B"
        else:
            winner = "B" if game_no % 2 == 1 else "A"
        results.append({"game": game_no, "winner": winner, "result": pgn_result})
    results.sort(key=lambda item: item["game"])
    return results


def pair_scores(results: list[dict]) -> list[float]:
    ordered = sorted(results, key=lambda item: int(item["game"]))
    if len(ordered) % 2 != 0:
        raise GateError(f"expected an even number of games, got {len(ordered)}")
    scores = []
    for index in range(0, len(ordered), 2):
        first, second = ordered[index], ordered[index + 1]
        if int(first["game"]) + 1 != int(second["game"]):
            raise GateError(
                "games are not consecutive pairs: "
                f"{first['game']} and {second['game']}"
            )
        score = game_score(first["winner"]) + game_score(second["winner"])
        if score not in PAIR_SCORES:
            raise GateError(f"unexpected pair score {score}")
        scores.append(score)
    return scores


def pentanomial_counts(scores: list[float]) -> list[int]:
    counts = [0, 0, 0, 0, 0]
    for score in scores:
        index = int(round(score * 2))
        if not 0 <= index <= 4 or PAIR_SCORES[index] != score:
            raise GateError(f"unexpected pair score {score}")
        counts[index] += 1
    return counts


def pentanomial_variance(counts: list[int]) -> float | None:
    pairs = sum(counts)
    if pairs < 2:
        return None
    mean = sum(count * score for count, score in zip(counts, PAIR_SCORES)) / pairs
    total = sum(
        count * (score - mean) ** 2 for count, score in zip(counts, PAIR_SCORES)
    )
    return total / (pairs - 1)


def elo_to_prob(elo: float, draw_elo: float) -> tuple[float, float, float]:
    pwin = 1.0 / (1.0 + 10.0 ** ((draw_elo - elo) / 400.0))
    ploss = 1.0 / (1.0 + 10.0 ** ((draw_elo + elo) / 400.0))
    pdraw = max(0.0, 1.0 - pwin - ploss)
    return pwin, pdraw, ploss


def draw_elo_from_rate(draw_rate: float) -> float:
    if draw_rate <= 0.0:
        return 0.0
    rate = min(draw_rate, 0.999999)
    return 400.0 * math.log10((1.0 + rate) / (1.0 - rate))


def pair_probabilities(elo: float, draw_elo: float) -> list[float]:
    pwin, pdraw, ploss = elo_to_prob(elo, draw_elo)
    return [
        ploss * ploss,
        2.0 * ploss * pdraw,
        pdraw * pdraw + 2.0 * pwin * ploss,
        2.0 * pwin * pdraw,
        pwin * pwin,
    ]


class PentanomialSprt:
    """SPRT on pentanomial pair outcomes with a shared drawElo parameter."""

    def __init__(
        self,
        elo0: float,
        elo1: float,
        alpha: float = 0.05,
        beta: float = 0.05,
        draw_elo: float = 0.0,
    ) -> None:
        if not (math.isfinite(elo0) and math.isfinite(elo1)):
            raise GateError("SPRT Elo bounds must be finite")
        if elo0 >= elo1:
            raise GateError("SPRT requires elo0 < elo1")
        if not (0.0 < alpha < 1.0):
            raise GateError("SPRT alpha must be between 0 and 1")
        if not (0.0 < beta < 1.0):
            raise GateError("SPRT beta must be between 0 and 1")
        if not math.isfinite(draw_elo) or draw_elo < 0.0:
            raise GateError("SPRT drawElo must be finite and non-negative")
        self.elo0 = float(elo0)
        self.elo1 = float(elo1)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.draw_elo = float(draw_elo)
        self.p0 = pair_probabilities(self.elo0, self.draw_elo)
        self.p1 = pair_probabilities(self.elo1, self.draw_elo)
        self.lower = math.log(self.beta / (1.0 - self.alpha))
        self.upper = math.log((1.0 - self.beta) / self.alpha)

    def llr(self, counts: list[int]) -> float:
        if len(counts) != 5:
            raise GateError("pentanomial counts must have five entries")
        if any(count < 0 for count in counts):
            raise GateError("pentanomial counts must be non-negative")
        total = 0.0
        for index, count in enumerate(counts):
            if count == 0:
                continue
            p0 = self.p0[index]
            p1 = self.p1[index]
            if p0 <= 0.0:
                return math.inf
            if p1 <= 0.0:
                return -math.inf
            total += count * math.log(p1 / p0)
        return total

    def decision_for_llr(self, llr: float) -> str:
        if llr >= self.upper:
            return "accept_h1"
        if llr <= self.lower:
            return "accept_h0"
        return "continue"

    def report(self, counts: list[int]) -> dict:
        llr = self.llr(counts)
        decision = self.decision_for_llr(llr)
        return {
            "decision": decision,
            "pairs": sum(counts),
            "llr": llr,
            "lower": self.lower,
            "upper": self.upper,
            "elo0": self.elo0,
            "elo1": self.elo1,
            "alpha": self.alpha,
            "beta": self.beta,
            "draw_elo": self.draw_elo,
            "pair_probabilities_h0": self.p0,
            "pair_probabilities_h1": self.p1,
        }


def elo_interval(
    score_lo: float, score_hi: float
) -> tuple[float | None, float | None]:
    lo_elo = None if score_lo <= 0.0 else match.elo_from_score(score_lo)
    hi_elo = None if score_hi >= 1.0 else match.elo_from_score(score_hi)
    return lo_elo, hi_elo


def score_statistics(
    results: list[dict],
    confidence: float = 0.95,
) -> dict:
    if not results:
        raise GateError("no game results to summarize")
    games = len(results)
    wins = sum(1 for result in results if result["winner"] == "A")
    losses = sum(1 for result in results if result["winner"] == "B")
    draws = games - wins - losses
    score = wins + 0.5 * draws
    score_fraction = score / games
    elo = match.elo_from_score(score_fraction)
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    wilson_lo, wilson_hi = match.wilson_interval(score_fraction, games, z)

    scores = pair_scores(results)
    counts = pentanomial_counts(scores)
    pairs = len(scores)
    variance = pentanomial_variance(counts)
    mean_pair = statistics.fmean(scores) if scores else 0.0
    if variance is not None:
        se_score = math.sqrt(variance / (4.0 * pairs))
        pent_lo = max(0.0, score_fraction - z * se_score)
        pent_hi = min(1.0, score_fraction + z * se_score)
    else:
        pent_lo = None
        pent_hi = None

    if pent_lo is not None and pent_hi is not None:
        score_lo, score_hi = pent_lo, pent_hi
        interval_kind = "pentanomial"
    else:
        score_lo, score_hi = wilson_lo, wilson_hi
        interval_kind = "wilson"

    elo_lo, elo_hi = elo_interval(score_lo, score_hi)
    elo_wilson_lo, elo_wilson_hi = elo_interval(wilson_lo, wilson_hi)
    margin = None
    if elo is not None and elo_lo is not None and elo_hi is not None:
        margin = max(abs(elo - elo_lo), abs(elo_hi - elo))

    return {
        "games": games,
        "pairs": pairs,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score,
        "score_fraction": score_fraction,
        "elo": elo,
        "elo_margin": margin,
        "confidence": confidence,
        "interval_kind": interval_kind,
        "score_ci": [score_lo, score_hi],
        "elo_ci": [elo_lo, elo_hi],
        "score_ci_pentanomial": (
            [pent_lo, pent_hi] if pent_lo is not None and pent_hi is not None else None
        ),
        "elo_ci_pentanomial": (
            list(elo_interval(pent_lo, pent_hi))
            if pent_lo is not None and pent_hi is not None
            else None
        ),
        "score_ci_wilson": [wilson_lo, wilson_hi],
        "elo_ci_wilson": [elo_wilson_lo, elo_wilson_hi],
        "pair_scores": scores,
        "pair_counts": counts,
        "mean_pair_score": mean_pair,
        "pair_variance": variance,
        "draw_rate": draws / games,
    }


def decide_verdict(
    sprt_decision: str,
    score_lo: float,
    score_hi: float,
) -> tuple[str, str]:
    if sprt_decision == "accept_h1":
        return "accept", "SPRT accepted H1"
    if score_lo > 0.5:
        return "accept", f"score CI lower bound {score_lo:.4f} is above 0.5 (positive Elo)"
    if sprt_decision == "accept_h0":
        return "reject", "SPRT accepted H0"
    if score_hi < 0.5:
        return "reject", f"score CI upper bound {score_hi:.4f} is below 0.5 (negative Elo)"
    return "continue", "SPRT is between its bounds and the score CI spans 0.5"


# ---------------------------------------------------------------------------
# Match execution
# ---------------------------------------------------------------------------


def build_match_argv(
    side_a: dict,
    side_b: dict,
    pairs: int,
    tc: str,
    openings: str,
    seed: int,
    parallel: int,
    confidence: float,
    max_moves: int | None = None,
    pgn: str | None = None,
) -> list[str]:
    argv = [
        sys.executable,
        str(TOOLS / "match.py"),
        "--a",
        side_a["path"],
        "--b",
        side_b["path"],
        "--games",
        str(2 * pairs),
        "--a-tc",
        tc,
        "--b-tc",
        tc,
        "--openings",
        openings,
        "--seed",
        str(seed),
        "--parallel",
        str(parallel),
        "--confidence",
        str(confidence),
    ]
    if max_moves is not None:
        argv += ["--max-moves", str(max_moves)]
    if pgn:
        argv += ["--pgn", pgn]
    for name, value in side_a["options"]:
        argv += ["--a-option", f"{name}={value}"]
    for name, value in side_b["options"]:
        argv += ["--b-option", f"{name}={value}"]
    return argv


def run_match(
    argv: list[str],
    expected_games: int,
    show_games: bool = False,
) -> tuple[list[dict], str]:
    print(
        f"Running {expected_games} games ({expected_games // 2} pairs) through tools/match.py...",
        file=sys.stderr,
        flush=True,
    )
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise GateError(f"failed to run tools/match.py: {exc}") from exc
    if show_games and proc.stdout:
        print(proc.stdout, end="")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise GateError(
            f"tools/match.py exited with status {proc.returncode}: {detail}"
        )
    results = parse_match_results(proc.stdout)
    if len(results) != expected_games:
        tail = "\n".join(proc.stdout.splitlines()[-5:])
        raise GateError(
            f"expected {expected_games} game results, parsed {len(results)}; "
            f"last match output:\n{tail}"
        )
    return results, proc.stdout


# ---------------------------------------------------------------------------
# Human summary
# ---------------------------------------------------------------------------


def _fmt_elo(value: float | None, unbounded: str = "unbounded") -> str:
    if value is None:
        return unbounded
    return f"{value:+.1f}"


def _fmt_bound(value: float | None, positive: bool) -> str:
    if value is None:
        return "+inf" if positive else "-inf"
    return f"{value:+.1f}"


def format_options(options: list[tuple[str, str]]) -> str:
    if not options:
        return ""
    return " [" + ", ".join(f"{name}={value}" for name, value in options) + "]"


def format_summary(
    report: dict,
    report_path: str | None = None,
) -> str:
    results = report["results"]
    sprt = report["sprt"]
    engines = report["engines"]
    confidence = results["confidence"]
    conf_pct = f"{confidence * 100:g}%"
    elo_lo, elo_hi = results["elo_ci"]
    lines = [
        f"Strength gate: {report['preset']} preset (tc {report['time_control']})",
        (
            f"A (candidate): {engines['a']['spec']} -> {engines['a']['path']}"
            f"{format_options(engines['a']['options'])}"
        ),
        (
            f"B (baseline): {engines['b']['spec']} -> {engines['b']['path']}"
            f"{format_options(engines['b']['options'])}"
        ),
        (
            f"Openings: {report['openings']} (seed {report['seed']}); "
            f"games: {results['games']} ({results['pairs']} pairs); "
            f"parallel: {report['parallel']}"
        ),
        (
            f"A: wins {results['wins']}, draws {results['draws']}, "
            f"losses {results['losses']}; score {results['score_fraction'] * 100:.1f}% "
            f"({results['score']:g}/{results['games']})"
        ),
        (
            f"Elo (A - B, 400 scale): {_fmt_elo(results['elo'])} "
            f"({conf_pct} CI {_fmt_bound(elo_lo, False)} to {_fmt_bound(elo_hi, True)}, "
            f"margin {_fmt_elo(results['elo_margin'], 'unbounded')})"
        ),
    ]
    counts = results["pair_counts"]
    pair_parts = [
        f"{label}: {count}" for label, count in zip(PAIR_LABELS, counts)
    ]
    lines.append(f"Pair results: {', '.join(pair_parts)}")
    decision_text = {
        "accept_h1": "accept H1",
        "accept_h0": "accept H0",
        "continue": "continue",
    }[sprt["decision"]]
    if sprt["decision"] == "accept_h1":
        relation = f"LLR {sprt['llr']:+.2f} >= upper {sprt['upper']:+.2f}"
    elif sprt["decision"] == "accept_h0":
        relation = f"LLR {sprt['llr']:+.2f} <= lower {sprt['lower']:+.2f}"
    else:
        relation = (
            f"LLR {sprt['llr']:+.2f} within [{sprt['lower']:+.2f}, {sprt['upper']:+.2f}]"
        )
    lines.append(
        f"SPRT (pentanomial): {decision_text} after {sprt['pairs']} pairs "
        f"({relation}; elo0={sprt['elo0']:g}, elo1={sprt['elo1']:g}, "
        f"alpha={sprt['alpha']:g}, beta={sprt['beta']:g}, "
        f"drawElo={sprt['draw_elo']:.1f})"
    )
    lines.append(
        f"Verdict: {report['verdict'].upper()} ({report['verdict_reason']}; "
        f"exit code {report['exit_code']})"
    )
    lines.append(f"Elapsed: {report['elapsed_seconds']:.1f}s")
    if report_path:
        lines.append(f"Report: {report_path}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_parallel() -> int:
    # Each concurrent game runs two engines. Two games keep the process count
    # at four engines by default.
    return max(1, min(2, os.cpu_count() or 1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gate.py",
        description=(
            "Run a paired STC or LTC match through tools/match.py and decide "
            "accept, reject, or continue with a pentanomial SPRT and Elo "
            "confidence intervals."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Engines: an executable path, `arsenic` or `ratsbane` (release "
            "binary under build/), `stockfish`, or `ladder:NAME` for a rung in "
            "tools/ladder.json. Use `--a-option` and `--b-option` for UCI "
            "options such as EvalFile=/path/to/net.nnue or Hash=64.\n\n"
            "Presets: stc is tc 10+0.1 with tools/openings_random.txt and 100 "
            "pairs; ltc is tc 60+0.6 with tools/openings_random.txt and 50 "
            "pairs. --tc, --openings, and --pairs override preset values.\n\n"
            "Exit codes: 0 accept, 1 reject, 2 continue, 3 error.\n\n"
            "Examples:\n"
            "  tools/gate.py --a build/arsenic/arsenic --b ladder:arsenic-previous \\\n"
            "      --preset stc --pairs 20 --report build/gate.json\n"
            "  tools/gate.py --a build/arsenic/arsenic --b ladder:stockfish-2400 \\\n"
            "      --preset ltc --pairs 10 --a-option EvalFile=build/nnue/v5.nnue\n"
            "  tools/gate.py --list-ladder"
        ),
    )
    parser.add_argument(
        "--a",
        "--candidate",
        dest="a",
        metavar="ENGINE",
        help="candidate engine (A): path, alias, or ladder:NAME",
    )
    parser.add_argument(
        "--b",
        "--baseline",
        dest="b",
        metavar="ENGINE",
        help="baseline engine (B): path, alias, or ladder:NAME",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="stc",
        help="STC or LTC preset (default: stc)",
    )
    parser.add_argument(
        "--tc",
        metavar="SEC+INC",
        help="override preset time control for both engines",
    )
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument(
        "--pairs",
        type=int,
        default=None,
        help="number of paired openings, two games each (default: preset)",
    )
    counts.add_argument(
        "--games",
        type=int,
        default=None,
        help="total games, must be even (alternative to --pairs)",
    )
    parser.add_argument(
        "--openings",
        metavar="FILE",
        help="opening file passed to tools/match.py (default: preset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="opening shuffle seed (default: 11)",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=default_parallel(),
        help=f"concurrent games, two engines each (default: {default_parallel()})",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        metavar="LEVEL",
        help="confidence level for Elo intervals (default: 0.95)",
    )
    parser.add_argument(
        "--elo0",
        type=float,
        default=None,
        metavar="ELO",
        help="SPRT H0 Elo bound (default: preset, 0)",
    )
    parser.add_argument(
        "--elo1",
        type=float,
        default=None,
        metavar="ELO",
        help="SPRT H1 Elo bound (default: preset, 5)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        metavar="VALUE",
        help="SPRT false positive rate (default: 0.05)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.05,
        metavar="VALUE",
        help="SPRT false negative rate (default: 0.05)",
    )
    parser.add_argument(
        "--draw-elo",
        type=float,
        default=None,
        metavar="ELO",
        help="pentanomial drawElo value (default: estimated from draw rate)",
    )
    parser.add_argument(
        "--a-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for engine A (repeatable)",
    )
    parser.add_argument(
        "--b-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for engine B (repeatable)",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=None,
        metavar="N",
        help="draw adjudication move limit passed to tools/match.py",
    )
    parser.add_argument("--pgn", metavar="FILE", help="write games in PGN format to FILE")
    parser.add_argument(
        "--report",
        metavar="FILE",
        default="gate-report.json",
        help="write the JSON report to FILE (default: gate-report.json)",
    )
    parser.add_argument(
        "--ladder",
        metavar="FILE",
        default=str(DEFAULT_LADDER),
        help=f"ladder file (default: {DEFAULT_LADDER})",
    )
    parser.add_argument(
        "--list-ladder",
        action="store_true",
        help="print ladder rungs with availability and exit",
    )
    parser.add_argument(
        "--show-games",
        action="store_true",
        help="print match.py per-game lines after the match",
    )
    return parser


def build_report(
    preset: str,
    side_a: dict,
    side_b: dict,
    pairs: int,
    tc: str,
    openings: str,
    seed: int,
    parallel: int,
    confidence: float,
    results: list[dict],
    stats: dict,
    sprt: dict,
    verdict: str,
    verdict_reason: str,
    elapsed: float,
    match_argv: list[str],
) -> dict:
    exit_code = EXIT_CODES[verdict]
    return {
        "format": "arsenic-gate-report",
        "version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "preset": preset,
        "time_control": tc,
        "openings": openings,
        "seed": seed,
        "parallel": parallel,
        "pairs": pairs,
        "engines": {
            "a": {
                "spec": side_a["spec"],
                "ladder_rung": side_a["ladder_rung"],
                "kind": side_a["kind"],
                "path": side_a["path"],
                "options": [list(item) for item in side_a["options"]],
            },
            "b": {
                "spec": side_b["spec"],
                "ladder_rung": side_b["ladder_rung"],
                "kind": side_b["kind"],
                "path": side_b["path"],
                "options": [list(item) for item in side_b["options"]],
            },
        },
        "match": {
            "command": match_argv,
            "confidence": confidence,
        },
        "results": {
            "games": stats["games"],
            "pairs": stats["pairs"],
            "wins": stats["wins"],
            "draws": stats["draws"],
            "losses": stats["losses"],
            "score": stats["score"],
            "score_fraction": stats["score_fraction"],
            "elo": stats["elo"],
            "elo_margin": stats["elo_margin"],
            "confidence": stats["confidence"],
            "interval_kind": stats["interval_kind"],
            "score_ci": stats["score_ci"],
            "elo_ci": stats["elo_ci"],
            "score_ci_pentanomial": stats["score_ci_pentanomial"],
            "elo_ci_pentanomial": stats["elo_ci_pentanomial"],
            "score_ci_wilson": stats["score_ci_wilson"],
            "elo_ci_wilson": stats["elo_ci_wilson"],
            "pair_scores": stats["pair_scores"],
            "pair_counts": stats["pair_counts"],
            "mean_pair_score": stats["mean_pair_score"],
            "pair_variance": stats["pair_variance"],
            "draw_rate": stats["draw_rate"],
            "game_results": results,
        },
        "sprt": sprt,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "exit_code": exit_code,
        "elapsed_seconds": elapsed,
    }


def write_report(path: str, report: dict) -> None:
    report_path = Path(path)
    if report_path.parent and not report_path.parent.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise GateError(f"cannot write report {path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ladder = load_ladder(args.ladder)
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return ERROR

    if args.list_ladder:
        print(list_ladder_text(ladder))
        return 0
    if not args.a or not args.b:
        parser.error("--a and --b are required (or use --list-ladder)")

    preset = PRESETS[args.preset]
    if args.games is not None:
        if args.games < 2 or args.games % 2 != 0:
            parser.error("--games must be even and at least 2")
        pairs = args.games // 2
    elif args.pairs is not None:
        if args.pairs < 1:
            parser.error("--pairs must be at least 1")
        pairs = args.pairs
    else:
        pairs = int(preset["pairs"])
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.max_moves is not None and args.max_moves < 0:
        parser.error("--max-moves must be non-negative")

    tc = args.tc if args.tc is not None else str(preset["tc"])
    try:
        match.parse_tc(tc)
    except SystemExit as exc:
        parser.error(str(exc))
    openings = args.openings if args.openings is not None else str(preset["openings"])
    elo0 = args.elo0 if args.elo0 is not None else float(preset["elo0"])
    elo1 = args.elo1 if args.elo1 is not None else float(preset["elo1"])

    try:
        side_a = resolve_side(args.a, ladder, args.a_option, "candidate A")
        side_b = resolve_side(args.b, ladder, args.b_option, "baseline B")
        if not Path(openings).is_file():
            raise GateError(f"opening file not found: {openings}")
        PentanomialSprt(
            elo0,
            elo1,
            args.alpha,
            args.beta,
            args.draw_elo if args.draw_elo is not None else 0.0,
        )
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return ERROR

    match_argv = build_match_argv(
        side_a,
        side_b,
        pairs,
        tc,
        openings,
        args.seed,
        args.parallel,
        args.confidence,
        args.max_moves,
        args.pgn,
    )

    start = time.monotonic()
    try:
        results, _ = run_match(match_argv, 2 * pairs, show_games=args.show_games)
        stats = score_statistics(results, args.confidence)
        draw_elo = (
            args.draw_elo
            if args.draw_elo is not None
            else draw_elo_from_rate(stats["draw_rate"])
        )
        sprt = PentanomialSprt(
            elo0, elo1, args.alpha, args.beta, draw_elo
        )
        sprt_report = sprt.report(stats["pair_counts"])
        verdict, verdict_reason = decide_verdict(
            sprt_report["decision"],
            stats["score_ci"][0],
            stats["score_ci"][1],
        )
        elapsed = time.monotonic() - start
        report = build_report(
            args.preset,
            side_a,
            side_b,
            pairs,
            tc,
            openings,
            args.seed,
            args.parallel,
            args.confidence,
            results,
            stats,
            sprt_report,
            verdict,
            verdict_reason,
            elapsed,
            match_argv,
        )
        if args.report:
            write_report(args.report, report)
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return ERROR

    print(format_summary(report, args.report))
    return EXIT_CODES[verdict]


if __name__ == "__main__":
    sys.exit(main())
