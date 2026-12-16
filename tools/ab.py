#!/usr/bin/env python3
"""Paired A/B test helper for tools/match.py.

Runs a fixed, reproducible match between a candidate engine and a baseline
engine with both sides at the same search control, a seeded opening order,
and colors alternating between games. The default is 110 games at depth 5
with seed 11 and the 55 built-in openings, so each opening is played twice
with colors swapped. Results print through the match summary with score and
Elo confidence intervals.

Only the Python standard library is required; everything is delegated to
tools/match.py.

Examples:
  tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline
  tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline \\
      --games 40 --depth 6 --parallel 4
  tools/ab.py --candidate build/arsenic/arsenic --baseline /tmp/baseline \\
      --movetime 100 --seed 11 --pgn /tmp/ab.pgn
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import match  # noqa: E402


def default_parallel() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ab.py",
        description=(
            "Run a fixed paired match between a candidate and a baseline "
            "engine and report W/D/L, score, and Elo with confidence intervals."
        ),
    )
    parser.add_argument(
        "--candidate",
        required=True,
        metavar="ENGINE",
        help="candidate engine: path, arsenic, ratsbane, or stockfish",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        metavar="ENGINE",
        help="baseline engine: path, arsenic, ratsbane, or stockfish",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=110,
        help="number of games (default: 110)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=5,
        help="search depth for both engines (default: 5)",
    )
    parser.add_argument(
        "--movetime",
        type=int,
        default=None,
        metavar="MS",
        help="use a fixed movetime in ms for both engines instead of --depth",
    )
    parser.add_argument(
        "--tc",
        default=None,
        metavar="SEC+INC",
        help="use clock time control for both engines instead of --depth",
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
        help=f"games to run concurrently (default: {default_parallel()})",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        metavar="LEVEL",
        help="confidence level for intervals (default: 0.95)",
    )
    parser.add_argument(
        "--openings",
        metavar="FILE",
        help="opening file passed to tools/match.py",
    )
    parser.add_argument("--pgn", metavar="FILE", help="write games in PGN format to FILE")
    parser.add_argument(
        "--candidate-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for the candidate engine (repeatable)",
    )
    parser.add_argument(
        "--baseline-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for the baseline engine (repeatable)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-game lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.movetime is not None and args.tc is not None:
        parser.error("--movetime and --tc cannot be combined")

    match_argv = [
        "--a", args.candidate,
        "--b", args.baseline,
        "--games", str(args.games),
        "--seed", str(args.seed),
        "--parallel", str(args.parallel),
        "--confidence", str(args.confidence),
    ]
    if args.tc is not None:
        match_argv += ["--a-tc", args.tc, "--b-tc", args.tc]
    elif args.movetime is not None:
        match_argv += ["--a-movetime", str(args.movetime), "--b-movetime", str(args.movetime)]
    else:
        match_argv += ["--a-depth", str(args.depth), "--b-depth", str(args.depth)]
    if args.openings:
        match_argv += ["--openings", args.openings]
    if args.pgn:
        match_argv += ["--pgn", args.pgn]
    if args.quiet:
        match_argv.append("--quiet")
    for option in args.candidate_option:
        match_argv += ["--a-option", option]
    for option in args.baseline_option:
        match_argv += ["--b-option", option]
    return match.main(match_argv)


if __name__ == "__main__":
    sys.exit(main())
