#!/usr/bin/env python3
"""Tactics regression checker for Arsenic, Ratsbane, and Stockfish.

Runs a fixed set of FEN positions through a UCI engine and checks that the
engine returns the expected move. Mate positions also check that the reported
score is a mate within the stated distance, and winning material positions
check a minimum centipawn score.

Only the Python standard library is required. The UCI process wrapper and
engine resolution are shared with tools/match.py.

Examples:
  tools/tactics.py --engine arsenic
  tools/tactics.py --engine arsenic --depth 8
  tools/tactics.py --engine stockfish --movetime 500
  tools/tactics.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import match  # noqa: E402


TACTICS: list[dict] = [
    {
        "name": "back-rank rook mate",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "move": "a1a8",
        "mate": 1,
    },
    {
        "name": "scholar mate",
        "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 3 4",
        "move": "f3f7",
        "mate": 1,
    },
    {
        "name": "back-rank queen mate",
        "fen": "3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1",
        "move": "d1d8",
        "mate": 1,
    },
    {
        "name": "bishop supports queen mate",
        "fen": "6k1/5ppp/8/8/8/2B5/8/6QK w - - 0 1",
        "move": "g1g7",
        "mate": 1,
    },
    {
        "name": "king supports queen mate",
        "fen": "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1",
        "move": "g1g7",
        "mate": 1,
    },
    {
        "name": "rook back-rank mate",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/1R4K1 w - - 0 1",
        "move": "b1b8",
        "mate": 1,
    },
    {
        "name": "king and rook mate",
        "fen": "7k/8/6K1/8/8/8/8/R7 w - - 0 1",
        "move": "a1a8",
        "mate": 1,
    },
    {
        "name": "smothered mate",
        "fen": "6rk/6pp/7N/8/8/8/8/6K1 w - - 0 1",
        "move": "h6f7",
        "mate": 1,
    },
    {
        "name": "queen back-rank mate",
        "fen": "7k/8/6K1/8/8/8/3Q4/8 w - - 0 1",
        "move": "d2d8",
        "mate": 1,
    },
    {
        "name": "queen mate in two, waiting move",
        "fen": "7k/8/5K2/8/8/8/8/1Q6 w - - 0 1",
        "move": "b1g1",
        "mate": 2,
    },
    {
        "name": "queen mate in two, h6 check",
        "fen": "7k/8/5K2/8/8/8/8/2Q5 w - - 0 1",
        "move": "c1h6",
        "mate": 2,
    },
    {
        "name": "knight fork on king and queen",
        "fen": "q3k3/8/8/1N6/8/8/P7/5BK1 w - - 0 1",
        "move": "b5c7",
        "min_cp": 100,
    },
    {
        "name": "knight captures hanging queen",
        "fen": "r3k2r/ppp2ppp/2n5/3q4/3P4/2N5/PPP2PPP/3Q2K1 w kq - 0 1",
        "move": "c3d5",
        "min_cp": 50,
    },
    {
        "name": "bishop captures hanging rook",
        "fen": "4k3/8/8/4r3/8/8/1B5P/4K3 w - - 0 1",
        "move": "b2e5",
        "min_cp": 100,
    },
    {
        "name": "rook skewer on king and queen",
        "fen": "4q3/4k3/8/8/8/8/3P4/R6K w - - 0 1",
        "move": "a1e1",
        "min_cp": 50,
    },
    {
        "name": "pawn captures hanging queen",
        "fen": "4k3/8/8/3q4/4P3/8/2P5/4K3 w - - 0 1",
        "move": "e4d5",
        "min_cp": 100,
    },
    {
        "name": "promotion to queen wins",
        "fen": "8/P7/8/8/8/8/8/k6K w - - 0 1",
        "moves": ("a7a8q", "a7a8r"),
        "min_cp": 200,
    },
    {
        "name": "b-pawn promotion wins",
        "fen": "8/1P6/8/8/8/8/8/k6K w - - 0 1",
        "moves": ("b7b8q", "b7b8r"),
        "min_cp": 200,
    },
    {
        "name": "pawn captures pinned knight",
        "fen": "4k3/8/2n5/1B1P4/8/8/8/4K3 w - - 0 1",
        "moves": ("d5c6", "b5c6"),
        "min_cp": 100,
    },
]


def validate_tactics() -> None:
    for test in TACTICS:
        try:
            board = match.Board.from_fen(test["fen"])
        except ValueError as exc:
            raise SystemExit(f"error: {test['name']}: invalid FEN: {exc}") from exc
        enemy = "b" if board.side == "w" else "w"
        if board.is_check(enemy):
            raise SystemExit(
                f"error: {test['name']}: non-moving side is already in check"
            )
        expected = test.get("moves") or (test["move"],)
        legal = {match.move_to_uci(move) for move in board.legal_moves()}
        for move in expected:
            if move not in legal:
                raise SystemExit(
                    f"error: {test['name']}: expected move {move} is not legal"
                )


def parse_score(info_lines: list[str]) -> tuple[str | None, int | None]:
    kind = None
    value = None
    for line in info_lines:
        tokens = line.split()
        if "score" not in tokens:
            continue
        index = tokens.index("score")
        if index + 2 >= len(tokens):
            continue
        candidate_kind = tokens[index + 1]
        if candidate_kind not in ("cp", "mate"):
            continue
        try:
            candidate_value = int(tokens[index + 2])
        except ValueError:
            continue
        kind = candidate_kind
        value = candidate_value
    return kind, value


def run_test(
    engine: match.Engine,
    test: dict,
    go_command: str,
    timeout: float,
) -> tuple[bool, str]:
    engine.send("ucinewgame")
    engine.send("position fen " + test["fen"])
    engine.send(go_command)
    infos: list[str] = []

    def is_bestmove(line: str) -> bool:
        if line.startswith("info "):
            infos.append(line)
        return line.startswith("bestmove")

    try:
        best_line = engine.wait_for(is_bestmove, timeout, "bestmove")
    except match.EngineError as exc:
        return False, f"engine error: {exc}"

    tokens = best_line.strip().split()
    best = tokens[1].lower() if len(tokens) >= 2 else "(none)"
    expected = test.get("moves") or (test["move"],)
    score_kind, score_value = parse_score(infos)
    if score_kind and score_value is not None:
        if score_kind == "mate":
            score_text = f"mate {score_value}"
        else:
            score_text = f"cp {score_value}"
    else:
        score_text = "no score"

    if best not in expected:
        return False, f"bestmove {best}, expected {'/'.join(expected)} ({score_text})"

    if "mate" in test:
        limit = test["mate"]
        if score_kind != "mate" or score_value is None:
            return False, f"bestmove {best}, expected mate <= {limit}, got {score_text}"
        if score_value < 1 or score_value > limit:
            return False, f"bestmove {best}, expected mate <= {limit}, got {score_text}"

    if "min_cp" in test:
        minimum = test["min_cp"]
        winning_mate = score_kind == "mate" and score_value is not None and score_value > 0
        enough_cp = score_kind == "cp" and score_value is not None and score_value >= minimum
        if not winning_mate and not enough_cp:
            return (
                False,
                f"bestmove {best}, expected score >= {minimum} cp, got {score_text}",
            )

    return True, f"bestmove {best} ({score_text})"


def list_tactics() -> None:
    print(f"Tactics positions ({len(TACTICS)}):")
    for index, test in enumerate(TACTICS, 1):
        expected = test.get("moves") or (test["move"],)
        requirement = " or ".join(expected)
        if "mate" in test:
            requirement += f", mate <= {test['mate']}"
        if "min_cp" in test:
            requirement += f", score >= {test['min_cp']} cp"
        print(f"  {index:2d}. {test['name']}: {requirement}")
        print(f"      {test['fen']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tactics.py",
        description=(
            "Run a set of known tactical positions through a UCI engine and "
            "check best moves and mate or centipawn scores."
        ),
    )
    parser.add_argument(
        "--engine",
        default="arsenic",
        metavar="ENGINE",
        help="engine: path, arsenic, ratsbane, or stockfish (default: arsenic)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        metavar="N",
        help="search depth per position (default: 8)",
    )
    parser.add_argument(
        "--movetime",
        type=int,
        default=None,
        metavar="MS",
        help="search time per position in milliseconds instead of depth",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="per-position bestmove timeout in seconds",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the tactic positions and exit"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        list_tactics()
        return 0
    if args.depth is not None and args.movetime is not None:
        raise SystemExit("error: cannot set both --depth and --movetime")
    if args.depth is not None and args.depth < 1:
        raise SystemExit("error: --depth must be positive")
    if args.movetime is not None and args.movetime < 1:
        raise SystemExit("error: --movetime must be positive")

    validate_tactics()
    spec = match.resolve_engine(args.engine)
    if args.movetime is not None:
        go_command = f"go movetime {args.movetime}"
        timeout = args.timeout or max(10.0, args.movetime / 1000.0 * 3.0 + 5.0)
        control_text = f"movetime {args.movetime} ms"
    else:
        depth = args.depth if args.depth is not None else 8
        go_command = f"go depth {depth}"
        timeout = args.timeout or 30.0
        control_text = f"depth {depth}"

    engine = match.Engine(spec.label, spec.path)
    print(f"Engine: {spec.label} ({spec.path}), {control_text}")
    passed = 0
    failed = 0
    start = time.monotonic()
    try:
        engine.start()
        for index, test in enumerate(TACTICS, 1):
            ok, detail = run_test(engine, test, go_command, timeout)
            if ok:
                passed += 1
                print(f"PASS {index:2d}. {test['name']}: {detail}")
            else:
                failed += 1
                print(f"FAIL {index:2d}. {test['name']}: {detail}")
            if not ok and detail.startswith("engine error"):
                break
    except match.EngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        engine.close()

    print()
    print(
        f"Summary: {passed} passed, {failed} failed of {len(TACTICS)} "
        f"in {time.monotonic() - start:.1f}s"
    )
    return 0 if failed == 0 and passed == len(TACTICS) else 1


if __name__ == "__main__":
    sys.exit(main())
