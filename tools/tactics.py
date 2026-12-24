#!/usr/bin/env python3
"""Tactics regression gate for Arsenic, Ratsbane, and Stockfish.

Runs a fixed set of FEN positions through a UCI engine and checks that the
engine returns an allowed move. Mate positions also check that the reported
score is a mate within the stated distance, and winning material positions
check a minimum centipawn score.

The set includes loss-derived NNUE regression positions from three Rudim
losses. Each gate position lists allowed moves, which include equal
alternatives measured with Stockfish, and forbidden moves, which are the
blunders played in those games or other moves Stockfish ranks clearly worse.
A candidate network can be tested through the EvalFile engine option.

Only the Python standard library is required. The UCI process wrapper and
engine resolution are shared with tools/match.py.

Examples:
  tools/tactics.py --engine arsenic
  tools/tactics.py --engine arsenic --depth 8
  tools/tactics.py --engine stockfish --movetime 500
  tools/tactics.py --engine build/arsenic/arsenic --eval-file net.nnue --depth 12
  tools/tactics.py --engine build/arsenic/arsenic --option EvalFile=net.nnue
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
    {
        "name": "Rudim loss 4dk7BLDt: 12...c5 blunder",
        "fen": "r2q1rk1/1b1n1ppp/p1pbpn2/1p4N1/3PP3/2N5/PPQ1BPPP/R1B2RK1 b - - 0 12",
        "allowed": ("e6e5", "h7h6"),
        "forbidden": ("c6c5",),
    },
    {
        "name": "Rudim loss HB6oQHDL: 14...Rdf8 blunder",
        "fen": "1k1r3r/1ppq2pp/2nbp3/p2np1B1/PPB1N3/2PP4/5PPP/R2Q1RK1 b - - 1 14",
        "allowed": ("d6e7", "a5b4"),
        "forbidden": ("d8f8",),
    },
    {
        "name": "Rudim loss xjfxm6CC: 7.Nxf7 blunder",
        "fen": "r1b1k2r/ppppqppp/5n2/2b1N3/2BnP3/2N5/PPPP1PPP/R1BQK2R w KQkq - 1 7",
        "allowed": ("e5f3", "e5d3"),
        "forbidden": ("e5f7",),
    },
    {
        "name": "SF/Arsenic disagreement HB6oQHDL: 13...a5",
        "fen": "1k1r3r/1ppq2pp/p1nbp3/3np3/PPB1N3/2PP4/5PPP/R1BQ1RK1 b - b3 0 13",
        "allowed": ("c6e7",),
        "forbidden": ("a6a5",),
    },
    {
        "name": "SF/Arsenic disagreement 4dk7BLDt: 23...d3",
        "fen": "r1r3k1/5pp1/p3p2p/1p6/3pb3/8/PP1BBPP1/2R2RK1 b - - 3 23",
        "allowed": ("g7g5", "f7f6", "e4d5"),
        "forbidden": ("d4d3",),
    },
    {
        "name": "SF/Arsenic disagreement HB6oQHDL: 14.Bg5",
        "fen": "1k1r3r/1ppq2pp/2nbp3/p2np3/PPB1N3/2PP4/5PPP/R1BQ1RK1 w - - 0 14",
        "allowed": ("c4b5",),
        "forbidden": ("c1g5", "b4b5"),
    },
    {
        "name": "SF/Arsenic disagreement HB6oQHDL: 24.Bb6",
        "fen": "1k5r/1p3rp1/2q1pn1p/B1P1p3/P7/8/2Q2PPP/R4RK1 w - - 1 24",
        "allowed": ("a5c3",),
        "forbidden": ("a5b6", "a1b1"),
    },
    {
        "name": "SF/Arsenic disagreement HB6oQHDL: 56...Qe6",
        "fen": "kn4r1/3q2r1/1B6/P2R2p1/3Q4/7P/5PP1/2R3K1 b - - 22 56",
        "allowed": ("b8c6", "d7f7"),
        "forbidden": ("d7e6", "d7b7"),
    },
    {
        "name": "SF/Arsenic disagreement HB6oQHDL: 25...Qxe4",
        "fen": "1k5r/1p1n1rp1/1Bq1p2p/2P1p3/P7/8/1Q3PPP/R4RK1 b - - 4 25",
        "allowed": ("e5e4", "h8f8", "f7f5", "f7f4", "h8c8"),
        "forbidden": ("c6e4",),
    },
]


def allowed_moves(test: dict) -> tuple[str, ...]:
    moves = test.get("allowed") or test.get("moves") or (test["move"],)
    return tuple(moves)


def validate_tactics(entries: list[dict] | None = None) -> None:
    for test in TACTICS if entries is None else entries:
        try:
            board = match.Board.from_fen(test["fen"])
        except ValueError as exc:
            raise SystemExit(f"error: {test['name']}: invalid FEN: {exc}") from exc
        enemy = "b" if board.side == "w" else "w"
        if board.is_check(enemy):
            raise SystemExit(
                f"error: {test['name']}: non-moving side is already in check"
            )
        expected = allowed_moves(test)
        forbidden = tuple(test.get("forbidden", ()))
        legal = {match.move_to_uci(move) for move in board.legal_moves()}
        for move in expected:
            if move not in legal:
                raise SystemExit(
                    f"error: {test['name']}: expected move {move} is not legal"
                )
        for move in forbidden:
            if move in expected:
                raise SystemExit(
                    f"error: {test['name']}: move {move} is both allowed and forbidden"
                )
            if move not in legal:
                raise SystemExit(
                    f"error: {test['name']}: forbidden move {move} is not legal"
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
    expected = allowed_moves(test)
    forbidden = tuple(test.get("forbidden", ()))
    score_kind, score_value = parse_score(infos)
    if score_kind and score_value is not None:
        if score_kind == "mate":
            score_text = f"mate {score_value}"
        else:
            score_text = f"cp {score_value}"
    else:
        score_text = "no score"

    if best in forbidden:
        return (
            False,
            f"bestmove {best} is forbidden, allowed {'/'.join(expected)} ({score_text})",
        )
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
        expected = allowed_moves(test)
        requirement = " or ".join(expected)
        if "forbidden" in test:
            requirement += f"; forbidden {'/'.join(test['forbidden'])}"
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
        "--option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="repeatable UCI engine option, for example EvalFile=net.nnue",
    )
    parser.add_argument(
        "--eval-file",
        metavar="PATH",
        default=None,
        help="test a TROXNNUE or SCENT network by setting the EvalFile option",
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


def build_options(raw_options: list[str], eval_file: str | None) -> list[tuple[str, str]]:
    options = [match.parse_option(option) for option in raw_options]
    if eval_file is not None:
        path = Path(eval_file).expanduser()
        if not path.is_file():
            raise SystemExit(f"error: eval file not found: {eval_file}")
        options = [
            (name, value) for name, value in options if name.lower() != "evalfile"
        ]
        options.append(("EvalFile", str(path)))
    return options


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
    options = build_options(args.option, args.eval_file)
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

    engine = match.Engine(spec.label, spec.path, options)
    option_text = ""
    if options:
        option_text = ", options: " + ", ".join(
            f"{name}={value}" for name, value in options
        )
    print(f"Engine: {spec.label} ({spec.path}), {control_text}{option_text}")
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
    passed_gate = failed == 0 and passed == len(TACTICS)
    print(f"Gate: {'PASS' if passed_gate else 'FAIL'}")
    return 0 if passed_gate else 1


if __name__ == "__main__":
    sys.exit(main())
