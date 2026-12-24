#!/usr/bin/env python3
"""Smoke tests for the tools/ match harness, opening tools, fastchess wrapper,
and SPSA tuner.

Runs with the standard library only:

  python3 tools/test_tools.py

The match tests use a small fake UCI engine written to a temporary directory.
The fastchess tests use a fake fastchess executable and the SPSA driver tests
use a deterministic mock evaluator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "nnue"))

import board_key  # noqa: E402
import check_overlap  # noqa: E402
import fastchess_ab  # noqa: E402
import gate  # noqa: E402
import labels  # noqa: E402
import match  # noqa: E402
import openings_to_epd  # noqa: E402
import spsa  # noqa: E402
import tactics  # noqa: E402


FAKE_ENGINE_SOURCE = r'''#!/usr/bin/env python3
import os
import random
import sys
import time

sys.path.insert(0, __TOOLS_DIR__)

import match


def capture_value(board, move):
    frm, to, promo = move
    piece = board.board[frm].upper()
    target = board.board[to].upper()
    values = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9}
    score = values.get(target, 0) * 100
    if piece == "P" and to == board.ep and board.board[to] == "":
        score += 100
    if promo:
        score += 800
    return score


def choose_move(board, legal, skill):
    if skill <= 0:
        key = repr(board.position_key())
        rng = random.Random(sum((i + 1) * ord(ch) for i, ch in enumerate(key)))
        return rng.choice(legal)
    best = legal[0]
    best_score = -10**9
    for move in legal:
        nb = board.apply(move)
        if not nb.legal_moves() and nb.is_check(nb.side):
            return move
        score = capture_value(board, move)
        if score > best_score:
            best_score = score
            best = move
    return best


def main():
    log_path = os.environ.get("FAKE_PID_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
    skill = 0
    delay_ms = 0
    board = match.Board.startpos()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if line == "uci":
            print("id name FakeEngine", flush=True)
            print("uciok", flush=True)
        elif tokens[0] == "setoption":
            if "name" in tokens and "value" in tokens:
                ni = tokens.index("name")
                vi = tokens.index("value")
                name = " ".join(tokens[ni + 1 : vi]).lower()
                value = tokens[vi + 1] if vi + 1 < len(tokens) else "0"
                if name == "skill":
                    skill = int(value)
                elif name == "delay":
                    delay_ms = int(value)
        elif line == "isready":
            print("readyok", flush=True)
        elif line == "ucinewgame":
            board = match.Board.startpos()
        elif tokens[0] == "position":
            if len(tokens) > 1 and tokens[1] == "startpos":
                board = match.Board.startpos()
                rest = tokens[2:]
            elif len(tokens) > 1 and tokens[1] == "fen":
                idx = tokens.index("moves") if "moves" in tokens else len(tokens)
                board = match.Board.from_fen(" ".join(tokens[2:idx]))
                rest = tokens[idx:]
            else:
                board = match.Board.startpos()
                rest = tokens[1:]
            if "moves" in rest:
                mi = rest.index("moves")
                for token in rest[mi + 1 :]:
                    move = match.parse_uci_move(token)
                    if move is not None:
                        board = board.apply(move)
        elif tokens[0] == "go":
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            legal = board.legal_moves()
            if not legal:
                print("bestmove (none)", flush=True)
            elif skill < 0:
                # Weak side forfeits with no move, giving a fast forced loss.
                print("bestmove (none)", flush=True)
            else:
                move = choose_move(board, legal, skill)
                print("bestmove " + match.move_to_uci(move), flush=True)
        elif line == "quit":
            break


if __name__ == "__main__":
    main()
'''


FAKE_FASTCHESS_SOURCE = r'''#!/usr/bin/env python3
import json
import os
import sys


def main():
    args = sys.argv[1:]
    entry = {"argv": args, "cwd": os.getcwd()}
    for index, token in enumerate(args):
        if token == "-openings" and index + 1 < len(args):
            value = args[index + 1]
            if value.startswith("file="):
                path = value[len("file="):]
                entry["openings_path"] = path
                entry["openings_exists"] = os.path.exists(path)
                try:
                    with open(path, encoding="utf-8") as handle:
                        entry["openings_text"] = handle.read()
                except OSError as exc:
                    entry["openings_error"] = str(exc)
    log_path = os.environ.get("FAKE_FC_LOG")
    if log_path:
        with open(log_path, "w", encoding="utf-8") as handle:
            json.dump(entry, handle)
    mode = os.environ.get("FAKE_FC_MODE", "normal")
    if mode == "normal":
        print("Indexing opening suite...")
        print("Started game 1 of 4")
        print("Elo: 191.00 +/- 120.50, nElo: 200.00 +/- 130.00")
        print("LOS: 99.00 %, DrawRatio: 0.00 %, PairsRatio: inf")
        print("Games: 4, Wins: 3, Losses: 1, Draws: 0, Points: 3.0 (75.00 %)")
    elif mode == "bad":
        print("no summary here")
        return 0
    elif mode == "fail":
        print("something broke", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class ToolsSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.temp = Path(cls.tempdir.name)
        cls.fake_engine = cls.temp / "fake_engine.py"
        source = FAKE_ENGINE_SOURCE.replace("__TOOLS_DIR__", repr(str(TOOLS)))
        cls.fake_engine.write_text(source, encoding="utf-8")
        cls.fake_engine.chmod(0o755)
        cls.fake_fastchess = cls.temp / "fake_fastchess.py"
        cls.fake_fastchess.write_text(FAKE_FASTCHESS_SOURCE, encoding="utf-8")
        cls.fake_fastchess.chmod(0o755)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def run_tool(self, script: str, args: list[str], env: dict | None = None,
                 timeout: float = 120.0) -> subprocess.CompletedProcess:
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        return subprocess.run(
            [sys.executable, str(TOOLS / script), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=full_env,
            check=False,
        )

    def test_sprt_decisions(self) -> None:
        draws = match.Sprt(-100, 100)
        for _ in range(100):
            self.assertIsNone(draws.add_winner(None))
        self.assertAlmostEqual(draws.llr, 0.0, places=12)
        self.assertIsNone(draws.decision())

        wins = match.Sprt(0, 400)
        decision = None
        while decision is None and wins.games < 100:
            decision = wins.add_winner("A")
        self.assertEqual(decision, "accept_h1")

        losses = match.Sprt(0, 400)
        decision = None
        while decision is None and losses.games < 100:
            decision = losses.add_winner("B")
        self.assertEqual(decision, "accept_h0")

        with self.assertRaises(ValueError):
            match.Sprt(10, 10)
        with self.assertRaises(ValueError):
            match.Sprt(0, 10, alpha=0.0)

    def test_openings_random_suite(self) -> None:
        entries = match.load_openings(str(TOOLS / "openings_random.txt"), None)
        self.assertEqual(len(entries), 4096)
        prepared = [match.prepare_opening(entry) for entry in entries]
        lines = {tuple(item["uci_moves"]) for item in prepared}
        positions = {item["board"].position_key() for item in prepared}
        self.assertEqual(len(lines), 4096)
        self.assertEqual(len(positions), 4096)
        for item in prepared:
            self.assertEqual(len(item["uci_moves"]), 6)
            self.assertTrue(item["board"].legal_moves(), item["name"])

    def test_gen_openings_cli(self) -> None:
        out1 = self.temp / "openings1.txt"
        out2 = self.temp / "openings2.txt"
        args = ["--count", "25", "--plies", "4", "--seed", "99",
                "--first-move", "e2e4,d2d4"]
        first = self.run_tool("gen_openings.py", args + ["--out", str(out1)])
        second = self.run_tool("gen_openings.py", args + ["--out", str(out2)])
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(out1.read_text(), out2.read_text())
        entries = match.load_openings(str(out1), None)
        self.assertEqual(len(entries), 25)
        prepared = [match.prepare_opening(entry) for entry in entries]
        for item in prepared:
            self.assertTrue(item["uci_moves"][0] in ("e2e4", "d2d4"))
        bad = self.run_tool("gen_openings.py", ["--first-move", "z9z9"])
        self.assertNotEqual(bad.returncode, 0)

    def test_openings_to_epd_cli(self) -> None:
        source = self.temp / "openings_mixed.txt"
        source.write_text(
            "\n".join(
                [
                    "# mixed opening formats",
                    "",
                    "named: e2e4 e7e5 g1f3",
                    "e2e4 e7e5",
                    "startpos moves d2d4 d7d5",
                    "4k3/8/8/8/8/8/8/4K3 w - - 5 10",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out1 = self.temp / "mixed1.epd"
        out2 = self.temp / "mixed2.epd"
        first = self.run_tool(
            "openings_to_epd.py",
            ["--input", str(source), "--output", str(out1)],
        )
        second = self.run_tool(
            "openings_to_epd.py",
            ["--input", str(source), "--output", str(out2)],
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(out1.read_text(), out2.read_text())
        lines = out1.read_text().splitlines()
        self.assertEqual(
            lines,
            [
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
                "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq d6 0 2",
                "4k3/8/8/8/8/8/8/4K3 w - - 5 10",
            ],
        )

    def test_openings_to_epd_random_suite(self) -> None:
        output = self.temp / "random.epd"
        proc = self.run_tool(
            "openings_to_epd.py",
            [
                "--input",
                str(TOOLS / "openings_random.txt"),
                "--output",
                str(output),
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = output.read_text()
        lines = text.splitlines()
        self.assertEqual(len(lines), 4096)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "84a67c0a4e4489d298a264064c29404dbe39b6f1aca9e21ac331dc61ff26431a",
        )
        positions = set()
        for line in lines:
            board = match.Board.from_fen(line)
            self.assertTrue(board.legal_moves())
            positions.add(board.position_key())
        self.assertEqual(len(positions), 4096)

    def test_openings_to_epd_errors(self) -> None:
        bad_move = self.temp / "bad_move.txt"
        bad_move.write_text("e2e4 e7e5 e1e1\n", encoding="utf-8")
        proc = self.run_tool("openings_to_epd.py", ["--input", str(bad_move)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("illegal move", proc.stderr)

        bad_fen = self.temp / "bad_fen.txt"
        bad_fen.write_text("8/8/8/8/8/8/8/8 x - - 0 1\n", encoding="utf-8")
        proc = self.run_tool("openings_to_epd.py", ["--input", str(bad_fen)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)

        empty = self.temp / "empty.txt"
        empty.write_text("# only a comment\n\n", encoding="utf-8")
        proc = self.run_tool("openings_to_epd.py", ["--input", str(empty)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no openings", proc.stderr)

        missing = self.temp / "does_not_exist.txt"
        proc = self.run_tool("openings_to_epd.py", ["--input", str(missing)])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)

    def test_fastchess_ab_build_command(self) -> None:
        engine = self.temp / "engine"
        epd = self.temp / "book.epd"
        pgn = self.temp / "games.pgn"
        options = fastchess_ab.normalize_options(
            [("Move Overhead", "40"), ("Hash", "32")], default_hash=16
        )
        self.assertEqual(options, [("Move Overhead", "40"), ("Hash", "32")])
        defaulted = fastchess_ab.normalize_options(
            [("Move Overhead", "40")], default_hash=16
        )
        self.assertEqual(defaulted, [("Hash", "16"), ("Move Overhead", "40")])
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.normalize_options([("Hash", "8"), ("hash", "16")])
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.parse_option("Hash")

        candidate = fastchess_ab.EngineConfig(
            str(engine), "candidate", tuple(options)
        )
        baseline = fastchess_ab.EngineConfig(
            str(engine), "baseline", (("Hash", "16"),)
        )
        command = fastchess_ab.build_command(
            fastchess="/usr/bin/fastchess",
            candidate=candidate,
            baseline=baseline,
            control=fastchess_ab.format_control(5, None),
            rounds=4,
            concurrency=2,
            seed=9,
            epd_path=str(epd),
            pgn=str(pgn),
        )
        self.assertEqual(command[0], "/usr/bin/fastchess")
        self.assertEqual(
            command[1:],
            [
                "-engine",
                f"cmd={engine.resolve()}",
                "name=candidate",
                "option.Move Overhead=40",
                "option.Hash=32",
                "-engine",
                f"cmd={engine.resolve()}",
                "name=baseline",
                "option.Hash=16",
                "-each",
                "depth=5",
                "-openings",
                f"file={epd.resolve()}",
                "format=epd",
                "order=random",
                "-srand",
                "9",
                "-rounds",
                "4",
                "-repeat",
                "-concurrency",
                "2",
                "-pgnout",
                f"file={pgn.resolve()}",
                "append=false",
            ],
        )
        self.assertEqual(fastchess_ab.format_control(None, "5+0.05"), "tc=5+0.05")
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.format_control(5, "5+0.05")
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.format_control(None, "5")
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.format_control(0, None)

    def test_fastchess_ab_parse_output(self) -> None:
        text = "\n".join(
            [
                "Elo: 5.00 +/- 10.00, nElo: 6.00 +/- 12.00",
                "Games: 10, Wins: 2, Losses: 4, Draws: 4, Points: 4.0 (40.00 %)",
                "----------------------------------------",
                "Results of A vs B:",
                "Elo: 15.50 +/- 25.25, nElo: 17.00 +/- 27.75",
                "LOS: 90.00 %, DrawRatio: 35.00 %, PairsRatio: 0.46",
                "Games: 20, Wins: 8, Losses: 5, Draws: 7, Points: 11.5 (57.50 %)",
            ]
        )
        result = fastchess_ab.parse_fastchess_output(text)
        self.assertEqual(result.games, 20)
        self.assertEqual(result.wins, 8)
        self.assertEqual(result.losses, 5)
        self.assertEqual(result.draws, 7)
        self.assertEqual(result.points, 11.5)
        self.assertEqual(result.score, 0.575)
        self.assertEqual(result.score_pct, 57.5)
        self.assertEqual(result.elo, 15.5)
        self.assertEqual(result.elo_margin, 25.25)
        self.assertEqual(result.nelo, 17.0)
        self.assertEqual(result.nelo_margin, 27.75)

        nan_text = "\n".join(
            [
                "Elo: -nan +/- -nan, nElo: -nan +/- -nan",
                "Games: 2, Wins: 2, Losses: 0, Draws: 0, Points: 2.0 (100.00 %)",
            ]
        )
        nan_result = fastchess_ab.parse_fastchess_output(nan_text)
        self.assertIsNone(nan_result.elo)
        self.assertIsNone(nan_result.elo_margin)
        self.assertAlmostEqual(nan_result.score, 1.0)

        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.parse_fastchess_output("nothing here")
        with self.assertRaises(fastchess_ab.RunnerError):
            fastchess_ab.parse_fastchess_output(
                "Games: 2, Wins: 1, Losses: 0, Draws: 0, Points: 1.0 (50.00 %)"
            )

    def test_fastchess_ab_cli_with_fake_fastchess(self) -> None:
        openings = self.temp / "openings_for_fc.txt"
        openings.write_text("e2e4 e7e5\nd2d4 d7d5\n", encoding="utf-8")
        log_path = self.temp / "fc_log.json"
        if log_path.exists():
            log_path.unlink()
        pgn = self.temp / "fc.pgn"
        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--fastchess",
                str(self.fake_fastchess),
                "--rounds",
                "2",
                "--depth",
                "3",
                "--concurrency",
                "2",
                "--seed",
                "7",
                "--openings",
                str(openings),
                "--candidate-option",
                "Hash=64",
                "--candidate-option",
                "Move Overhead=40",
                "--baseline-option",
                "Hash=32",
                "--pgn",
                str(pgn),
                "--quiet",
            ],
            env={"FAKE_FC_LOG": str(log_path)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Games: 4 (fake_engine.py wins: 3, draws: 0, fake_engine.py wins: 1)", proc.stdout)
        self.assertIn("Score (fake_engine.py): 3/4 (75.00%)", proc.stdout)
        self.assertIn("Elo difference (fake_engine.py - fake_engine.py): +191.00 +/- 120.50", proc.stdout)
        self.assertNotIn("Indexing opening suite", proc.stdout)
        self.assertTrue(log_path.exists())
        entry = json.loads(log_path.read_text())
        args = entry["argv"]
        self.assertIn("depth=3", args)
        self.assertIn("-repeat", args)
        self.assertIn("-srand", args)
        self.assertEqual(args[args.index("-srand") + 1], "7")
        self.assertEqual(args[args.index("-rounds") + 1], "2")
        self.assertEqual(args[args.index("-concurrency") + 1], "2")
        self.assertEqual(
            args[args.index("-pgnout") + 1],
            f"file={pgn.resolve()}",
        )
        self.assertEqual(args[args.index("-pgnout") + 2], "append=false")
        self.assertIn("option.Hash=64", args)
        self.assertIn("option.Move Overhead=40", args)
        self.assertIn("option.Hash=32", args)
        self.assertIn("name=fake_engine.py-candidate", args)
        self.assertIn("name=fake_engine.py-baseline", args)
        self.assertTrue(entry["openings_exists"])
        self.assertEqual(len(entry["openings_text"].splitlines()), 2)
        self.assertNotEqual(Path(entry["cwd"]).resolve(), TOOLS.parent.resolve())
        self.assertFalse(Path(entry["openings_path"]).exists())

        epd = self.temp / "direct.epd"
        epd.write_text("4k3/8/8/8/8/8/8/4K3 w - - 0 1\n", encoding="utf-8")
        if log_path.exists():
            log_path.unlink()
        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--fastchess",
                str(self.fake_fastchess),
                "--rounds",
                "1",
                "--tc",
                "5+0.05",
                "--openings",
                str(epd),
                "--quiet",
            ],
            env={"FAKE_FC_LOG": str(log_path)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = json.loads(log_path.read_text())
        self.assertEqual(entry["openings_path"], str(epd.resolve()))
        self.assertIn("tc=5+0.05", entry["argv"])
        self.assertTrue(epd.exists())

    def test_fastchess_ab_errors(self) -> None:
        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--fastchess",
                str(self.temp / "missing_fastchess"),
                "--rounds",
                "1",
                "--depth",
                "1",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("fastchess", proc.stderr)

        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--rounds",
                "1",
                "--depth",
                "1",
                "--quiet",
            ],
            env={"FASTCHESS": str(self.temp / "env_missing_fastchess")},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("fastchess", proc.stderr)

        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--fastchess",
                str(self.fake_fastchess),
                "--rounds",
                "1",
                "--depth",
                "1",
                "--quiet",
            ],
            env={"FAKE_FC_MODE": "bad"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("could not parse", proc.stderr)

        proc = self.run_tool(
            "fastchess_ab.py",
            [
                "--candidate",
                str(self.fake_engine),
                "--baseline",
                str(self.fake_engine),
                "--fastchess",
                str(self.fake_fastchess),
                "--rounds",
                "1",
                "--depth",
                "1",
                "--candidate-option",
                "BadOption",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("option must be NAME=VALUE", proc.stderr)

    def test_spsa_math(self) -> None:
        self.assertEqual(
            spsa.schedules(1, a=1.0, c=1.0, alpha=0.5, gamma=0.5, A=0.0),
            (1.0, 1.0),
        )
        a_k, c_k = spsa.schedules(
            2, a=1.0, c=1.0, alpha=1.0, gamma=1.0, A=1.0
        )
        self.assertAlmostEqual(a_k, 1.0 / 3.0)
        self.assertAlmostEqual(c_k, 0.5)
        with self.assertRaises(ValueError):
            spsa.schedules(0)
        with self.assertRaises(ValueError):
            spsa.schedules(1, a=0.0)
        with self.assertRaises(ValueError):
            spsa.schedules(1, c=0.0)
        with self.assertRaises(ValueError):
            spsa.schedules(1, alpha=-1.0)

        rng_one = random.Random(12)
        rng_two = random.Random(12)
        deltas_one = spsa.sample_deltas(8, rng_one)
        deltas_two = spsa.sample_deltas(8, rng_two)
        self.assertEqual(deltas_one, deltas_two)
        self.assertEqual(len(deltas_one), 8)
        self.assertTrue(all(delta in (-1, 1) for delta in deltas_one))
        with self.assertRaises(ValueError):
            spsa.sample_deltas(0, rng_one)

        plus, minus = spsa.propose_points(
            [10.0, 2.0],
            [1, -1],
            2.0,
            [5.0, 5.0],
            [0.0, 0.0],
            [20.0, 100.0],
        )
        self.assertEqual(plus, [20.0, 0.0])
        self.assertEqual(minus, [0.0, 12.0])
        with self.assertRaises(ValueError):
            spsa.propose_points([1.0], [2], 1.0, [1.0], [0.0], [10.0])

        gradient = spsa.estimate_gradient(0.6, 0.4, [1, -1], 0.5)
        self.assertAlmostEqual(gradient[0], 0.2)
        self.assertAlmostEqual(gradient[1], -0.2)
        with self.assertRaises(ValueError):
            spsa.estimate_gradient(0.5, 0.5, [1], 0.0)

        updated = spsa.update_parameters(
            [10.0, 10.0],
            [0.1, -0.1],
            2.0,
            [5.0, 5.0],
            [0.0, 0.0],
            [100.0, 100.0],
        )
        self.assertAlmostEqual(updated[0], 11.0)
        self.assertAlmostEqual(updated[1], 9.0)
        masked = spsa.update_parameters(
            [10.0, 10.0],
            [0.1, -0.1],
            2.0,
            [5.0, 5.0],
            [0.0, 0.0],
            [100.0, 100.0],
            active=[False, True],
        )
        self.assertAlmostEqual(masked[0], 10.0)
        self.assertAlmostEqual(masked[1], 9.0)
        clamped = spsa.update_parameters(
            [9.9],
            [1.0],
            2.0,
            [5.0],
            [0.0],
            [10.0],
        )
        self.assertEqual(clamped, [10.0])

        parameters = [spsa.Parameter("X", 0, 10, 100, 5)]
        settings = spsa.SpsaSettings(
            a=1.0, c=1.0, alpha=0.0, gamma=0.0, A=0.0, iterations=1, seed=1
        )
        theta, details = spsa.spsa_iteration(
            [10.0], [1], 0.6, 0.4, 1, parameters, settings
        )
        self.assertAlmostEqual(theta[0], 10.5)
        self.assertAlmostEqual(details["gradient"]["X"], 0.1)
        self.assertEqual(details["a_k"], 1.0)
        self.assertEqual(details["c_k"], 1.0)

        theta = [0.0]
        rng = random.Random(5)
        objective = lambda point: 1.0 / (1.0 + abs(point[0] - 10.0) / 10.0)
        start_score = objective(theta)
        for iteration in range(1, 51):
            a_k, c_k = spsa.schedules(
                iteration, a=20.0, c=1.0, alpha=0.602, gamma=0.101
            )
            deltas = spsa.sample_deltas(1, rng)
            plus, minus = spsa.propose_points(
                theta, deltas, c_k, [1.0], [-100.0], [100.0]
            )
            gradient = spsa.estimate_gradient(
                objective(plus), objective(minus), deltas, c_k
            )
            theta = spsa.update_parameters(
                theta, gradient, a_k, [1.0], [-100.0], [100.0]
            )
        self.assertGreater(theta[0], 5.0)
        self.assertGreater(objective(theta), start_score)

    def test_spsa_config_parsing(self) -> None:
        parameters = spsa.parse_parameters(
            [
                {
                    "name": "Move Overhead",
                    "min": 0,
                    "current": 30,
                    "max": 200,
                    "step": 5,
                }
            ]
        )
        self.assertEqual(
            parameters, [spsa.Parameter("Move Overhead", 0, 30, 200, 5)]
        )
        settings = spsa.parse_settings(
            {
                "parameters": [],
                "spsa": {
                    "iterations": 4,
                    "seed": 9,
                    "a": 1.5,
                    "c": 0.5,
                    "alpha": 0.6,
                    "gamma": 0.1,
                    "A": 2.0,
                },
            }
        )
        self.assertEqual(settings.iterations, 4)
        self.assertEqual(settings.seed, 9)
        self.assertEqual(settings.a, 1.5)
        self.assertEqual(settings.c, 0.5)
        self.assertEqual(settings.A, 2.0)
        defaults = spsa.parse_settings([])
        self.assertEqual(defaults.iterations, spsa.DEFAULT_ITERATIONS)
        self.assertEqual(defaults.seed, spsa.DEFAULT_SEED)

        bad_cases = [
            [],
            {"parameters": []},
            {"parameters": [{"name": "X", "min": 0, "current": 1, "max": 2}]},
            {"parameters": [{"name": "X", "min": 5, "current": 5,
                             "max": 5, "step": 1}]},
            {"parameters": [{"name": "X", "min": 0, "current": 11,
                             "max": 10, "step": 1}]},
            {"parameters": [{"name": "X", "min": 0, "current": 5,
                             "max": 10, "step": 0}]},
            {"parameters": [{"name": "X", "min": 0, "current": 5,
                             "max": 10, "step": 1},
                            {"name": "x", "min": 0, "current": 5,
                             "max": 10, "step": 1}]},
            {"parameters": [{"name": "X", "min": 0, "current": 5.5,
                             "max": 10, "step": 1}]},
            {"parameters": [{"name": "X", "min": True, "current": 1,
                             "max": 10, "step": 1}]},
        ]
        for data in bad_cases:
            with self.assertRaises(spsa.ConfigError):
                spsa.parse_parameters(data)
        for data in (
            {"spsa": {"iterations": 0}},
            {"spsa": {"seed": -1}},
            {"spsa": {"a": 0}},
            {"spsa": {"bogus": 1}},
        ):
            with self.assertRaises(spsa.ConfigError):
                spsa.parse_settings(data)

        config_path = self.temp / "tuner_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "parameters": [
                        {"name": "Hash", "min": 1, "current": 16,
                         "max": 64, "step": 8}
                    ],
                    "spsa": {"iterations": 2},
                }
            ),
            encoding="utf-8",
        )
        loaded, loaded_settings = spsa.load_config(str(config_path))
        self.assertEqual(loaded[0].name, "Hash")
        self.assertEqual(loaded_settings.iterations, 2)

        malformed = self.temp / "malformed.json"
        malformed.write_text("{not json", encoding="utf-8")
        with self.assertRaises(spsa.ConfigError):
            spsa.load_config(str(malformed))
        with self.assertRaises(spsa.ConfigError):
            spsa.load_config(str(self.temp / "missing_config.json"))

    def test_spsa_driver_with_mock_evaluator(self) -> None:
        parameters = [
            spsa.Parameter("A", 0, 20, 100, 10),
            spsa.Parameter("B", 0, 10, 50, 5),
        ]
        target = {"A": 60, "B": 30}
        calls: list[dict[str, int]] = []

        def evaluator(options: dict[str, int]) -> dict:
            calls.append(dict(options))
            self.assertIn(options["A"], range(0, 101))
            self.assertIn(options["B"], range(0, 51))
            distance = abs(options["A"] - target["A"]) + abs(options["B"] - target["B"])
            score = 1.0 - distance / 200.0
            return {
                "score": score,
                "games": 2,
                "wins": 1,
                "losses": 0,
                "draws": 1,
            }

        settings = spsa.SpsaSettings(
            a=2.0, c=1.0, alpha=0.602, gamma=0.101, A=0.0,
            iterations=5, seed=4,
        )
        logs: list[str] = []
        result = spsa.run_spsa(parameters, evaluator, settings, log=logs.append)
        self.assertEqual(result["iterations"], 5)
        self.assertEqual(result["evaluations"], len(calls))
        self.assertLessEqual(result["evaluations"], 1 + 2 * 5)
        self.assertEqual(len(result["history"]), 1 + 5 * 3)
        self.assertEqual(len(logs), 1 + 5)
        kinds = [entry["kind"] for entry in result["history"]]
        self.assertEqual(kinds.count("initial"), 1)
        self.assertEqual(kinds.count("plus"), 5)
        self.assertEqual(kinds.count("minus"), 5)
        self.assertEqual(kinds.count("update"), 5)
        scored = [
            entry for entry in result["history"]
            if entry["kind"] in ("initial", "plus", "minus")
        ]
        max_entry = max(scored, key=lambda entry: entry["score"])
        self.assertEqual(result["best_score"], max_entry["score"])
        self.assertEqual(result["best_parameters"], max_entry["parameters"])
        self.assertGreaterEqual(result["best_score"], result["initial_score"])
        self.assertEqual(result["initial_parameters"], {"A": 20, "B": 10})
        for name, value in result["best_parameters"].items():
            parameter = next(p for p in parameters if p.name == name)
            self.assertIsInstance(value, int)
            self.assertGreaterEqual(value, parameter.minimum)
            self.assertLessEqual(value, parameter.maximum)
        self.assertEqual(result["best_stats"]["games"], 2)
        self.assertEqual(result["spsa"]["a"], 2.0)

        calls.clear()
        repeated = spsa.run_spsa(parameters, evaluator, settings)
        self.assertEqual(repeated, result)

        bad_parameters = [spsa.Parameter("X", 0, 5, 10, 1)]
        with self.assertRaises(ValueError):
            spsa.run_spsa(
                bad_parameters,
                lambda options: {"score": 1.5},
                spsa.SpsaSettings(iterations=1),
            )

    def test_spsa_parse_match_output(self) -> None:
        text = "\n".join(
            [
                "game 1: A (W) vs B (B) | italian | 1-0 A wins (checkmate)",
                "Match: A (depth 1) vs B (depth 1)",
                "Games: 10 (A white on odd games)",
                "A wins: 4, draws: 2, B wins: 4",
                "Score (A): 5/10 (50.0%)",
                "Elo difference (A - B, 400 scale): +0.0",
                "Total time: 1.2s",
            ]
        )
        parsed = spsa.parse_match_output(text)
        self.assertEqual(parsed["games"], 10)
        self.assertEqual(parsed["wins"], 4)
        self.assertEqual(parsed["losses"], 4)
        self.assertEqual(parsed["draws"], 2)
        self.assertEqual(parsed["score"], 0.5)
        self.assertEqual(parsed["elo"], 0.0)
        with self.assertRaises(spsa.ConfigError):
            spsa.parse_match_output("no score here")

    def test_spsa_cli_with_fake_fastchess(self) -> None:
        config_path = self.temp / "spsa_cli_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "parameters": [
                        {"name": "Move Overhead", "min": 0, "current": 30,
                         "max": 200, "step": 5},
                        {"name": "Hash", "min": 1, "current": 16,
                         "max": 64, "step": 8},
                    ],
                    "spsa": {"iterations": 1, "seed": 2},
                }
            ),
            encoding="utf-8",
        )
        openings = self.temp / "spsa_openings.txt"
        openings.write_text("e2e4 e7e5\nd2d4 d7d5\n", encoding="utf-8")
        log_path = self.temp / "spsa_fc_log.json"
        if log_path.exists():
            log_path.unlink()
        output = self.temp / "spsa_best.json"
        proc = self.run_tool(
            "spsa.py",
            [
                "--config", str(config_path),
                "--engine", str(self.fake_engine),
                "--baseline", str(self.fake_engine),
                "--runner", "fastchess",
                "--fastchess", str(self.fake_fastchess),
                "--rounds", "1",
                "--depth", "1",
                "--concurrency", "1",
                "--match-seed", "4",
                "--seed", "2",
                "--iterations", "1",
                "--openings", str(openings),
                "--output", str(output),
                "--quiet",
            ],
            env={"FAKE_FC_LOG": str(log_path)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Best score:", proc.stdout)
        self.assertIn("Wrote best parameters", proc.stdout)
        self.assertTrue(output.exists())
        result = json.loads(output.read_text())
        self.assertEqual(result["best_parameters"], {"Move Overhead": 30, "Hash": 16})
        self.assertAlmostEqual(result["best_score"], 0.75)
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(result["evaluations"], 3)
        self.assertEqual(len(result["history"]), 4)
        self.assertEqual(result["best_stats"]["games"], 4)
        self.assertEqual(result["best_stats"]["wins"], 3)
        self.assertEqual(result["best_stats"]["losses"], 1)

        entry = json.loads(log_path.read_text())
        args = entry["argv"]
        self.assertIn("name=fake_engine.py-candidate", args)
        self.assertIn("name=fake_engine.py-baseline", args)
        move_overhead_options = [
            token for token in args if token.startswith("option.Move Overhead=")
        ]
        hash_options = [token for token in args if token.startswith("option.Hash=")]
        self.assertIn("option.Move Overhead=30", move_overhead_options)
        self.assertIn("option.Hash=16", hash_options)
        self.assertTrue(
            any(token in ("option.Move Overhead=25", "option.Move Overhead=35")
                for token in move_overhead_options)
        )
        self.assertTrue(
            any(token in ("option.Hash=8", "option.Hash=24")
                for token in hash_options)
        )
        self.assertTrue(entry["openings_exists"])
        self.assertEqual(len(entry["openings_text"].splitlines()), 2)
        self.assertFalse(Path(entry["openings_path"]).exists())

        if log_path.exists():
            log_path.unlink()
        stdout_run = self.run_tool(
            "spsa.py",
            [
                "--config", str(config_path),
                "--engine", str(self.fake_engine),
                "--runner", "fastchess",
                "--fastchess", str(self.fake_fastchess),
                "--rounds", "1",
                "--depth", "1",
                "--concurrency", "1",
                "--match-seed", "4",
                "--seed", "2",
                "--iterations", "1",
                "--openings", str(openings),
                "--quiet",
            ],
            env={"FAKE_FC_LOG": str(log_path)},
        )
        self.assertEqual(stdout_run.returncode, 0, stdout_run.stderr)
        printed = json.loads(stdout_run.stdout)
        self.assertEqual(printed["best_parameters"], {"Move Overhead": 30, "Hash": 16})

    def test_spsa_cli_errors(self) -> None:
        bad_config = self.temp / "spsa_bad_config.json"
        bad_config.write_text(
            json.dumps(
                {
                    "parameters": [
                        {"name": "Move Overhead", "min": 100, "current": 30,
                         "max": 10, "step": 5}
                    ]
                }
            ),
            encoding="utf-8",
        )
        proc = self.run_tool(
            "spsa.py",
            ["--config", str(bad_config), "--engine", str(self.fake_engine)],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("min must be less than max", proc.stderr)

        malformed = self.temp / "spsa_malformed.json"
        malformed.write_text("{oops", encoding="utf-8")
        proc = self.run_tool(
            "spsa.py",
            ["--config", str(malformed), "--engine", str(self.fake_engine)],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("invalid JSON", proc.stderr)

        config_path = self.temp / "spsa_error_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "parameters": [
                        {"name": "Move Overhead", "min": 0, "current": 30,
                         "max": 200, "step": 5}
                    ]
                }
            ),
            encoding="utf-8",
        )
        proc = self.run_tool(
            "spsa.py",
            [
                "--config", str(config_path),
                "--engine", str(self.fake_engine),
                "--runner", "fastchess",
                "--fastchess", str(self.fake_fastchess),
                "--candidate-option", "Move Overhead=10",
                "--iterations", "1",
            ],
            env={"FAKE_FC_LOG": str(self.temp / "spsa_error_log.json")},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("conflicts with a tuned parameter", proc.stderr)

        proc = self.run_tool(
            "spsa.py",
            [
                "--config", str(config_path),
                "--engine", str(self.fake_engine),
                "--runner", "fastchess",
                "--fastchess", str(self.temp / "missing_fc"),
                "--iterations", "1",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertIn("fastchess", proc.stderr)

        proc = self.run_tool(
            "spsa.py",
            [
                "--config", str(config_path),
                "--engine", str(self.fake_engine),
                "--runner", "match",
                "--openings", str(self.temp / "missing_openings.txt"),
                "--iterations", "1",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("opening file not found", proc.stderr)

    def test_parallel_sprt_self_play_continues(self) -> None:
        proc = self.run_tool(
            "match.py",
            [
                "--a", str(self.fake_engine),
                "--b", str(self.fake_engine),
                "--games", "8",
                "--a-depth", "1",
                "--b-depth", "1",
                "--parallel", "4",
                "--max-moves", "10",
                "--openings", str(TOOLS / "openings_random.txt"),
                "--seed", "5",
                "--sprt", "-1", "1",
                "--quiet",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Games: 8", proc.stdout)
        self.assertIn("SPRT: continue after 8 games", proc.stdout)
        self.assertIn("CI", proc.stdout)

    def test_parallel_sprt_accepts_h1_and_cleans_up(self) -> None:
        pid_log = self.temp / "pids.log"
        if pid_log.exists():
            pid_log.unlink()
        start = time.monotonic()
        proc = self.run_tool(
            "match.py",
            [
                "--a", str(self.fake_engine),
                "--b", str(self.fake_engine),
                "--a-option", "Skill=5",
                "--b-option", "Skill=-1",
                "--a-option", "Delay=30",
                "--b-option", "Delay=30",
                "--games", "200",
                "--a-depth", "1",
                "--b-depth", "1",
                "--parallel", "4",
                "--max-moves", "40",
                "--openings", str(TOOLS / "openings_random.txt"),
                "--seed", "7",
                "--sprt", "0", "400",
                "--quiet",
            ],
            env={"FAKE_PID_LOG": str(pid_log)},
        )
        elapsed = time.monotonic() - start
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("SPRT: accept H1", proc.stdout)
        self.assertNotIn("Engine failures:", proc.stdout)
        match_games = re.search(r"^Games: (\d+)", proc.stdout, re.MULTILINE)
        if match_games is None:
            self.fail(proc.stdout)
        games = int(match_games.group(1))
        self.assertGreaterEqual(games, 1)
        self.assertLess(games, 20)
        self.assertLess(elapsed, 90.0)
        time.sleep(0.2)
        self.assertTrue(pid_log.exists(), "fake engine did not record pids")
        pids = [int(line) for line in pid_log.read_text().splitlines() if line]
        self.assertTrue(pids)
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists():
                state = stat.read_text().rsplit(")", 1)[1].split()[0]
                self.assertEqual(state, "Z", f"engine pid {pid} still alive")

    def test_match_without_sprt_unchanged(self) -> None:
        proc = self.run_tool(
            "match.py",
            [
                "--a", str(self.fake_engine),
                "--b", str(self.fake_engine),
                "--a-option", "Skill=5",
                "--b-option", "Skill=0",
                "--games", "2",
                "--a-depth", "1",
                "--b-depth", "1",
                "--parallel", "2",
                "--max-moves", "10",
                "--openings", str(TOOLS / "openings_random.txt"),
                "--quiet",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Games: 2", proc.stdout)
        self.assertNotIn("SPRT:", proc.stdout)

    def test_gate_presets_and_statistics(self) -> None:
        self.assertEqual(gate.PRESETS["stc"]["tc"], "10+0.1")
        self.assertEqual(gate.PRESETS["ltc"]["tc"], "60+0.6")
        for preset in gate.PRESETS.values():
            self.assertTrue(str(preset["openings"]).endswith("tools/openings_random.txt"))
        self.assertGreater(
            int(gate.PRESETS["stc"]["pairs"]), int(gate.PRESETS["ltc"]["pairs"])
        )

        results = [
            {"game": 1, "winner": "A"},
            {"game": 2, "winner": None},
            {"game": 3, "winner": None},
            {"game": 4, "winner": None},
            {"game": 5, "winner": None},
            {"game": 6, "winner": "B"},
        ]
        self.assertEqual(gate.pair_scores(results), [1.5, 1.0, 0.5])
        self.assertEqual(gate.pentanomial_counts([1.5, 1.0, 0.5]), [0, 1, 1, 1, 0])
        stats = gate.score_statistics(results, 0.95)
        self.assertEqual(stats["games"], 6)
        self.assertEqual(stats["pairs"], 3)
        self.assertEqual(stats["wins"], 1)
        self.assertEqual(stats["draws"], 4)
        self.assertEqual(stats["losses"], 1)
        self.assertAlmostEqual(stats["score_fraction"], 0.5)
        self.assertAlmostEqual(stats["elo"], 0.0, places=9)
        lo, hi = stats["score_ci_pentanomial"]
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(stats["interval_kind"], "pentanomial")
        scores = [1.5, 1.0, 0.5]
        mean = sum(scores) / 3.0
        variance = sum((score - mean) ** 2 for score in scores) / 2.0
        self.assertAlmostEqual(stats["mean_pair_score"], mean)
        self.assertAlmostEqual(stats["pair_variance"], variance)
        z = statistics.NormalDist().inv_cdf(0.975)
        self.assertAlmostEqual(lo, 0.5 - z * math.sqrt(variance / 12.0))
        self.assertAlmostEqual(hi, 0.5 + z * math.sqrt(variance / 12.0))
        self.assertEqual(
            stats["score_ci_wilson"], list(match.wilson_interval(0.5, 6, z))
        )

        all_wins = [
            {"game": index, "winner": "A"} for index in range(1, 5)
        ]
        win_stats = gate.score_statistics(all_wins, 0.95)
        self.assertIsNone(win_stats["elo"])
        self.assertEqual(win_stats["pair_counts"], [0, 0, 0, 0, 2])
        self.assertEqual(win_stats["score_ci"], [1.0, 1.0])

    def test_gate_pentanomial_sprt(self) -> None:
        sprt = gate.PentanomialSprt(0.0, 400.0, 0.05, 0.05, 0.0)
        self.assertAlmostEqual(sprt.lower, math.log(0.05 / 0.95))
        self.assertAlmostEqual(sprt.upper, math.log(0.95 / 0.05))
        self.assertEqual(sprt.decision_for_llr(sprt.upper), "accept_h1")
        self.assertEqual(sprt.decision_for_llr(sprt.lower), "accept_h0")
        self.assertEqual(sprt.decision_for_llr(0.0), "continue")
        self.assertGreater(sprt.llr([0, 0, 0, 0, 3]), sprt.upper)
        self.assertLess(sprt.llr([3, 0, 0, 0, 0]), sprt.lower)
        report = sprt.report([0, 0, 0, 0, 3])
        self.assertEqual(report["decision"], "accept_h1")
        self.assertEqual(report["pairs"], 3)
        self.assertAlmostEqual(sum(report["pair_probabilities_h0"]), 1.0)
        self.assertAlmostEqual(sum(report["pair_probabilities_h1"]), 1.0)
        with self.assertRaises(gate.GateError):
            sprt.llr([1, 2])
        with self.assertRaises(gate.GateError):
            sprt.llr([-1, 0, 0, 0, 0])

        self.assertAlmostEqual(sum(gate.pair_probabilities(0.0, 0.0)), 1.0)
        self.assertAlmostEqual(
            gate.pair_probabilities(0.0, 0.0)[0],
            gate.pair_probabilities(0.0, 0.0)[4],
        )
        draw_elo = gate.draw_elo_from_rate(0.4)
        pwin, pdraw, ploss = gate.elo_to_prob(0.0, draw_elo)
        self.assertAlmostEqual(pdraw, 0.4)
        self.assertAlmostEqual(pwin, ploss)
        self.assertAlmostEqual(
            sum(gate.pair_probabilities(10.0, draw_elo)), 1.0
        )
        with self.assertRaises(gate.GateError):
            gate.PentanomialSprt(5.0, 5.0)
        with self.assertRaises(gate.GateError):
            gate.PentanomialSprt(0.0, 5.0, alpha=0.0)
        with self.assertRaises(gate.GateError):
            gate.PentanomialSprt(0.0, 5.0, beta=1.0)
        with self.assertRaises(gate.GateError):
            gate.PentanomialSprt(0.0, 5.0, draw_elo=-1.0)

    def test_gate_verdict_rule(self) -> None:
        self.assertEqual(gate.decide_verdict("accept_h1", 0.4, 0.6)[0], "accept")
        self.assertEqual(gate.decide_verdict("continue", 0.51, 0.6)[0], "accept")
        self.assertEqual(gate.decide_verdict("accept_h0", 0.4, 0.6)[0], "reject")
        self.assertEqual(gate.decide_verdict("continue", 0.4, 0.49)[0], "reject")
        self.assertEqual(gate.decide_verdict("continue", 0.4, 0.5)[0], "continue")
        self.assertEqual(gate.decide_verdict("continue", 0.5, 0.6)[0], "continue")
        self.assertEqual(gate.decide_verdict("continue", 0.4, 0.6)[0], "continue")

    def test_gate_match_parsing_and_options(self) -> None:
        output = "\n".join(
            [
                "game 1: arsenic (W) vs arsenic (B) | italian | 1-0 arsenic wins (checkmate) | 1 plies | 0.1s",
                "game 2: arsenic (W) vs arsenic (B) | italian | 1-0 arsenic wins (checkmate) | 2 plies | 0.1s",
                "game 3: arsenic (W) vs arsenic (B) | italian | 1/2-1/2 draw (move limit) | 4 plies | 0.2s",
                "game 4: arsenic (W) vs arsenic (B) | italian | 0-1 arsenic wins (checkmate) | 3 plies | 0.1s",
            ]
        )
        results = gate.parse_match_results(output)
        self.assertEqual(
            [result["winner"] for result in results], ["A", "B", None, "A"]
        )

        merged = gate.merge_options(
            {"UCI_LimitStrength": True, "UCI_Elo": 2200},
            ["UCI_Elo=2400", "EvalFile=/tmp/v5.nnue"],
        )
        self.assertEqual(
            merged,
            [
                ("EvalFile", "/tmp/v5.nnue"),
                ("UCI_Elo", "2400"),
                ("UCI_LimitStrength", "true"),
            ],
        )
        with self.assertRaises(gate.GateError):
            gate.merge_options([], ["BadOption"])

        side_a = {
            "path": str(self.fake_engine),
            "options": [("EvalFile", "/tmp/net.nnue"), ("Hash", "64")],
        }
        side_b = {"path": str(self.fake_engine), "options": []}
        argv = gate.build_match_argv(
            side_a,
            side_b,
            7,
            "10+0.1",
            str(TOOLS / "openings_random.txt"),
            11,
            2,
            0.95,
        )
        self.assertEqual(argv[argv.index("--a-tc") + 1], "10+0.1")
        self.assertEqual(argv[argv.index("--b-tc") + 1], "10+0.1")
        self.assertEqual(argv[argv.index("--games") + 1], "14")
        self.assertIn("EvalFile=/tmp/net.nnue", argv)
        self.assertIn("Hash=64", argv)
        self.assertEqual(argv[argv.index("--openings") + 1], str(TOOLS / "openings_random.txt"))

    def test_gate_ladder_loading_and_listing(self) -> None:
        ladder = gate.load_ladder(TOOLS / "ladder.json")
        names = [rung["name"] for rung in ladder["rungs"]]
        self.assertIn("arsenic-previous", names)
        previous = gate.find_rung(ladder, "arsenic-previous")
        self.assertEqual(previous["kind"], "previous-arsenic")
        self.assertEqual(previous.get("env"), "ARSENIC_BASELINE")
        external = [
            rung for rung in ladder["rungs"] if rung.get("kind") == "external"
        ]
        self.assertTrue(external)
        self.assertTrue(all(rung["engine"] == "stockfish" for rung in external))
        for rung in external:
            self.assertIn("UCI_LimitStrength", rung["options"])
            self.assertIn("UCI_Elo", rung["options"])

        proc = self.run_tool("gate.py", ["--list-ladder"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Opponent ladder:", proc.stdout)
        self.assertIn("arsenic-previous:", proc.stdout)

        missing_ladder = self.temp / "gate_missing_ladder.json"
        missing_binary = self.temp / "missing_engine_binary"
        missing_ladder.write_text(
            json.dumps(
                {
                    "rungs": [
                        {
                            "name": "ghost",
                            "kind": "external",
                            "engine": str(missing_binary),
                            "env": "GATE_TEST_ENGINE",
                            "description": "missing engine",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        proc = self.run_tool(
            "gate.py",
            ["--list-ladder", "--ladder", str(missing_ladder)],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ghost: missing", proc.stdout)
        self.assertIn("set GATE_TEST_ENGINE to override", proc.stdout)

        proc = self.run_tool(
            "gate.py",
            ["--list-ladder", "--ladder", str(missing_ladder)],
            env={"GATE_TEST_ENGINE": str(self.fake_engine)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(str(self.fake_engine), proc.stdout)

        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                "ladder:ghost",
                "--tc",
                "1+0.01",
                "--games",
                "2",
                "--ladder",
                str(missing_ladder),
                "--openings",
                str(TOOLS / "openings_random.txt"),
            ],
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("skipped for baseline B", proc.stderr)
        self.assertIn("never installs", proc.stderr)

        bad_ladder = self.temp / "gate_bad_ladder.json"
        bad_ladder.write_text(
            json.dumps(
                {"rungs": [{"name": "dup", "engine": "x"}, {"name": "dup", "engine": "y"}]}
            ),
            encoding="utf-8",
        )
        proc = self.run_tool(
            "gate.py", ["--list-ladder", "--ladder", str(bad_ladder)]
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("duplicate ladder rung", proc.stderr)

    def test_gate_cli_fake_accept_and_report(self) -> None:
        openings = self.temp / "gate_openings.txt"
        openings.write_text("e2e4 e7e5\nd2d4 d7d5\n", encoding="utf-8")
        report_path = self.temp / "gate_accept.json"
        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--a-option",
                "Skill=5",
                "--b-option",
                "Skill=-1",
                "--a-option",
                "EvalFile=/tmp/a.nnue",
                "--b-option",
                "Hash=16",
                "--tc",
                "2+0.02",
                "--pairs",
                "3",
                "--openings",
                str(openings),
                "--seed",
                "3",
                "--parallel",
                "2",
                "--max-moves",
                "10",
                "--elo0",
                "0",
                "--elo1",
                "400",
                "--report",
                str(report_path),
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Verdict: ACCEPT", proc.stdout)
        self.assertIn("SPRT (pentanomial): accept H1", proc.stdout)
        self.assertIn("Elo (A - B", proc.stdout)
        self.assertTrue(report_path.exists())
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["format"], "arsenic-gate-report")
        self.assertEqual(report["preset"], "stc")
        self.assertEqual(report["time_control"], "2+0.02")
        self.assertEqual(report["results"]["games"], 6)
        self.assertEqual(report["results"]["pairs"], 3)
        self.assertEqual(report["results"]["wins"], 6)
        self.assertEqual(report["results"]["draws"], 0)
        self.assertEqual(report["results"]["losses"], 0)
        self.assertEqual(report["results"]["pair_counts"], [0, 0, 0, 0, 3])
        self.assertEqual(report["sprt"]["decision"], "accept_h1")
        self.assertEqual(report["sprt"]["elo1"], 400.0)
        self.assertEqual(report["verdict"], "accept")
        self.assertEqual(report["exit_code"], 0)
        self.assertIn(["EvalFile", "/tmp/a.nnue"], report["engines"]["a"]["options"])
        self.assertIn(["Hash", "16"], report["engines"]["b"]["options"])

    def test_gate_cli_fake_reject_and_continue(self) -> None:
        openings = self.temp / "gate_verdict_openings.txt"
        openings.write_text("e2e4 e7e5\nd2d4 d7d5\n", encoding="utf-8")
        reject_report = self.temp / "gate_reject.json"
        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--a-option",
                "Skill=-1",
                "--b-option",
                "Skill=5",
                "--tc",
                "2+0.02",
                "--pairs",
                "2",
                "--openings",
                str(openings),
                "--max-moves",
                "10",
                "--elo0",
                "0",
                "--elo1",
                "400",
                "--report",
                str(reject_report),
            ],
        )
        self.assertEqual(proc.returncode, gate.REJECT, proc.stderr)
        self.assertIn("Verdict: REJECT", proc.stdout)
        report = json.loads(reject_report.read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["exit_code"], gate.REJECT)
        self.assertEqual(report["sprt"]["decision"], "accept_h0")
        self.assertEqual(report["results"]["losses"], 4)

        continue_report = self.temp / "gate_continue.json"
        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--a-option",
                "Skill=0",
                "--b-option",
                "Skill=0",
                "--tc",
                "2+0.02",
                "--pairs",
                "2",
                "--openings",
                str(openings),
                "--max-moves",
                "4",
                "--elo1",
                "400",
                "--report",
                str(continue_report),
            ],
        )
        self.assertEqual(proc.returncode, gate.CONTINUE, proc.stderr)
        self.assertIn("Verdict: CONTINUE", proc.stdout)
        report = json.loads(continue_report.read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "continue")
        self.assertEqual(report["exit_code"], gate.CONTINUE)
        self.assertEqual(report["sprt"]["decision"], "continue")

    def test_gate_cli_errors(self) -> None:
        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--games",
                "3",
                "--tc",
                "1+0.01",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--games must be even", proc.stderr)

        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--tc",
                "1+0.01",
                "--elo0",
                "5",
                "--elo1",
                "5",
            ],
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("elo0 < elo1", proc.stderr)

        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--tc",
                "1+0.01",
                "--games",
                "2",
                "--openings",
                str(self.temp / "does_not_exist.txt"),
            ],
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("opening file not found", proc.stderr)

        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                str(self.fake_engine),
                "--tc",
                "1+0.01",
                "--games",
                "2",
                "--openings",
                str(TOOLS / "openings_random.txt"),
                "--a-option",
                "BadOption",
            ],
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("option must be NAME=VALUE", proc.stderr)

        proc = self.run_tool(
            "gate.py",
            [
                "--a",
                str(self.fake_engine),
                "--b",
                "ladder:no-such-rung",
                "--tc",
                "1+0.01",
                "--games",
                "2",
                "--openings",
                str(TOOLS / "openings_random.txt"),
            ],
        )
        self.assertEqual(proc.returncode, gate.ERROR)
        self.assertIn("unknown ladder rung", proc.stderr)

    def test_board_key_normalizes_side_castling_and_en_passant(self) -> None:
        white = "4k3/8/8/3p4/8/8/4P3/4K3 w KQkq e3 12 34"
        white_plain = "4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1"
        black_equivalent = "4k3/4p3/8/8/3P4/8/8/4K3 b KQkq - 8 21"
        self.assertEqual(board_key.board_key_text(white), board_key.board_key_text(white_plain))
        self.assertEqual(
            board_key.board_key_text(white), board_key.board_key_text(black_equivalent)
        )
        self.assertEqual(len(board_key.board_key_text(white)), 48)
        with self.assertRaises(board_key.FenError):
            board_key.board_key("not a fen")

    def _write_bullet_record(self, path: Path, fen: str) -> None:
        occupancy, packed = board_key.board_key(fen)
        record = occupancy.to_bytes(8, "little") + packed + bytes(8)
        path.write_bytes(record)

    def test_check_overlap_filters_by_board_key(self) -> None:
        work = self.temp / "overlap"
        work.mkdir(exist_ok=True)
        target_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        data = work / "target.data"
        self._write_bullet_record(data, target_fen)
        val = work / "val.txt"
        val_lines = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Qkq - 7 34 | 99 | 0-1",
            "4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1 | 10 | 1/2-1/2",
        ]
        val.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
        out = work / "disjoint.txt"
        stats_path = work / "stats.json"
        proc = self.run_tool(
            "nnue/check_overlap.py",
            [
                "--val", str(val),
                "--data", str(data),
                "--out", str(out),
                "--stats", str(stats_path),
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("matched_lines=2", proc.stdout)
        self.assertIn("unique_board_keys=2", proc.stdout)
        self.assertIn("disjoint_lines=1", proc.stdout)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["validation"]["duplicate_lines"], 1)
        self.assertEqual(stats["matched_lines"], 2)
        self.assertEqual(stats["output"]["lines"], 1)
        self.assertEqual(out.read_text(encoding="utf-8"), val_lines[2] + "\n")

    def test_check_overlap_reads_arsp_dataset(self) -> None:
        binary = ROOT / "build" / "arsp" / ("arsp.exe" if os.name == "nt" else "arsp")
        if not binary.is_file():
            self.skipTest("arsp binary is not built")
        work = self.temp / "overlap-arsp"
        work.mkdir(exist_ok=True)
        source = work / "source.txt"
        source.write_text(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0\n",
            encoding="utf-8",
        )
        dataset = work / "dataset.arsp"
        result = subprocess.run(
            [str(binary), "pack", "--input", str(source), "--dataset", str(dataset)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        val = work / "val.txt"
        val.write_text(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Qkq - 4 12 | 25 | 1-0\n"
            "4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1 | 10 | 1/2-1/2\n",
            encoding="utf-8",
        )
        proc = self.run_tool(
            "nnue/check_overlap.py",
            ["--val", str(val), "--arsp", str(dataset)],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("target=arsp", proc.stdout)
        self.assertIn("matched_lines=1", proc.stdout)
        self.assertIn("disjoint_lines=1", proc.stdout)

    def test_validation_set_metadata_is_complete(self) -> None:
        metadata = json.loads(
            (TOOLS / "nnue" / "val_deep.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["format"], "arsenic-validation-set")
        self.assertEqual(metadata["recipe"]["seed"], 900001)
        self.assertEqual(metadata["recipe"]["games"], 600)
        self.assertEqual(metadata["positions"], 16864)
        self.assertEqual(len(metadata["sha256"]), 64)
        self.assertIn("snapshot 811", metadata["filter"]["dataset"])
        openings = ROOT / metadata["recipe"]["openings"]
        self.assertEqual(
            hashlib.sha256(openings.read_bytes()).hexdigest(),
            metadata["recipe"]["openings_sha256"],
        )

    def test_mate_label_thresholds(self) -> None:
        self.assertEqual(labels.resolve_mate_threshold(None, False), 29000)
        self.assertEqual(labels.resolve_mate_threshold(None, True), 10000)
        self.assertEqual(labels.resolve_mate_threshold(10000, True), 10000)
        self.assertEqual(labels.resolve_mate_threshold(5000, False), 5000)
        with self.assertRaises(ValueError):
            labels.resolve_mate_threshold(29000, True)
        with self.assertRaises(ValueError):
            labels.resolve_mate_threshold(0, False)
        scores = [-29999, -10000, -500, 0, 9999, 10000, 29999]
        self.assertEqual(labels.clipped_label_count(scores), 2)
        self.assertEqual(
            labels.nonmate_mask(scores, 29000),
            [False, True, True, True, True, True, False],
        )
        self.assertEqual(
            labels.nonmate_mask(scores, 10000),
            [False, False, True, True, True, False, False],
        )


FAKE_TACTICS_ENGINE_SOURCE = r'''#!/usr/bin/env python3
import json
import os
import sys

sys.path.insert(0, __TOOLS_DIR__)

import match


def main():
    log_path = os.environ.get("FAKE_TACTICS_OPTION_LOG")
    map_path = os.environ.get("FAKE_TACTICS_MAP")
    mapping = {}
    if map_path:
        with open(map_path, encoding="utf-8") as handle:
            mapping = json.load(handle)
    board = match.Board.startpos()
    current_fen = ""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if line == "uci":
            print("id name FakeTactics", flush=True)
            print("uciok", flush=True)
        elif tokens[0] == "setoption":
            if log_path:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        elif line == "isready":
            print("readyok", flush=True)
        elif tokens[0] == "position":
            if len(tokens) > 1 and tokens[1] == "startpos":
                board = match.Board.startpos()
                current_fen = ""
            elif len(tokens) > 1 and tokens[1] == "fen":
                idx = tokens.index("moves") if "moves" in tokens else len(tokens)
                current_fen = " ".join(tokens[2:idx])
                board = match.Board.from_fen(current_fen)
        elif tokens[0] == "go":
            entry = mapping.get(current_fen)
            if isinstance(entry, dict):
                move = entry["move"]
                info = entry["info"]
            elif isinstance(entry, str):
                move = entry
                info = f"info depth 1 score cp 0 pv {move}"
            else:
                legal = board.legal_moves()
                move = match.move_to_uci(legal[0]) if legal else "(none)"
                info = f"info depth 1 score cp 0 pv {move}"
            print(info, flush=True)
            print(f"bestmove {move}", flush=True)
        elif line == "quit":
            break


if __name__ == "__main__":
    main()
'''


class TacticsGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.temp = Path(cls.tempdir.name)
        cls.fake_engine = cls.temp / "fake_tactics_engine.py"
        source = FAKE_TACTICS_ENGINE_SOURCE.replace(
            "__TOOLS_DIR__", repr(str(TOOLS))
        )
        cls.fake_engine.write_text(source, encoding="utf-8")
        cls.fake_engine.chmod(0o755)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def run_tool(self, script: str, args: list[str], env: dict | None = None,
                 timeout: float = 120.0) -> subprocess.CompletedProcess:
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        return subprocess.run(
            [sys.executable, str(TOOLS / script), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=full_env,
            check=False,
        )

    def test_tactics_positions_and_validation(self) -> None:
        tactics.validate_tactics()
        self.assertEqual(len(tactics.TACTICS), 28)
        loss_fens = {
            "r2q1rk1/1b1n1ppp/p1pbpn2/1p4N1/3PP3/2N5/PPQ1BPPP/R1B2RK1 b - - 0 12": "c6c5",
            "1k1r3r/1ppq2pp/2nbp3/p2np1B1/PPB1N3/2PP4/5PPP/R2Q1RK1 b - - 1 14": "d8f8",
            "r1b1k2r/ppppqppp/5n2/2b1N3/2BnP3/2N5/PPPP1PPP/R1BQK2R w KQkq - 1 7": "e5f7",
        }
        by_fen = {test["fen"]: test for test in tactics.TACTICS}
        for fen, forbidden in loss_fens.items():
            self.assertIn(fen, by_fen)
            self.assertIn("allowed", by_fen[fen])
            self.assertIn(forbidden, by_fen[fen]["forbidden"])
        gate_tests = [test for test in tactics.TACTICS if "forbidden" in test]
        self.assertGreaterEqual(len(gate_tests), 9)
        for test in gate_tests:
            self.assertTrue(test["allowed"])
            self.assertTrue(test["forbidden"])
            self.assertFalse(set(test["allowed"]) & set(test["forbidden"]))

        with self.assertRaises(SystemExit):
            tactics.validate_tactics(
                [
                    {
                        "name": "overlap",
                        "fen": "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
                        "allowed": ("e1e2",),
                        "forbidden": ("e1e2",),
                    }
                ]
            )
        with self.assertRaises(SystemExit):
            tactics.validate_tactics(
                [
                    {
                        "name": "illegal forbidden",
                        "fen": "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
                        "allowed": ("e1e2",),
                        "forbidden": ("a1a2",),
                    }
                ]
            )

    def test_tactics_run_test_allowed_and_forbidden(self) -> None:
        class StubEngine:
            def __init__(self, lines: list[str]):
                self.lines = list(lines)

            def send(self, command: str) -> None:
                pass

            def wait_for(self, predicate, timeout: float, what: str) -> str:
                for line in self.lines:
                    if predicate(line):
                        return line
                raise AssertionError("missing bestmove")

        gate_test = {
            "name": "gate",
            "fen": "r2q1rk1/1b1n1ppp/p1pbpn2/1p4N1/3PP3/2N5/PPQ1BPPP/R1B2RK1 b - - 0 12",
            "allowed": ("e6e5", "h7h6"),
            "forbidden": ("c6c5",),
        }
        ok, detail = tactics.run_test(
            StubEngine(["info depth 1 score cp -9 pv e6e5", "bestmove e6e5"]),
            gate_test,
            "go depth 1",
            5.0,
        )
        self.assertTrue(ok, detail)
        ok, detail = tactics.run_test(
            StubEngine(["info depth 1 score cp -9 pv h7h6", "bestmove h7h6"]),
            gate_test,
            "go depth 1",
            5.0,
        )
        self.assertTrue(ok, detail)
        ok, detail = tactics.run_test(
            StubEngine(["info depth 1 score cp 26 pv c6c5", "bestmove c6c5"]),
            gate_test,
            "go depth 1",
            5.0,
        )
        self.assertFalse(ok)
        self.assertIn("forbidden", detail)
        ok, detail = tactics.run_test(
            StubEngine(["bestmove d6c7"]),
            gate_test,
            "go depth 1",
            5.0,
        )
        self.assertFalse(ok)
        self.assertIn("expected", detail)

        mate_test = {
            "name": "mate",
            "fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
            "allowed": ("a1a8",),
            "forbidden": ("a1a7",),
            "mate": 1,
        }
        ok, detail = tactics.run_test(
            StubEngine(["info score mate 1 pv a1a8", "bestmove a1a8"]),
            mate_test,
            "go depth 1",
            5.0,
        )
        self.assertTrue(ok, detail)
        ok, detail = tactics.run_test(
            StubEngine(["info score mate 1 pv a1a7", "bestmove a1a7"]),
            mate_test,
            "go depth 1",
            5.0,
        )
        self.assertFalse(ok)
        self.assertIn("forbidden", detail)

    def test_tactics_build_options_and_eval_file(self) -> None:
        net = self.temp / "candidate.nnue"
        net.write_bytes(b"TROXNNUE")
        self.assertEqual(tactics.build_options([], None), [])
        self.assertEqual(
            tactics.build_options(["Hash=64"], None), [("Hash", "64")]
        )
        self.assertEqual(
            tactics.build_options(
                ["EvalFile=old.nnue", "Hash=64"], str(net)
            ),
            [("Hash", "64"), ("EvalFile", str(net))],
        )
        with self.assertRaises(SystemExit):
            tactics.build_options(["BadOption"], None)
        with self.assertRaises(SystemExit):
            tactics.build_options([], str(self.temp / "missing.nnue"))

        args = tactics.build_parser().parse_args(
            ["--option", "Hash=32", "--eval-file", str(net), "--depth", "4"]
        )
        self.assertEqual(args.option, ["Hash=32"])
        self.assertEqual(args.eval_file, str(net))
        self.assertEqual(args.depth, 4)

    def test_tactics_cli_eval_file_and_gate_exit_codes(self) -> None:
        net = self.temp / "candidate.nnue"
        net.write_bytes(b"TROXNNUE")
        option_log = self.temp / "tactics_options.log"
        if option_log.exists():
            option_log.unlink()
        mapping_path = self.temp / "tactics_map.json"
        allowed_map = {}
        for test in tactics.TACTICS:
            move = tactics.allowed_moves(test)[0]
            if "mate" in test:
                info = f"info depth 1 score mate {test['mate']} pv {move}"
            elif "min_cp" in test:
                info = f"info depth 1 score cp {test['min_cp']} pv {move}"
            else:
                info = f"info depth 1 score cp 0 pv {move}"
            allowed_map[test["fen"]] = {"move": move, "info": info}
        mapping_path.write_text(json.dumps(allowed_map), encoding="utf-8")

        proc = self.run_tool(
            "tactics.py",
            [
                "--engine",
                str(self.fake_engine),
                "--depth",
                "1",
                "--eval-file",
                str(net),
                "--option",
                "Hash=32",
            ],
            env={
                "FAKE_TACTICS_MAP": str(mapping_path),
                "FAKE_TACTICS_OPTION_LOG": str(option_log),
            },
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Gate: PASS", proc.stdout)
        self.assertIn("28 passed, 0 failed", proc.stdout)
        self.assertIn(f"EvalFile={net}", proc.stdout)
        logged = option_log.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"setoption name EvalFile value {net}", logged)
        self.assertIn("setoption name Hash value 32", logged)

        c5_fen = (
            "r2q1rk1/1b1n1ppp/p1pbpn2/1p4N1/3PP3/2N5/PPQ1BPPP/R1B2RK1 "
            "b - - 0 12"
        )
        bad_map = dict(allowed_map)
        bad_map[c5_fen] = {
            "move": "c6c5",
            "info": "info depth 1 score cp 26 pv c6c5",
        }
        mapping_path.write_text(json.dumps(bad_map), encoding="utf-8")
        proc = self.run_tool(
            "tactics.py",
            [
                "--engine",
                str(self.fake_engine),
                "--depth",
                "1",
                "--timeout",
                "10",
            ],
            env={"FAKE_TACTICS_MAP": str(mapping_path)},
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("Gate: FAIL", proc.stdout)
        self.assertIn("12...c5 blunder", proc.stdout)
        self.assertIn("forbidden", proc.stdout)
        self.assertIn("27 passed, 1 failed", proc.stdout)

        proc = self.run_tool(
            "tactics.py",
            [
                "--engine",
                str(self.fake_engine),
                "--depth",
                "1",
                "--eval-file",
                str(self.temp / "missing.nnue"),
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("eval file not found", proc.stderr)

        proc = self.run_tool("tactics.py", ["--list"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Tactics positions (28):", proc.stdout)
        self.assertIn("forbidden c6c5", proc.stdout)


if __name__ == "__main__":
    unittest.main()
