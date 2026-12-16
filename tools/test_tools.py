#!/usr/bin/env python3
"""Smoke tests for the tools/ match harness and opening generator.

Runs with the standard library only:

  python3 tools/test_tools.py

The match tests use a small fake UCI engine written to a temporary directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import fastchess_ab  # noqa: E402
import match  # noqa: E402
import openings_to_epd  # noqa: E402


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
        self.assertEqual(len(entries), 400)
        prepared = [match.prepare_opening(entry) for entry in entries]
        lines = {tuple(item["uci_moves"]) for item in prepared}
        positions = {item["board"].position_key() for item in prepared}
        self.assertEqual(len(lines), 400)
        self.assertEqual(len(positions), 400)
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
        self.assertEqual(len(lines), 400)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "63667b4c5c6d3573a9c9ea94d5b7e5a760be37435d5687d3611f8b40af5a9a5f",
        )
        positions = set()
        for line in lines:
            board = match.Board.from_fen(line)
            self.assertTrue(board.legal_moves())
            positions.add(board.position_key())
        self.assertEqual(len(positions), 400)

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


if __name__ == "__main__":
    unittest.main()
