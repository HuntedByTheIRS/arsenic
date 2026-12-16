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

import match  # noqa: E402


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


class ToolsSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.temp = Path(cls.tempdir.name)
        cls.fake_engine = cls.temp / "fake_engine.py"
        source = FAKE_ENGINE_SOURCE.replace("__TOOLS_DIR__", repr(str(TOOLS)))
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
