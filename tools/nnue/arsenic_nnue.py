#!/usr/bin/env python3
"""Generate self-play data, inspect, and submit TROXNNUE networks.

The ``selfplay`` command runs Arsenic against itself and writes one FEN per
line with a result token. The ``inspect`` command validates TROXNNUE v1, v2,
v4, and v5 files and prints their metadata. The ``submit`` command uploads a
finished network to Trioxide Test. The ``dataset`` command downloads the
public distributed self-play dataset from Trioxide Test as plain text lines or
compact 32-byte BulletFormat records, either from the combined file or
incrementally shard by shard. The ``dataset`` and ``selfplay`` commands use
only the Python standard library; NumPy is needed for network inspection and
submission.

Training lives in the Bullet crate under ``tools/nnue/bullet``; see
``tools/nnue/README.md`` for the full data preparation, training, export, and
matching workflow.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import copy
import gzip
import hashlib
import http.client
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INPUTS = 768
MAX_HIDDEN = 1024
MAX_PIECES = 32
WEIGHT_SCALE = 1024
ACTIVATION_SHIFT = 5
ACTIVATION_LIMIT = 127
ACTIVATION_SCALE = WEIGHT_SCALE >> ACTIVATION_SHIFT
OUTPUT_WEIGHT_SHIFT = 10
OUTPUT_SHIFT = ACTIVATION_SHIFT + OUTPUT_WEIGHT_SHIFT
MAX_WEIGHT = 32767
MIN_WEIGHT = -32768
MAX_OUTPUT_BIAS = 2**31 - 1
MIN_OUTPUT_BIAS = -(2**31)
MAGIC = b"TROXNNUE"
FORMAT_VERSION = 2
V4_ACTIVATION_LIMIT = 255
V4_OUTPUT_WEIGHT_SCALE = 64
V4_MAX_OUTPUT_BUCKETS = 8
V5_KING_BUCKET_LAYOUT_SIZE = 32
V5_MAX_KING_BUCKETS = 16
SUPPORTED_FORMAT_VERSIONS = (1, 2, 4, 5)
WDL_SCALE = 0.00368208

PIECE_INDEX = {piece: index for index, piece in enumerate("PNBRQK")}
PIECE_INDEX.update(
    {piece.lower(): index + 6 for index, piece in enumerate("PNBRQK")}
)
RESULT_TOKENS = {
    "1-0": 1.0,
    "0-1": 0.0,
    "1/2-1/2": 0.5,
    "draw": 0.5,
}


def parse_result(token: str) -> float:
    key = token.strip().lower()
    if key in RESULT_TOKENS:
        return RESULT_TOKENS[key]
    try:
        value = float(key)
    except ValueError as exc:
        raise ValueError(f"invalid result '{token}'") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"result out of range '{token}'")
    return value


def split_line(line: str) -> tuple[str, str]:
    if "|" in line:
        fen, result = line.split("|", 1)
        return fen.strip(), result.strip()
    if "\t" in line:
        fen, result = line.split("\t", 1)
        return fen.strip(), result.strip()
    fields = line.split()
    if len(fields) < 7:
        raise ValueError("expected a FEN followed by a result")
    return " ".join(fields[:-1]), fields[-1]


def split_line_with_score(line: str) -> tuple[str, int | None, str]:
    fields = [part.strip() for part in line.split("|")]
    if len(fields) == 3:
        try:
            score = int(fields[1])
        except ValueError as error:
            raise ValueError(f"invalid score {fields[1]!r}") from error
        return fields[0], score, fields[2]
    fen, result = split_line(line)
    return fen, None, result


def fnv1a32(data: bytes) -> int:
    digest = 2166136261
    for byte in data:
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return digest


def network_info(data: bytes) -> dict[str, Any]:
    if len(data) < 28 or data[:8] != MAGIC:
        raise ValueError("not a TROXNNUE network")
    version, inputs, hidden = struct.unpack_from("<III", data, 8)
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(f"unsupported TROXNNUE version {version}")
    if inputs != INPUTS:
        raise ValueError(f"network has {inputs} inputs, expected {INPUTS}")
    if not 1 <= hidden <= MAX_HIDDEN:
        raise ValueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    if version in (4, 5):
        if len(data) < 32:
            raise ValueError("network header is truncated")
        buckets, eval_scale_q8 = struct.unpack_from("<II", data, 20)
        if not 1 <= buckets <= V4_MAX_OUTPUT_BUCKETS:
            raise ValueError(
                f"output buckets must be between 1 and {V4_MAX_OUTPUT_BUCKETS}"
            )
        if eval_scale_q8 <= 0:
            raise ValueError("eval scale must be positive")
        if version == 5:
            if len(data) < 64:
                raise ValueError("v5 network header is truncated")
            king_buckets = struct.unpack_from("<I", data, 28)[0]
            if not 1 <= king_buckets <= V5_MAX_KING_BUCKETS:
                raise ValueError(
                    f"king buckets must be between 1 and {V5_MAX_KING_BUCKETS}"
                )
            layout = list(data[32:64])
            if any(entry >= king_buckets for entry in layout):
                raise ValueError("king bucket layout entry out of range")
            if set(layout) != set(range(king_buckets)):
                raise ValueError("king bucket layout must use every bucket")
            expected = (
                64
                + INPUTS * king_buckets * hidden * 2
                + hidden * 2
                + buckets * 2 * hidden * 2
                + buckets * 4
                + 4
            )
        else:
            king_buckets = 1
            layout = [0] * V5_KING_BUCKET_LAYOUT_SIZE
            expected = (
                28
                + INPUTS * hidden * 2
                + hidden * 2
                + buckets * 2 * hidden * 2
                + buckets * 4
                + 4
            )
    else:
        buckets = 1
        eval_scale_q8 = 400 * 256
        king_buckets = 1
        layout = [0] * V5_KING_BUCKET_LAYOUT_SIZE
        expected = 28 + 2 * hidden * (INPUTS + 2)
    if len(data) != expected:
        raise ValueError(f"network size {len(data)} does not match hidden {hidden}")
    checksum = struct.unpack_from("<I", data, len(data) - 4)[0]
    if checksum != fnv1a32(data[:-4]):
        raise ValueError("network checksum does not match")
    info: dict[str, Any] = {
        "version": int(version),
        "inputs": int(inputs),
        "hidden": int(hidden),
        "output_buckets": int(buckets),
        "eval_scale_q8": int(eval_scale_q8),
    }
    if version == 5:
        info["king_buckets"] = int(king_buckets)
        info["king_bucket_layout"] = layout
    return info


def nnue_format_version(data: bytes) -> int:
    return network_info(data)["version"]


def parse_nnue_weights(data: bytes) -> dict[str, Any]:
    """Parse a TROXNNUE v1, v2, v4, or v5 file into float weights."""
    import numpy as np
    info = network_info(data)
    version = info["version"]
    hidden = info["hidden"]
    if version in (4, 5):
        buckets = info["output_buckets"]
        feature_buckets = info.get("king_buckets", 1)
        offset = 64 if version == 5 else 28
        feature_weights = (
            np.frombuffer(
                data,
                dtype="<i2",
                count=feature_buckets * INPUTS * hidden,
                offset=offset,
            )
            .reshape((feature_buckets * INPUTS, hidden))
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT)
        )
        offset += feature_buckets * INPUTS * hidden * 2
        feature_bias = (
            np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT)
        )
        offset += hidden * 2
        output_weights = (
            np.frombuffer(
                data, dtype="<i2", count=buckets * 2 * hidden, offset=offset
            )
            .reshape((buckets, 2 * hidden))
            .astype(np.float32)
            / float(V4_OUTPUT_WEIGHT_SCALE)
        )
        offset += buckets * 2 * hidden * 2
        output_biases = (
            np.frombuffer(data, dtype="<i4", count=buckets, offset=offset)
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT * V4_OUTPUT_WEIGHT_SCALE)
        )
        return {
            "feature_weights": feature_weights,
            "feature_bias": feature_bias,
            "output_weights": output_weights,
            "output_biases": output_biases,
        }
    offset = 20
    feature_weights = (
        np.frombuffer(data, dtype="<i2", count=INPUTS * hidden, offset=offset)
        .reshape((INPUTS, hidden))
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += INPUTS * hidden * 2
    feature_bias = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    output_weights = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    output_bias = np.array(
        [
            int(np.frombuffer(data, dtype="<i4", count=1, offset=offset)[0])
            / float(ACTIVATION_SCALE * WEIGHT_SCALE)
        ],
        dtype=np.float32,
    )
    return {
        "feature_weights": feature_weights,
        "feature_bias": feature_bias,
        "output_weights": output_weights,
        "output_bias": output_bias,
    }


def manifest_path_for(net_path: Path) -> Path:
    return net_path.parent / f"{net_path.name}.json"


def parse_board(fen: str) -> dict[tuple[int, int], str]:
    """Parse the piece placement of a FEN into (file, rank) squares."""
    board: dict[tuple[int, int], str] = {}
    fields = fen.split()
    if not fields:
        return board
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        return board
    for rank_index, row in enumerate(ranks):
        rank = 8 - rank_index
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
            else:
                if file < 8:
                    board[(file, rank)] = ch
                file += 1
    return board


def is_in_check(fen: str) -> bool:
    """Return whether the side to move is in check in a FEN."""
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        return False
    board = parse_board(fen)
    side = fields[1]
    king = "K" if side == "w" else "k"
    king_square = next((sq for sq, piece in board.items() if piece == king), None)
    if king_square is None:
        return False
    kf, kr = king_square
    enemy_pawn = "p" if side == "w" else "P"
    enemy_knight = "n" if side == "w" else "N"
    enemy_bishop = "b" if side == "w" else "B"
    enemy_rook = "r" if side == "w" else "R"
    enemy_queen = "q" if side == "w" else "Q"
    enemy_king = "k" if side == "w" else "K"
    pawn_rank = kr + 1 if side == "w" else kr - 1
    for df in (-1, 1):
        if board.get((kf + df, pawn_rank)) == enemy_pawn:
            return True
    for df, dr in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
        if board.get((kf + df, kr + dr)) == enemy_knight:
            return True
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if (df or dr) and board.get((kf + df, kr + dr)) == enemy_king:
                return True
    for df, dr, pieces in (
        (1, 0, (enemy_rook, enemy_queen)),
        (-1, 0, (enemy_rook, enemy_queen)),
        (0, 1, (enemy_rook, enemy_queen)),
        (0, -1, (enemy_rook, enemy_queen)),
        (1, 1, (enemy_bishop, enemy_queen)),
        (1, -1, (enemy_bishop, enemy_queen)),
        (-1, 1, (enemy_bishop, enemy_queen)),
        (-1, -1, (enemy_bishop, enemy_queen)),
    ):
        f, r = kf + df, kr + dr
        while 0 <= f < 8 and 1 <= r <= 8:
            piece = board.get((f, r))
            if piece is not None:
                if piece in pieces:
                    return True
                break
            f += df
            r += dr
    return False


def is_tactical_move(fen: str, uci_move: str) -> bool:
    """Return whether a UCI move is a capture or promotion."""
    if len(uci_move) < 4:
        return False
    if len(uci_move) == 5 and uci_move[4] in "qrbn":
        return True
    try:
        to_file = ord(uci_move[2]) - ord("a")
        to_rank = int(uci_move[3])
    except ValueError:
        return False
    if not 0 <= to_file < 8 or not 1 <= to_rank <= 8:
        return False
    board = parse_board(fen)
    if (to_file, to_rank) in board:
        return True
    fields = fen.split()
    if len(fields) >= 4:
        ep_square = fields[3]
        if len(ep_square) == 2 and ep_square == uci_move[2:4]:
            try:
                from_file = ord(uci_move[0]) - ord("a")
                from_rank = int(uci_move[1])
            except ValueError:
                return False
            if board.get((from_file, from_rank)) in ("P", "p"):
                return True
    return False


class SelfPlayError(RuntimeError):
    pass


class SelfPlayEngine:
    def __init__(self, path: str, options: list[tuple[str, str]], timeout: float) -> None:
        engine_path = Path(path)
        if not engine_path.is_file():
            raise SelfPlayError(
                f"engine binary not found: {path}; build it with python3 build.py or pass --engine"
            )
        try:
            self.process = subprocess.Popen(
                [str(engine_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as error:
            raise SelfPlayError(f"cannot start engine {path}: {error}") from error
        self.timeout = timeout
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()
        self.send("uci")
        self._read_until(lambda line: line == "uciok")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self._read_until(lambda line: line == "readyok")

    def _read_loop(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self.lines.put(line.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def send(self, command: str) -> None:
        if self.process.stdin is None:
            raise SelfPlayError("engine stdin is closed")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _read_until(self, predicate, timeout: float | None = None) -> list[str]:
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        collected: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SelfPlayError("engine timed out")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty as error:
                raise SelfPlayError("engine timed out") from error
            if line is None:
                raise SelfPlayError("engine exited unexpectedly")
            collected.append(line)
            if predicate(line):
                return collected

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.send("quit")
                self.process.wait(timeout=3)
        except Exception:
            pass
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=3)

    def position(self, moves: list[str], start_fen: str | None) -> None:
        if start_fen:
            command = f"position fen {start_fen}"
        else:
            command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self.send(command)

    def fen(self) -> str:
        self.send("d")
        lines = self._read_until(lambda line: line.startswith("info string fen "))
        line = next(line for line in lines if line.startswith("info string fen "))
        return line[len("info string fen ") :].strip()

    def legal_moves(self) -> list[str]:
        self.send("go perft 1")
        lines = self._read_until(lambda line: line.startswith("nodes "))
        moves: list[str] = []
        pattern = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):\s+\d+$")
        for line in lines:
            match = pattern.match(line)
            if match:
                moves.append(match.group(1))
        return moves

    def search(self, depth: int) -> tuple[str, int | None]:
        self.send(f"go depth {depth}")
        lines = self._read_until(lambda line: line.startswith("bestmove "))
        best = ""
        score: int | None = None
        for line in lines:
            if line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2:
                    best = parts[1]
            elif line.startswith("info ") and " score " in line:
                fields = line.split()
                for index, token in enumerate(fields):
                    if token == "score" and index + 2 < len(fields):
                        kind = fields[index + 1]
                        try:
                            value = int(fields[index + 2])
                        except ValueError:
                            continue
                        if kind == "cp":
                            score = value
                        elif kind == "mate":
                            score = 100000 if value > 0 else -100000
        if not best:
            raise SelfPlayError("engine returned no bestmove")
        return best, score


def build_selfplay_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arsenic_nnue.py selfplay",
        description="Generate FEN and result training lines from engine self-play.",
    )
    parser.add_argument("--engine", default="build/arsenic/arsenic")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--skip-plies", type=int, default=8)
    parser.add_argument("--random-plies", type=int, default=8)
    parser.add_argument("--positions-per-game", type=int, default=32)
    parser.add_argument(
        "--write-scores",
        action="store_true",
        help="write FEN | score | result with white-relative search scores",
    )
    parser.add_argument(
        "--filter-quiet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop positions where the side to move is in check or the move "
             "is a capture or promotion",
    )
    parser.add_argument("--resign-score", type=int, default=0,
                        help="adjudicate a loss after this many plies losing by cp; 0 disables")
    parser.add_argument("--resign-plies", type=int, default=3)
    parser.add_argument("--start-fen", default=None)
    parser.add_argument(
        "--openings",
        type=Path,
        default=None,
        help="opening file: named UCI move lines or one FEN per line",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="merge new positions into an existing output file",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hash", type=int, default=64)
    parser.add_argument("--option", action="append", default=[],
                        metavar="NAME=VALUE", help="extra UCI option")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def selfplay_command(args: argparse.Namespace) -> int:
    if args.games < 1:
        raise SystemExit("--games must be positive")
    if args.depth < 1:
        raise SystemExit("--depth must be positive")
    if args.max_plies < 1:
        raise SystemExit("--max-plies must be positive")
    if not 0 <= args.skip_plies <= args.max_plies:
        raise SystemExit("--skip-plies must be in [0, max-plies]")
    if args.random_plies < 0:
        raise SystemExit("--random-plies must be non-negative")
    options = [("Hash", str(args.hash)), ("Threads", str(args.threads))]
    for text in args.option:
        if "=" not in text:
            raise SystemExit(f"--option must be NAME=VALUE, got {text!r}")
        name, value = text.split("=", 1)
        options.append((name.strip(), value.strip()))
    rng = __import__("random").Random(args.seed)
    openings: list[tuple[str | None, list[str]]] = []
    if args.openings is not None:
        if not args.openings.is_file():
            raise SystemExit(f"opening file not found: {args.openings}")
        for line_number, raw in enumerate(
            args.openings.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                line = line.split(":", 1)[1].strip()
            if not line:
                continue
            tokens = line.split()
            if "/" in tokens[0]:
                openings.append((line, []))
            else:
                openings.append((None, tokens))
        if not openings:
            raise SystemExit(f"no openings found in {args.openings}")
    engine = SelfPlayEngine(args.engine, options, args.timeout)
    outcomes: dict[str, dict[str, Any]] = {}
    if args.append and args.out.is_file():
        for line_number, raw in enumerate(
            args.out.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fen, score_value, result_token = split_line_with_score(line)
                value = parse_result(result_token)
            except ValueError as error:
                raise SystemExit(f"{args.out}:{line_number}: {error}") from error
            key = " ".join(fen.split()[:4])
            entry = outcomes.setdefault(key, {
                "fen": fen, "sum": 0.0, "count": 0,
                "score_sum": 0, "score_count": 0,
            })
            entry["sum"] = float(entry["sum"]) + value
            entry["count"] = int(entry["count"]) + 1
            if score_value is not None:
                entry["score_sum"] = int(entry["score_sum"]) + score_value
                entry["score_count"] = int(entry["score_count"]) + 1
    total_games = 0
    total_positions = 0
    try:
        for game_index in range(args.games):
            engine.send("ucinewgame")
            start_fen = args.start_fen
            moves: list[str] = []
            if openings:
                opening_fen, opening_moves = rng.choice(openings)
                if opening_fen is not None:
                    start_fen = opening_fen
                moves = list(opening_moves)
            game_entries: list[tuple[str, int | None]] = []
            result_token = "1/2-1/2"
            losing_streak = 0
            for ply in range(len(moves), args.max_plies):
                engine.position(moves, start_fen)
                fen = engine.fen()
                side = fen.split()[1]
                if len(moves) < args.random_plies:
                    legal = engine.legal_moves()
                    if not legal:
                        if is_in_check(fen):
                            result_token = "0-1" if side == "w" else "1-0"
                        break
                    move = rng.choice(legal)
                    score = None
                else:
                    move, score = engine.search(args.depth)
                    if move in ("0000", "(none)"):
                        if is_in_check(fen):
                            result_token = "0-1" if side == "w" else "1-0"
                        break
                if args.resign_score > 0 and score is not None:
                    if score <= -args.resign_score:
                        losing_streak += 1
                        if losing_streak >= args.resign_plies:
                            result_token = "0-1" if side == "w" else "1-0"
                            break
                    else:
                        losing_streak = 0
                if ply >= args.skip_plies:
                    quiet = not args.filter_quiet or (
                        not is_in_check(fen) and not is_tactical_move(fen, move)
                    )
                    white_score = None
                    if score is not None:
                        white_score = score if side == "w" else -score
                    if quiet and (not args.write_scores or white_score is not None):
                        game_entries.append((fen, white_score))
                moves.append(move)
            if args.positions_per_game > 0 and len(game_entries) > args.positions_per_game:
                chosen = sorted(rng.sample(range(len(game_entries)), args.positions_per_game))
                game_entries = [game_entries[index] for index in chosen]
            value = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result_token]
            for fen, score_value in game_entries:
                key = " ".join(fen.split()[:4])
                entry = outcomes.setdefault(key, {
                    "fen": fen, "sum": 0.0, "count": 0,
                    "score_sum": 0, "score_count": 0,
                })
                entry["sum"] = float(entry["sum"]) + value
                entry["count"] = int(entry["count"]) + 1
                if score_value is not None:
                    entry["score_sum"] = int(entry["score_sum"]) + score_value
                    entry["score_count"] = int(entry["score_count"]) + 1
                total_positions += 1
            total_games += 1
            if args.games >= 10 and ((game_index + 1) % max(1, args.games // 10) == 0 or game_index + 1 == args.games):
                print(
                    f"selfplay {game_index + 1}/{args.games} games, "
                    f"{len(outcomes)} unique positions",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        engine.close()
    lines: list[str] = []
    for entry in sorted(outcomes.values(), key=lambda item: str(item["fen"])):
        mean = float(entry["sum"]) / max(int(entry["count"]), 1)
        if mean <= 0.001:
            token = "0-1"
        elif mean >= 0.999:
            token = "1-0"
        elif abs(mean - 0.5) <= 0.001:
            token = "1/2-1/2"
        else:
            token = f"{mean:.4f}"
        if args.write_scores and int(entry.get("score_count", 0)) > 0:
            mean_score = round(
                float(entry["score_sum"]) / int(entry["score_count"])
            )
            lines.append(f"{entry['fen']} | {mean_score} | {token}")
        else:
            lines.append(f"{entry['fen']} | {token}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(args.out)
    print(
        f"wrote {args.out} with {len(lines)} unique positions "
        f"from {total_games} self-play games ({total_positions} sampled)"
    )
    return 0


def build_submit_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arsenic_nnue.py submit")
    parser.add_argument("--net", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--server", default="https://ttest.spectoria.dev")
    parser.add_argument("--key", default=os.environ.get("TTEST_WORKER_KEY", ""))
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--match-result",
        default="",
        help="test match evidence stored with the submission (for example result vs embedded)",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def build_inspect_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arsenic_nnue.py inspect")
    parser.add_argument("--net", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    return parser


def submit_network(args: argparse.Namespace) -> int:
    net_path: Path = args.net
    if not net_path.is_file():
        print(f"network not found: {net_path}", file=sys.stderr)
        return 1
    blob = net_path.read_bytes()
    try:
        weights = parse_nnue_weights(blob)
    except ValueError as error:
        print(f"invalid network: {error}", file=sys.stderr)
        return 1
    if not args.key:
        print(
            "A worker key is required. Create one on your Trioxide Test account page "
            "and pass --key or set TTEST_WORKER_KEY.",
            file=sys.stderr,
        )
        return 1
    manifest_path = args.manifest or manifest_path_for(net_path)
    metadata: dict = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            print(f"cannot read manifest {manifest_path}: {error}", file=sys.stderr)
            return 1
        if isinstance(loaded, dict):
            metadata = loaded
    hidden = int(weights["feature_weights"].shape[1])
    info = network_info(blob)
    version = info["version"]
    metadata.setdefault("format", "TROXNNUE")
    metadata.setdefault("format_version", version)
    metadata.setdefault("inputs", INPUTS)
    metadata.setdefault("hidden", hidden)
    if version in (4, 5):
        metadata.setdefault("output_buckets", info["output_buckets"])
        metadata.setdefault("eval_scale", info["eval_scale_q8"] / 256.0)
    if version == 5:
        metadata.setdefault("king_buckets", info["king_buckets"])
        metadata.setdefault("king_bucket_layout", info["king_bucket_layout"])
    metadata.setdefault("sha256", hashlib.sha256(blob).hexdigest())
    metadata.setdefault("size", len(blob))
    if args.notes:
        metadata["notes"] = args.notes
    if args.match_result:
        metadata["match_evidence"] = args.match_result
    payload = {
        "filename": net_path.name,
        "nnue_b64": base64.b64encode(blob).decode("ascii"),
        "metadata": metadata,
        "notes": args.notes or str(metadata.get("notes", "")),
    }
    body = json.dumps(payload).encode("utf-8")
    url = args.server.rstrip("/") + "/api/nnue/submit"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {args.key}",
            "Content-Type": "application/json",
            "User-Agent": "ArsenicNNUETool/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        print(f"submission failed ({error.code}): {detail}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"submission failed: {error}", file=sys.stderr)
        return 1
    try:
        result = json.loads(raw)
    except ValueError:
        result = {}
    print(
        f"submitted {net_path.name} (network #{result.get('id', '?')}): "
        f"status={result.get('status', 'unknown')} hidden={hidden} "
        f"sha256={hashlib.sha256(blob).hexdigest()}"
    )
    print(f"track review status at {args.server.rstrip('/')}/account")
    return 0 if 200 <= status < 300 else 1


def inspect_network(args: argparse.Namespace) -> int:
    net_path: Path = args.net
    if not net_path.is_file():
        print(f"network not found: {net_path}", file=sys.stderr)
        return 1
    blob = net_path.read_bytes()
    try:
        weights = parse_nnue_weights(blob)
        info_data = network_info(blob)
    except ValueError as error:
        print(f"invalid network: {error}", file=sys.stderr)
        return 1
    manifest_path = args.manifest or manifest_path_for(net_path)
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = None
    info = {
        "path": str(net_path),
        "format": "TROXNNUE",
        "format_version": info_data["version"],
        "inputs": INPUTS,
        "hidden": int(weights["feature_weights"].shape[1]),
        "size": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "manifest": str(manifest_path) if manifest is not None else None,
    }
    if info_data["version"] in (4, 5):
        info["output_buckets"] = info_data["output_buckets"]
        info["eval_scale_q8"] = info_data["eval_scale_q8"]
        info["eval_scale"] = round(info_data["eval_scale_q8"] / 256.0, 6)
    if info_data["version"] == 5:
        info["king_buckets"] = info_data["king_buckets"]
        info["king_bucket_layout"] = info_data["king_bucket_layout"]
    if isinstance(manifest, dict):
        for field, value in manifest.items():
            if field not in info:
                info[field] = value
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


DATASET_USER_AGENT = "ArsenicNNUEDataset/1.1"
DATASET_BINARY_FORMAT = "bullet-chessboard-v1"
DATASET_BINARY_RECORD_BYTES = 32


def build_dataset_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arsenic_nnue.py dataset",
        description="Download the public distributed self-play dataset from Trioxide Test.",
    )
    parser.add_argument("--server", default="https://ttest.spectoria.dev")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--format",
        choices=("arsp", "bullet", "text"),
        default="arsp",
        help="arsp: compressed ARSP dataset directory (default); bullet: 32-byte BulletFormat records; text: FEN | score | result lines",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="download only new immutable shards and append them to an existing output",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="incremental state file (default: OUT.state.json)",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="allow downloading a dataset whose manifest has zero positions",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--jobs",
        type=int,
        default=32,
        help="parallel shard download threads for --incremental (default: 32)",
    )
    return parser


def _fetch_dataset_manifest(server: str, timeout: float) -> dict[str, Any]:
    manifest_url = server + "/selfplay/manifest.json"
    request = urllib.request.Request(
        manifest_url, headers={"User-Agent": DATASET_USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=min(timeout, 60.0)) as response:
        manifest = json.loads(response.read().decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("dataset manifest is not a JSON object")
    return manifest


def _fetch_document_bytes(urls: list[str], timeout: float) -> tuple[bytes, str]:
    last_error: Exception | None = None
    for url in urls:
        request = urllib.request.Request(
            url, headers={"User-Agent": DATASET_USER_AGENT}
        )
        try:
            with urllib.request.urlopen(
                request, timeout=min(timeout, 60.0)
            ) as response:
                return response.read(), url
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            last_error = error
    assert last_error is not None
    raise last_error


def _load_legacy_shard_pages(
    manifest: dict[str, Any], server: str, timeout: float
) -> list[dict[str, Any]]:
    raw_pages = manifest.get("legacy_shard_pages")
    if not isinstance(raw_pages, list):
        return []
    entries: list[dict[str, Any]] = []
    for raw in raw_pages:
        if not isinstance(raw, dict):
            raise ValueError("invalid legacy shard page descriptor")
        relative = _valid_arsp_relative(raw.get("file"))
        sha256 = str(raw.get("sha256") or "")
        size = int(raw.get("bytes") or 0)
        count = int(raw.get("shards") or 0)
        positions = int(raw.get("positions") or 0)
        if len(sha256) != 64 or size <= 0 or count < 0 or positions < 0:
            raise ValueError(f"invalid legacy shard page {relative}")
        urls: list[str] = []
        declared = str(raw.get("url") or "")
        if declared.startswith(("http://", "https://")):
            urls.append(declared)
        base = str(manifest.get("shards_base_url") or "").rstrip("/")
        if base:
            candidate = base + "/" + relative
            if candidate not in urls:
                urls.append(candidate)
        name = relative.rsplit("/", 1)[-1]
        fallback = server.rstrip("/") + "/selfplay/legacy/index/" + name
        if fallback not in urls:
            urls.append(fallback)
        data, _ = _fetch_document_bytes(urls, timeout)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"legacy shard page {relative} failed verification")
        try:
            page = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"legacy shard page {relative} is not valid JSON") from error
        if not isinstance(page, dict) or not isinstance(page.get("shards"), list):
            raise ValueError(f"legacy shard page {relative} has no shard list")
        page_entries = [entry for entry in page["shards"] if isinstance(entry, dict)]
        if len(page_entries) != count or sum(
            int(entry.get("positions") or 0) for entry in page_entries
        ) != positions:
            raise ValueError(f"legacy shard page {relative} count mismatch")
        entries.extend(page_entries)
    return entries


def _select_dataset_shards(
    manifest: dict[str, Any], fmt: str, server: str, timeout: float = 30.0
) -> tuple[list[dict[str, Any]], int]:
    expected_positions = int(manifest.get("positions") or 0)
    if fmt == "bullet":
        if manifest.get("binary_format") != DATASET_BINARY_FORMAT:
            raise ValueError("dataset manifest does not offer the compact binary format")
        if int(manifest.get("binary_record_bytes") or 0) != DATASET_BINARY_RECORD_BYTES:
            raise ValueError("unexpected compact binary record size in manifest")
    raw_entries = manifest.get("shards")
    if not isinstance(raw_entries, list):
        raw_entries = _load_legacy_shard_pages(manifest, server, timeout)
    if not isinstance(raw_entries, list) or (
        raw_entries == [] and int(manifest.get("shards_count") or 0) > 0
    ):
        raise ValueError("dataset manifest has no shard list")
    shards_base = str(manifest.get("shards_base_url") or "").rstrip("/")
    shards: list[dict[str, Any]] = []
    for raw in raw_entries:
        if not isinstance(raw, dict):
            raise ValueError("invalid shard entry in manifest")
        batch_id = int(raw.get("id") or 0)
        positions = int(raw.get("positions") or 0)
        if batch_id <= 0 or positions <= 0:
            raise ValueError("invalid shard id or position count in manifest")
        if fmt == "bullet":
            url = str(raw.get("binary_url") or "")
            sha256 = str(raw.get("binary_sha256") or "")
            raw_bytes = int(raw.get("binary_bytes") or 0)
            if raw_bytes != positions * DATASET_BINARY_RECORD_BYTES:
                raise ValueError(f"shard {batch_id} has inconsistent binary byte count")
            if not url:
                name = f"shards/shard-{batch_id:06d}.data.gz"
                url = (
                    f"{shards_base}/{name}" if shards_base
                    else f"{server}/selfplay/shards/{batch_id}.data.gz"
                )
        else:
            url = str(raw.get("url") or "")
            sha256 = str(raw.get("sha256") or "")
            raw_bytes = int(raw.get("bytes") or 0)
            if not url:
                name = f"shards/shard-{batch_id:06d}.txt.gz"
                url = (
                    f"{shards_base}/{name}" if shards_base
                    else f"{server}/selfplay/shards/{batch_id}.txt.gz"
                )
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"shard {batch_id} URL is not HTTP(S)")
        if len(sha256) != 64:
            raise ValueError(f"shard {batch_id} has an invalid SHA-256")
        shards.append({
            "id": batch_id,
            "url": url,
            "sha256": sha256,
            "positions": positions,
            "raw_bytes": raw_bytes,
        })
    total_positions = sum(entry["positions"] for entry in shards)
    if total_positions != expected_positions:
        raise ValueError(
            f"manifest position total {total_positions} does not match {expected_positions}"
        )
    total_bytes = sum(entry["raw_bytes"] for entry in shards)
    manifest_bytes = (
        int(manifest.get("binary_bytes") or 0)
        if fmt == "bullet" else int(manifest.get("bytes") or 0)
    )
    if shards and manifest_bytes and total_bytes != manifest_bytes:
        raise ValueError(
            f"manifest byte total {total_bytes} does not match {manifest_bytes}"
        )
    return shards, expected_positions


def _write_dataset_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_dataset_state(path: Path, fmt: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("state_version") != 1:
        return None
    if state.get("format") != fmt or not isinstance(state.get("shards"), list):
        return None
    return state


def _state_matches_prefix(
    state: dict[str, Any], shards: list[dict[str, Any]], out_path: Path
) -> bool:
    old_shards = state["shards"]
    if len(old_shards) > len(shards) or not out_path.is_file():
        return False
    for index, old in enumerate(old_shards):
        current = shards[index]
        try:
            if int(old.get("id") or 0) != current["id"]:
                return False
            if int(old.get("positions") or 0) != current["positions"]:
                return False
            if int(old.get("raw_bytes") or 0) != current["raw_bytes"]:
                return False
        except (AttributeError, TypeError, ValueError):
            return False
        if str(old.get("sha256") or "") != current["sha256"]:
            return False
    expected_size = sum(int(old["raw_bytes"]) for old in old_shards)
    return out_path.stat().st_size >= expected_size


def _fetch_dataset_shard(
    entry: dict[str, Any],
    fmt: str,
    timeout: float,
    server: str = "",
) -> bytes:
    urls = [entry["url"]]
    if server:
        suffix = "data.gz" if fmt == "bullet" else "txt.gz"
        fallback_url = f"{server}/selfplay/shards/{entry['id']}.{suffix}"
        if fallback_url != entry["url"]:
            urls.append(fallback_url)
    last_error: Exception | None = None
    compressed = b""
    for url in urls:
        request = urllib.request.Request(
            url, headers={"User-Agent": DATASET_USER_AGENT}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                compressed = response.read()
            break
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            last_error = error
    else:
        assert last_error is not None
        raise last_error
    if hashlib.sha256(compressed).hexdigest() != entry["sha256"]:
        raise ValueError(f"shard {entry['id']} SHA-256 mismatch")
    raw = gzip.decompress(compressed)
    if len(raw) != entry["raw_bytes"]:
        raise ValueError(
            f"shard {entry['id']} wrote {len(raw)} raw bytes, expected {entry['raw_bytes']}"
        )
    if fmt == "text":
        lines = raw.count(b"\n")
        if lines != entry["positions"]:
            raise ValueError(
                f"shard {entry['id']} has {lines} positions, "
                f"expected {entry['positions']}"
            )
    return raw


def _download_shard_dataset(
    server: str,
    manifest: dict[str, Any],
    out_path: Path,
    fmt: str,
    timeout: float,
) -> tuple[int, int]:
    shards, expected_positions = _select_dataset_shards(
        manifest, fmt, server, timeout
    )
    temporary = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
    written = 0
    try:
        with temporary.open("wb") as target:
            for entry in shards:
                raw = _fetch_dataset_shard(entry, fmt, timeout, server)
                target.write(raw)
                written += len(raw)
        os.replace(temporary, out_path)
        return expected_positions, written
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _fetch_json_document(
    urls: list[str], timeout: float
) -> tuple[dict[str, Any], str]:
    last_error: Exception | None = None
    for url in urls:
        request = urllib.request.Request(
            url, headers={"User-Agent": DATASET_USER_AGENT}
        )
        try:
            with urllib.request.urlopen(
                request, timeout=min(timeout, 60.0)
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON document is not an object")
            return payload, url
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
            last_error = error
    assert last_error is not None
    raise last_error


def _valid_arsp_relative(value: Any) -> str:
    relative = str(value or "")
    if (
        not relative
        or relative.startswith("/")
        or "\\" in relative
        or ".." in relative.split("/")
    ):
        raise ValueError(f"invalid ARSP relative path {relative!r}")
    return relative


def _arsp_urls(
    relative: str,
    bases: list[str],
    server: str,
    manifest_models: dict[str, str] | None = None,
) -> list[str]:
    urls: list[str] = []
    if manifest_models and relative in manifest_models:
        url = manifest_models[relative]
        if url.startswith(("http://", "https://")):
            urls.append(url)
    for base in bases:
        candidate = base.rstrip("/") + "/" + relative
        if candidate not in urls:
            urls.append(candidate)
    fallback = server.rstrip("/") + "/selfplay/arsp/" + relative
    if fallback not in urls:
        urls.append(fallback)
    return urls


def _prepare_arsp_manifest(
    server: str,
    top_manifest: dict[str, Any],
    arsp_manifest_url: str,
    arsp_manifest: dict[str, Any],
    timeout: float = 30.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    if arsp_manifest.get("format") != "arsp":
        raise ValueError("ARSP manifest has an unexpected format")
    arsp_version = int(arsp_manifest.get("version") or 0)
    if arsp_version not in (1, 2):
        raise ValueError("ARSP manifest version is not supported")
    raw_models = arsp_manifest.get("models")
    if not isinstance(raw_models, list):
        raise ValueError("ARSP manifest is missing models")
    base = arsp_manifest_url.rsplit("/", 1)[0]
    if arsp_version == 1:
        raw_shards = arsp_manifest.get("shards")
        if not isinstance(raw_shards, list):
            raise ValueError("ARSP manifest is missing shards")
    else:
        raw_pages = arsp_manifest.get("shard_pages")
        if not isinstance(raw_pages, list):
            raise ValueError("ARSP manifest is missing shard_pages")
        raw_shards = []
        for raw_page in raw_pages:
            if not isinstance(raw_page, dict):
                raise ValueError("invalid ARSP shard page descriptor")
            relative = _valid_arsp_relative(raw_page.get("file"))
            sha256 = str(raw_page.get("sha256") or "")
            size = int(raw_page.get("bytes") or 0)
            count = int(raw_page.get("shards") or 0)
            positions = int(raw_page.get("positions") or 0)
            if len(sha256) != 64 or size <= 0 or count < 0 or positions < 0:
                raise ValueError(f"invalid ARSP shard page {relative}")
            urls = _arsp_urls(relative, [base], server)
            data, _ = _fetch_document_bytes(urls, timeout)
            if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError(f"ARSP shard page {relative} failed verification")
            try:
                page = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError(f"ARSP shard page {relative} is not valid JSON") from error
            if (
                not isinstance(page, dict)
                or page.get("format") != "arsp-shard-page"
                or int(page.get("version") or 0) != 1
                or not isinstance(page.get("shards"), list)
            ):
                raise ValueError(f"ARSP shard page {relative} has an unexpected format")
            if int(page.get("schema_id") or 0) != int(arsp_manifest.get("schema_id") or 0):
                raise ValueError(f"ARSP shard page {relative} has a different schema")
            page_shards = [entry for entry in page["shards"] if isinstance(entry, dict)]
            if len(page_shards) != count or sum(
                int(entry.get("positions") or 0) for entry in page_shards
            ) != positions:
                raise ValueError(f"ARSP shard page {relative} count mismatch")
            raw_shards.extend(page_shards)
    top_models: dict[str, str] = {}
    raw_top_models = top_manifest.get("arsp_models")
    if isinstance(raw_top_models, list):
        for entry in raw_top_models:
            if isinstance(entry, dict):
                file = str(entry.get("file") or "")
                url = str(entry.get("url") or "")
                if file and url:
                    top_models[file] = url
    models: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for raw in raw_models:
        if not isinstance(raw, dict):
            raise ValueError("invalid ARSP model entry")
        relative = _valid_arsp_relative(raw.get("file"))
        sha = str(raw.get("sha256") or "")
        if len(sha) != 64:
            raise ValueError(f"ARSP model {relative} has an invalid SHA-256")
        size = int(raw.get("bytes") or 0)
        if size <= 0:
            raise ValueError(f"ARSP model {relative} has invalid byte count")
        if relative in seen_models:
            continue
        seen_models.add(relative)
        models.append({
            "file": relative,
            "sha256": sha,
            "bytes": size,
            "urls": _arsp_urls(relative, [base], server, top_models),
            "raw": dict(raw),
        })
    shards: list[dict[str, Any]] = []
    seen_shards: set[str] = set()
    for raw in raw_shards:
        if not isinstance(raw, dict):
            raise ValueError("invalid ARSP shard entry")
        relative = _valid_arsp_relative(raw.get("file"))
        sha = str(raw.get("sha256") or "")
        if len(sha) != 64:
            raise ValueError(f"ARSP shard {relative} has an invalid SHA-256")
        size = int(raw.get("bytes") or 0)
        positions = int(raw.get("positions") or 0)
        if size <= 0 or positions <= 0:
            raise ValueError(f"ARSP shard {relative} has invalid sizes")
        if relative in seen_shards:
            raise ValueError(f"duplicate ARSP shard {relative}")
        seen_shards.add(relative)
        shards.append({
            "file": relative,
            "sha256": sha,
            "bytes": size,
            "positions": positions,
            "urls": _arsp_urls(relative, [base], server),
            "raw": dict(raw),
        })
    total_positions = sum(entry["positions"] for entry in shards)
    declared = int(arsp_manifest.get("positions") or 0)
    if total_positions != declared:
        raise ValueError(
            f"ARSP shard positions total {total_positions} does not match {declared}"
        )
    return models, shards, total_positions


def _load_arsp_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(state, dict)
        or state.get("state_version") != 1
        or state.get("format") != "arsp"
        or not isinstance(state.get("shards"), list)
        or not isinstance(state.get("models"), list)
    ):
        return None
    return state


def _arsp_state_current(
    state: dict[str, Any],
    out_dir: Path,
    shards: list[dict[str, Any]],
) -> bool:
    old_shards = state["shards"]
    if len(old_shards) > len(shards):
        return False
    for index, old in enumerate(old_shards):
        current = shards[index]
        if (
            old.get("file") != current["file"]
            or old.get("sha256") != current["sha256"]
            or int(old.get("bytes") or 0) != current["bytes"]
            or int(old.get("positions") or 0) != current["positions"]
        ):
            return False
        path = out_dir / current["file"]
        if not path.is_file() or path.stat().st_size != current["bytes"]:
            return False
    for old in state["models"]:
        if not isinstance(old, dict):
            return False
        relative = str(old.get("file") or "")
        if not relative:
            return False
        path = out_dir / relative
        if not path.is_file() or path.stat().st_size != int(old.get("bytes") or 0):
            return False
    return True


def _download_arsp_file(
    entry: dict[str, Any], destination: Path, timeout: float
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        destination.name + f".tmp.{os.getpid()}.{threading.get_ident()}"
    )
    last_error: Exception | None = None
    try:
        for url in entry["urls"]:
            request = urllib.request.Request(
                url, headers={"User-Agent": DATASET_USER_AGENT}
            )
            try:
                hasher = hashlib.sha256()
                size = 0
                with urllib.request.urlopen(request, timeout=timeout) as response, \
                        temporary.open("wb") as target:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        hasher.update(block)
                        size += len(block)
                        target.write(block)
                if size != entry["bytes"]:
                    raise ValueError(
                        f"{entry['file']} is {size} bytes, expected {entry['bytes']}"
                    )
                if hasher.hexdigest() != entry["sha256"]:
                    raise ValueError(f"{entry['file']} SHA-256 mismatch")
                os.replace(temporary, destination)
                return
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
                last_error = error
                temporary.unlink(missing_ok=True)
        assert last_error is not None
        raise last_error
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _download_arsp_dataset(
    server: str, manifest: dict[str, Any], args: argparse.Namespace
) -> tuple[int, int]:
    expected_arsp_positions = int(manifest.get("arsp_positions") or 0)
    manifest_urls: list[str] = []
    declared_url = str(manifest.get("arsp_manifest_url") or "")
    if declared_url.startswith(("http://", "https://")):
        manifest_urls.append(declared_url)
    fallback_manifest = server + "/selfplay/arsp/manifest.json"
    if fallback_manifest not in manifest_urls:
        manifest_urls.append(fallback_manifest)
    try:
        arsp_manifest, arsp_manifest_url = _fetch_json_document(
            manifest_urls, args.timeout
        )
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        if expected_arsp_positions == 0 and args.allow_empty:
            arsp_manifest = {
                "format": "arsp",
                "version": 1,
                "schema_id": 2,
                "models": [],
                "shards": [],
                "positions": 0,
            }
            arsp_manifest_url = fallback_manifest
        else:
            raise ValueError("dataset manifest does not offer ARSP format") from error
    models, shards, positions = _prepare_arsp_manifest(
        server, manifest, arsp_manifest_url, arsp_manifest, args.timeout
    )
    if expected_arsp_positions and positions != expected_arsp_positions:
        raise ValueError(
            f"ARSP manifest has {positions} positions, expected {expected_arsp_positions}"
        )
    out_dir: Path = args.out
    state_path = args.state or out_dir.with_name(out_dir.name + ".state.json")
    state = _load_arsp_state(state_path)
    if state is not None and not _arsp_state_current(state, out_dir, shards):
        state = None
    if state is None:
        if out_dir.exists():
            print(f"rebuilding {out_dir}: no usable incremental state", file=sys.stderr)
            if out_dir.is_dir():
                shutil.rmtree(out_dir)
            else:
                out_dir.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "state_version": 1,
            "format": "arsp",
            "server": server,
            "version": 0,
            "models": [],
            "shards": [],
        }
        _write_dataset_state(state_path, state)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    known_model_files = {
        str(entry.get("file") or "") for entry in state["models"] if isinstance(entry, dict)
    }
    model_downloaded = False
    for entry in models:
        if entry["file"] in known_model_files:
            continue
        destination = out_dir / entry["file"]
        _download_arsp_file(entry, destination, args.timeout)
        state["models"].append({
            "file": entry["file"],
            "sha256": entry["sha256"],
            "bytes": entry["bytes"],
        })
        known_model_files.add(entry["file"])
        model_downloaded = True
    if model_downloaded:
        _write_dataset_state(state_path, state)

    old_count = len(state["shards"])
    missing = len(shards) - old_count
    if missing > 0:
        workers = max(1, min(args.jobs, missing))

        def fetch_entry(index: int) -> dict[str, Any]:
            entry = shards[index]
            destination = out_dir / entry["file"]
            _download_arsp_file(entry, destination, args.timeout)
            return {
                "file": entry["file"],
                "sha256": entry["sha256"],
                "bytes": entry["bytes"],
                "positions": entry["positions"],
            }

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        pending: dict[concurrent.futures.Future[dict[str, Any]], int] = {}
        completed: dict[int, dict[str, Any]] = {}
        next_submit = old_count
        next_commit = old_count
        last_state = time.monotonic()
        try:
            while next_commit < len(shards):
                while next_submit < len(shards) and len(pending) < workers * 2:
                    future = executor.submit(fetch_entry, next_submit)
                    pending[future] = next_submit
                    next_submit += 1
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    index = pending.pop(future)
                    completed[index] = future.result()
                while next_commit in completed:
                    entry = completed.pop(next_commit)
                    state["shards"].append(entry)
                    positions_done = sum(
                        int(item.get("positions") or 0)
                        for item in state["shards"]
                    )
                    print(
                        f"fetched shard {entry['file']} "
                        f"({positions_done}/{positions} positions)",
                        flush=True,
                    )
                    next_commit += 1
                    now = time.monotonic()
                    if now - last_state >= 1.0 and next_commit < len(shards):
                        _write_dataset_state(state_path, state)
                        last_state = now
        except BaseException:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            _write_dataset_state(state_path, state)
            raise
        else:
            executor.shutdown(wait=True)
    state["version"] = int(manifest.get("version") or 0)
    state["updated_at"] = manifest.get("updated_at")
    _write_dataset_state(state_path, state)
    exported = copy.deepcopy(arsp_manifest)
    exported["version"] = 1
    exported.pop("shard_pages", None)
    exported.pop("shard_bytes", None)
    exported["models"] = [dict(entry["raw"]) for entry in models]
    exported["shards"] = [dict(entry["raw"]) for entry in shards]
    exported["positions"] = positions
    manifest_path = out_dir / "manifest.json"
    temporary_manifest = manifest_path.with_name(
        manifest_path.name + f".tmp.{os.getpid()}"
    )
    temporary_manifest.write_text(
        json.dumps(exported, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    added = len(shards) - old_count
    if added == 0:
        print(
            f"dataset v{manifest.get('version', '?')} already up to date in {out_dir} "
            f"({positions} positions, {len(shards)} shards)"
        )
    else:
        print(
            f"appended {added} new ARSP shards to {out_dir} "
            f"({positions} positions, dataset v{manifest.get('version', '?')})"
        )
    return positions, sum(entry["bytes"] for entry in shards)


def download_public_dataset(args: argparse.Namespace) -> int:
    server = args.server.rstrip("/")
    out_path: Path = args.out
    fmt = args.format
    if args.jobs < 1:
        print("error: --jobs must be a positive integer", file=sys.stderr)
        return 2
    try:
        manifest = _fetch_dataset_manifest(server, args.timeout)
        version = manifest.get("version", "?")
        if int(manifest.get("positions") or 0) == 0 and not args.allow_empty:
            raise ValueError(
                "dataset has no positions yet; wait for contributors or pass --allow-empty"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "arsp":
            positions, written = _download_arsp_dataset(server, manifest, args)
            print(
                f"wrote {positions} ARSP positions from dataset v{version} to {out_path} "
                f"(shards={manifest.get('arsp_shards_count', 0)}, bytes={written}, "
                f"updated={manifest.get('updated_at')})"
            )
            if args.manifest is not None:
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                temporary_manifest = args.manifest.with_name(
                    args.manifest.name + f".tmp.{os.getpid()}"
                )
                temporary_manifest.write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                os.replace(temporary_manifest, args.manifest)
            return 0
        if args.incremental:
            shards, expected_positions = _select_dataset_shards(
                manifest, fmt, server, args.timeout
            )
            state_path = args.state or out_path.with_name(out_path.name + ".state.json")
            state: dict[str, Any] | None = _load_dataset_state(state_path, fmt)
            if state is not None and not _state_matches_prefix(state, shards, out_path):
                state = None
            if state is None:
                if out_path.exists() and out_path.stat().st_size > 0:
                    print(
                        f"rebuilding {out_path}: no usable incremental state",
                        file=sys.stderr,
                    )
                with out_path.open("wb"):
                    pass
                state = {
                    "state_version": 1,
                    "format": fmt,
                    "server": server,
                    "version": 0,
                    "shards": [],
                    "output_bytes": 0,
                    "output_positions": 0,
                }
                _write_dataset_state(state_path, state)
            state_shards = state["shards"]
            old_count = len(state_shards)
            expected_size = sum(int(old["raw_bytes"]) for old in state_shards)
            if out_path.stat().st_size > expected_size:
                with out_path.open("r+b") as handle:
                    handle.truncate(expected_size)
            state["output_bytes"] = expected_size
            state["output_positions"] = sum(int(old["positions"]) for old in state_shards)
            offsets: list[int] = []
            cursor = expected_size
            for entry in shards[old_count:]:
                offsets.append(cursor)
                cursor += entry["raw_bytes"]
            expected_total = cursor
            if state_shards:
                print(
                    f"resuming {out_path} at {old_count} shards, "
                    f"{state['output_positions']} positions"
                )
            missing = len(shards) - old_count
            if missing > 0:
                workers = max(1, min(args.jobs, missing))
                write_lock = threading.Lock()

                def fetch_and_store(index: int) -> tuple[int, int]:
                    entry = shards[index]
                    raw = _fetch_dataset_shard(entry, fmt, args.timeout, server)
                    offset = offsets[index - old_count]
                    if hasattr(os, "pwrite"):
                        view = memoryview(raw)
                        position = 0
                        while position < len(view):
                            position += os.pwrite(
                                handle.fileno(), view[position:], offset + position
                            )
                    else:
                        with write_lock:
                            handle.seek(offset)
                            view = memoryview(raw)
                            while view:
                                written_now = handle.write(view)
                                if not written_now:
                                    raise OSError("short write while storing shard")
                                view = view[written_now:]
                    lines = raw.count(b"\n") if fmt == "text" else 0
                    return len(raw), lines

                with out_path.open("r+b", buffering=0) as handle:
                    handle.truncate(expected_total)
                    executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=workers
                    )
                    pending: dict[
                        concurrent.futures.Future[tuple[int, int]], int
                    ] = {}
                    completed: dict[int, tuple[int, int]] = {}
                    next_submit = old_count
                    next_commit = old_count
                    last_state = time.monotonic()
                    try:
                        while next_commit < len(shards):
                            while (
                                next_submit < len(shards)
                                and len(pending) < workers * 2
                            ):
                                future = executor.submit(fetch_and_store, next_submit)
                                pending[future] = next_submit
                                next_submit += 1
                            done, _ = concurrent.futures.wait(
                                pending,
                                return_when=concurrent.futures.FIRST_COMPLETED,
                            )
                            for future in done:
                                index = pending.pop(future)
                                completed[index] = future.result()
                            while next_commit in completed:
                                written, _ = completed.pop(next_commit)
                                entry = shards[next_commit]
                                if written != entry["raw_bytes"]:
                                    raise ValueError(
                                        f"unexpected output size after shard {entry['id']}"
                                    )
                                state_shards.append({
                                    "id": entry["id"],
                                    "sha256": entry["sha256"],
                                    "positions": entry["positions"],
                                    "raw_bytes": entry["raw_bytes"],
                                })
                                state["output_bytes"] += written
                                state["output_positions"] += entry["positions"]
                                state["version"] = int(manifest.get("version") or 0)
                                state["updated_at"] = manifest.get("updated_at")
                                next_commit += 1
                                print(
                                    f"fetched shard {entry['id']} "
                                    f"({state['output_positions']}/{expected_positions} positions, "
                                    f"{state['output_bytes']}/{expected_total} raw bytes)",
                                    flush=True,
                                )
                                now = time.monotonic()
                                if now - last_state >= 1.0 and next_commit < len(shards):
                                    _write_dataset_state(state_path, state)
                                    last_state = now
                    except BaseException:
                        for future in pending:
                            future.cancel()
                        executor.shutdown(wait=True, cancel_futures=True)
                        handle.truncate(state["output_bytes"])
                        _write_dataset_state(state_path, state)
                        raise
                    else:
                        executor.shutdown(wait=True)
                        _write_dataset_state(state_path, state)
            if state["output_bytes"] != expected_total:
                raise ValueError(
                    f"incremental output is {state['output_bytes']} bytes, expected {expected_total}"
                )
            if state["output_positions"] != expected_positions:
                raise ValueError(
                    f"incremental output has {state['output_positions']} positions, "
                    f"expected {expected_positions}"
                )
            state["version"] = int(manifest.get("version") or 0)
            state["updated_at"] = manifest.get("updated_at")
            _write_dataset_state(state_path, state)
            added = len(shards) - old_count
            if added == 0:
                print(
                    f"dataset v{version} already up to date in {out_path} "
                    f"({expected_positions} positions, {len(shards)} shards)"
                )
            else:
                print(
                    f"appended {added} new shards to {out_path} "
                    f"({expected_positions} positions, format={fmt}, dataset v{version})"
                )
        else:
            positions, written = _download_shard_dataset(
                server, manifest, out_path, fmt, args.timeout
            )
            print(
                f"wrote {positions} positions from dataset v{version} to {out_path} "
                f"(format={fmt}, shards={manifest.get('shards_count', 0)}, "
                f"bytes={written}, updated={manifest.get('updated_at')})"
            )
        if args.manifest is not None:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            temporary_manifest = args.manifest.with_name(
                args.manifest.name + f".tmp.{os.getpid()}"
            )
            temporary_manifest.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temporary_manifest, args.manifest)
        return 0
    except (urllib.error.URLError, http.client.HTTPException, ValueError,
            gzip.BadGzipFile, OSError, EOFError) as error:
        print(f"dataset download failed: {error}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arsenic_nnue.py",
        description="Offline NNUE helper for self-play data, inspection, and submission.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selfplay", help="generate self-play training positions")
    sub.add_parser("dataset", help="download the public self-play dataset")
    sub.add_parser("submit", help="submit a trained network to Trioxide Test")
    sub.add_parser("inspect", help="inspect a TROXNNUE network file")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    command, rest = argv[0], argv[1:]
    if command == "selfplay":
        return selfplay_command(build_selfplay_parser().parse_args(rest))
    if command == "dataset":
        return download_public_dataset(build_dataset_parser().parse_args(rest))
    if command == "submit":
        return submit_network(build_submit_parser().parse_args(rest))
    if command == "inspect":
        return inspect_network(build_inspect_parser().parse_args(rest))
    build_parser().error(f"unknown command {command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())