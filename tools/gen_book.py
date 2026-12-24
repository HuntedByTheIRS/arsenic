#!/usr/bin/env python3
"""Generate a compact Polyglot opening book for Arsenic.

The generator uses Stockfish as an analysis oracle. It walks a small curated
opening tree from the start position and the bench opening positions from an
EPD/opening file, keeps the top scoring moves at each node, and writes sorted
Polyglot entries (big-endian key, move, weight, learn). Known trap continuations
are excluded.

Only the Python standard library is required, plus tools/match.py for board
legality. Stockfish must be available when generating; verification and
probing only read the generated binary.

Examples:
  tools/gen_book.py --stockfish /usr/local/bin/stockfish --openings none --jobs 16
  tools/gen_book.py --verify tools/arsenic_book.bin
  tools/gen_book.py --probe e2e4 e7e5 g1f3 b8c6

The checked-in tools/arsenic_book.bin is generated from the curated tree only
with the defaults (depth 18, margin 10) and --openings none.
"""

from __future__ import annotations

import argparse
import multiprocessing
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import match  # noqa: E402
import openings_to_epd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POLYGLOT_HEADER = ROOT / "libtrioxide" / "book" / "polyglot_random.hpp"
DEFAULT_OUT = ROOT / "tools" / "arsenic_book.bin"
DEFAULT_OPENINGS = ROOT / "tools" / "openings_random.txt"

ENTRY = struct.Struct(">QHHI")

CURATED_ROOT_MOVES = ("e2e4", "d2d4", "g1f3", "c2c4")
CURATED_DEPTH = 10
CURATED_REPLY_DEPTH = 2
CURATED_REPLY_BRANCH = 4
COVER_DEPTH = 4
DEFAULT_OPENINGS_LIMIT = 400
DEFAULT_DEPTH = 18
DEFAULT_MARGIN = 10
ROOT_MARGIN = 35
MAX_BRANCH = 2

# Continued from 1.e4 e5 2.Nc3 Nf6 3.Nf3 Nc6 4.Bb5 Nd4 5.Bc4 Bc5. The knight
# grabs on e5 and gets trapped after 6...Qe7 7.Nxf7 d5 8.Nxh8 dxc4.
TRAP_LINE = (
    "e2e4 e7e5 b1c3 g8f6 g1f3 b8c6 f1b5 c6d4 "
    "b5c4 f8c5 f3e5 d8e7 e5f7 d7d5 f7h8 d5c4"
).split()
TRAP_BAN_PLIES = (10, 12, 14)


@dataclass(frozen=True)
class Line:
    score: int
    move: str
    pv: tuple[str, ...]


def resolve_stockfish(explicit: str | None) -> str:
    override = explicit if explicit is not None else "stockfish"
    if "/" in override or Path(override).exists():
        path = str(Path(override).expanduser())
        if Path(path).is_file() and Path(path).stat().st_mode & 0o111:
            return path
        raise SystemExit(f"error: stockfish not executable: {override}")
    found = shutil.which(override)
    if found:
        return found
    for candidate in ("/usr/local/bin/stockfish", "/usr/bin/stockfish"):
        if Path(candidate).is_file():
            return candidate
    raise SystemExit(
        "error: stockfish not found; pass --stockfish PATH or install it"
    )


def load_polyglot_random(path: Path = POLYGLOT_HEADER) -> list[int]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"error: cannot read {path}: {exc}") from exc
    values = [int(token, 16) for token in re.findall(r"0x[0-9A-Fa-f]{16}", text)]
    if len(values) != 781:
        raise SystemExit(
            f"error: expected 781 Polyglot Zobrist values in {path}, "
            f"found {len(values)}"
        )
    return values


RANDOM = load_polyglot_random()

PIECE_INDEX = {
    "P": (0, 1),
    "N": (1, 1),
    "B": (2, 1),
    "R": (3, 1),
    "Q": (4, 1),
    "K": (5, 1),
    "p": (0, 0),
    "n": (1, 0),
    "b": (2, 0),
    "r": (3, 0),
    "q": (4, 0),
    "k": (5, 0),
}
CASTLE_INDEX = {"K": 768, "Q": 769, "k": 770, "q": 771}
PROMO_CODE = {"n": 1, "b": 2, "r": 3, "q": 4}


def polyglot_key(board: match.Board) -> int:
    key = 0
    for square, piece in enumerate(board.board):
        if not piece:
            continue
        piece_type, color_index = PIECE_INDEX[piece]
        key ^= RANDOM[64 * (piece_type * 2 + color_index) + square]
    for right, index in CASTLE_INDEX.items():
        if right in board.castling:
            key ^= RANDOM[index]
    if board.ep is not None:
        side = board.side
        ep_file = board.ep % 8
        ep_rank = board.ep // 8
        pawn_rank = ep_rank - 1 if side == "w" else ep_rank + 1
        if 0 <= pawn_rank < 8:
            own_pawn = "P" if side == "w" else "p"
            can_capture = False
            if ep_file > 0:
                can_capture |= (
                    board.board[pawn_rank * 8 + ep_file - 1] == own_pawn
                )
            if ep_file < 7:
                can_capture |= (
                    board.board[pawn_rank * 8 + ep_file + 1] == own_pawn
                )
            if can_capture:
                key ^= RANDOM[772 + ep_file]
    if board.side == "w":
        key ^= RANDOM[780]
    return key


def encode_move(move: tuple[int, int, str | None]) -> int:
    frm, to, promo = move
    code = PROMO_CODE.get(promo or "", 0)
    return (to & 0x3F) | ((frm & 0x3F) << 6) | (code << 12)


def decode_move(raw: int) -> tuple[int, int, str | None]:
    to = raw & 0x3F
    frm = (raw >> 6) & 0x3F
    code = (raw >> 12) & 0x7
    promo = {1: "n", 2: "b", 3: "r", 4: "q"}.get(code)
    return frm, to, promo


def board_fen(board: match.Board) -> str:
    ranks = []
    for rank in range(7, -1, -1):
        empty = 0
        row = []
        for file in range(8):
            piece = board.board[rank * 8 + file]
            if piece:
                if empty:
                    row.append(str(empty))
                    empty = 0
                row.append(piece)
            else:
                empty += 1
        if empty:
            row.append(str(empty))
        ranks.append("".join(row))
    castling = board.castling or "-"
    ep = match.square_name(board.ep) if board.ep is not None else "-"
    return (
        f"{'/'.join(ranks)} {board.side} {castling} {ep} "
        f"{board.halfmove} {board.fullmove}"
    )


def position_id(board: match.Board) -> str:
    castling = board.castling or "-"
    ep = match.square_name(board.ep) if board.ep is not None else "-"
    return f"{''.join(board.board)}|{board.side}|{castling}|{ep}"


def legal_by_uci(board: match.Board) -> dict[str, tuple[int, int, str | None]]:
    return {match.move_to_uci(move): move for move in board.legal_moves()}


def trap_bans() -> dict[tuple[int, str], str]:
    board = match.Board.startpos()
    banned: dict[tuple[int, str], str] = {}
    for ply, uci in enumerate(TRAP_LINE):
        if ply in TRAP_BAN_PLIES:
            banned[(polyglot_key(board), uci)] = (
                "known Four Knights trap continuation"
            )
        move = match.parse_uci_move(uci)
        if move is None or move not in board.legal_moves():
            raise SystemExit(f"error: trap line move is illegal: {uci}")
        board = board.apply(move)
    return banned


def parse_score(parts: list[str]) -> int:
    index = parts.index("score")
    kind = parts[index + 1]
    value = int(parts[index + 2])
    if kind == "cp":
        return value
    if kind == "mate":
        if value > 0:
            return 30000 - value * 100
        return -30000 - value * 100
    return 0


def score_to_weight(score: int, best: int) -> int:
    delta = max(0, best - score)
    return max(16, 100 - delta * 4)


class StockfishWorker:
    def __init__(self, path: str, depth: int, multipv: int, hash_mb: int) -> None:
        self.path = path
        self.depth = depth
        self.multipv = max(1, multipv)
        self.hash_mb = hash_mb
        self.process: subprocess.Popen[str] | None = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        self.send(f"setoption name Hash value {self.hash_mb}")
        self.send(f"setoption name MultiPV value {self.multipv}")
        self.send("isready")
        self.wait_for("readyok")

    def close(self) -> None:
        if self.process is not None:
            try:
                self.send("quit")
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
            self.process = None

    def send(self, command: str) -> None:
        assert self.process is not None and self.process.stdin is not None
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def wait_for(self, token: str) -> None:
        assert self.process is not None and self.process.stdout is not None
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise SystemExit("error: stockfish exited unexpectedly")
            if line.strip() == token:
                return

    def analyze(self, fen: str) -> list[Line]:
        self.send("ucinewgame")
        self.send(f"position fen {fen}")
        self.send(f"go depth {self.depth}")
        assert self.process is not None and self.process.stdout is not None
        latest: dict[int, tuple[int, str, tuple[str, ...]]] = {}
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise SystemExit("error: stockfish exited during analysis")
            line = line.strip()
            if line.startswith("bestmove"):
                break
            parts = line.split()
            if parts[:2] != ["info", "depth"] or "multipv" not in parts:
                continue
            if " pv " not in line or " score " not in line:
                continue
            depth = int(parts[2])
            mp = int(parts[parts.index("multipv") + 1])
            score = parse_score(parts)
            pv = tuple(parts[parts.index("pv") + 1 :])
            previous = latest.get(mp)
            if previous is None or depth >= previous[0]:
                latest[mp] = (depth, str(score), pv)
        result = []
        for mp in sorted(latest):
            depth_value, score_text, pv = latest[mp]
            del depth_value
            result.append(Line(score=int(score_text), move=pv[0], pv=pv))
        return result


_ENGINE: StockfishWorker | None = None


def init_worker(path: str, depth: int, multipv: int, hash_mb: int) -> None:
    global _ENGINE
    _ENGINE = StockfishWorker(path, depth, multipv, hash_mb)
    _ENGINE.start()


def worker_analyze(task: tuple[int, str]) -> tuple[int, list[Line]]:
    assert _ENGINE is not None
    key, fen = task
    lines = _ENGINE.analyze(fen)
    return key, lines


def analyze_positions(
    pool: multiprocessing.pool.Pool,
    positions: list[tuple[str, match.Board]],
    cache: dict[int, list[Line]],
) -> dict[int, list[Line]]:
    """Analyze positions, caching by Polyglot key across all levels."""
    tasks: list[tuple[int, str]] = []
    for _tag, board in positions:
        key = polyglot_key(board)
        if key not in cache:
            tasks.append((key, board_fen(board)))
            cache[key] = []  # Mark pending to avoid duplicate tasks.
    if tasks:
        for key, lines in pool.map(worker_analyze, tasks, chunksize=4):
            cache[key] = lines
    return cache


def select_moves(
    lines: list[Line],
    legal: dict[str, tuple[int, int, str | None]],
    *,
    margin: int,
    max_branch: int,
    allow: tuple[str, ...] | None = None,
) -> list[tuple[str, int]]:
    usable = []
    for line in lines:
        if line.move in legal:
            usable.append(line)
    if not usable:
        return []
    usable.sort(key=lambda line: (-line.score, line.move))
    if allow is not None:
        allowed = set(allow)
        usable = [line for line in usable if line.move in allowed]
        if not usable:
            return []
    best = usable[0].score
    chosen = []
    for line in usable:
        if line.score < best - margin:
            continue
        if len(chosen) >= max_branch:
            break
        chosen.append((line.move, score_to_weight(line.score, best)))
    return chosen


def load_epd(path: Path) -> list[match.Board]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SystemExit(f"error: cannot read {path}: {exc}") from exc
    boards = []
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        fen = text.split(";")[0].strip()
        try:
            boards.append(match.Board.from_fen(fen))
        except ValueError as exc:
            raise SystemExit(f"error: bad EPD FEN in {path}: {text}: {exc}") from exc
    if not boards:
        raise SystemExit(f"error: no positions found in {path}")
    return boards


def build_book(
    *,
    stockfish: str,
    depth: int,
    jobs: int,
    openings_path: Path | list[match.Board] | None,
    out_path: Path,
    curated_depth: int = CURATED_DEPTH,
    cover_depth: int = COVER_DEPTH,
    max_branch: int = MAX_BRANCH,
    margin: int = DEFAULT_MARGIN,
    openings_limit: int = DEFAULT_OPENINGS_LIMIT,
) -> None:
    bans = trap_bans()
    entries: dict[tuple[int, int], int] = {}

    def add_entries(
        board: match.Board,
        chosen: list[tuple[str, int]],
        stats: dict[str, int],
    ) -> list[tuple[str, match.Board]]:
        key = polyglot_key(board)
        legal = legal_by_uci(board)
        children = []
        for uci, weight in chosen:
            if (key, uci) in bans:
                stats["trap_skips"] += 1
                continue
            move = legal[uci]
            raw = encode_move(move)
            pair = (key, raw)
            if weight > entries.get(pair, 0):
                entries[pair] = weight
            children.append((uci, board.apply(move)))
        return children

    stats = {"positions": 0, "entries": 0, "trap_skips": 0}
    analysis_cache: dict[int, list[Line]] = {}
    multipv = max(6, max_branch + 1)
    hash_mb = 32
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        processes=jobs,
        initializer=init_worker,
        initargs=(stockfish, depth, multipv, hash_mb),
    ) as pool:
        # Curated tree from the start position.
        frontier: list[tuple[str, match.Board, str]] = [
            ("curated:root", match.Board.startpos(), "")
        ]
        for ply in range(curated_depth):
            positions = [(tag, board) for tag, board, _path in frontier]
            analysis = analyze_positions(pool, positions, analysis_cache)
            next_frontier: list[tuple[str, match.Board, str]] = []
            for tag, board, path in frontier:
                legal = legal_by_uci(board)
                key = polyglot_key(board)
                if ply == 0:
                    chosen = select_moves(
                        analysis[key],
                        legal,
                        margin=ROOT_MARGIN,
                        max_branch=len(CURATED_ROOT_MOVES),
                        allow=CURATED_ROOT_MOVES,
                    )
                elif ply < CURATED_REPLY_DEPTH:
                    chosen = select_moves(
                        analysis[key],
                        legal,
                        margin=ROOT_MARGIN,
                        max_branch=CURATED_REPLY_BRANCH,
                    )
                else:
                    chosen = select_moves(
                        analysis[key],
                        legal,
                        margin=margin,
                        max_branch=max_branch,
                    )
                children = add_entries(board, chosen, stats)
                for uci, child in children:
                    next_frontier.append(
                        (f"curated:{ply + 1}:{tag}:{uci}", child, path + uci)
                    )
            if ply + 1 >= curated_depth:
                break
            frontier = next_frontier
            if not frontier:
                break

        # Coverage tree over the bench/opening positions.
        if openings_path is not None:
            if isinstance(openings_path, list):
                roots = openings_path
            else:
                roots = load_epd(openings_path)
            if openings_limit > 0:
                roots = roots[:openings_limit]
            frontier = [
                (f"cover:{index}:root", board, "")
                for index, board in enumerate(roots)
            ]
            for ply in range(cover_depth):
                positions = [(tag, board) for tag, board, _path in frontier]
                analysis = analyze_positions(pool, positions, analysis_cache)
                next_frontier = []
                for tag, board, path in frontier:
                    legal = legal_by_uci(board)
                    key = polyglot_key(board)
                    chosen = select_moves(
                        analysis[key],
                        legal,
                        margin=margin,
                        max_branch=max_branch,
                    )
                    children = add_entries(board, chosen, stats)
                    for uci, child in children:
                        next_frontier.append(
                            (f"cover:{ply + 1}:{tag}:{uci}", child, path + uci)
                        )
                if ply + 1 >= cover_depth:
                    break
                frontier = next_frontier
                if not frontier:
                    break
    stats["positions"] = len(analysis_cache)

    ordered = sorted(entries.items())
    if not ordered:
        raise SystemExit("error: generated book has no entries")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        for (key, raw), weight in ordered:
            handle.write(ENTRY.pack(key, raw, weight, 0))
    stats["entries"] = len(ordered)
    stats["bytes"] = out_path.stat().st_size
    print(
        f"wrote {out_path}: {stats['entries']} entries, "
        f"{stats['bytes']} bytes, {stats['positions']} positions analyzed, "
        f"{stats['trap_skips']} trap moves skipped"
    )


def read_book(path: Path) -> list[tuple[int, int, int, int]]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"error: cannot read {path}: {exc}") from exc
    if len(data) % ENTRY.size != 0:
        raise SystemExit(
            f"error: {path} size {len(data)} is not a multiple of {ENTRY.size}"
        )
    return [
        ENTRY.unpack_from(data, offset)
        for offset in range(0, len(data), ENTRY.size)
    ]


def book_lookup(
    book: list[tuple[int, int, int, int]], board: match.Board
) -> list[tuple[str, int]]:
    key = polyglot_key(board)
    legal = legal_by_uci(board)
    found = []
    for entry_key, raw, weight, _learn in book:
        if entry_key != key:
            continue
        frm, to, promo = decode_move(raw)
        uci = match.square_name(frm) + match.square_name(to) + (promo or "")
        if uci in legal:
            found.append((uci, weight))
    return found


def verify_book(path: Path) -> int:
    book = read_book(path)
    if not book:
        raise SystemExit("error: book is empty")
    previous = -1
    seen: set[tuple[int, int]] = set()
    bans = trap_bans()
    banned_entries = {}
    for (key, uci), reason in bans.items():
        move = match.parse_uci_move(uci)
        if move is None:
            raise SystemExit(f"error: bad trap move: {uci}")
        banned_entries[(key, encode_move(move))] = reason
    for index, (key, raw, weight, learn) in enumerate(book):
        if key < previous:
            raise SystemExit(f"error: entry {index} is not sorted by key")
        previous = key
        if (key, raw) in seen:
            raise SystemExit(f"error: duplicate entry at {index}")
        seen.add((key, raw))
        if weight == 0:
            raise SystemExit(f"error: zero weight entry at {index}")
        if learn != 0:
            raise SystemExit(f"error: non-zero learn field at {index}")
        if raw == 0:
            raise SystemExit(f"error: null move at {index}")
        reason = banned_entries.get((key, raw))
        if reason is not None:
            raise SystemExit(f"error: banned trap entry at {index}: {reason}")
    start = match.Board.startpos()
    start_moves = book_lookup(book, start)
    if not start_moves:
        raise SystemExit("error: book has no moves from the start position")
    print(
        f"verified {path}: {len(book)} entries, {path.stat().st_size} bytes, "
        f"trap bans checked: {len(banned_entries)}, start moves: "
        + ", ".join(f"{uci}({weight})" for uci, weight in sorted(start_moves))
    )
    return 0


def probe_line(book_path: Path, moves: list[str]) -> int:
    book = read_book(book_path)
    board = match.Board.startpos()
    plies = []
    for index, uci in enumerate(moves):
        legal = legal_by_uci(board)
        if uci not in legal:
            raise SystemExit(f"error: illegal move at ply {index}: {uci}")
        found = book_lookup(book, board)
        plies.append(
            f"{index + 1}. {uci} [book: "
            + (
                ", ".join(f"{m}({w})" for m, w in sorted(found))
                if found
                else "miss"
            )
            + "]"
        )
        board = board.apply(legal[uci])
    print("\n".join(plies))
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stockfish", default="/usr/local/bin/stockfish",
        help="path to the Stockfish executable",
    )
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument(
        "--jobs", type=int, default=min(16, multiprocessing.cpu_count()),
    )
    parser.add_argument(
        "--openings", default=str(DEFAULT_OPENINGS),
        help="EPD or match.py opening file for coverage positions; "
        "use 'none' to skip coverage",
    )
    parser.add_argument(
        "--openings-limit",
        type=int,
        default=DEFAULT_OPENINGS_LIMIT,
        help="maximum number of coverage openings to read; 0 means all",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--cover-depth", type=int, default=COVER_DEPTH)
    parser.add_argument("--curated-depth", type=int, default=CURATED_DEPTH)
    parser.add_argument("--branch", type=int, default=MAX_BRANCH)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    parser.add_argument("--verify", metavar="BOOK")
    parser.add_argument("--probe", nargs="+", metavar="MOVE")
    parser.add_argument("--probe-book", default=str(DEFAULT_OUT))
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.verify:
        return verify_book(Path(args.verify))
    if args.probe:
        return probe_line(Path(args.probe_book), args.probe)
    if args.depth < 1:
        raise SystemExit("error: --depth must be at least 1")
    if args.jobs < 1:
        raise SystemExit("error: --jobs must be at least 1")
    stockfish = resolve_stockfish(args.stockfish)
    openings_path = None
    if args.openings.lower() != "none":
        source = Path(args.openings)
        if source.suffix.lower() == ".epd":
            openings_path = source
        else:
            try:
                fens = openings_to_epd.convert_openings(str(source))
            except (SystemExit, match.OpeningError) as exc:
                raise SystemExit(f"error: {exc}") from exc
            boards = [match.Board.from_fen(fen) for fen in fens]
            openings_path = boards
    build_book(
        stockfish=stockfish,
        depth=args.depth,
        jobs=args.jobs,
        openings_path=openings_path,
        out_path=Path(args.out),
        curated_depth=args.curated_depth,
        cover_depth=args.cover_depth,
        max_branch=args.branch,
        margin=args.margin,
        openings_limit=args.openings_limit,
    )
    return verify_book(Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
