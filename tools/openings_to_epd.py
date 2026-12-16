#!/usr/bin/env python3
"""Convert tools/match.py opening files to EPD for fastchess.

Reads opening files with the same rules as tools/match.py: blank lines and
lines starting with # are ignored, and each remaining line is either a FEN
position or a legal UCI move sequence from the start position, optionally
prefixed with a name (`italian: e2e4 e7e5 ...` or `italian e2e4 e7e5 ...`).
Every loaded opening is validated with match.py's board rules, then written as
one FEN line in its final position, in input order.

Only the Python standard library is required.

Examples:
  tools/openings_to_epd.py --input tools/openings_random.txt \\
      --output /tmp/openings.epd
  tools/openings_to_epd.py --input tools/openings.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import match  # noqa: E402


def board_to_fen(board: match.Board) -> str:
    """Return the six-field FEN for a match.py Board."""
    rows: list[str] = []
    for rank in range(7, -1, -1):
        empty = 0
        row: list[str] = []
        for file_index in range(8):
            piece = board.board[rank * 8 + file_index]
            if piece:
                if empty:
                    row.append(str(empty))
                    empty = 0
                row.append(piece)
            else:
                empty += 1
        if empty:
            row.append(str(empty))
        rows.append("".join(row))
    placement = "/".join(rows)
    castling = board.castling or "-"
    ep = "-" if board.ep is None else match.square_name(board.ep)
    return f"{placement} {board.side} {castling} {ep} {board.halfmove} {board.fullmove}"


def convert_openings(path: str) -> list[str]:
    """Return one final-position FEN per opening in path, validating each one."""
    entries = match.load_openings(path, None)
    if not entries:
        raise match.OpeningError(f"opening file {path}: no openings")
    fens: list[str] = []
    for entry in entries:
        opening = match.prepare_opening(entry)
        fens.append(board_to_fen(opening["board"]))
    return fens


def format_epd(fens: list[str]) -> str:
    if not fens:
        raise ValueError("no positions to write")
    return "\n".join(fens) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openings_to_epd.py",
        description=(
            "Convert a tools/match.py opening file into an EPD file with one "
            "final-position FEN per opening, in input order."
        ),
        epilog=(
            "Examples:\n"
            "  tools/openings_to_epd.py --input tools/openings_random.txt "
            "--output /tmp/openings.epd\n"
            "  tools/openings_to_epd.py --input tools/openings.txt\n\n"
            "Input lines may be named UCI move sequences (`name: e2e4 ...`), "
            "plain move sequences, or FEN lines. Blank lines and lines "
            "starting with # are ignored. Illegal moves and malformed FENs "
            "are reported as errors."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        required=True,
        metavar="FILE",
        help="opening file in tools/match.py format",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="write EPD to FILE instead of standard output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        fens = convert_openings(args.input)
    except match.OpeningError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = format_epd(fens)
    if args.output:
        output_path = Path(args.output)
        try:
            if output_path.parent and not output_path.parent.exists():
                output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.output}: {exc}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
