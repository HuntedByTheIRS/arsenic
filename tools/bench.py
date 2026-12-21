#!/usr/bin/env python3
"""Build an engine release binary and benchmark it against Stockfish."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""


def usage() -> None:
    print(
        "usage: tools/bench.py [--engine=arsenic|ratsbane] [--games N] [--movetime MS]"
    )
    print(
        "                      [--depth N] [--tc SEC+INC] [--pgn FILE] [extra match.py options]"
    )
    print()
    print(
        "Builds the chosen engine release binary if it is missing and runs it against"
    )
    print("Stockfish at a fixed search depth, then prints the score and Elo estimate.")
    print("Defaults: arsenic, 10 games, 150 ms per move, Stockfish depth 2.")
    print(
        "Use --tc SEC+INC (for example --tc 10+0.1) for clock time controls instead"
    )
    print("of the default movetime and depth.")
    print()
    print(
        "Extra arguments are passed to tools/match.py (for example --seed 7,"
    )
    print("--parallel 4, or --openings tools/openings.txt).")


def require_value(flag: str, args: list[str], index: int) -> str:
    if index >= len(args) or not args[index]:
        print(f"error: {flag} requires a value", file=sys.stderr)
        usage()
        raise SystemExit(2)
    return args[index]


def is_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def main() -> int:
    engine = "arsenic"
    games = "10"
    movetime = "150"
    sf_depth = "2"
    tc = ""
    extra: list[str] = []

    args = sys.argv[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg.startswith("--engine="):
            engine = arg[len("--engine=") :]
        elif arg == "--engine":
            engine = require_value(arg, args, index)
            index += 1
        elif arg.startswith("--games="):
            games = arg[len("--games=") :]
        elif arg == "--games":
            games = require_value(arg, args, index)
            index += 1
        elif arg.startswith("--movetime="):
            movetime = arg[len("--movetime=") :]
        elif arg == "--movetime":
            movetime = require_value(arg, args, index)
            index += 1
        elif arg.startswith("--depth="):
            sf_depth = arg[len("--depth=") :]
        elif arg == "--depth":
            sf_depth = require_value(arg, args, index)
            index += 1
        elif arg.startswith("--tc="):
            tc = arg[len("--tc=") :]
        elif arg == "--tc":
            tc = require_value(arg, args, index)
            index += 1
        elif arg in ("-h", "--help"):
            usage()
            return 0
        elif arg == "--pgn" and index < len(args):
            extra.extend([arg, args[index]])
            index += 1
        else:
            extra.append(arg)

    if engine not in ("arsenic", "ratsbane"):
        print(
            f"error: invalid engine: {engine} (expected arsenic or ratsbane)",
            file=sys.stderr,
        )
        usage()
        return 2

    binary = ROOT / "build" / engine / f"{engine}{EXE}"
    if not is_executable(binary):
        print(f"building {engine} release binary")
        result = subprocess.call(
            [sys.executable, str(ROOT / "build.py"), "--release", engine]
        )
        if result != 0:
            return result

    match = [sys.executable, str(ROOT / "tools" / "match.py")]
    if tc:
        command = [
            *match,
            "--a",
            str(binary),
            "--b",
            "stockfish",
            "--games",
            games,
            "--a-tc",
            tc,
            "--b-tc",
            tc,
            *extra,
        ]
    else:
        command = [
            *match,
            "--a",
            str(binary),
            "--b",
            "stockfish",
            "--games",
            games,
            "--a-movetime",
            movetime,
            "--b-depth",
            sf_depth,
            *extra,
        ]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
