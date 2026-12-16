#!/usr/bin/env python3
"""Run paired engine matches through fastchess.

Builds a fastchess command for a candidate and baseline engine at equal depth
or clock control, uses an EPD opening book (converting a tools/match.py
opening file when needed), and parses fastchess's summary into games, wins,
losses, draws, score, and Elo with its reported margin.

Engine arguments accept an executable path, `arsenic` or `ratsbane` (the
release binary under build/), or `stockfish`, using the same resolver as
tools/match.py. Options pass through as fastchess `option.NAME=VALUE` tokens,
and Hash defaults to 16 MB unless an option or --hash sets it.

Only the Python standard library is required. fastchess must be installed;
set FASTCHESS or pass --fastchess when it is not in PATH or /usr/sbin.

Examples:
  tools/fastchess_ab.py --candidate build/arsenic/arsenic \\
      --baseline build/arsenic/arsenic --rounds 10 --depth 5 --concurrency 4
  tools/fastchess_ab.py --candidate arsenic --baseline stockfish \\
      --tc 5+0.05 --rounds 5 --openings tools/openings_random.txt --seed 7
  tools/fastchess_ab.py --candidate arsenic --baseline /tmp/baseline \\
      --rounds 20 --candidate-option Hash=64 --baseline-option Hash=64
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import match  # noqa: E402
import openings_to_epd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HASH = 16
DEFAULT_DEPTH = 5
DEFAULT_ROUNDS = 10
DEFAULT_SEED = 11
DEFAULT_OPENINGS = ROOT / "tools" / "openings_random.txt"


class RunnerError(Exception):
    pass


@dataclass(frozen=True)
class EngineConfig:
    path: str
    name: str
    options: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FastchessResult:
    games: int
    wins: int
    losses: int
    draws: int
    points: float
    score: float
    score_pct: float
    elo: float | None
    elo_margin: float | None
    nelo: float | None
    nelo_margin: float | None


def default_concurrency() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def resolve_fastchess(explicit: str | None = None) -> str:
    override = explicit if explicit is not None else os.environ.get("FASTCHESS")
    if override is not None:
        if not override.strip():
            raise RunnerError(
                "fastchess path is empty; set FASTCHESS or pass --fastchess"
            )
        path = os.path.abspath(os.path.expanduser(override))
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        raise RunnerError(
            f"fastchess not found or not executable at {override}; "
            "install fastchess alpha (for example `sudo pacman -S fastchess` "
            "on Arch) or point FASTCHESS / --fastchess at the binary"
        )
    candidates = [shutil.which("fastchess"), "/usr/sbin/fastchess",
                  "/usr/bin/fastchess", "/usr/local/bin/fastchess"]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RunnerError(
        "fastchess not found; install fastchess alpha (for example "
        "`sudo pacman -S fastchess` on Arch), add it to PATH, set "
        "FASTCHESS=/path/to/fastchess, or pass --fastchess"
    )


def parse_option(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise RunnerError(f"option must be NAME=VALUE, got {text!r}")
    name, value = text.split("=", 1)
    name = name.strip()
    if not name:
        raise RunnerError(f"option name is empty in {text!r}")
    if "\n" in name or "\r" in name:
        raise RunnerError(f"option name has a newline in {text!r}")
    return name, value.strip()


def normalize_options(
    options: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    default_hash: int | None = DEFAULT_HASH,
) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, value in options:
        clean_name = name.strip()
        if not clean_name:
            raise RunnerError("option name is empty")
        if "=" in clean_name:
            raise RunnerError(f"option name cannot contain '=': {name!r}")
        key = clean_name.lower()
        if key in seen:
            raise RunnerError(f"duplicate option {clean_name!r}")
        seen.add(key)
        result.append((clean_name, str(value).strip()))
    if default_hash is not None:
        if default_hash < 1:
            raise RunnerError("hash must be at least 1 MB")
        if "hash" not in seen:
            result.insert(0, ("Hash", str(default_hash)))
    return result


def format_control(depth: int | None, tc: str | None) -> str:
    if depth is not None and tc is not None:
        raise RunnerError("cannot combine --depth and --tc")
    if depth is not None:
        if depth < 1:
            raise RunnerError("depth must be at least 1")
        return f"depth={depth}"
    if tc is not None:
        try:
            match.parse_tc(tc)
        except SystemExit as exc:
            raise RunnerError(str(exc).replace("error: ", "", 1)) from exc
        return f"tc={tc.strip().lower()}"
    raise RunnerError("a depth or time control is required")


def validate_rounds(rounds: int) -> None:
    if rounds < 1:
        raise RunnerError("rounds must be at least 1")


def validate_concurrency(concurrency: int) -> None:
    if concurrency < 1:
        raise RunnerError("concurrency must be at least 1")


def validate_seed(seed: int) -> None:
    if seed < 0:
        raise RunnerError("seed must be non-negative")


def unique_engine_names(candidate: str, baseline: str) -> tuple[str, str]:
    if candidate != baseline:
        return candidate, baseline
    return f"{candidate}-candidate", f"{baseline}-baseline"


def prepare_openings(path: str) -> tuple[str, str | None]:
    """Return (epd_path, temporary_path_to_remove) for fastchess."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise RunnerError(f"opening file not found: {path}")
    resolved = str(source.resolve())
    if source.suffix.lower() == ".epd":
        try:
            lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            raise RunnerError(f"cannot read opening file {path}: {exc}") from exc
        has_position = any(
            line.strip() and not line.strip().startswith("#") for line in lines
        )
        if not has_position:
            raise RunnerError(f"opening file {path} has no positions")
        return resolved, None
    try:
        fens = openings_to_epd.convert_openings(resolved)
    except match.OpeningError as exc:
        raise RunnerError(str(exc)) from exc
    try:
        text = openings_to_epd.format_epd(fens)
    except ValueError as exc:
        raise RunnerError(str(exc)) from exc
    try:
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="tools_openings_", suffix=".epd",
            delete=False,
        )
    except OSError as exc:
        raise RunnerError(f"cannot create temporary EPD file: {exc}") from exc
    temp_path = handle.name
    try:
        with handle:
            handle.write(text)
    except OSError as exc:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise RunnerError(f"cannot write temporary EPD file: {exc}") from exc
    return temp_path, temp_path


def cleanup_openings(cleanup_path: str | None) -> None:
    if cleanup_path is None:
        return
    try:
        os.unlink(cleanup_path)
    except OSError:
        pass


def build_command(
    fastchess: str,
    candidate: EngineConfig,
    baseline: EngineConfig,
    control: str,
    rounds: int,
    concurrency: int,
    seed: int,
    epd_path: str,
    pgn: str | None = None,
) -> list[str]:
    validate_rounds(rounds)
    validate_concurrency(concurrency)
    validate_seed(seed)
    if not control.strip():
        raise RunnerError("search control is empty")
    if not candidate.name.strip() or not baseline.name.strip():
        raise RunnerError("engine names must not be empty")
    command = [fastchess]
    for engine in (candidate, baseline):
        engine_path = os.path.abspath(os.path.expanduser(engine.path))
        command.extend([
            "-engine",
            f"cmd={engine_path}",
            f"name={engine.name}",
        ])
        for name, value in engine.options:
            command.append(f"option.{name}={value}")
    command.extend(["-each", control])
    command.extend([
        "-openings",
        f"file={os.path.abspath(epd_path)}",
        "format=epd",
        "order=random",
    ])
    command.extend(["-srand", str(seed)])
    command.extend(["-rounds", str(rounds), "-repeat"])
    command.extend(["-concurrency", str(concurrency)])
    if pgn:
        command.extend(["-pgnout", f"file={os.path.abspath(pgn)}", "append=false"])
    return command


_FLOAT_TOKEN = r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+)|(?:nan)|(?:inf(?:inity)?))"
_ELO_RE = re.compile(
    r"^\s*Elo:\s*(" + _FLOAT_TOKEN + r")\s*\+/-\s*(" + _FLOAT_TOKEN + r")"
    r",\s*nElo:\s*(" + _FLOAT_TOKEN + r")\s*\+/-\s*(" + _FLOAT_TOKEN + r")",
    re.MULTILINE | re.IGNORECASE,
)
_GAMES_RE = re.compile(
    r"^\s*Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)"
    r",\s*Points:\s*([0-9]+(?:\.[0-9]+)?)\s*\(([0-9]+(?:\.[0-9]+)?)\s*%\)",
    re.MULTILINE,
)


def _finite_or_none(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def parse_fastchess_output(text: str) -> FastchessResult:
    games_matches = list(_GAMES_RE.finditer(text))
    if not games_matches:
        tail = "\n".join(text.strip().splitlines()[-5:])
        raise RunnerError(
            "could not parse a fastchess summary from output"
            + (f"; last lines:\n{tail}" if tail else "")
        )
    match_games = games_matches[-1]
    games = int(match_games.group(1))
    wins = int(match_games.group(2))
    losses = int(match_games.group(3))
    draws = int(match_games.group(4))
    points = float(match_games.group(5))
    if games < 1:
        raise RunnerError("fastchess summary reported zero games")
    if wins + losses + draws != games:
        raise RunnerError(
            f"fastchess summary W/D/L ({wins}/{draws}/{losses}) does not match "
            f"games ({games})"
        )
    if points < -1e-9 or points > games + 1e-9:
        raise RunnerError(f"fastchess summary points out of range: {points}")
    score = points / games
    score_pct = float(match_games.group(6))
    elo = elo_margin = nelo = nelo_margin = None
    elo_matches = list(_ELO_RE.finditer(text))
    if elo_matches:
        match_elo = elo_matches[-1]
        elo = _finite_or_none(match_elo.group(1))
        elo_margin = _finite_or_none(match_elo.group(2))
        nelo = _finite_or_none(match_elo.group(3))
        nelo_margin = _finite_or_none(match_elo.group(4))
    return FastchessResult(
        games=games,
        wins=wins,
        losses=losses,
        draws=draws,
        points=points,
        score=score,
        score_pct=score_pct,
        elo=elo,
        elo_margin=elo_margin,
        nelo=nelo,
        nelo_margin=nelo_margin,
    )


def format_summary(
    result: FastchessResult,
    candidate_label: str,
    baseline_label: str,
) -> str:
    lines = [
        f"Fastchess: {candidate_label} vs {baseline_label}",
        f"Games: {result.games} ({candidate_label} wins: {result.wins}, "
        f"draws: {result.draws}, {baseline_label} wins: {result.losses})",
        f"Score ({candidate_label}): {result.points:g}/{result.games} "
        f"({result.score_pct:.2f}%)",
    ]
    if result.elo is not None:
        margin = (
            f" +/- {result.elo_margin:.2f}"
            if result.elo_margin is not None
            else ""
        )
        lines.append(
            f"Elo difference ({candidate_label} - {baseline_label}): "
            f"{result.elo:+.2f}{margin}"
        )
    else:
        lines.append(
            f"Elo difference ({candidate_label} - {baseline_label}): n/a "
            "(unbounded or undefined score)"
        )
    return "\n".join(lines)


def run_fastchess(command: list[str]) -> subprocess.CompletedProcess[str]:
    # fastchess writes config.json into its working directory, so run it in a
    # temporary directory to keep the repository clean.
    try:
        with tempfile.TemporaryDirectory(prefix="fastchess_run_") as tempdir:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                cwd=tempdir,
            )
    except OSError as exc:
        raise RunnerError(f"failed to run fastchess {command[0]}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fastchess_ab.py",
        description=(
            "Run a paired match between a candidate and baseline engine with "
            "fastchess, using depth or clock control and an EPD opening book."
        ),
        epilog=(
            "Engine arguments: an executable path, `arsenic` or `ratsbane` "
            "(the release binary under build/), or `stockfish`.\n\n"
            "Options pass through as fastchess option tokens. Hash defaults to "
            "16 MB for each engine unless --hash or an engine option sets it.\n\n"
            "Examples:\n"
            "  tools/fastchess_ab.py --candidate build/arsenic/arsenic "
            "--baseline build/arsenic/arsenic --rounds 10 --depth 5 "
            "--concurrency 4\n"
            "  tools/fastchess_ab.py --candidate arsenic --baseline stockfish "
            "--tc 5+0.05 --rounds 5 --openings tools/openings_random.txt\n"
            "  tools/fastchess_ab.py --candidate arsenic --baseline /tmp/base "
            "--rounds 20 --candidate-option Hash=64 --baseline-option Hash=64"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--depth",
        type=int,
        default=None,
        metavar="N",
        help=f"search depth for both engines in plies (default: {DEFAULT_DEPTH})",
    )
    control.add_argument(
        "--tc",
        default=None,
        metavar="SEC+INC",
        help="clock time control for both engines, for example 5+0.05",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        metavar="N",
        help=(
            "rounds to play; each round plays the opening twice with colors "
            f"swapped (default: {DEFAULT_ROUNDS})"
        ),
    )
    parser.add_argument(
        "--concurrency",
        "--parallel",
        dest="concurrency",
        type=int,
        default=default_concurrency(),
        metavar="N",
        help=f"games to run concurrently (default: {default_concurrency()})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"opening order seed passed to fastchess -srand (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--openings",
        default=str(DEFAULT_OPENINGS),
        metavar="FILE",
        help=(
            "EPD file or tools/match.py opening file; match files are "
            f"converted automatically (default: {DEFAULT_OPENINGS})"
        ),
    )
    parser.add_argument(
        "--hash",
        type=int,
        default=DEFAULT_HASH,
        metavar="MB",
        help=f"default Hash option in MB for both engines (default: {DEFAULT_HASH})",
    )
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
    parser.add_argument("--pgn", metavar="FILE", help="write games in PGN format to FILE")
    parser.add_argument(
        "--fastchess",
        default=None,
        metavar="PATH",
        help="path to the fastchess binary (default: FASTCHESS or PATH)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress fastchess output and print only the parsed summary",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cleanup_path: str | None = None
    try:
        fastchess = resolve_fastchess(args.fastchess)
        candidate_spec = match.resolve_engine(args.candidate)
        baseline_spec = match.resolve_engine(args.baseline)
        if args.depth is None and args.tc is None:
            control = format_control(DEFAULT_DEPTH, None)
        else:
            control = format_control(args.depth, args.tc)
        candidate_options = normalize_options(
            [parse_option(option) for option in args.candidate_option],
            default_hash=args.hash,
        )
        baseline_options = normalize_options(
            [parse_option(option) for option in args.baseline_option],
            default_hash=args.hash,
        )
        candidate_name, baseline_name = unique_engine_names(
            candidate_spec.label, baseline_spec.label
        )
        candidate = EngineConfig(
            path=candidate_spec.path,
            name=candidate_name,
            options=tuple(candidate_options),
        )
        baseline = EngineConfig(
            path=baseline_spec.path,
            name=baseline_name,
            options=tuple(baseline_options),
        )
        epd_path, cleanup_path = prepare_openings(args.openings)
        if args.pgn:
            pgn_path_obj = Path(args.pgn).expanduser().resolve()
            if pgn_path_obj.parent and not pgn_path_obj.parent.exists():
                pgn_path_obj.parent.mkdir(parents=True, exist_ok=True)
            pgn_path = str(pgn_path_obj)
        else:
            pgn_path = None
        command = build_command(
            fastchess=fastchess,
            candidate=candidate,
            baseline=baseline,
            control=control,
            rounds=args.rounds,
            concurrency=args.concurrency,
            seed=args.seed,
            epd_path=epd_path,
            pgn=pgn_path,
        )
        proc = run_fastchess(command)
    except RunnerError as exc:
        cleanup_openings(cleanup_path)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except BaseException:
        cleanup_openings(cleanup_path)
        raise
    finally:
        cleanup_openings(cleanup_path)

    if proc.stdout and not args.quiet:
        sys.stdout.write(proc.stdout)
        if not proc.stdout.endswith("\n"):
            sys.stdout.write("\n")
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        if not proc.stderr.endswith("\n"):
            sys.stderr.write("\n")
    if proc.returncode != 0:
        print(
            f"error: fastchess exited with status {proc.returncode}",
            file=sys.stderr,
        )
        return proc.returncode if proc.returncode > 0 else 1
    try:
        result = parse_fastchess_output(proc.stdout + "\n" + proc.stderr)
    except RunnerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print()
    print(format_summary(result, candidate_spec.label, baseline_spec.label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
