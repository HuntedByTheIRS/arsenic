#!/usr/bin/env python3
"""Trioxide Test distributed self-play worker.

Claims deterministic game seeds from Trioxide Test, runs Arsenic's native
datagen locally, then uploads the positions so the server can deduplicate and
publish the combined dataset. Designed to run unattended in the background:
it retries network and datagen failures, resumes unfinished batches, lowers
its CPU priority, and logs progress. Only the Python standard library is
required.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VERSION = "1.8"
USER_AGENT = f"TrioxideTestSelfplayWorker/{VERSION}"
DEFAULT_WORK_DIR = "~/.ttest-selfplay"
MAX_LOG_BYTES = 5 * 1024 * 1024
DATAGEN_STALL_SECONDS = 600.0
_LOG_FILE: Path | None = None
_LOG_HANDLE: Any = None
_LOG_LOCK = threading.Lock()


class WorkerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _rotate_log(path: Path) -> None:
    if not path.is_file():
        return
    backup = path.with_name(path.name + ".1")
    backup.unlink(missing_ok=True)
    try:
        path.replace(backup)
    except OSError:
        pass


def configure_log_file(path: Path) -> None:
    global _LOG_FILE, _LOG_HANDLE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size >= MAX_LOG_BYTES:
        _rotate_log(path)
    _LOG_FILE = path
    _LOG_HANDLE = path.open("a", encoding="utf-8", buffering=1)


def log(message: str) -> None:
    global _LOG_HANDLE
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[selfplay {stamp}] {message}\n"
    with _LOG_LOCK:
        if _LOG_HANDLE is not None and _LOG_FILE is not None:
            try:
                _LOG_HANDLE.write(line)
                _LOG_HANDLE.flush()
                if _LOG_HANDLE.tell() >= MAX_LOG_BYTES:
                    _LOG_HANDLE.close()
                    _rotate_log(_LOG_FILE)
                    _LOG_HANDLE = _LOG_FILE.open("a", encoding="utf-8", buffering=1)
                return
            except OSError:
                pass
        print(line, end="", flush=True)


def detect_cpu_model() -> str:
    try:
        model = platform.processor() or platform.machine() or ""
    except Exception:  # noqa: BLE001
        model = ""
    return " ".join(model.split())[:128]


def request_json(
    server: str,
    path: str,
    key: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    url = server.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, method="POST" if data is not None else "GET"
    )
    request.add_header("User-Agent", USER_AGENT)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            if not body:
                return {}
            parsed = json.loads(body.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {"value": parsed}
    except urllib.error.HTTPError as error:
        detail = error.read(4000).decode("utf-8", "replace") if error.fp else ""
        message = detail or str(error.reason) or "request failed"
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and parsed.get("error"):
                message = str(parsed["error"])
        except ValueError:
            pass
        raise WorkerError(error.code, message) from error


def download_file(server: str, path: str, target: Path, timeout: float = 60.0) -> None:
    url = server.rstrip("/") + path
    request = urllib.request.Request(url, method="GET")
    request.add_header("User-Agent", USER_AGENT)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        raise WorkerError(error.code, f"download failed: {error.reason}") from error
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    temporary.write_bytes(data)
    temporary.replace(target)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def pid_is_worker(pid: int) -> bool:
    if not pid_alive(pid):
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    if cmdline.is_file():
        try:
            text = cmdline.read_bytes().decode("utf-8", "replace")
        except OSError:
            return True
        return "selfplay" in text
    return True


class WorkerLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle: Any = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        self.handle = handle
        return True

    def release(self) -> None:
        if self.handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self.handle.close()
        self.handle = None


def work_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    work_dir = Path(args.work_dir).expanduser()
    log_file = Path(args.log_file).expanduser() if args.log_file else work_dir / "selfplay.log"
    pid_file = Path(args.pid_file).expanduser() if args.pid_file else work_dir / "selfplay.pid"
    pending = work_dir / "pending.json"
    return work_dir, log_file, pid_file, pending


def priority_prefix(nice: int) -> list[str]:
    if nice > 0 and os.name != "nt" and shutil.which("nice"):
        return ["nice", "-n", str(nice)]
    return []


def priority_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        try:
            return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        except AttributeError:
            return {}
    return {}


def datagen_binary_build_info(binary: Path) -> dict[str, str] | None:
    """Ask the binary how it was built; older binaries return None."""
    try:
        result = subprocess.run(
            [str(binary), "--build-info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    info: dict[str, str] = {}
    for token in result.stdout.split():
        key, separator, value = token.partition("=")
        if separator:
            info[key] = value
    if "build_mode" not in info:
        return None
    return info


def datagen_build_optimized(binary: Path) -> bool | None:
    """Check whether binary itself was built as an optimized release build."""
    info = datagen_binary_build_info(binary)
    if info is not None:
        mode = info.get("build_mode", "")
        if mode == "debug":
            return False
        if mode == "release":
            return info.get("sanitizers", "0") in ("0", "false", "")
        return None
    build_ninja = binary.parent.parent / "build.ninja"
    try:
        text = build_ninja.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("cxxflags ="):
            return " -O0" not in line and "-fsanitize" not in line
    return None


def worker_datagen_copy(binary: Path, work_dir: Path) -> Path:
    """Keep a private copy so test builds cannot replace the running binary."""
    source = binary.resolve()
    target = (work_dir / source.name).resolve()
    if source == target:
        return source
    temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(source, temporary)
        if os.name != "nt":
            temporary.chmod(temporary.stat().st_mode | 0o111)
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return target


def find_datagen(explicit: str, repo: str, nice: int) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("ARSENIC_DATAGEN", "")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    explicit_candidates = len(candidates)
    roots = [Path(repo).expanduser()] if repo else []
    roots.append(Path.cwd())
    names = ("datagen.exe", "datagen") if os.name == "nt" else ("datagen",)
    for root in roots:
        for name in names:
            candidates.append(root / "build" / "datagen" / name)
    for index, candidate in enumerate(candidates):
        if not (
            candidate.is_file()
            and (os.name == "nt" or os.access(candidate, os.X_OK))
        ):
            continue
        if datagen_build_optimized(candidate) is False:
            if index < explicit_candidates:
                log(
                    f"warning: datagen {candidate} was built without "
                    "optimization; rebuild it with --release --native"
                )
                return candidate.resolve()
            log(
                f"datagen {candidate} was built without optimization; "
                "rebuilding with --release --native"
            )
            continue
        return candidate.resolve()
    for root in roots:
        build_script = root / "build.py"
        if not build_script.is_file():
            continue
        log(f"datagen missing or unoptimized; building it with {build_script}")
        build_command = [sys.executable, str(build_script)]
        jobs = max(1, (os.cpu_count() or 2) // 2)
        command = priority_prefix(nice) + build_command + [
            "--release", "--native", "datagen", f"-j{jobs}",
        ]
        try:
            result = subprocess.run(
                command, cwd=str(build_script.parent), check=False,
                stdout=sys.stderr, stderr=sys.stderr, **priority_kwargs()
            )
        except OSError as error:
            raise SystemExit(f"error: cannot run datagen build command: {error}") from error
        if result.returncode != 0:
            raise SystemExit(
                f"error: datagen build failed with exit code {result.returncode}. "
                "Check that Python 3, Ninja, a C++23 compiler, and network access are available, "
                "or pass --datagen PATH."
            )
        for name in names:
            candidate = build_script.parent / "build" / "datagen" / name
            if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
                return candidate.resolve()
    raise SystemExit(
        "error: datagen not found. Run this from an Arsenic checkout (so "
        "`python3 build.py --release --native datagen` can build it) or pass "
        "--datagen PATH / --repo PATH."
    )


def is_polyglot_book(path: Path) -> bool:
    """Return True for a Polyglot book: .bin suffix or binary content."""
    if path.suffix.lower() == ".bin":
        return True
    try:
        with path.open("rb") as handle:
            chunk = handle.read(512)
    except OSError:
        return False
    return b"\x00" in chunk


def validate_openings(path: Path) -> str:
    """Check a local openings path and return 'book' or 'text'."""
    if not is_polyglot_book(path):
        return "text"
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    if size < 16 or size % 16 != 0:
        raise SystemExit(
            f"error: invalid Polyglot opening book {path}: size must be a "
            "non-zero multiple of 16 bytes"
        )
    return "book"


def find_openings(
    explicit: str, repo: str, server: str, work_dir: Path
) -> Path:
    del repo
    override = explicit or os.environ.get("ARSENIC_OPENINGS", "")
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_file():
            raise SystemExit(f"error: openings file not found: {candidate}")
        resolved = candidate.resolve()
        kind = validate_openings(resolved)
        log(f"using {kind} openings {resolved}")
        return resolved
    cached = work_dir / "openings_random.txt"
    try:
        log("downloading canonical openings_random.txt from server")
        download_file(server, "/worker/openings_random.txt", cached)
    except Exception as error:  # noqa: BLE001
        if not cached.is_file():
            raise SystemExit(
                f"error: cannot download openings_random.txt from {server}: {error}"
            ) from error
        log(f"using cached openings_random.txt after download error: {error}")
    return cached.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--server", default="https://ttest.spectoria.dev")
    parser.add_argument(
        "--key",
        default=os.environ.get("TTEST_WORKER_KEY", ""),
        help="account worker key (default: TTEST_WORKER_KEY)",
    )
    parser.add_argument("--repo", default=".", help="Arsenic checkout root")
    parser.add_argument(
        "--datagen",
        default="",
        help="path to build/datagen/datagen (default: discover or build under --repo)",
    )
    parser.add_argument(
        "--openings", default="", help="openings file path or Polyglot .bin book"
    )
    parser.add_argument(
        "--book-plies",
        type=int,
        default=0,
        help="plies sampled from a Polyglot book (0 uses datagen default 8)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="datagen worker threads (default: half the CPU cores)",
    )
    parser.add_argument(
        "--nice",
        type=int,
        default=10,
        help="POSIX nice level for datagen and builds; 0 disables (default 10)",
    )
    parser.add_argument(
        "--games-per-batch",
        type=int,
        default=0,
        help="games to request per batch (0 uses the server default)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=0,
        help="stop after this many successful batches (0 runs until stopped)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=0.0,
        help="stop after this many minutes (0 runs until stopped)",
    )
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--worker-name", default=socket.gethostname() or "selfplay-worker"
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=15.0,
        help="base seconds for network/datagen retry backoff (default 15)",
    )
    parser.add_argument(
        "--keep-temp", action="store_true", help="keep generated text files"
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--background",
        action="store_true",
        help="detach and keep running in the background, logging to --log-file",
    )
    parser.add_argument(
        "--log-file",
        default="",
        help="background log file (default WORKDIR/selfplay.log)",
    )
    parser.add_argument(
        "--pid-file",
        default="",
        help="background pid file (default WORKDIR/selfplay.pid)",
    )
    parser.add_argument("--status", action="store_true", help="show background status")
    parser.add_argument("--stop", action="store_true", help="stop a background worker")
    return parser.parse_args(argv)


def load_pending(work_dir: Path) -> dict[str, Any] | None:
    pending = read_json(work_dir / "pending.json")
    if not pending:
        return None
    try:
        batch = pending.get("batch")
        if not isinstance(batch, dict):
            raise ValueError("missing batch")
        int(batch["batch_id"])
        int(batch["seed"])
        int(batch["games"])
    except (KeyError, TypeError, ValueError):
        (work_dir / "pending.json").unlink(missing_ok=True)
        return None
    return pending


def run_datagen(
    command: list[str], nice: int, temporary: Path, batch_id: int = 0
) -> int:
    del nice
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **priority_kwargs(),
    )
    started = time.monotonic()
    progress: dict[str, Any] = {"last": started, "line": ""}

    def pump_output() -> None:
        if process.stdout is None:
            return
        try:
            for raw_line in process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                progress["last"] = time.monotonic()
                progress["line"] = line
                log(line)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=pump_output, daemon=True)
    reader.start()
    last_report = started

    def stop_process() -> None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=2)

    try:
        while True:
            try:
                returncode = process.wait(timeout=5.0)
                reader.join(timeout=2)
                return returncode
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if now - last_report >= 30.0:
                    if progress["line"]:
                        log(
                            f"batch #{batch_id}: still generating after "
                            f"{now - started:.0f}s (last datagen output "
                            f"{now - progress['last']:.0f}s ago: "
                            f"{progress['line']})"
                        )
                    else:
                        log(
                            f"batch #{batch_id}: still generating after "
                            f"{now - started:.0f}s (waiting for datagen output)"
                        )
                    last_report = now
                if now - progress["last"] >= DATAGEN_STALL_SECONDS:
                    stalled = now - progress["last"]
                    log(
                        f"batch #{batch_id}: datagen produced no output for "
                        f"{stalled:.0f}s; restarting generation"
                    )
                    stop_process()
                    temporary.unlink(missing_ok=True)
                    raise WorkerError(
                        500, f"datagen stalled for {stalled:.0f}s without output"
                    )
    except KeyboardInterrupt:
        stop_process()
        temporary.unlink(missing_ok=True)
        raise


def datagen_recipe_args(recipe: dict[str, Any]) -> list[str]:
    args = [
        "--depth", str(int(recipe.get("depth", 4))),
        "--label-depth", str(int(recipe.get("label_depth", 6))),
        "--label-interval", str(int(recipe.get("label_interval", 1))),
        "--positions-per-game", str(int(recipe.get("positions_per_game", 32))),
        "--skip-plies", str(int(recipe.get("skip_plies", 8))),
        "--random-plies", str(int(recipe.get("random_plies", 8))),
        "--random-move-permille", str(int(recipe.get("random_move_permille", 0))),
        "--eval", str(recipe.get("eval", "handcrafted")),
    ]
    label_nodes = int(recipe.get("label_nodes", 0) or 0)
    if label_nodes > 0:
        args.extend(["--label-nodes", str(label_nodes)])
    endgame_depth = int(recipe.get("label_endgame_depth", 0) or 0)
    endgame_pieces = int(recipe.get("label_endgame_pieces", 0) or 0)
    if endgame_depth > 0 and endgame_pieces > 0:
        args.extend([
            "--label-endgame-depth", str(endgame_depth),
            "--label-endgame-pieces", str(endgame_pieces),
        ])
    return args


def generate_batch(
    args: argparse.Namespace,
    datagen: Path,
    openings: Path,
    work_dir: Path,
    pending: dict[str, Any],
    workers: int,
) -> tuple[Path, bytes, int, int]:
    batch = pending["batch"]
    batch_id = int(batch["batch_id"])
    seed = int(batch["seed"])
    games = int(batch["games"])
    recipe = pending.get("recipe") or {}
    filename = f"batch-{batch_id}-seed-{seed}.txt"
    out_path = work_dir / filename
    if out_path.is_file() and out_path.stat().st_size > 0:
        raw = out_path.read_bytes()
        positions = sum(1 for line in raw.splitlines() if line.strip())
        log(f"batch #{batch_id}: reusing generated {positions} positions")
        return out_path, raw, positions, int(pending.get("duration_ms") or 0)
    temporary = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    temporary.unlink(missing_ok=True)
    command = priority_prefix(args.nice) + [
        str(datagen),
        "--out", str(temporary),
        "--games", str(games),
        *datagen_recipe_args(recipe),
        "--workers", str(workers),
        "--seed", str(seed),
        "--openings", str(openings),
    ]
    if args.book_plies > 0:
        command.extend(["--book-plies", str(args.book_plies)])
    log(
        f"batch #{batch_id}: generating {games} games, seed {seed}, "
        f"{workers} workers, nice {args.nice}"
    )
    started = time.monotonic()
    returncode = run_datagen(command, args.nice, temporary, batch_id)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if returncode != 0:
        temporary.unlink(missing_ok=True)
        raise WorkerError(500, f"datagen exited with {returncode}")
    if not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise WorkerError(500, "datagen produced no positions")
    temporary.replace(out_path)
    raw = out_path.read_bytes()
    positions = sum(1 for line in raw.splitlines() if line.strip())
    pending["duration_ms"] = elapsed_ms
    pending["output"] = filename
    pending["status"] = "ready"
    atomic_write_json(work_dir / "pending.json", pending)
    return out_path, raw, positions, elapsed_ms


def submit_batch(
    args: argparse.Namespace,
    pending: dict[str, Any],
    out_path: Path,
    raw: bytes,
    positions: int,
    elapsed_ms: int,
    workers: int,
    cpu_model: str,
) -> dict[str, Any] | None:
    batch = pending["batch"]
    batch_id = int(batch["batch_id"])
    seed = int(batch["seed"])
    games = int(batch["games"])
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    payload = {
        "batch_id": batch_id,
        "seed": seed,
        "games": games,
        "positions": positions,
        "data_gzip_b64": base64.b64encode(compressed).decode("ascii"),
        "duration_ms": elapsed_ms,
        "worker_name": args.worker_name,
        "worker_threads": workers,
        "cpu_model": cpu_model,
        "worker_version": VERSION,
    }
    log(
        f"batch #{batch_id}: uploading {positions} positions "
        f"({len(compressed)} compressed bytes, {elapsed_ms / 1000:.1f}s)"
    )
    attempt = 0
    while True:
        attempt += 1
        delay = min(args.retry_delay * (2 ** min(attempt - 1, 5)), 300.0)
        try:
            result = request_json(
                args.server,
                "/api/selfplay/submit",
                args.key,
                payload,
                timeout=max(args.timeout, 180.0),
            )
            if not args.keep_temp:
                out_path.unlink(missing_ok=True)
            return result
        except WorkerError as error:
            if error.status in (401, 403):
                raise
            if error.status in (400, 404, 409, 413):
                hint = (
                    " (lower --games-per-batch)" if error.status == 413 else ""
                )
                log(
                    f"batch #{batch_id}: server rejected submission "
                    f"({error.status}): {error.message}; discarding{hint}"
                )
                if not args.keep_temp:
                    out_path.unlink(missing_ok=True)
                return None
            log(
                f"batch #{batch_id}: submit error {error.status} {error.message}; "
                f"retry in {delay:g}s"
            )
        except OSError as error:
            log(f"batch #{batch_id}: submit network error {error}; retry in {delay:g}s")
        time.sleep(delay)


def clear_pending(work_dir: Path, output: Path | None = None) -> None:
    (work_dir / "pending.json").unlink(missing_ok=True)
    if output is not None:
        output.unlink(missing_ok=True)


def run_worker(args: argparse.Namespace) -> int:
    cpu_count = max(1, os.cpu_count() or 2)
    if args.workers < 0:
        print("error: --workers must not be negative", file=sys.stderr)
        return 2
    if args.workers > max(2, cpu_count * 2):
        print(
            f"error: --workers must be at most {max(2, cpu_count * 2)} on this machine",
            file=sys.stderr,
        )
        return 2
    if args.batches < 0:
        print("error: --batches must not be negative", file=sys.stderr)
        return 2
    if args.book_plies < 0:
        print("error: --book-plies must not be negative", file=sys.stderr)
        return 2
    if args.minutes < 0:
        print("error: --minutes must not be negative", file=sys.stderr)
        return 2
    if args.retry_delay < 0:
        print("error: --retry-delay must not be negative", file=sys.stderr)
        return 2
    if not 0 <= args.nice <= 19:
        print("error: --nice must be between 0 and 19", file=sys.stderr)
        return 2
    workers = args.workers or max(1, cpu_count // 2)
    work_dir, _log_file, _pid_file, _pending_path = work_paths(args)
    work_dir.mkdir(parents=True, exist_ok=True)
    found_datagen = find_datagen(args.datagen, args.repo, args.nice)
    datagen = worker_datagen_copy(found_datagen, work_dir)
    if datagen != found_datagen:
        log(f"running private datagen copy {datagen} from {found_datagen}")
    openings = find_openings(args.openings, args.repo, args.server, work_dir)
    cpu_model = detect_cpu_model()
    try:
        status = request_json(
            args.server, "/api/selfplay/worker-status", args.key, None, timeout=args.timeout
        )
        dataset = status.get("dataset") or {}
        log(
            f"server check ok for {status.get('username', '?')}: "
            f"dataset v{dataset.get('version', '?')} has "
            f"{dataset.get('positions', '?')} positions, "
            f"active claims {status.get('active_claims', '?')}/"
            f"{status.get('max_active_claims', '?')}"
        )
    except (WorkerError, OSError, ValueError) as error:
        log(f"server check warning: {error}")
    log(
        f"v{VERSION} server {args.server.rstrip('/')}, datagen {datagen}, "
        f"{workers} workers, nice {args.nice}, openings {openings}"
    )
    deadline = time.monotonic() + args.minutes * 60.0 if args.minutes > 0 else None
    successful = 0
    consecutive_rejections = 0
    total_positions = 0
    total_added = 0
    total_duplicates = 0
    started = time.monotonic()
    pending = load_pending(work_dir)
    if pending:
        batch = pending["batch"]
        log(
            f"resuming pending batch #{batch['batch_id']} "
            f"seed {batch['seed']} status {pending.get('status', 'generating')}"
        )
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if args.batches > 0 and successful >= args.batches and pending is None:
            break
        if pending is None:
            claim_payload: dict[str, Any] = {
                "worker_name": args.worker_name,
                "worker_threads": workers,
                "cpu_model": cpu_model,
                "worker_version": VERSION,
            }
            if args.games_per_batch > 0:
                claim_payload["games"] = args.games_per_batch
            try:
                batch = request_json(
                    args.server, "/api/selfplay/claim", args.key,
                    claim_payload, timeout=args.timeout,
                )
            except WorkerError as error:
                if error.status in (401, 403) or (
                    400 <= error.status < 500 and error.status != 429
                ):
                    print(f"error: {error.message}", file=sys.stderr)
                    return 1
                delay = min(
                    args.retry_delay * (1.5 if error.status == 429 else 1.0), 300.0
                )
                log(f"claim failed ({error.status}): {error.message}; retry in {delay:g}s")
                time.sleep(delay)
                continue
            except OSError as error:
                delay = min(args.retry_delay, 300.0)
                log(f"claim network error: {error}; retry in {delay:g}s")
                time.sleep(delay)
                continue
            if batch.get("games_clamped"):
                log(
                    f"server clamped requested {batch.get('requested_games')} games "
                    f"to {batch.get('games')} (server maximum)"
                )
            pending = {
                "batch": {
                    "batch_id": int(batch["batch_id"]),
                    "seed": int(batch["seed"]),
                    "games": int(batch["games"]),
                },
                "recipe": batch.get("recipe") or {},
                "output": f"batch-{int(batch['batch_id'])}-seed-{int(batch['seed'])}.txt",
                "status": "generating",
                "claimed_at": time.time(),
            }
            atomic_write_json(work_dir / "pending.json", pending)
        try:
            out_path, raw, positions, elapsed_ms = generate_batch(
                args, datagen, openings, work_dir, pending, workers
            )
        except KeyboardInterrupt:
            log("interrupted during generation; pending batch will resume")
            break
        except (WorkerError, OSError) as error:
            delay = min(args.retry_delay, 60.0)
            log(f"generation failed: {error}; retry in {delay:g}s")
            time.sleep(delay)
            continue
        try:
            result = submit_batch(
                args, pending, out_path, raw, positions,
                elapsed_ms, workers, cpu_model,
            )
        except KeyboardInterrupt:
            log("interrupted during upload; pending batch will resume")
            break
        except WorkerError as error:
            print(f"error: {error.message}", file=sys.stderr)
            return 1
        if result is None:
            clear_pending(work_dir, None if args.keep_temp else out_path)
            pending = None
            consecutive_rejections += 1
            if consecutive_rejections >= 3:
                print(
                    "error: three consecutive submissions were rejected; "
                    "check the server and worker versions before continuing",
                    file=sys.stderr,
                )
                return 1
            continue
        consecutive_rejections = 0
        summary = result.get("batch") or {}
        dataset = result.get("dataset") or {}
        successful += 1
        total_positions += int(summary.get("positions") or 0)
        total_added += int(summary.get("added") or 0)
        total_duplicates += int(summary.get("duplicates") or 0)
        clear_pending(work_dir, None if args.keep_temp else out_path)
        pending = None
        log(
            f"batch #{summary.get('id', '?')} accepted: "
            f"{summary.get('positions', 0)} positions, "
            f"+{summary.get('added', 0)} added, "
            f"{summary.get('duplicates', 0)} duplicates; "
            f"dataset v{dataset.get('version', '?')} "
            f"has {dataset.get('positions', '?')} positions"
        )
    elapsed = time.monotonic() - started
    log(
        f"stopped after {successful} batches in {elapsed:.1f}s: "
        f"{total_positions} positions, +{total_added} added, "
        f"{total_duplicates} duplicates"
    )
    return 0


def tail_log(path: Path, lines: int = 12, max_bytes: int = 16384) -> list[str]:
    if not path.is_file():
        return []
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
        return data.decode("utf-8", "replace").splitlines()[-lines:]
    except OSError:
        return []


def preflight_server(server: str, key: str, timeout: float) -> dict[str, Any]:
    status = request_json(
        server, "/api/selfplay/worker-status", key, None, timeout=timeout
    )
    dataset = status.get("dataset") or {}
    log(
        f"server check ok for {status.get('username', '?')}: "
        f"dataset v{dataset.get('version', '?')} has "
        f"{dataset.get('positions', '?')} positions, "
        f"active claims {status.get('active_claims', '?')}/"
        f"{status.get('max_active_claims', '?')}"
    )
    return status


def start_background(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.key:
        print(
            "error: provide --key YOUR_WORKER_KEY or set TTEST_WORKER_KEY",
            file=sys.stderr,
        )
        return 2
    work_dir, log_file, pid_file, _pending_path = work_paths(args)
    work_dir.mkdir(parents=True, exist_ok=True)
    if pid_file.is_file():
        try:
            existing = int(pid_file.read_text().strip() or "0")
        except ValueError:
            existing = 0
        if pid_is_worker(existing):
            print(f"[selfplay] already running with pid {existing}; log {log_file}")
            return 0
        pid_file.unlink(missing_ok=True)
    try:
        preflight_server(args.server, args.key, args.timeout)
    except (WorkerError, OSError, ValueError) as error:
        print(f"error: worker preflight failed: {error}", file=sys.stderr)
        return 1
    child_argv = [sys.executable, str(Path(__file__).resolve())]
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--background" or arg.startswith("--key="):
            continue
        if arg == "--key":
            skip_next = True
            continue
        child_argv.append(arg)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TTEST_WORKER_KEY"] = args.key
    env["TTEST_SELFPLAY_LOG_FILE"] = str(log_file)
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(child_argv, **kwargs)
    deadline = time.monotonic() + 5.0
    ready = False
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        if pid_file.is_file():
            try:
                if int(pid_file.read_text().strip() or "0") == process.pid:
                    ready = True
                    break
            except (OSError, ValueError):
                pass
        time.sleep(0.1)
    if process.poll() is not None and process.returncode != 0:
        tail = "\n".join(tail_log(log_file, 12))
        print(
            f"error: background worker exited with code {process.returncode}\n{tail}",
            file=sys.stderr,
        )
        return 1
    if not ready and process.poll() is not None:
        print(
            "error: background worker exited during startup; check the log file",
            file=sys.stderr,
        )
        return 1
    print(
        f"[selfplay] started background worker pid {process.pid}\n"
        f"  log: {log_file}\n"
        f"  status: python3 {Path(__file__).resolve()} --status --work-dir {work_dir}\n"
        f"  stop: python3 {Path(__file__).resolve()} --stop --work-dir {work_dir}\n"
        f"  reboot persistence: install a systemd --user service or run the worker "
        f"from your OS service manager"
    )
    return 0


def show_status(argv: list[str]) -> int:
    args = parse_args(argv)
    work_dir, log_file, pid_file, pending_path = work_paths(args)
    pid = 0
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip() or "0")
        except ValueError:
            pid = 0
    running = pid > 0 and pid_is_worker(pid)
    print(f"[selfplay] running: {'yes pid ' + str(pid) if running else 'no'}")
    pending = read_json(pending_path)
    if pending:
        batch = pending.get("batch") or {}
        status = pending.get("status", "?")
        claimed_at = float(pending.get("claimed_at") or 0)
        detail = ""
        if claimed_at:
            detail = f" (claimed {time.time() - claimed_at:.0f}s ago)"
        print(
            f"[selfplay] pending batch #{batch.get('batch_id', '?')} "
            f"seed {batch.get('seed', '?')} status {status}{detail}"
        )
        output_name = str(pending.get("output") or "")
        if output_name:
            output_file = work_dir / output_name
            temp_size = 0
            for candidate in work_dir.glob(output_name + ".tmp.*"):
                try:
                    temp_size = max(temp_size, candidate.stat().st_size)
                except OSError:
                    pass
            if output_file.is_file():
                print(f"[selfplay] generated output: {output_file} ({output_file.stat().st_size} bytes)")
            elif temp_size:
                print(f"[selfplay] generating: {temp_size} bytes written so far")
    print(f"[selfplay] log: {log_file}")
    if log_file.is_file():
        try:
            print(f"[selfplay] log modified: {time.time() - log_file.stat().st_mtime:.0f}s ago")
        except OSError:
            pass
        for line in tail_log(log_file, 12):
            print(line)
    if not running:
        print(
            "[selfplay] not running; --background survives terminal close but not "
            "reboot, so install a systemd --user service or comparable OS service"
        )
    return 0 if running or pending else 1


def stop_background(argv: list[str]) -> int:
    args = parse_args(argv)
    _work_dir, _log_file, pid_file, _pending_path = work_paths(args)
    if not pid_file.is_file():
        print("[selfplay] not running (no pid file)")
        return 0
    try:
        pid = int(pid_file.read_text().strip() or "0")
    except ValueError:
        pid = 0
    if pid <= 0 or not pid_is_worker(pid):
        print("[selfplay] not running")
        pid_file.unlink(missing_ok=True)
        return 0
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            try:
                same_group = os.getpgid(pid) == pid
            except OSError:
                same_group = False
            if same_group:
                os.killpg(pid, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
    except OSError as error:
        print(f"[selfplay] could not signal pid {pid}: {error}", file=sys.stderr)
        return 1
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and pid_is_worker(pid):
        time.sleep(0.2)
    if pid_is_worker(pid):
        print(f"[selfplay] pid {pid} still running; sent termination signal")
        return 1
    pid_file.unlink(missing_ok=True)
    print(f"[selfplay] stopped pid {pid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    log_env = os.environ.get("TTEST_SELFPLAY_LOG_FILE", "")
    if log_env:
        configure_log_file(Path(log_env).expanduser())
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ("-h", "--help"):
        parse_args(raw_argv)
        return 0
    args = parse_args(raw_argv)
    if args.status:
        return show_status(raw_argv)
    if args.stop:
        return stop_background(raw_argv)
    if args.background:
        return start_background(raw_argv)
    if not args.key:
        print(
            "error: provide --key YOUR_WORKER_KEY or set TTEST_WORKER_KEY",
            file=sys.stderr,
        )
        return 2
    work_dir, _log_file, pid_file, _pending_path = work_paths(args)
    work_dir.mkdir(parents=True, exist_ok=True)
    lock = WorkerLock(work_dir / "selfplay.lock")
    if not lock.acquire():
        existing = ""
        if pid_file.is_file():
            try:
                existing = pid_file.read_text().strip()
            except OSError:
                pass
        print(
            f"error: another selfplay worker holds the lock for {work_dir}"
            + (f" (pid {existing})" if existing else ""),
            file=sys.stderr,
        )
        return 2
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    def handle_signal(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signum, handle_signal)
        except (ValueError, OSError):
            pass
    try:
        return run_worker(args)
    except KeyboardInterrupt:
        log("interrupted; exiting")
        return 130
    finally:
        if pid_file.is_file():
            try:
                if pid_file.read_text().strip() == str(os.getpid()):
                    pid_file.unlink(missing_ok=True)
            except OSError:
                pass
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
