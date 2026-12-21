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
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VERSION = "1.1"
USER_AGENT = f"TrioxideTestSelfplayWorker/{VERSION}"
DEFAULT_WORK_DIR = "~/.ttest-selfplay"


class WorkerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[selfplay {stamp}] {message}", flush=True)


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
    temporary = target.with_name(target.name + ".tmp")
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


def find_datagen(explicit: str, repo: str, nice: int) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("ARSENIC_DATAGEN", "")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    roots = [Path(repo).expanduser()] if repo else []
    roots.append(Path.cwd())
    for root in roots:
        candidates.append(root / "build" / "datagen" / "datagen")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    for root in roots:
        build_script = root / "build.sh"
        if build_script.is_file():
            log(f"datagen missing; building it with {build_script}")
            if os.access(build_script, os.X_OK):
                build_command = [str(build_script)]
            else:
                build_command = ["bash", str(build_script)]
            command = priority_prefix(nice) + build_command + [
                "--release", "--native", "datagen",
            ]
            subprocess.run(
                command, cwd=str(build_script.parent), check=False, **priority_kwargs()
            )
            candidate = build_script.parent / "build" / "datagen" / "datagen"
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()
    raise SystemExit(
        "error: datagen not found. Run this from an Arsenic checkout (so "
        "`./build.sh --release --native datagen` can build it) or pass "
        "--datagen PATH / --repo PATH."
    )


def find_openings(
    explicit: str, repo: str, server: str, work_dir: Path
) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_path = os.environ.get("ARSENIC_OPENINGS", "")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    roots = [Path(repo).expanduser()] if repo else []
    roots.append(Path.cwd())
    for root in roots:
        candidates.append(root / "tools" / "openings_random.txt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    cached = work_dir / "openings_random.txt"
    if not cached.is_file() or time.time() - cached.stat().st_mtime > 86400:
        log("downloading openings_random.txt from server")
        try:
            download_file(server, "/worker/openings_random.txt", cached)
        except Exception as error:  # noqa: BLE001
            if not cached.is_file():
                raise SystemExit(
                    f"error: cannot get openings_random.txt: {error}"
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
    parser.add_argument("--openings", default="", help="openings file path")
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
    command: list[str], nice: int, temporary: Path
) -> int:
    process = subprocess.Popen(command, **priority_kwargs())
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)
        raise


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
    temporary = out_path.with_name(out_path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    command = priority_prefix(args.nice) + [
        str(datagen),
        "--out", str(temporary),
        "--games", str(games),
        "--depth", str(int(recipe.get("depth", 4))),
        "--label-depth", str(int(recipe.get("label_depth", 6))),
        "--label-interval", str(int(recipe.get("label_interval", 1))),
        "--positions-per-game", str(int(recipe.get("positions_per_game", 32))),
        "--workers", str(workers),
        "--seed", str(seed),
        "--eval", str(recipe.get("eval", "handcrafted")),
        "--openings", str(openings),
    ]
    log(
        f"batch #{batch_id}: generating {games} games, seed {seed}, "
        f"{workers} workers, nice {args.nice}"
    )
    started = time.monotonic()
    returncode = run_datagen(command, args.nice, temporary)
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
                log(
                    f"batch #{batch_id}: server rejected submission "
                    f"({error.status}): {error.message}; discarding"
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
    if args.workers < 0:
        print("error: --workers must not be negative", file=sys.stderr)
        return 2
    workers = args.workers or max(1, (os.cpu_count() or 2) // 2)
    work_dir, _log_file, _pid_file, _pending_path = work_paths(args)
    work_dir.mkdir(parents=True, exist_ok=True)
    datagen = find_datagen(args.datagen, args.repo, args.nice)
    openings = find_openings(args.openings, args.repo, args.server, work_dir)
    cpu_model = detect_cpu_model()
    log(
        f"v{VERSION} server {args.server.rstrip('/')}, datagen {datagen}, "
        f"{workers} workers, nice {args.nice}, openings {openings}"
    )
    deadline = time.monotonic() + args.minutes * 60.0 if args.minutes > 0 else None
    successful = 0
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
            }
            if args.games_per_batch > 0:
                claim_payload["games"] = args.games_per_batch
            try:
                batch = request_json(
                    args.server, "/api/selfplay/claim", args.key,
                    claim_payload, timeout=args.timeout,
                )
            except WorkerError as error:
                if error.status in (401, 403):
                    print(f"error: {error.message}", file=sys.stderr)
                    return 1
                delay = min(args.retry_delay, 300.0)
                log(f"claim failed ({error.status}): {error.message}; retry in {delay:g}s")
                time.sleep(delay)
                continue
            except OSError as error:
                delay = min(args.retry_delay, 300.0)
                log(f"claim network error: {error}; retry in {delay:g}s")
                time.sleep(delay)
                continue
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
            continue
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
        if pid_alive(existing):
            print(f"[selfplay] already running with pid {existing}; log {log_file}")
            return 0
        pid_file.unlink(missing_ok=True)
    child_argv = [sys.executable, str(Path(__file__).resolve())]
    child_argv.extend(arg for arg in argv if arg != "--background")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": handle,
            "stderr": subprocess.STDOUT,
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200
        else:
            kwargs["start_new_session"] = True
        process = subprocess.Popen(child_argv, **kwargs)
    pid_file.write_text(f"{process.pid}\n", encoding="utf-8")
    print(
        f"[selfplay] started background worker pid {process.pid}\n"
        f"  log: {log_file}\n"
        f"  status: python3 {Path(__file__).resolve()} --status --work-dir {work_dir}\n"
        f"  stop: python3 {Path(__file__).resolve()} --stop --work-dir {work_dir}"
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
    running = pid > 0 and pid_alive(pid)
    print(f"[selfplay] running: {'yes pid ' + str(pid) if running else 'no'}")
    pending = read_json(pending_path)
    if pending:
        batch = pending.get("batch") or {}
        print(
            f"[selfplay] pending batch #{batch.get('batch_id', '?')} "
            f"seed {batch.get('seed', '?')} status {pending.get('status', '?')}"
        )
    print(f"[selfplay] log: {log_file}")
    if log_file.is_file():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-8:]:
            print(line)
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
    if pid <= 0 or not pid_alive(pid):
        print("[selfplay] not running")
        pid_file.unlink(missing_ok=True)
        return 0
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as error:
        print(f"[selfplay] could not signal pid {pid}: {error}", file=sys.stderr)
        return 1
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and pid_alive(pid):
        time.sleep(0.2)
    if pid_alive(pid):
        print(f"[selfplay] pid {pid} still running; sent SIGTERM")
        return 1
    pid_file.unlink(missing_ok=True)
    print(f"[selfplay] stopped pid {pid}")
    return 0


def main(argv: list[str] | None = None) -> int:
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
    if pid_file.is_file():
        try:
            existing = int(pid_file.read_text().strip() or "0")
        except ValueError:
            existing = 0
        if existing and existing != os.getpid() and pid_alive(existing):
            print(
                f"error: another selfplay worker is already running with pid {existing}",
                file=sys.stderr,
            )
            return 2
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


if __name__ == "__main__":
    raise SystemExit(main())
