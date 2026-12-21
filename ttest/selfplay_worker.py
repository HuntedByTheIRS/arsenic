#!/usr/bin/env python3
"""Trioxide Test distributed self-play worker.

Claims deterministic game seeds from Trioxide Test, runs Arsenic's native
datagen locally, then uploads the positions so the server can deduplicate and
publish the combined dataset. Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VERSION = "1.0"
USER_AGENT = f"TrioxideTestSelfplayWorker/{VERSION}"


class WorkerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def log(message: str) -> None:
    print(f"[selfplay] {message}", flush=True)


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
        message = detail or error.reason or "request failed"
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


def find_datagen(explicit: str, repo: str) -> Path:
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
    raise SystemExit(
        "error: datagen not found. Build it with `./build.sh --release --native "
        "datagen` and pass --datagen PATH or --repo PATH."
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
                raise SystemExit(f"error: cannot get openings_random.txt: {error}") from error
    return cached.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="path to build/datagen/datagen (default: discover under --repo)",
    )
    parser.add_argument("--openings", default="", help="openings file path")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="datagen worker threads (default: CPU count - 1)",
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
    parser.add_argument("--work-dir", default="~/.ttest-selfplay")
    parser.add_argument(
        "--worker-name", default=socket.gethostname() or "selfplay-worker"
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=15.0,
        help="seconds before retrying network errors",
    )
    parser.add_argument(
        "--keep-temp", action="store_true", help="keep generated text files"
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args(argv)


def run_batch(
    args: argparse.Namespace,
    datagen: Path,
    openings: Path,
    work_dir: Path,
    batch: dict[str, Any],
    workers: int,
    cpu_model: str,
) -> dict[str, Any]:
    batch_id = int(batch["batch_id"])
    seed = int(batch["seed"])
    games = int(batch["games"])
    recipe = batch.get("recipe") or {}
    out_path = work_dir / f"batch-{batch_id}-seed-{seed}.txt"
    command = [
        str(datagen),
        "--out", str(out_path),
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
    log(f"batch #{batch_id}: generating {games} games, seed {seed}, {workers} workers")
    started = time.monotonic()
    completed = subprocess.run(command, check=False)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if completed.returncode != 0:
        raise WorkerError(500, f"datagen exited with {completed.returncode}")
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise WorkerError(500, "datagen produced no positions")
    raw = out_path.read_bytes()
    positions = sum(1 for line in raw.splitlines() if line.strip())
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
    last_error: Exception | None = None
    for attempt in range(1, 4):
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
            last_error = error
            if error.status in (400, 401, 403, 404, 409, 413):
                break
            log(f"batch #{batch_id}: submit retry {attempt}/3 after {error.message}")
            time.sleep(args.retry_delay)
        except OSError as error:
            last_error = error
            log(f"batch #{batch_id}: submit retry {attempt}/3 after {error}")
            time.sleep(args.retry_delay)
    if not args.keep_temp:
        out_path.unlink(missing_ok=True)
    if isinstance(last_error, WorkerError):
        raise last_error
    raise WorkerError(500, f"submission failed: {last_error}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.key:
        print(
            "error: provide --key YOUR_WORKER_KEY or set TTEST_WORKER_KEY",
            file=sys.stderr,
        )
        return 2
    if args.workers < 0:
        print("error: --workers must not be negative", file=sys.stderr)
        return 2
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    datagen = find_datagen(args.datagen, args.repo)
    openings = find_openings(args.openings, args.repo, args.server, work_dir)
    cpu_model = detect_cpu_model()
    log(
        f"server {args.server.rstrip('/')}, datagen {datagen}, {workers} workers, "
        f"openings {openings}"
    )
    deadline = time.monotonic() + args.minutes * 60.0 if args.minutes > 0 else None
    successful = 0
    total_positions = 0
    total_added = 0
    total_duplicates = 0
    started = time.monotonic()
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if args.batches > 0 and successful >= args.batches:
            break
        try:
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
            except (WorkerError, OSError) as error:
                if isinstance(error, WorkerError) and error.status in (401, 403):
                    print(f"error: {error.message}", file=sys.stderr)
                    return 1
                log(f"claim failed: {error}; retrying in {args.retry_delay:g}s")
                time.sleep(args.retry_delay)
                continue
            try:
                result = run_batch(
                    args, datagen, openings, work_dir, batch, workers, cpu_model
                )
            except (WorkerError, OSError) as error:
                log(f"batch failed: {error}")
                if isinstance(error, WorkerError) and error.status in (401, 403):
                    print(f"error: {error.message}", file=sys.stderr)
                    return 1
                time.sleep(min(args.retry_delay, 5.0))
                continue
            summary = result.get("batch") or {}
            dataset = result.get("dataset") or {}
            successful += 1
            total_positions += int(summary.get("positions") or 0)
            total_added += int(summary.get("added") or 0)
            total_duplicates += int(summary.get("duplicates") or 0)
            log(
                f"batch #{summary.get('id', '?')} accepted: "
                f"{summary.get('positions', 0)} positions, "
                f"+{summary.get('added', 0)} added, "
                f"{summary.get('duplicates', 0)} duplicates; "
                f"dataset v{dataset.get('version', '?')} "
                f"has {dataset.get('positions', '?')} positions"
            )
        except KeyboardInterrupt:
            break
    elapsed = time.monotonic() - started
    log(
        f"stopped after {successful} batches in {elapsed:.1f}s: "
        f"{total_positions} positions, +{total_added} added, "
        f"{total_duplicates} duplicates"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
