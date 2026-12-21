#!/usr/bin/env python3
"""Trioxide Test worker.

Cross-platform Python 3 worker for the Trioxide Test server. It registers with
a worker key from your account page, stores its worker credential, claims game
chunks, downloads engine builds with SHA-256 verification, runs tools/match.py,
and submits results. Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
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

VERSION = "2.0"
USER_AGENT = "TrioxideTestWorker/2.0"
FILE_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
TARGET_RE = re.compile(r"^[a-z0-9]+-[a-z0-9]+$")


class WorkerError(RuntimeError):
    pass


class HttpFailure(WorkerError):
    def __init__(self, status: int, message: str, code: str = "") -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.code = code


def detect_cpu_model() -> str:
    model = ""
    try:
        model = platform.processor() or ""
    except Exception:  # noqa: BLE001
        model = ""
    if not model:
        model = platform.machine() or ""
    return " ".join(model.split())[:128]


def detect_target() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin":
        system = "macos"
    if machine in ("x86_64", "amd64", "x64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    elif machine.startswith("arm"):
        arch = "arm"
    else:
        arch = machine.replace("_", "-") or "unknown"
    return f"{system}-{arch}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def request_json(
    server: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = server.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("User-Agent", USER_AGENT)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            if not body:
                return {}
            parsed = json.loads(body.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {"value": parsed}
    except urllib.error.HTTPError as error:
        detail = error.read(4000).decode("utf-8", "replace") if error.fp else ""
        message = detail
        code = ""
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict):
                if parsed.get("error"):
                    message = str(parsed["error"])
                if parsed.get("status"):
                    code = str(parsed["status"])
                elif parsed.get("code"):
                    code = str(parsed["code"])
        except ValueError:
            pass
        raise HttpFailure(error.code, message or str(error), code) from error
    except urllib.error.URLError as error:
        raise WorkerError(f"cannot reach server: {error.reason}") from error


def load_credentials(work_dir: Path, server: str) -> dict[str, Any] | None:
    path = work_dir / "worker.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("server") != server:
        return None
    if not data.get("worker_id") or not data.get("secret") or not data.get("target"):
        return None
    return data


def save_credentials(work_dir: Path, credentials: dict[str, Any]) -> None:
    path = work_dir / "worker.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(credentials, indent=2), encoding="utf-8")
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    os.replace(temporary, path)


def download_build(
    server: str, token: str, build: dict[str, Any], destination_dir: Path
) -> Path:
    filename = str(build.get("filename", ""))
    if not FILE_RE.match(filename) or filename in (".", ".."):
        raise WorkerError(f"server returned an invalid build filename: {filename!r}")
    expected = str(build.get("sha256", "")).lower()
    if len(expected) != 64:
        raise WorkerError("server returned a build without a valid SHA-256")
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename
    if destination.is_file() and sha256_file(destination) == expected:
        if os.name != "nt":
            try:
                destination.chmod(0o755)
            except OSError:
                pass
        return destination
    url = server.rstrip("/") + str(build.get("download_path", ""))
    if not str(build.get("download_path", "")).startswith("/"):
        raise WorkerError("server returned an invalid build download path")
    request = urllib.request.Request(url)
    request.add_header("User-Agent", USER_AGENT)
    request.add_header("Authorization", f"Bearer {token}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    total = 0
    limit = 256 * 1024 * 1024
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > limit:
                    raise WorkerError("build artifact is too large")
                digest.update(block)
                out.write(block)
    except urllib.error.HTTPError as error:
        temporary.unlink(missing_ok=True)
        raise WorkerError(f"build download failed with HTTP {error.code}") from error
    except urllib.error.URLError as error:
        temporary.unlink(missing_ok=True)
        raise WorkerError(f"build download failed: {error.reason}") from error
    if digest.hexdigest() != expected:
        temporary.unlink(missing_ok=True)
        raise WorkerError("build checksum did not match the manifest")
    os.replace(temporary, destination)
    if os.name != "nt":
        destination.chmod(0o755)
    return destination


def download_network(
    server: str, token: str, network: dict[str, Any], destination_dir: Path
) -> Path:
    filename = str(network.get("filename", ""))
    if not FILE_RE.match(filename) or filename in (".", ".."):
        raise WorkerError(f"server returned an invalid network filename: {filename!r}")
    expected = str(network.get("sha256", "")).lower()
    if len(expected) != 64:
        raise WorkerError("server returned a network without a valid SHA-256")
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename
    if destination.is_file() and sha256_file(destination) == expected:
        return destination
    download_path = str(network.get("download_path", ""))
    if not download_path.startswith("/"):
        raise WorkerError("server returned an invalid network download path")
    url = server.rstrip("/") + download_path
    request = urllib.request.Request(url)
    request.add_header("User-Agent", USER_AGENT)
    request.add_header("Authorization", f"Bearer {token}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    total = 0
    limit = 64 * 1024 * 1024
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > limit:
                    raise WorkerError("network artifact is too large")
                digest.update(block)
                out.write(block)
    except urllib.error.HTTPError as error:
        temporary.unlink(missing_ok=True)
        raise WorkerError(f"network download failed with HTTP {error.code}") from error
    except urllib.error.URLError as error:
        temporary.unlink(missing_ok=True)
        raise WorkerError(f"network download failed: {error.reason}") from error
    if digest.hexdigest() != expected:
        temporary.unlink(missing_ok=True)
        raise WorkerError("network checksum did not match the manifest")
    os.replace(temporary, destination)
    return destination


def parse_summary(output: str) -> tuple[int, int, int]:
    games: int | None = None
    wins = draws = losses = None
    for line in output.splitlines():
        text = line.strip()
        match = re.match(r"^Games:\s*(\d+)", text)
        if match:
            games = int(match.group(1))
            continue
        match = re.match(
            r"^.+? wins: (\d+), draws: (\d+), .+? wins: (\d+)$", text
        )
        if match:
            wins, draws, losses = (int(value) for value in match.groups())
    if games is None or wins is None or draws is None or losses is None:
        raise WorkerError("could not parse the match summary")
    if wins + draws + losses != games:
        raise WorkerError("match summary game counts do not add up")
    return wins, draws, losses


def parse_pair_results(output: str) -> list[int] | None:
    labels = ("0-2", "0.5-1.5", "1-1", "1.5-0.5", "2-0")
    for line in output.splitlines():
        text = line.strip()
        if not text.startswith("Pair results:"):
            continue
        values: dict[str, int] = {}
        for part in text.split(":", 1)[1].split(","):
            if ":" not in part:
                continue
            label, raw = part.split(":", 1)
            label = label.strip()
            try:
                values[label] = int(raw.strip())
            except ValueError:
                return None
        if any(label not in values for label in labels):
            return None
        counts = [values[label] for label in labels]
        if any(value < 0 for value in counts):
            return None
        return counts
    return None


def find_match_script(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    here = Path(__file__).resolve()
    candidates.extend(
        [
            here.with_name("match.py"),
            here.parent.parent / "tools" / "match.py",
            here.parent.parent / "match.py",
            Path.cwd() / "match.py",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise WorkerError(
        "match.py was not found; download it next to worker.py or pass --match-script"
    )


class Worker:
    def __init__(
        self,
        server: str,
        credentials: dict[str, Any],
        args: argparse.Namespace,
        match_script: Path,
    ) -> None:
        self.server = server
        self.worker_id = int(credentials["worker_id"])
        self.token = str(credentials["secret"])
        self.name = str(credentials.get("name", args.name or "worker"))
        self.target = str(credentials["target"])
        self.args = args
        self.match_script = match_script
        self.work_dir = Path(args.work_dir).expanduser()
        self.stop_event = threading.Event()
        self.active_lock = threading.Lock()
        self.active: dict[int, threading.Event] = {}
        self.counter_lock = threading.Lock()
        self.done_chunks = 0
        self.max_chunks = 1 if args.once else args.max_chunks
        self.heartbeat_interval = max(5, int(args.heartbeat))
        self.retry_seconds = max(1, int(args.poll_interval))
        self.chunk_timeout = float(args.chunk_timeout)
        self.pending_logged = False

    def log(self, message: str) -> None:
        print(f"[ttest-worker] {message}", flush=True)

    def heartbeat_once(self) -> dict[str, Any]:
        return request_json(
            self.server, "POST", "/api/worker/heartbeat", {},
            self.token, timeout=30,
        )

    def heartbeat_loop(self) -> None:
        while not self.stop_event.wait(self.heartbeat_interval):
            try:
                response = self.heartbeat_once()
                if response.get("worker_status") == "pending" and not self.pending_logged:
                    self.log("worker is waiting for administrator approval")
                    self.pending_logged = True
                with self.active_lock:
                    items = list(self.active.items())
                for chunk_id, cancel_event in items:
                    try:
                        response = request_json(
                            self.server, "POST",
                            f"/api/worker/chunk/{chunk_id}/heartbeat",
                            {}, self.token, timeout=30,
                        )
                        if response.get("cancel"):
                            cancel_event.set()
                    except HttpFailure as error:
                        if error.status == 401:
                            self.log("worker credentials were rejected; stopping")
                            self.stop_event.set()
                            return
                        if error.status == 403:
                            self.log(f"worker was disabled: {error.message}")
                            self.stop_event.set()
                            return
                        if error.status in (404, 409, 410):
                            cancel_event.set()
            except HttpFailure as error:
                if error.status in (401, 403):
                    self.log(f"server rejected worker: {error.message}; stopping")
                    self.stop_event.set()
                    return
                self.log(f"heartbeat failed: {error}")
            except Exception as error:  # noqa: BLE001
                self.log(f"heartbeat failed: {error}")

    def build_match_command(
        self,
        config: dict[str, Any],
        chunk: dict[str, Any],
        candidate: Path,
        baseline: Path,
        pgn_path: Path,
        networks: dict[str, Path] | None = None,
    ) -> list[str]:
        command = [
            sys.executable, str(self.match_script),
            "--a", str(candidate), "--b", str(baseline),
            "--games", str(int(chunk["games"])),
            "--seed", str(int(chunk["seed"])),
            "--quiet",
            "--pgn", str(pgn_path),
        ]
        control = config.get("control") or {}
        if "depth" in control:
            value = str(int(control["depth"]))
            command.extend(["--a-depth", value, "--b-depth", value])
        elif "tc" in control:
            value = str(control["tc"])
            command.extend(["--a-tc", value, "--b-tc", value])
        elif "movetime" in control:
            value = str(int(control["movetime"]))
            command.extend(["--a-movetime", value, "--b-movetime", value])
        else:
            raise WorkerError("server test has an unsupported control")
        shared = dict(config.get("options") or {})
        candidate_options = {**shared, **(config.get("a_options") or {})}
        baseline_options = {**shared, **(config.get("b_options") or {})}
        for name in sorted(candidate_options):
            command.extend(["--a-option", f"{name}={candidate_options[name]}"])
        for name in sorted(baseline_options):
            command.extend(["--b-option", f"{name}={baseline_options[name]}"])
        if networks:
            if networks.get("candidate") is not None:
                command.extend([
                    "--a-option", f"EvalFile={networks['candidate']}"
                ])
            if networks.get("baseline") is not None:
                command.extend([
                    "--b-option", f"EvalFile={networks['baseline']}"
                ])
        return command

    def submit_result(
        self, chunk_id: int, payload: dict[str, Any], attempts: int = 3
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return request_json(
                    self.server, "POST",
                    f"/api/worker/chunk/{chunk_id}/result",
                    payload, self.token, timeout=60,
                )
            except HttpFailure as error:
                if error.status == 401:
                    self.stop_event.set()
                    raise
                if error.status in (404, 409, 410):
                    return {"ok": True, "accepted": False, "reason": error.message}
                if 400 <= error.status < 500:
                    raise
                last_error = error
            except WorkerError as error:
                last_error = error
            if attempt + 1 < attempts:
                time.sleep(1.0 + attempt * 2.0)
        raise WorkerError(f"could not submit result: {last_error}")

    def submit_error(self, chunk_id: int, message: str) -> None:
        try:
            self.submit_result(chunk_id, {"error": message[:1000]})
        except Exception as error:  # noqa: BLE001
            self.log(f"could not report chunk {chunk_id} error: {error}")

    def run_chunk(self, claim: dict[str, Any]) -> None:
        chunk = claim["chunk"]
        test = claim["test"]
        config = test["config"]
        builds = claim["builds"]
        chunk_id = int(chunk["id"])
        cancel_event = threading.Event()
        with self.active_lock:
            self.active[chunk_id] = cancel_event
        try:
            self.log(
                f"claimed test #{test['id']} chunk {int(chunk['index']) + 1} "
                f"({chunk['games']} games)"
            )
            candidate_build = builds["candidate"]
            baseline_build = builds["baseline"]
            candidate = download_build(
                self.server, self.token, candidate_build,
                self.work_dir / "builds" / str(candidate_build["id"]),
            )
            baseline = download_build(
                self.server, self.token, baseline_build,
                self.work_dir / "builds" / str(baseline_build["id"]),
            )
            pgn_dir = self.work_dir / "pgns"
            pgn_dir.mkdir(parents=True, exist_ok=True)
            pgn_path = pgn_dir / f"test{int(test['id'])}_chunk{chunk_id}.pgn"
            if pgn_path.exists():
                pgn_path.unlink()
            network_paths: dict[str, Path] = {}
            networks = claim.get("networks") or {}
            for role in ("candidate", "baseline"):
                network = networks.get(role)
                if isinstance(network, dict):
                    network_paths[role] = download_network(
                        self.server, self.token, network,
                        self.work_dir / "networks" / str(network.get("id", role)),
                    )
            command = self.build_match_command(
                config, chunk, candidate, baseline, pgn_path,
                networks=network_paths or None,
            )
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + self.chunk_timeout
            stdout = stderr = ""
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cancel_event.is_set() or self.stop_event.is_set():
                        process.terminate()
                        try:
                            process.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.communicate()
                        self.log(f"chunk {chunk_id} cancelled")
                        return
                    if time.monotonic() > deadline:
                        process.kill()
                        process.communicate()
                        raise WorkerError("chunk timed out")
            if process.returncode != 0:
                tail = (stderr or stdout or "").strip()[-600:]
                raise WorkerError(
                    f"match harness exited {process.returncode}: {tail}"
                )
            wins, draws, losses = parse_summary(stdout)
            if wins + draws + losses != int(chunk["games"]):
                raise WorkerError(
                    f"expected {chunk['games']} games, parsed "
                    f"{wins + draws + losses}"
                )
            payload: dict[str, Any] = {
                "games": wins + draws + losses,
                "wins": wins,
                "draws": draws,
                "losses": losses,
            }
            pair_results = parse_pair_results(stdout)
            if pair_results is not None and sum(pair_results) * 2 == wins + draws + losses:
                payload["pair_results"] = pair_results
            if pgn_path.is_file():
                if pgn_path.stat().st_size <= 4_000_000:
                    payload["pgn"] = pgn_path.read_text(
                        encoding="utf-8", errors="replace"
                    )
                pgn_path.unlink(missing_ok=True)
            response = self.submit_result(chunk_id, payload)
            if response.get("accepted"):
                self.log(
                    f"chunk {chunk_id} finished: {wins}/{draws}/{losses} "
                    f"(candidate W/D/L)"
                )
            else:
                self.log(
                    f"chunk {chunk_id} was not accepted: "
                    f"{response.get('reason', response.get('error', 'unknown'))}"
                )
        finally:
            with self.active_lock:
                self.active.pop(chunk_id, None)

    def slot_loop(self, slot: int) -> None:
        while not self.stop_event.is_set():
            with self.counter_lock:
                if self.max_chunks is not None and self.done_chunks >= self.max_chunks:
                    return
            try:
                claim = request_json(
                    self.server, "POST", "/api/worker/claim", {},
                    self.token, timeout=30,
                )
            except HttpFailure as error:
                if error.status == 401:
                    self.log("worker credentials were rejected; stopping")
                    self.stop_event.set()
                    return
                if error.status == 403:
                    if error.code == "pending" or "pending approval" in error.message:
                        if not self.pending_logged:
                            self.log("worker is pending administrator approval; waiting")
                            self.pending_logged = True
                        self.stop_event.wait(max(10, self.retry_seconds))
                        continue
                    self.log(f"worker rejected: {error.message}; stopping")
                    self.stop_event.set()
                    return
                self.log(f"claim failed: {error}")
                self.stop_event.wait(self.retry_seconds)
                continue
            except Exception as error:  # noqa: BLE001
                self.log(f"claim failed: {error}")
                self.stop_event.wait(self.retry_seconds)
                continue
            chunk = claim.get("chunk")
            if not chunk:
                wait_seconds = max(1.0, float(claim.get("retry_after_seconds", 10)))
                self.stop_event.wait(wait_seconds)
                continue
            try:
                self.run_chunk(claim)
            except Exception as error:  # noqa: BLE001
                chunk_id = int(chunk["id"])
                self.log(f"chunk {chunk_id} failed: {error}")
                self.submit_error(chunk_id, str(error))
            finally:
                with self.counter_lock:
                    self.done_chunks += 1

    def run(self) -> int:
        try:
            response = self.heartbeat_once()
            if response.get("worker_status") == "pending":
                self.log("worker is waiting for administrator approval")
                self.pending_logged = True
        except Exception as error:  # noqa: BLE001
            self.log(f"initial heartbeat failed: {error}")
        heartbeat = threading.Thread(
            target=self.heartbeat_loop, name="ttest-heartbeat", daemon=True
        )
        heartbeat.start()
        threads = []
        for slot in range(max(1, int(self.args.concurrency))):
            thread = threading.Thread(
                target=self.slot_loop, args=(slot,),
                name=f"ttest-slot-{slot}", daemon=True,
            )
            thread.start()
            threads.append(thread)
        try:
            while any(thread.is_alive() for thread in threads):
                for thread in threads:
                    thread.join(timeout=0.5)
                if self.stop_event.is_set():
                    break
        except KeyboardInterrupt:
            self.log("interrupted; stopping")
            self.stop_event.set()
        for thread in threads:
            thread.join(timeout=10)
        self.stop_event.set()
        heartbeat.join(timeout=5)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trioxide Test worker")
    parser.add_argument("--server", required=True, help="server base URL")
    parser.add_argument(
        "--key", "--token", "--invite", dest="key", default="",
        help="worker key from your account page (used for first registration)",
    )
    parser.add_argument("--name", default="", help="worker display name")
    parser.add_argument("--target", default="", help="override detected platform target")
    parser.add_argument("--bench-nps", type=int, default=0, help="measured engine nodes per second for hardware normalization")
    parser.add_argument("--work-dir", default="~/.ttest-worker", help="worker state directory")
    parser.add_argument("--concurrency", type=int, default=1, help="chunks to run at once")
    parser.add_argument("--heartbeat", type=int, default=30, metavar="SECONDS")
    parser.add_argument("--poll-interval", type=int, default=5, metavar="SECONDS")
    parser.add_argument("--chunk-timeout", type=int, default=10800, metavar="SECONDS")
    parser.add_argument("--match-script", default=None, help="path to tools/match.py")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--once", action="store_true", help="claim one chunk and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.concurrency <= 64:
        parser.error("--concurrency must be between 1 and 64")
    if args.once:
        args.concurrency = 1
    server = args.server.strip().rstrip("/")
    if not (server.startswith("https://") or server.startswith("http://")):
        parser.error("--server must start with https:// or http://")
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    target = args.target.strip().lower() or detect_target()
    if not TARGET_RE.match(target):
        raise SystemExit("invalid target name")
    credentials = load_credentials(work_dir, server)
    if credentials is None:
        if not args.key:
            raise SystemExit(
                "no saved worker credentials; pass --key KEY from your account page "
                "for first registration"
            )
        payload = {
            "name": args.name or socket.gethostname(),
            "target": target,
            "cpu_count": os.cpu_count() or 1,
            "concurrency": args.concurrency,
            "version": VERSION,
            "cpu_model": detect_cpu_model(),
            "bench_nps": max(0, int(args.bench_nps)),
            "key": args.key,
        }
        try:
            response = request_json(server, "POST", "/api/worker/register", payload)
        except HttpFailure as error:
            raise SystemExit(f"registration failed: {error}") from error
        except WorkerError as error:
            raise SystemExit(f"registration failed: {error}") from error
        credentials = {
            "server": server,
            "worker_id": response["worker_id"],
            "secret": response["secret"],
            "name": payload["name"],
            "target": target,
        }
        save_credentials(work_dir, credentials)
        status = response.get("status", "pending")
        print(
            f"[ttest-worker] registered worker {credentials['worker_id']} "
            f"as {credentials['name']} ({target}), status {status}",
            flush=True,
        )
        if status == "pending":
            print(
                "[ttest-worker] waiting for an administrator to approve this "
                "worker in the admin panel",
                flush=True,
            )
    try:
        match_script = find_match_script(args.match_script)
    except WorkerError as error:
        raise SystemExit(str(error)) from error
    worker = Worker(server, credentials, args, match_script)

    def request_stop(signum: int, frame: object) -> None:
        del signum, frame
        worker.stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
