#!/usr/bin/env python3
"""Trioxide Test NNUE trainer worker.

Registers with a worker key from your TTest account, claims server-assigned
dataset shards, trains the current global network on GPU and CPU, and uploads
updated weights for the server to average and publish under
files.spectoria.dev/arsenic-nnue. Needs Python 3, NumPy, and PyTorch.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VERSION = "2.0"
USER_AGENT = "TrioxideTestNnueTrainer/2.0"


class WorkerError(RuntimeError):
    pass


class HttpFailure(WorkerError):
    def __init__(self, status: int, message: str, code: str = "") -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.code = code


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
        except ValueError:
            pass
        raise HttpFailure(error.code, message or str(error), code) from error
    except urllib.error.URLError as error:
        raise WorkerError(f"cannot reach server: {error.reason}") from error


def download_bytes(server: str, path: str, token: str, timeout: float = 300.0) -> bytes:
    if not path.startswith("/"):
        raise WorkerError("server returned an invalid download path")
    request = urllib.request.Request(server.rstrip("/") + path)
    request.add_header("User-Agent", USER_AGENT)
    request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read(2000).decode("utf-8", "replace") if error.fp else ""
        raise HttpFailure(error.code, detail or str(error)) from error
    except urllib.error.URLError as error:
        raise WorkerError(f"download failed: {error.reason}") from error


def load_credentials(work_dir: Path, server: str) -> dict[str, Any] | None:
    path = work_dir / "nnue_worker.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("server") != server:
        return None
    if not data.get("trainer_id") or not data.get("secret"):
        return None
    return data


def save_credentials(work_dir: Path, credentials: dict[str, Any]) -> None:
    path = work_dir / "nnue_worker.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(credentials, indent=2), encoding="utf-8")
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    os.replace(temporary, path)


def find_train_script(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    here = Path(__file__).resolve()
    candidates.extend(
        [
            here.with_name("nnue_train.py"),
            here.parent.parent / "tools" / "nnue" / "train.py",
            Path.cwd() / "nnue_train.py",
            Path.cwd() / "tools" / "nnue" / "train.py",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise WorkerError(
        "nnue_train.py was not found; download it next to nnue_worker.py or pass --train-script"
    )


def load_train_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("ttest_nnue_train", path)
    if spec is None or spec.loader is None:
        raise WorkerError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as error:
        raise WorkerError(
            "NumPy and PyTorch are required for NNUE training: "
            f"{error}"
        ) from error
    return module


class TrainerWorker:
    def __init__(
        self, server: str, credentials: dict[str, Any], args: argparse.Namespace,
        train_lib: Any,
    ) -> None:
        self.server = server
        self.trainer_id = int(credentials["trainer_id"])
        self.token = str(credentials["secret"])
        self.name = str(credentials.get("name", args.name or "nnue-trainer"))
        self.args = args
        self.train_lib = train_lib
        self.work_dir = Path(args.work_dir).expanduser()
        self.stop_event = threading.Event()
        self.active_lock = threading.Lock()
        self.active: dict[int, threading.Event] = {}
        self.max_tasks = 1 if args.once else args.max_tasks
        self.done_tasks = 0
        self.heartbeat_interval = max(5, int(args.heartbeat))
        self.retry_seconds = max(1, int(args.poll_interval))
        self.pending_logged = False

    def log(self, message: str) -> None:
        print(f"[ttest-nnue] {message}", flush=True)

    def heartbeat_loop(self) -> None:
        while not self.stop_event.wait(self.heartbeat_interval):
            try:
                response = request_json(
                    self.server, "POST", "/api/nnue/heartbeat", {},
                    self.token, timeout=30,
                )
                if response.get("trainer_status") == "pending" and not self.pending_logged:
                    self.log("trainer is waiting for administrator approval")
                    self.pending_logged = True
                with self.active_lock:
                    items = list(self.active.items())
                for task_id, cancel_event in items:
                    try:
                        response = request_json(
                            self.server, "POST",
                            f"/api/nnue/tasks/{task_id}/heartbeat",
                            {}, self.token, timeout=30,
                        )
                        if response.get("cancel"):
                            cancel_event.set()
                    except HttpFailure as error:
                        if error.status in (401, 403):
                            self.log(f"server rejected trainer: {error.message}; stopping")
                            self.stop_event.set()
                            return
                        if error.status in (404, 409, 410):
                            cancel_event.set()
            except HttpFailure as error:
                if error.status in (401, 403):
                    self.log(f"server rejected trainer: {error.message}; stopping")
                    self.stop_event.set()
                    return
                self.log(f"heartbeat failed: {error}")
            except Exception as error:  # noqa: BLE001
                self.log(f"heartbeat failed: {error}")

    def fail_task(self, task_id: int, message: str) -> None:
        try:
            request_json(
                self.server, "POST", f"/api/nnue/tasks/{task_id}/fail",
                {"error": message[:1000]}, self.token, timeout=30,
            )
        except Exception as error:  # noqa: BLE001
            self.log(f"could not release task {task_id}: {error}")

    def run_task(self, claim: dict[str, Any]) -> None:
        task = claim["task"]
        config = claim["config"]
        task_id = int(task["id"])
        cancel_event = threading.Event()
        with self.active_lock:
            self.active[task_id] = cancel_event
        files: list[Path] = []
        try:
            self.log(
                f"claimed round #{task['round_id']} task {task_id} "
                f"({task['positions']} positions, base version {task['base_version']})"
            )
            weights_blob = download_bytes(
                self.server, claim["weights"]["path"], self.token
            )
            expected_sha = str(claim["weights"].get("sha256", "")).lower()
            if expected_sha and hashlib.sha256(weights_blob).hexdigest() != expected_sha:
                raise WorkerError("base weights checksum did not match the manifest")
            weights_path = self.work_dir / f"task-{task_id}-base.npz"
            weights_path.write_bytes(weights_blob)
            files.append(weights_path)
            dataset_blob = download_bytes(
                self.server, claim["dataset"]["path"], self.token
            )
            dataset_path = self.work_dir / f"task-{task_id}.txt"
            dataset_path.write_bytes(dataset_blob)
            files.append(dataset_path)
            weights = self.train_lib.load_weights_npz(weights_path)
            if int(weights["feature_weights"].shape[1]) != int(config["hidden"]):
                raise WorkerError("base weights hidden size does not match task config")
            features, targets = self.train_lib.load_dataset(dataset_path, None)
            if len(targets) != int(task["positions"]):
                raise WorkerError(
                    f"dataset has {len(targets)} positions, expected {task['positions']}"
                )
            model = self.train_lib.model_from_weights(weights)
            metrics = self.train_lib.train_distributed(
                model,
                features,
                targets,
                epochs=int(config["epochs"]),
                batch_size=int(config["batch_size"]),
                lr=float(config["learning_rate"]),
                weight_decay=float(config["weight_decay"]),
                seed=int(config["seed"]),
                device=self.args.device,
                cpu_fraction=float(self.args.cpu_fraction),
                threads=int(self.args.threads),
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                self.log(f"task {task_id} cancelled by server")
                return
            out_weights = self.train_lib.weights_from_model(model)
            out_path = self.work_dir / f"task-{task_id}-out.npz"
            import numpy as np

            np.savez_compressed(out_path, **out_weights)
            files.append(out_path)
            encoded = base64.b64encode(out_path.read_bytes()).decode("ascii")
            payload = {
                "positions": int(metrics["positions"]),
                "train_loss": float(metrics["train_loss"]),
                "seconds": float(metrics["seconds"]),
                "device": str(metrics["device"]),
                "gpu_name": str(metrics.get("gpu_name", ""))[:128],
                "weights_npz_b64": encoded,
            }
            response = request_json(
                self.server, "POST", f"/api/nnue/tasks/{task_id}/result",
                payload, self.token, timeout=300,
            )
            if response.get("accepted"):
                self.log(
                    f"task {task_id} finished: loss {metrics['train_loss']:.6f} "
                    f"{metrics['positions']} positions on {metrics['device']} "
                    f"({metrics['positions_per_s']:.0f} pos/s), "
                    f"server version {response.get('version')}"
                    + (
                        ", round completed"
                        if response.get("round_completed")
                        else ""
                    )
                )
            else:
                self.log(
                    f"task {task_id} was not accepted: "
                    f"{response.get('reason', response.get('error', 'unknown'))}"
                )
        except HttpFailure as error:
            if error.status == 401:
                self.stop_event.set()
                self.log("trainer credentials were rejected; stopping")
                return
            if error.status in (403, 404, 409, 410):
                self.log(f"task {task_id} rejected: {error.message}")
                return
            self.log(f"task {task_id} failed: {error}")
            self.fail_task(task_id, str(error))
        except Exception as error:  # noqa: BLE001
            if cancel_event.is_set():
                self.log(f"task {task_id} cancelled")
                return
            self.log(f"task {task_id} failed: {error}")
            self.fail_task(task_id, str(error))
        finally:
            with self.active_lock:
                self.active.pop(task_id, None)
            for path in files:
                path.unlink(missing_ok=True)

    def run(self) -> int:
        try:
            response = request_json(
                self.server, "POST", "/api/nnue/heartbeat", {},
                self.token, timeout=30,
            )
            if response.get("trainer_status") == "pending":
                self.log("trainer is waiting for administrator approval")
                self.pending_logged = True
        except Exception as error:  # noqa: BLE001
            self.log(f"initial heartbeat failed: {error}")
        heartbeat = threading.Thread(
            target=self.heartbeat_loop, name="ttest-nnue-heartbeat", daemon=True
        )
        heartbeat.start()
        try:
            while not self.stop_event.is_set():
                if self.max_tasks is not None and self.done_tasks >= self.max_tasks:
                    break
                try:
                    claim = request_json(
                        self.server, "POST", "/api/nnue/claim", {},
                        self.token, timeout=30,
                    )
                except HttpFailure as error:
                    if error.status == 401:
                        self.log("trainer credentials were rejected; stopping")
                        break
                    if error.status == 403:
                        if error.code == "pending" or "pending approval" in error.message:
                            if not self.pending_logged:
                                self.log("trainer is pending administrator approval; waiting")
                                self.pending_logged = True
                            self.stop_event.wait(max(10, self.retry_seconds))
                            continue
                        self.log(f"trainer rejected: {error.message}; stopping")
                        break
                    self.log(f"claim failed: {error}")
                    self.stop_event.wait(self.retry_seconds)
                    continue
                except Exception as error:  # noqa: BLE001
                    self.log(f"claim failed: {error}")
                    self.stop_event.wait(self.retry_seconds)
                    continue
                task = claim.get("task")
                if not task:
                    wait_seconds = max(1.0, float(claim.get("retry_after_seconds", 10)))
                    self.stop_event.wait(wait_seconds)
                    continue
                self.run_task(claim)
                self.done_tasks += 1
        except KeyboardInterrupt:
            self.log("interrupted; stopping")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            heartbeat.join(timeout=5)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trioxide Test NNUE trainer worker")
    parser.add_argument("--server", required=True, help="server base URL")
    parser.add_argument(
        "--key", "--token", "--invite", dest="key", default="",
        help="worker key from your account page (used for first registration)",
    )
    parser.add_argument("--name", default="", help="trainer display name")
    parser.add_argument("--work-dir", default="~/.ttest-nnue", help="trainer state directory")
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto",
        help="auto uses CUDA when available",
    )
    parser.add_argument(
        "--cpu-fraction", type=float, default=0.0,
        help="fraction of each batch trained on the CPU alongside the GPU",
    )
    parser.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads")
    parser.add_argument("--heartbeat", type=int, default=30, metavar="SECONDS")
    parser.add_argument("--poll-interval", type=int, default=5, metavar="SECONDS")
    parser.add_argument("--train-script", default=None, help="path to nnue_train.py")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--once", action="store_true", help="train one task and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.cpu_fraction < 1.0:
        parser.error("--cpu-fraction must be in [0, 1)")
    if args.once:
        args.max_tasks = 1
    server = args.server.strip().rstrip("/")
    if not (server.startswith("https://") or server.startswith("http://")):
        parser.error("--server must start with https:// or http://")
    try:
        train_path = find_train_script(args.train_script)
        train_lib = load_train_module(train_path)
    except WorkerError as error:
        raise SystemExit(str(error)) from error
    gpu_name = ""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        gpu_name = ""
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    credentials = load_credentials(work_dir, server)
    if credentials is None:
        if not args.key:
            raise SystemExit(
                "no saved trainer credentials; pass --key KEY from your account page "
                "for first registration"
            )
        payload = {
            "name": args.name or socket.gethostname(),
            "device": args.device,
            "gpu_name": gpu_name,
            "version": VERSION,
            "key": args.key,
        }
        try:
            response = request_json(server, "POST", "/api/nnue/register", payload)
        except HttpFailure as error:
            raise SystemExit(f"registration failed: {error}") from error
        except WorkerError as error:
            raise SystemExit(f"registration failed: {error}") from error
        credentials = {
            "server": server,
            "trainer_id": response["trainer_id"],
            "secret": response["secret"],
            "name": payload["name"],
            "device": args.device,
            "gpu_name": gpu_name,
        }
        save_credentials(work_dir, credentials)
        status = response.get("status", "pending")
        print(
            f"[ttest-nnue] registered trainer {credentials['trainer_id']} "
            f"as {credentials['name']} ({args.device}{' ' + gpu_name if gpu_name else ''}), "
            f"status {status}",
            flush=True,
        )
        if status == "pending":
            print(
                "[ttest-nnue] waiting for an administrator to approve this trainer "
                "in the NNUE admin panel",
                flush=True,
            )
    worker = TrainerWorker(server, credentials, args, train_lib)
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
