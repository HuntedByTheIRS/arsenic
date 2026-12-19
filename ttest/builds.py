"""Background engine build manager."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .config import Config, host_target
from .db import Database
from .repo import GitRepo
from .utils import now_ts, sha256_file
from .validation import validate_filename


class BuildManager:
    def __init__(self, config: Config, db: Database, repo: GitRepo) -> None:
        self.config = config
        self.db = db
        self.repo = repo
        self.host = host_target()
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="ttest-build", daemon=True)
        self.thread.start()

    def notify(self) -> None:
        with self.condition:
            self.condition.notify_all()

    def stop(self) -> None:
        self.stop_event.set()
        self.notify()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            row = self.db.claim_queued_build(now_ts())
            if row is None:
                with self.condition:
                    self.condition.wait(timeout=2.0)
                continue
            self._build(row)

    def _build(self, row: dict[str, Any]) -> None:
        build_id = int(row["id"])
        commit = row["commit_sha"]
        target = row["target"]
        if target != self.host:
            self.db.fail_build(
                build_id,
                f"server builds only {self.host}; upload a {target} artifact instead",
                now_ts(),
            )
            return
        work_dir = self.config.data_dir / "worktrees" / f"build-{build_id}"
        try:
            self.repo.worktree_add(work_dir, commit)
            command = list(self.config.build_command)
            environment = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": "/tmp",
                "LANG": "C.UTF-8",
            }
            if self.config.build_image:
                docker = shutil.which("docker")
                if not docker:
                    self.db.fail_build(build_id, "docker CLI is not installed", now_ts())
                    return
                command = [
                    docker, "run", "--rm", "--network", "none",
                    "--security-opt", "no-new-privileges",
                    "--user", f"{os.getuid()}:{os.getgid()}",
                    "-e", "HOME=/tmp", "--tmpfs", "/tmp",
                    "-v", f"{work_dir}:/src:rw", "-w", "/src",
                    self.config.build_image,
                    *command,
                ]
                environment = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": "/tmp",
                }
            proc = subprocess.run(
                command,
                cwd=str(work_dir),
                env=environment,
                capture_output=True,
                text=True,
                timeout=self.config.build_timeout,
                check=False,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                self.db.fail_build(build_id, f"build failed: {tail}", now_ts())
                return
            binary = work_dir / "build" / "arsenic" / "arsenic"
            if not binary.is_file():
                self.db.fail_build(
                    build_id, "build finished without build/arsenic/arsenic", now_ts()
                )
                return
            filename = validate_filename("arsenic")
            relative = Path("builds") / commit / target / filename
            destination = self.config.data_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".part")
            shutil.copy2(binary, temporary)
            temporary.chmod(0o755)
            digest = sha256_file(temporary)
            size = temporary.stat().st_size
            os.replace(temporary, destination)
            self.db.finish_build(
                build_id, filename, relative.as_posix(), digest, size, now_ts()
            )
        except subprocess.TimeoutExpired:
            self.db.fail_build(build_id, "build timed out", now_ts())
        except Exception as error:  # noqa: BLE001
            self.db.fail_build(build_id, str(error), now_ts())
        finally:
            try:
                self.repo.worktree_remove(work_dir)
            except Exception:
                shutil.rmtree(work_dir, ignore_errors=True)
            if self.config.log_level >= 1:
                print(f"[ttest] build #{build_id} finished", file=sys.stderr, flush=True)
