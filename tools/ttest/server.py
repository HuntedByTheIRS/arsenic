#!/usr/bin/env python3
"""Trioxide Test server.

Self-hosted distributed testing for Arsenic and Ratsbane. The server queues
engine-vs-engine tests, builds requested commits, leases game chunks to
workers, aggregates results, runs SPRT, and optionally reports to and merges
GitHub pull requests. It uses only the Python standard library plus
tools/match.py for identical SPRT math.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import html
import http.server
import json
import math
import os
import platform
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

TOOLS_ROOT = Path(__file__).resolve().parent.parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

import match as match_harness  # noqa: E402

TERMINAL_STATUSES = frozenset(
    {"passed", "failed", "inconclusive", "cancelled", "error"}
)
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
TARGET_RE = re.compile(r"^[a-z0-9]+-[a-z0-9]+$")
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
OPTION_NAME_RE = re.compile(r"^[A-Za-z0-9 _.,()+/:-]{1,64}$")
FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
PR_REF_RE = re.compile(r"^refs?/?pull/(\d+)/head$")
TC_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:\+[0-9]+(?:\.[0-9]+)?)?$")

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS invites (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  code_hash TEXT NOT NULL UNIQUE,
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL,
  max_uses INTEGER NOT NULL,
  uses INTEGER NOT NULL DEFAULT 0,
  note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS workers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  secret_hash TEXT NOT NULL UNIQUE,
  target TEXT NOT NULL,
  cpu_count INTEGER NOT NULL,
  concurrency INTEGER NOT NULL,
  version TEXT NOT NULL DEFAULT '',
  ip TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  last_seen REAL NOT NULL,
  chunks_done INTEGER NOT NULL DEFAULT 0,
  games_done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS builds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  commit_sha TEXT NOT NULL,
  target TEXT NOT NULL,
  ref TEXT NOT NULL DEFAULT '',
  filename TEXT NOT NULL DEFAULT '',
  rel_path TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL DEFAULT '',
  size INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'queued',
  error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  built_by TEXT NOT NULL DEFAULT 'server',
  UNIQUE(commit_sha, target)
);
CREATE TABLE IF NOT EXISTS tests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  base_sha TEXT NOT NULL,
  candidate_sha TEXT NOT NULL,
  base_ref TEXT NOT NULL DEFAULT '',
  candidate_ref TEXT NOT NULL DEFAULT '',
  pull_request INTEGER,
  pr_url TEXT NOT NULL DEFAULT '',
  pr_title TEXT NOT NULL DEFAULT '',
  pr_author TEXT NOT NULL DEFAULT '',
  config_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  finish_reason TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  games INTEGER NOT NULL DEFAULT 0,
  wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  losses INTEGER NOT NULL DEFAULT 0,
  llr REAL NOT NULL DEFAULT 0.0,
  last_activity REAL NOT NULL,
  promotion_attempted INTEGER NOT NULL DEFAULT 0,
  promoted_at REAL,
  promotion_note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  test_id INTEGER NOT NULL REFERENCES tests(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  games INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'available',
  worker_id INTEGER,
  lease_expires REAL,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  candidate_wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  baseline_wins INTEGER NOT NULL DEFAULT 0,
  pgn_path TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  UNIQUE(test_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_chunks_test_status ON chunks(test_id, status);
CREATE INDEX IF NOT EXISTS idx_tests_status ON tests(status);
CREATE INDEX IF NOT EXISTS idx_builds_commit_target ON builds(commit_sha, target);
"""


def now_ts() -> float:
    return time.time()


def host_target() -> str:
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


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_target(target: str) -> str:
    target = target.strip().lower()
    if not TARGET_RE.match(target):
        raise ValueError("target must look like linux-x64 or windows-x64")
    return target


def validate_ref(ref: str) -> str:
    ref = ref.strip()
    if not ref or len(ref) > 200 or not REF_RE.match(ref):
        raise ValueError("invalid git ref")
    if ref.startswith("-") or ".." in ref or "@{" in ref:
        raise ValueError("invalid git ref")
    return ref


def validate_commit_sha(sha: str) -> str:
    sha = sha.strip().lower()
    if not SHA_RE.match(sha):
        raise ValueError("commit must be a 40-character hexadecimal SHA")
    return sha


def validate_filename(filename: str) -> str:
    filename = filename.strip()
    if not FILENAME_RE.match(filename) or filename in (".", ".."):
        raise ValueError("invalid artifact filename")
    return filename


def normalize_control(value: str) -> dict[str, Any]:
    text = value.strip()
    if text.startswith("depth:"):
        try:
            depth = int(text.split(":", 1)[1])
        except ValueError as error:
            raise ValueError("depth control must be an integer") from error
        if not 1 <= depth <= 64:
            raise ValueError("depth control must be between 1 and 64")
        return {"depth": depth}
    if text.startswith("movetime:"):
        try:
            millis = int(text.split(":", 1)[1])
        except ValueError as error:
            raise ValueError("movetime control must be an integer") from error
        if not 1 <= millis <= 10_000_000:
            raise ValueError("movetime control is out of range")
        return {"movetime": millis}
    if text.startswith("tc:"):
        tc = text.split(":", 1)[1].strip()
        if not TC_RE.match(tc):
            raise ValueError("tc control must look like 10+0.1")
        return {"tc": tc}
    if text.startswith("match:"):
        return {"match": text.split(":", 1)[1].strip()}
    raise ValueError("control must start with depth:, movetime:, or tc:")


def normalize_options(raw: Any, label: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object of NAME: VALUE strings")
    if len(raw) > 32:
        raise ValueError(f"{label} has too many entries")
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{label} names and values must be strings")
        key = key.strip()
        value = value.strip()
        if not OPTION_NAME_RE.match(key):
            raise ValueError(f"invalid option name in {label}")
        if len(value) > 200 or "\n" in value or "\r" in value:
            raise ValueError(f"invalid option value in {label}")
        result[key] = value
    return result


def normalize_test_config(raw: dict[str, Any], config: "Config") -> dict[str, Any]:
    control_source = raw.get("time_control", raw.get("control"))
    if control_source is None:
        control_source = config.default_control
    if isinstance(control_source, str):
        control = normalize_control(control_source)
    elif isinstance(control_source, dict):
        control = normalize_control_dict(control_source)
    else:
        raise ValueError("time_control must be a string or object")
    options = normalize_options(raw.get("options"), "options")
    a_options = normalize_options(raw.get("a_options"), "a_options")
    b_options = normalize_options(raw.get("b_options"), "b_options")

    sprt_raw = raw.get("sprt") if isinstance(raw.get("sprt"), dict) else {}
    try:
        elo0 = float(
            sprt_raw.get("elo0", raw.get("elo0", config.default_elo0))
        )
        elo1 = float(
            sprt_raw.get("elo1", raw.get("elo1", config.default_elo1))
        )
        alpha = float(
            sprt_raw.get("alpha", raw.get("alpha", config.default_alpha))
        )
        beta = float(sprt_raw.get("beta", raw.get("beta", config.default_beta)))
    except (TypeError, ValueError) as error:
        raise ValueError("SPRT bounds and rates must be numbers") from error
    if not (math.isfinite(elo0) and math.isfinite(elo1)) or elo0 >= elo1:
        raise ValueError("SPRT requires finite elo0 < elo1")
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
        raise ValueError("SPRT alpha and beta must be between 0 and 1")

    try:
        max_games = int(raw.get("max_games", config.default_max_games))
        chunk_games = int(raw.get("chunk_games", config.default_chunk_games))
    except (TypeError, ValueError) as error:
        raise ValueError("max_games and chunk_games must be integers") from error
    if not 2 <= max_games <= 100_000:
        raise ValueError("max_games must be between 2 and 100000")
    if not 1 <= chunk_games <= 1000:
        raise ValueError("chunk_games must be between 1 and 1000")
    if chunk_games > max_games:
        chunk_games = max_games
    return {
        "control": control,
        "options": options,
        "a_options": a_options,
        "b_options": b_options,
        "sprt": {
            "elo0": elo0,
            "elo1": elo1,
            "alpha": alpha,
            "beta": beta,
        },
        "max_games": max_games,
        "chunk_games": chunk_games,
    }


def normalize_control_dict(raw: dict[str, Any]) -> dict[str, Any]:
    if set(raw.keys()) == {"depth"}:
        depth = int(raw["depth"])
        if not 1 <= depth <= 64:
            raise ValueError("depth control must be between 1 and 64")
        return {"depth": depth}
    if set(raw.keys()) == {"movetime"}:
        millis = int(raw["movetime"])
        if not 1 <= millis <= 10_000_000:
            raise ValueError("movetime control is out of range")
        return {"movetime": millis}
    if set(raw.keys()) == {"tc"}:
        tc = str(raw["tc"]).strip()
        if not TC_RE.match(tc):
            raise ValueError("tc control must look like 10+0.1")
        return {"tc": tc}
    raise ValueError("control object must have depth, movetime, or tc")


def sprt_state(
    sprt_config: dict[str, Any], wins: int, draws: int, losses: int
) -> dict[str, Any]:
    sprt = match_harness.Sprt(
        float(sprt_config["elo0"]),
        float(sprt_config["elo1"]),
        float(sprt_config["alpha"]),
        float(sprt_config["beta"]),
    )
    win_term = sprt._win_term
    loss_term = sprt._loss_term
    llr = (
        wins * win_term
        + draws * 0.5 * (win_term + loss_term)
        + losses * loss_term
    )
    if llr >= sprt.upper:
        decision = "accept_h1"
    elif llr <= sprt.lower:
        decision = "accept_h0"
    else:
        decision = "continue"
    return {
        "llr": llr,
        "lower": sprt.lower,
        "upper": sprt.upper,
        "decision": decision,
        "games": wins + draws + losses,
    }


def format_time_ago(timestamp: float | None) -> str:
    if timestamp is None:
        return "never"
    delta = max(0, int(now_ts() - timestamp))
    if delta < 60:
        return f"{delta}s ago"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def safe_http_url(value: str) -> str | None:
    if value.startswith("https://") or value.startswith("http://"):
        return value
    return None


@dataclasses.dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8180
    data_dir: Path = Path("/opt/ttest/data")
    repo: Path = Path("/opt/ttest/arsenic")
    repo_url: str = "https://github.com/HuntedByTheIRS/arsenic.git"
    public_url: str = "https://ttest.spectoria.dev"
    admin_token: str = ""
    github_secret: str = ""
    github_token: str = ""
    github_repo: str = "HuntedByTheIRS/arsenic"
    github_label: str = "ttest"
    auto_promote: bool = True
    merge_method: str = "merge"
    trust_proxy: bool = True
    open_registration: bool = False
    build_targets: tuple[str, ...] = ()
    auto_build_targets: tuple[str, ...] = ()
    lease_seconds: int = 3600
    heartbeat_seconds: int = 30
    default_control: str = "depth:5"
    default_max_games: int = 2000
    default_chunk_games: int = 20
    default_elo0: float = 0.0
    default_elo1: float = 5.0
    default_alpha: float = 0.05
    default_beta: float = 0.05
    request_body_limit: int = 1_000_000
    result_body_limit: int = 6_000_000
    build_upload_limit: int = 64 * 1024 * 1024
    rate_limit_per_minute: int = 180
    registration_limit_per_hour: int = 8
    build_timeout: int = 1200
    max_chunk_attempts: int = 3
    online_window_seconds: int = 180
    build_command: tuple[str, ...] = ("./build.sh", "--release", "arsenic")
    build_image: str = ""
    start_background: bool = True
    log_level: int = 1


class RateLimiter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.windows: dict[tuple[str, int], int] = {}

    def allow(self, key: str, limit: int, window_seconds: float) -> bool:
        now = time.monotonic()
        bucket = int(now // window_seconds)
        map_key = (key, bucket)
        with self.lock:
            count = self.windows.get(map_key, 0) + 1
            self.windows[map_key] = count
            if len(self.windows) > 20_000:
                cutoff = int((now - 2 * window_seconds) // window_seconds)
                self.windows = {
                    item: value
                    for item, value in self.windows.items()
                    if item[1] >= cutoff
                }
        return count <= limit


class GitError(RuntimeError):
    pass


class GitRepo:
    def __init__(self, path: Path, url: str = "") -> None:
        self.path = path
        self.url = url
        self.lock = threading.Lock()
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / ".git").exists():
            if not url:
                raise GitError(f"no git repository at {self.path} and no repo url")
            if any(self.path.iterdir()):
                raise GitError(f"{self.path} is not an empty directory or git repo")
            self._run_raw(
                ["git", "clone", "--no-tags", url, str(self.path)],
                cwd=self.path.parent,
                timeout=600,
            )

    def _run_raw(
        self, argv: list[str], cwd: Path | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                argv,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise GitError(f"git command timed out: {' '.join(argv[:3])}") from error

    def _git(self, args: list[str], timeout: int = 120) -> str:
        proc = self._run_raw(
            ["git", "-C", str(self.path), *args], timeout=timeout
        )
        if proc.returncode != 0:
            message = (proc.stderr or proc.stdout).strip().splitlines()
            raise GitError(message[-1] if message else "git failed")
        return proc.stdout.strip()

    def _rev_parse(self, ref: str) -> str | None:
        proc = self._run_raw(
            ["git", "-C", str(self.path), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            timeout=30,
        )
        if proc.returncode != 0:
            return None
        value = proc.stdout.strip().lower()
        return value if SHA_RE.match(value) else None

    def resolve_ref(self, ref: str) -> str:
        ref = validate_ref(ref)
        with self.lock:
            if SHA_RE.match(ref.lower()):
                sha = self._rev_parse(ref)
                if sha is None:
                    self._run_raw(
                        ["git", "-C", str(self.path), "fetch", "--no-tags", "origin", ref],
                        timeout=120,
                    )
                    sha = self._rev_parse(ref)
                if sha:
                    return sha
                raise GitError(f"commit {ref} is not available in the repository")
            pr_match = PR_REF_RE.match(ref)
            if pr_match:
                number = pr_match.group(1)
                remote = f"refs/remotes/ttest/pr/{number}"
                proc = self._run_raw(
                    [
                        "git", "-C", str(self.path), "fetch", "--no-tags", "origin",
                        f"refs/pull/{number}/head:{remote}",
                    ],
                    timeout=180,
                )
                if proc.returncode != 0:
                    message = (proc.stderr or proc.stdout).strip().splitlines()
                    raise GitError(message[-1] if message else "fetch of pull ref failed")
                sha = self._rev_parse(remote)
                if sha:
                    return sha
                raise GitError(f"pull request ref {ref} did not resolve")
            remote = f"refs/remotes/ttest/heads/{ref}"
            proc = self._run_raw(
                [
                    "git", "-C", str(self.path), "fetch", "--no-tags", "origin",
                    f"refs/heads/{ref}:{remote}",
                ],
                timeout=180,
            )
            if proc.returncode != 0:
                # Maybe ref is a tag or a full ref name; try a direct fetch.
                proc = self._run_raw(
                    ["git", "-C", str(self.path), "fetch", "--no-tags", "origin", ref],
                    timeout=180,
                )
            if proc.returncode == 0:
                sha = self._rev_parse(remote) or self._rev_parse("FETCH_HEAD")
                if sha:
                    return sha
            sha = self._rev_parse(ref)
            if sha:
                return sha
            raise GitError(f"ref {ref} was not found")

    def worktree_add(self, directory: Path, sha: str) -> None:
        with self.lock:
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=True)
            directory.parent.mkdir(parents=True, exist_ok=True)
            self._git(["worktree", "add", "--detach", str(directory), sha], timeout=180)

    def worktree_remove(self, directory: Path) -> None:
        with self.lock:
            self._run_raw(
                ["git", "-C", str(self.path), "worktree", "remove", "--force", str(directory)],
                timeout=120,
            )
            self._run_raw(
                ["git", "-C", str(self.path), "worktree", "prune"], timeout=60
            )


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(path), check_same_thread=False, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def create_invite(
        self, code_hash: str, max_uses: int, expires_at: float, note: str, now: float
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO invites(code_hash, created_at, expires_at, max_uses, note) "
                "VALUES (?, ?, ?, ?, ?)",
                (code_hash, now, expires_at, max_uses, note),
            )
            return int(cursor.lastrowid)

    def consume_invite(self, code_hash: str, now: float) -> bool:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT id, max_uses, uses, expires_at FROM invites WHERE code_hash = ?",
                (code_hash,),
            ).fetchone()
            if row is None or row["expires_at"] <= now or row["uses"] >= row["max_uses"]:
                return False
            self.conn.execute(
                "UPDATE invites SET uses = uses + 1 WHERE id = ?", (row["id"],)
            )
            return True

    def create_worker(
        self,
        name: str,
        secret_hash: str,
        target: str,
        cpu_count: int,
        concurrency: int,
        version: str,
        ip: str,
        now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO workers(name, secret_hash, target, cpu_count, concurrency, "
                "version, ip, created_at, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, secret_hash, target, cpu_count, concurrency, version, ip, now, now),
            )
            return int(cursor.lastrowid)

    def worker_by_secret_hash(self, secret_hash: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM workers WHERE secret_hash = ?", (secret_hash,)
            ).fetchone()
            return self._dict(row)

    def worker_by_id(self, worker_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM workers WHERE id = ?", (worker_id,)
            ).fetchone()
            return self._dict(row)

    def touch_worker(self, worker_id: int, now: float, ip: str | None = None) -> None:
        with self.lock, self.conn:
            if ip is not None:
                self.conn.execute(
                    "UPDATE workers SET last_seen = ?, ip = ? WHERE id = ?",
                    (now, ip, worker_id),
                )
            else:
                self.conn.execute(
                    "UPDATE workers SET last_seen = ? WHERE id = ?", (now, worker_id)
                )

    def list_workers(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, name, target, cpu_count, concurrency, version, created_at, "
                "last_seen, chunks_done, games_done FROM workers "
                "ORDER BY last_seen DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def ensure_build(self, commit_sha: str, target: str, ref: str, now: float) -> str:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT id, status FROM builds WHERE commit_sha = ? AND target = ?",
                (commit_sha, target),
            ).fetchone()
            if row is not None:
                if row["status"] == "ready":
                    return "ready"
                if row["status"] in ("queued", "building"):
                    return row["status"]
                self.conn.execute(
                    "UPDATE builds SET status = 'queued', error = '', updated_at = ?, ref = ? "
                    "WHERE id = ?",
                    (now, ref, row["id"]),
                )
                return "queued"
            self.conn.execute(
                "INSERT INTO builds(commit_sha, target, ref, status, created_at, updated_at) "
                "VALUES (?, ?, ?, 'queued', ?, ?)",
                (commit_sha, target, ref, now, now),
            )
            return "queued"

    def claim_queued_build(self, now: float) -> dict[str, Any] | None:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT * FROM builds WHERE status = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            self.conn.execute(
                "UPDATE builds SET status = 'building', updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            return dict(row)

    def finish_build(
        self,
        build_id: int,
        filename: str,
        rel_path: str,
        digest: str,
        size: int,
        now: float,
        built_by: str = "server",
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE builds SET filename = ?, rel_path = ?, sha256 = ?, size = ?, "
                "status = 'ready', error = '', updated_at = ?, built_by = ? WHERE id = ?",
                (filename, rel_path, digest, size, now, built_by, build_id),
            )

    def fail_build(self, build_id: int, error: str, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE builds SET status = 'error', error = ?, updated_at = ? WHERE id = ?",
                (error[:2000], now, build_id),
            )

    def upsert_uploaded_build(
        self,
        commit_sha: str,
        target: str,
        filename: str,
        rel_path: str,
        digest: str,
        size: int,
        now: float,
    ) -> int:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT id FROM builds WHERE commit_sha = ? AND target = ?",
                (commit_sha, target),
            ).fetchone()
            if row is not None:
                self.conn.execute(
                    "UPDATE builds SET filename = ?, rel_path = ?, sha256 = ?, size = ?, "
                    "status = 'ready', error = '', updated_at = ?, built_by = 'upload' "
                    "WHERE id = ?",
                    (filename, rel_path, digest, size, now, row["id"]),
                )
                return int(row["id"])
            cursor = self.conn.execute(
                "INSERT INTO builds(commit_sha, target, filename, rel_path, sha256, size, "
                "status, created_at, updated_at, built_by) "
                "VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, 'upload')",
                (commit_sha, target, filename, rel_path, digest, size, now, now),
            )
            return int(cursor.lastrowid)

    def build_by_id(self, build_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM builds WHERE id = ?", (build_id,)
            ).fetchone()
            return self._dict(row)

    def ready_build(self, commit_sha: str, target: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM builds WHERE commit_sha = ? AND target = ? AND status = 'ready'",
                (commit_sha, target),
            ).fetchone()
            return self._dict(row)

    def builds_for_commits(
        self, commits: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        if not commits:
            return []
        placeholders = ",".join("?" for _ in commits)
        with self.lock:
            rows = self.conn.execute(
                f"SELECT * FROM builds WHERE commit_sha IN ({placeholders}) "
                "ORDER BY commit_sha, target",
                commits,
            ).fetchall()
            return [dict(row) for row in rows]

    def list_builds(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, commit_sha, target, status, filename, sha256, size, "
                "created_at, updated_at, built_by, error FROM builds "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def create_test(self, fields: dict[str, Any], now: float) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO tests(name, base_sha, candidate_sha, base_ref, candidate_ref, "
                "pull_request, pr_url, pr_title, pr_author, config_json, status, created_at, "
                "last_activity) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (
                    fields["name"],
                    fields["base_sha"],
                    fields["candidate_sha"],
                    fields.get("base_ref", ""),
                    fields.get("candidate_ref", ""),
                    fields.get("pull_request"),
                    fields.get("pr_url", ""),
                    fields.get("pr_title", ""),
                    fields.get("pr_author", ""),
                    json.dumps(fields["config"], sort_keys=True),
                    now,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_test(self, test_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM tests WHERE id = ?", (test_id,)
            ).fetchone()
            return self._dict(row)

    def list_tests(
        self, active_only: bool = False, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self.lock:
            if active_only:
                rows = self.conn.execute(
                    "SELECT * FROM tests WHERE status NOT IN "
                    "('passed','failed','inconclusive','cancelled','error') "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM tests ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(row) for row in rows]

    def active_tests_for_pr(self, pull_request: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM tests WHERE pull_request = ? AND status NOT IN "
                "('passed','failed','inconclusive','cancelled','error')",
                (pull_request,),
            ).fetchall()
            return [dict(row) for row in rows]

    def cancel_test(self, test_id: int, reason: str, now: float) -> dict[str, Any] | None:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT * FROM tests WHERE id = ?", (test_id,)
            ).fetchone()
            if row is None:
                return None
            if row["status"] not in TERMINAL_STATUSES:
                self.conn.execute(
                    "UPDATE tests SET status = 'cancelled', finish_reason = ?, "
                    "finished_at = ?, last_activity = ? WHERE id = ?",
                    (reason[:500], now, now, test_id),
                )
                self.conn.execute(
                    "UPDATE chunks SET status = 'cancelled' "
                    "WHERE test_id = ? AND status IN ('available','leased')",
                    (test_id,),
                )
            return self.get_test(test_id)

    def claim_chunk(
        self,
        worker_id: int,
        target: str,
        lease_seconds: int,
        max_attempts: int,
        now: float,
    ) -> dict[str, Any] | None:
        with self.lock, self.conn:
            expired = self.conn.execute(
                "SELECT id, attempts FROM chunks WHERE status = 'leased' "
                "AND lease_expires IS NOT NULL AND lease_expires < ?",
                (now,),
            ).fetchall()
            for item in expired:
                attempts = int(item["attempts"]) + 1
                if attempts >= max_attempts:
                    self.conn.execute(
                        "UPDATE chunks SET status = 'failed', worker_id = NULL, "
                        "lease_expires = NULL, attempts = ?, error = 'lease expired' "
                        "WHERE id = ?",
                        (attempts, item["id"]),
                    )
                else:
                    self.conn.execute(
                        "UPDATE chunks SET status = 'available', worker_id = NULL, "
                        "lease_expires = NULL, attempts = ? WHERE id = ?",
                        (attempts, item["id"]),
                    )

            tests = self.conn.execute(
                "SELECT * FROM tests WHERE status IN ('pending','running') "
                "ORDER BY last_activity ASC, id ASC"
            ).fetchall()
            for test_row in tests:
                test = dict(test_row)
                base_build = self.ready_build(test["base_sha"], target)
                candidate_build = self.ready_build(test["candidate_sha"], target)
                if base_build is None or candidate_build is None:
                    continue
                config = json.loads(test["config_json"])
                chunk_row = self.conn.execute(
                    "SELECT * FROM chunks WHERE test_id = ? AND status = 'available' "
                    "ORDER BY idx LIMIT 1",
                    (test["id"],),
                ).fetchone()
                if chunk_row is None:
                    totals = self.conn.execute(
                        "SELECT COUNT(*) AS count, COALESCE(SUM(games), 0) AS assigned "
                        "FROM chunks WHERE test_id = ? AND status NOT IN ('failed','cancelled')",
                        (test["id"],),
                    ).fetchone()
                    assigned = int(totals["assigned"])
                    max_games = int(config["max_games"])
                    if assigned >= max_games:
                        continue
                    chunk_games = min(int(config["chunk_games"]), max_games - assigned)
                    next_index = int(totals["count"])
                    seed = int.from_bytes(secrets.token_bytes(4), "big") & 0x7FFFFFFF
                    cursor = self.conn.execute(
                        "INSERT INTO chunks(test_id, idx, games, seed, status, worker_id, "
                        "lease_expires, created_at, started_at) "
                        "VALUES (?, ?, ?, ?, 'leased', ?, ?, ?, ?)",
                        (
                            test["id"], next_index, chunk_games, seed, worker_id,
                            now + lease_seconds, now, now,
                        ),
                    )
                    chunk_id = int(cursor.lastrowid)
                    chunk_row = self.conn.execute(
                        "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
                    ).fetchone()
                else:
                    self.conn.execute(
                        "UPDATE chunks SET status = 'leased', worker_id = ?, "
                        "lease_expires = ?, started_at = ?, error = '' WHERE id = ?",
                        (worker_id, now + lease_seconds, now, chunk_row["id"]),
                    )
                    chunk_row = self.conn.execute(
                        "SELECT * FROM chunks WHERE id = ?", (chunk_row["id"],)
                    ).fetchone()
                self.conn.execute(
                    "UPDATE tests SET status = CASE WHEN status = 'pending' THEN 'running' "
                    "ELSE status END, started_at = COALESCE(started_at, ?), "
                    "last_activity = ? WHERE id = ?",
                    (now, now, test["id"]),
                )
                test = dict(
                    self.conn.execute(
                        "SELECT * FROM tests WHERE id = ?", (test["id"],)
                    ).fetchone()
                )
                return {
                    "chunk": dict(chunk_row),
                    "test": test,
                    "config": config,
                    "builds": {
                        "candidate": candidate_build,
                        "baseline": base_build,
                    },
                }
            return None

    def heartbeat_chunk(
        self, chunk_id: int, worker_id: int, lease_seconds: int, now: float
    ) -> dict[str, Any]:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                return {"ok": False, "http": 404, "error": "chunk not found"}
            chunk = dict(row)
            if chunk["worker_id"] != worker_id:
                return {"ok": False, "http": 409, "error": "chunk belongs to another worker"}
            if chunk["status"] == "done":
                return {"ok": True, "cancel": True, "reason": "chunk already done"}
            if chunk["status"] == "cancelled":
                return {"ok": True, "cancel": True, "reason": "cancelled"}
            if chunk["status"] != "leased":
                return {"ok": False, "http": 409, "error": "chunk is not leased"}
            test = self.get_test(int(chunk["test_id"]))
            if test is None:
                return {"ok": False, "http": 404, "error": "test not found"}
            if test["status"] in TERMINAL_STATUSES:
                with self.lock, self.conn:
                    self.conn.execute(
                        "UPDATE chunks SET status = 'cancelled' WHERE id = ?", (chunk_id,)
                    )
                return {"ok": True, "cancel": True, "reason": "test finished"}
            with self.lock, self.conn:
                self.conn.execute(
                    "UPDATE chunks SET lease_expires = ? WHERE id = ?",
                    (now + lease_seconds, chunk_id),
                )
            return {"ok": True, "cancel": False}

    def fail_chunk(
        self,
        chunk_id: int,
        worker_id: int,
        error: str,
        max_attempts: int,
        now: float,
    ) -> dict[str, Any]:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                return {"ok": False, "http": 404, "error": "chunk not found"}
            chunk = dict(row)
            if chunk["worker_id"] != worker_id:
                return {"ok": False, "http": 409, "error": "chunk belongs to another worker"}
            if chunk["status"] != "leased":
                return {"ok": True, "accepted": False, "reason": chunk["status"]}
            attempts = int(chunk["attempts"]) + 1
            status = "failed" if attempts >= max_attempts else "available"
            self.conn.execute(
                "UPDATE chunks SET status = ?, worker_id = NULL, lease_expires = NULL, "
                "attempts = ?, error = ?, finished_at = ? WHERE id = ?",
                (
                    status,
                    attempts,
                    error[:1000],
                    now if status == "failed" else None,
                    chunk_id,
                ),
            )
            return {"ok": True, "accepted": True, "status": status, "attempts": attempts}

    def submit_chunk_result(
        self,
        chunk_id: int,
        worker_id: int,
        wins: int,
        draws: int,
        losses: int,
        pgn_rel: str,
        now: float,
    ) -> dict[str, Any]:
        games = wins + draws + losses
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                return {"ok": False, "http": 404, "error": "chunk not found"}
            chunk = dict(row)
            if chunk["status"] == "cancelled":
                return {"ok": True, "accepted": False, "reason": "cancelled"}
            if chunk["status"] == "done":
                return {"ok": False, "http": 409, "error": "chunk already finished"}
            if chunk["status"] != "leased" or chunk["worker_id"] != worker_id:
                return {"ok": False, "http": 409, "error": "chunk is not leased to this worker"}
            test = self.get_test(int(chunk["test_id"]))
            if test is None:
                return {"ok": False, "http": 404, "error": "test not found"}
            if test["status"] in TERMINAL_STATUSES:
                self.conn.execute(
                    "UPDATE chunks SET status = 'cancelled' WHERE id = ?", (chunk_id,)
                )
                return {
                    "ok": True,
                    "accepted": False,
                    "reason": "test_finished",
                    "test_status": test["status"],
                }
            if games != int(chunk["games"]):
                return {
                    "ok": False,
                    "http": 400,
                    "error": f"expected {chunk['games']} games, got {games}",
                }
            self.conn.execute(
                "UPDATE chunks SET status = 'done', finished_at = ?, candidate_wins = ?, "
                "draws = ?, baseline_wins = ?, pgn_path = ?, error = '' WHERE id = ?",
                (now, wins, draws, losses, pgn_rel, chunk_id),
            )
            self.conn.execute(
                "UPDATE workers SET chunks_done = chunks_done + 1, "
                "games_done = games_done + ? WHERE id = ?",
                (games, worker_id),
            )
            total_wins = int(test["wins"]) + wins
            total_draws = int(test["draws"]) + draws
            total_losses = int(test["losses"]) + losses
            total_games = total_wins + total_draws + total_losses
            config = json.loads(test["config_json"])
            state = sprt_state(config["sprt"], total_wins, total_draws, total_losses)
            new_status = "running"
            finish_reason = test["finish_reason"]
            finished_at = test["finished_at"]
            if state["decision"] == "accept_h1":
                new_status = "passed"
                finish_reason = "sprt_accept_h1"
                finished_at = now
            elif state["decision"] == "accept_h0":
                new_status = "failed"
                finish_reason = "sprt_accept_h0"
                finished_at = now
            elif total_games >= int(config["max_games"]):
                new_status = "inconclusive"
                finish_reason = "max_games"
                finished_at = now
            self.conn.execute(
                "UPDATE tests SET games = ?, wins = ?, draws = ?, losses = ?, llr = ?, "
                "status = ?, finish_reason = ?, finished_at = ?, last_activity = ?, "
                "started_at = COALESCE(started_at, ?) WHERE id = ?",
                (
                    total_games,
                    total_wins,
                    total_draws,
                    total_losses,
                    state["llr"],
                    new_status,
                    finish_reason,
                    finished_at,
                    now,
                    now,
                    test["id"],
                ),
            )
            if new_status in TERMINAL_STATUSES:
                self.conn.execute(
                    "UPDATE chunks SET status = 'cancelled' WHERE test_id = ? "
                    "AND status IN ('available','leased')",
                    (test["id"],),
                )
            updated = self.get_test(int(test["id"]))
            return {
                "ok": True,
                "accepted": True,
                "chunk_id": chunk_id,
                "test": updated,
                "finished": new_status in TERMINAL_STATUSES,
                "previous_status": test["status"],
            }

    def mark_promotion_attempt(self, test_id: int, now: float) -> bool:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT promotion_attempted FROM tests WHERE id = ?", (test_id,)
            ).fetchone()
            if row is None or int(row["promotion_attempted"]) != 0:
                return False
            self.conn.execute(
                "UPDATE tests SET promotion_attempted = 1, last_activity = ? WHERE id = ?",
                (now, test_id),
            )
            return True

    def set_promotion_result(
        self, test_id: int, promoted: bool, note: str, now: float
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE tests SET promoted_at = ?, promotion_note = ?, last_activity = ? "
                "WHERE id = ?",
                (now if promoted else None, note[:1000], now, test_id),
            )

    def test_chunks(self, test_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT c.*, w.name AS worker_name FROM chunks c "
                "LEFT JOIN workers w ON w.id = c.worker_id WHERE c.test_id = ? "
                "ORDER BY c.idx",
                (test_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def chunk_by_id(self, chunk_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            return self._dict(row)

    def chunk_for_pgn(self, test_id: int, chunk_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND test_id = ?",
                (chunk_id, test_id),
            ).fetchone()
            return self._dict(row)

    def counts(self) -> dict[str, int]:
        with self.lock:
            tests = self.conn.execute(
                "SELECT COUNT(*) AS n FROM tests"
            ).fetchone()["n"]
            active = self.conn.execute(
                "SELECT COUNT(*) AS n FROM tests WHERE status NOT IN "
                "('passed','failed','inconclusive','cancelled','error')"
            ).fetchone()["n"]
            workers = self.conn.execute(
                "SELECT COUNT(*) AS n FROM workers"
            ).fetchone()["n"]
            games = self.conn.execute(
                "SELECT COALESCE(SUM(games), 0) AS n FROM tests"
            ).fetchone()["n"]
        return {
            "tests": int(tests),
            "active_tests": int(active),
            "workers": int(workers),
            "games": int(games),
        }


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
                "PATH": os.environ.get(
                    "PATH", "/usr/local/bin:/usr/bin:/bin"
                ),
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
                self.db.fail_build(build_id, "build finished without build/arsenic/arsenic", now_ts())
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


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(
        self, token: str, repo: str, timeout: float = 5.0,
        api: str = "https://api.github.com",
    ) -> None:
        self.token = token
        self.repo = repo
        self.timeout = timeout
        self.api = api.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.repo)

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | list[Any] | None:
        if not self.enabled:
            return None
        url = f"{self.api}/repos/{self.repo}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Authorization", f"Bearer {self.token}")
        request.add_header("Accept", "application/vnd.github+json")
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        request.add_header("User-Agent", "TrioxideTest/1.0")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                if not body:
                    return None
                return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read(2000).decode("utf-8", "replace") if error.fp else ""
            raise GitHubError(
                f"GitHub {method} {path} returned {error.code}: {detail}"
            ) from error
        except Exception as error:  # noqa: BLE001
            raise GitHubError(f"GitHub {method} {path} failed: {error}") from error

    def update_status(
        self, sha: str, state: str, description: str, target_url: str,
        context: str = "ttest",
    ) -> None:
        self._request(
            "POST",
            f"/statuses/{sha}",
            {
                "state": state,
                "description": description[:140],
                "target_url": target_url,
                "context": context,
            },
        )

    def comment(self, number: int, body: str) -> None:
        self._request("POST", f"/issues/{number}/comments", {"body": body})

    def merge(self, number: int, method: str = "merge") -> None:
        self._request(
            "PUT",
            f"/pulls/{number}/merge",
            {
                "merge_method": method,
                "commit_title": "Merge via Trioxide Test",
            },
        )


class App:
    def __init__(
        self,
        config: Config,
        db: Database | None = None,
        repo: GitRepo | None = None,
        github: GitHubClient | None = None,
        build_manager: BuildManager | None = None,
    ) -> None:
        self.config = config
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        (self.config.data_dir / "pgns").mkdir(parents=True, exist_ok=True)
        self.db = db or Database(config.data_dir / "ttest.sqlite3")
        self.repo = repo or GitRepo(config.repo, config.repo_url)
        self.github = github or GitHubClient(
            config.github_token, config.github_repo
        )
        self.builds = build_manager or BuildManager(config, self.db, self.repo)
        self.rate = RateLimiter()
        self.auto_targets = tuple(
            validate_target(item)
            for item in (
                config.auto_build_targets
                or config.build_targets
                or (host_target(),)
            )
        )
        if config.start_background:
            self.builds.start()

    def close(self) -> None:
        self.builds.stop()
        self.db.close()

    def target(self) -> str:
        return host_target()

    def public_test_url(self, test_id: int) -> str:
        return f"{self.config.public_url.rstrip('/')}/test/{test_id}"

    def note(self, message: str) -> None:
        if self.config.log_level >= 1:
            print(f"[ttest] {message}", file=sys.stderr, flush=True)

    def client_ip(self, handler: http.server.BaseHTTPRequestHandler) -> str:
        if self.config.trust_proxy:
            header = handler.headers.get("CF-Connecting-IP", "").strip()
            if header and len(header) <= 64:
                return header
            forwarded = handler.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            if forwarded and len(forwarded) <= 64:
                return forwarded
        return handler.client_address[0] if handler.client_address else "unknown"

    def admin_ok(self, token: str) -> bool:
        configured = self.config.admin_token
        if not configured or not token:
            return False
        return hmac.compare_digest(configured.encode(), token.encode())

    def worker_from_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        return self.db.worker_by_secret_hash(sha256_hex(token.encode("utf-8")))

    def register_worker(
        self, payload: dict[str, Any], ip: str, now: float
    ) -> dict[str, Any]:
        name = str(payload.get("name", "")).strip()[:64] or "worker"
        if "\n" in name or "\r" in name:
            raise ValueError("invalid worker name")
        target = validate_target(str(payload.get("target", "")))
        try:
            cpu_count = int(payload.get("cpu_count", 1))
            concurrency = int(payload.get("concurrency", 1))
        except (TypeError, ValueError) as error:
            raise ValueError("cpu_count and concurrency must be integers") from error
        if not 1 <= cpu_count <= 1024 or not 1 <= concurrency <= 64:
            raise ValueError("cpu_count or concurrency out of range")
        version = str(payload.get("version", ""))[:32]
        invite = str(payload.get("invite", "")).strip()
        if invite:
            if not self.db.consume_invite(sha256_hex(invite.encode("utf-8")), now):
                raise PermissionError("invite code is invalid or used up")
        elif not self.config.open_registration:
            raise PermissionError("an invite code is required")
        secret = secrets.token_urlsafe(32)
        worker_id = self.db.create_worker(
            name, sha256_hex(secret.encode("utf-8")), target, cpu_count,
            concurrency, version, ip, now,
        )
        return {
            "worker_id": worker_id,
            "secret": secret,
            "heartbeat_seconds": self.config.heartbeat_seconds,
            "server_time": now,
        }

    def create_test(self, params: dict[str, Any], actor: str = "admin") -> dict[str, Any]:
        config = normalize_test_config(params, self.config)
        base_ref = validate_ref(str(params.get("base_ref", params.get("base", "main"))))
        candidate_ref_raw = params.get("candidate_ref", params.get("candidate"))
        if candidate_ref_raw is None or not str(candidate_ref_raw).strip():
            raise ValueError("candidate_ref is required")
        candidate_ref = validate_ref(str(candidate_ref_raw))
        base_sha = self.repo.resolve_ref(base_ref)
        candidate_sha = self.repo.resolve_ref(candidate_ref)
        if not SHA_RE.match(base_sha) or not SHA_RE.match(candidate_sha):
            raise GitError("resolved commit is not a 40-character SHA")
        pull_request = params.get("pull_request")
        if pull_request is not None:
            try:
                pull_request = int(pull_request)
            except (TypeError, ValueError) as error:
                raise ValueError("pull_request must be an integer") from error
            if pull_request <= 0:
                raise ValueError("pull_request must be positive")
        name = str(params.get("name", "")).strip()
        if not name:
            name = f"{candidate_ref} vs {base_ref}"
        name = " ".join(name.split())[:200]
        pr_url = str(params.get("pr_url", "")).strip()[:300]
        if pr_url and safe_http_url(pr_url) is None:
            pr_url = ""
        if not pr_url and pull_request is not None:
            pr_url = f"https://github.com/{self.config.github_repo}/pull/{pull_request}"
        pr_title = " ".join(str(params.get("pr_title", "")).split())[:200]
        pr_author = str(params.get("pr_author", "")).strip()[:64]
        now = now_ts()
        fields = {
            "name": name,
            "base_sha": base_sha,
            "candidate_sha": candidate_sha,
            "base_ref": base_ref,
            "candidate_ref": candidate_ref,
            "pull_request": pull_request,
            "pr_url": pr_url,
            "pr_title": pr_title,
            "pr_author": pr_author,
            "config": config,
        }
        test_id = self.db.create_test(fields, now)
        for commit, ref in ((base_sha, base_ref), (candidate_sha, candidate_ref)):
            for target in self.auto_targets:
                self.db.ensure_build(commit, target, ref, now)
        self.builds.notify()
        test = self.db.get_test(test_id)
        self.notify_test_created(test)
        return test

    def notify_test_created(self, test: dict[str, Any] | None) -> None:
        if test is None or test.get("pull_request") is None or not self.github.enabled:
            return
        try:
            number = int(test["pull_request"])
            url = self.public_test_url(int(test["id"]))
            config = json.loads(test["config_json"])
            self.github.update_status(
                test["candidate_sha"], "pending",
                f"Trioxide Test #{test['id']} queued", url,
            )
            self.github.comment(
                number,
                f"Trioxide Test #{test['id']} started for {test['candidate_sha'][:12]} "
                f"against {test['base_sha'][:12]}.\n\n"
                f"Control: `{config['control']}` | SPRT {config['sprt']['elo0']:g} to "
                f"{config['sprt']['elo1']:g} | max {config['max_games']} games\n\n"
                f"{url}",
            )
        except Exception as error:  # noqa: BLE001
            self.note(f"GitHub notification failed on test create: {error}")

    def notify_test_finished(self, test: dict[str, Any] | None) -> None:
        if test is None or test.get("pull_request") is None or not self.github.enabled:
            return
        try:
            number = int(test["pull_request"])
            url = self.public_test_url(int(test["id"]))
            config = json.loads(test["config_json"])
            status = test["status"]
            if status == "passed":
                state = "success"
                conclusion = "passed SPRT"
            elif status in ("failed", "inconclusive"):
                state = "failure"
                conclusion = f"finished as {status}"
            else:
                state = "error"
                conclusion = f"ended as {status}"
            self.github.update_status(
                test["candidate_sha"], state,
                f"Trioxide Test #{test['id']} {conclusion}", url,
            )
            lines = [
                f"Trioxide Test #{test['id']} {conclusion}.",
                "",
                f"Games: {test['games']} | W/D/L: "
                f"{test['wins']}/{test['draws']}/{test['losses']} | "
                f"LLR: {test['llr']:+.2f}",
                f"{url}",
            ]
            if (
                status == "passed"
                and self.config.auto_promote
                and self.db.mark_promotion_attempt(int(test["id"]), now_ts())
            ):
                try:
                    self.github.merge(number, self.config.merge_method)
                    self.db.set_promotion_result(
                        int(test["id"]), True, "merged automatically", now_ts()
                    )
                    lines.append("Merged automatically after passing SPRT.")
                except GitHubError as error:
                    self.db.set_promotion_result(
                        int(test["id"]), False, f"auto-merge failed: {error}", now_ts()
                    )
                    lines.append(f"Auto-merge failed: {error}")
            self.github.comment(number, "\n".join(lines))
        except Exception as error:  # noqa: BLE001
            self.note(f"GitHub notification failed on test finish: {error}")

    def claim_for_worker(self, worker: dict[str, Any]) -> dict[str, Any]:
        now = now_ts()
        claimed = self.db.claim_chunk(
            int(worker["id"]), worker["target"],
            self.config.lease_seconds, self.config.max_chunk_attempts, now,
        )
        if claimed is None:
            return {"chunk": None, "retry_after_seconds": 10}
        chunk = claimed["chunk"]
        test = claimed["test"]
        config = claimed["config"]
        builds = {}
        for role in ("candidate", "baseline"):
            build = claimed["builds"][role]
            builds[role] = {
                "id": build["id"],
                "commit_sha": build["commit_sha"],
                "target": build["target"],
                "filename": build["filename"],
                "sha256": build["sha256"],
                "size": build["size"],
                "download_path": f"/api/worker/builds/{build['id']}",
            }
        return {
            "chunk": {
                "id": chunk["id"],
                "index": chunk["idx"],
                "games": chunk["games"],
                "seed": chunk["seed"],
                "test_id": test["id"],
            },
            "test": {
                "id": test["id"],
                "name": test["name"],
                "base_sha": test["base_sha"],
                "candidate_sha": test["candidate_sha"],
                "config": config,
            },
            "builds": builds,
            "lease_seconds": self.config.lease_seconds,
        }

    def submit_result(
        self, worker: dict[str, Any], chunk_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        now = now_ts()
        if "error" in payload and payload.get("error"):
            error = str(payload["error"])[:1000]
            result = self.db.fail_chunk(
                chunk_id, int(worker["id"]), error,
                self.config.max_chunk_attempts, now,
            )
            return result
        try:
            wins = int(payload.get("wins", 0))
            draws = int(payload.get("draws", 0))
            losses = int(payload.get("losses", 0))
            games = int(payload.get("games", wins + draws + losses))
        except (TypeError, ValueError) as error:
            return {"ok": False, "http": 400, "error": "game counts must be integers"}
        if min(wins, draws, losses) < 0:
            return {"ok": False, "http": 400, "error": "game counts cannot be negative"}
        if games != wins + draws + losses:
            return {"ok": False, "http": 400, "error": "game counts do not add up"}
        pgn_rel = ""
        pgn_text = payload.get("pgn")
        if pgn_text:
            if not isinstance(pgn_text, str):
                return {"ok": False, "http": 400, "error": "pgn must be a string"}
            data = pgn_text.encode("utf-8", "replace")
            if len(data) > 4_000_000:
                return {"ok": False, "http": 400, "error": "pgn is too large"}
            chunk_row = self.db.chunk_by_id(chunk_id)
            if (
                chunk_row is not None
                and chunk_row["worker_id"] == int(worker["id"])
                and chunk_row["status"] == "leased"
            ):
                test_id = int(chunk_row["test_id"])
                pgn_rel = f"pgns/test_{test_id}/chunk_{chunk_id}.pgn"
                destination = self.config.data_dir / pgn_rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".part")
                temporary.write_bytes(data)
                os.replace(temporary, destination)
        result = self.db.submit_chunk_result(
            chunk_id, int(worker["id"]), wins, draws, losses, pgn_rel, now
        )
        if result.get("ok") and result.get("finished") and result.get("accepted"):
            self.notify_test_finished(result.get("test"))
        return result

    def webhook_signature_ok(self, signature: str, body: bytes) -> bool:
        secret = self.config.github_secret
        if not secret or not signature.startswith("sha256="):
            return False
        expected = hmac.new(
            secret.encode("utf-8"), body, hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(f"sha256={expected}", signature)

    def handle_webhook(
        self, event: str, signature: str, body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if not self.webhook_signature_ok(signature, body):
            return 401, {"error": "invalid webhook signature"}
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return 400, {"error": "invalid JSON"}
        if not isinstance(payload, dict):
            return 400, {"error": "invalid payload"}
        repository = payload.get("repository", {})
        full_name = str(repository.get("full_name", ""))
        if full_name.lower() != self.config.github_repo.lower():
            return 200, {"ignored": "repository"}
        if event == "pull_request":
            return self._handle_pull_request(payload)
        return 200, {"ignored": f"event {event}"}

    def _handle_pull_request(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", ""))
        pr = payload.get("pull_request")
        if not isinstance(pr, dict):
            return 400, {"error": "missing pull_request"}
        number = int(pr.get("number", payload.get("number", 0)))
        if number <= 0:
            return 400, {"error": "missing PR number"}
        if action == "closed":
            for test in self.db.active_tests_for_pr(number):
                self.db.cancel_test(int(test["id"]), "PR closed", now_ts())
            return 200, {"cancelled": "closed"}
        if action not in ("opened", "reopened", "synchronize", "labeled"):
            return 200, {"ignored": action}
        labels = pr.get("labels") or []
        label_names = {
            str(label.get("name", "")).lower()
            for label in labels if isinstance(label, dict)
        }
        wanted = self.config.github_label.lower()
        if action == "labeled":
            label = payload.get("label") or {}
            if str(label.get("name", "")).lower() != wanted:
                return 200, {"ignored": "label"}
        if pr.get("draft"):
            return 200, {"ignored": "draft"}
        if wanted not in label_names:
            return 200, {"ignored": "label missing"}
        head = pr.get("head") or {}
        base = pr.get("base") or {}
        head_sha = str(head.get("sha", ""))
        base_sha = str(base.get("sha", ""))
        if not SHA_RE.match(head_sha) or not SHA_RE.match(base_sha):
            return 400, {"error": "missing PR commits"}
        for previous in self.db.active_tests_for_pr(number):
            if (
                previous["candidate_sha"] != head_sha
                or previous["base_sha"] != base_sha
            ):
                self.db.cancel_test(int(previous["id"]), "PR updated", now_ts())
        for existing in self.db.active_tests_for_pr(number):
            if (
                existing["candidate_sha"] == head_sha
                and existing["base_sha"] == base_sha
            ):
                return 200, {"ignored": "duplicate", "test_id": existing["id"]}
        title = " ".join(str(pr.get("title", "")).split())[:160]
        user = pr.get("user") or {}
        params = {
            "name": f"PR #{number}: {title}" if title else f"PR #{number}",
            "base_ref": str(base.get("ref") or "main"),
            "candidate_ref": f"pull/{number}/head",
            "pull_request": number,
            "pr_url": str(pr.get("html_url", "")),
            "pr_title": title,
            "pr_author": str(user.get("login", "")),
        }
        try:
            test = self.create_test(params, actor="webhook")
        except (GitError, ValueError) as error:
            self.note(f"webhook test creation failed: {error}")
            return 502 if isinstance(error, GitError) else 400, {"error": str(error)}
        return 202, {"test_id": test["id"], "status": test["status"]}

    def snapshot(self, test_id: int | None = None) -> dict[str, Any]:
        now = now_ts()
        workers = self.db.list_workers(200)
        online_window = max(self.config.online_window_seconds, self.config.heartbeat_seconds * 4)
        for worker in workers:
            worker["online"] = (now - float(worker["last_seen"])) < online_window
        result: dict[str, Any] = {
            "server": {
                "name": "Trioxide Test",
                "time": now,
                "public_url": self.config.public_url,
                "github_repo": self.config.github_repo,
                "host_target": self.target(),
                "auto_targets": list(self.auto_targets),
                "github_enabled": self.github.enabled,
                "auto_promote": self.config.auto_promote,
            },
            "counts": self.db.counts(),
            "workers": workers,
        }
        if test_id is not None:
            result["test"] = self._test_api(test_id)
        else:
            result["active_tests"] = [
                self._test_api(int(row["id"]), chunks=False)
                for row in self.db.list_tests(active_only=True, limit=100)
            ]
            result["recent_tests"] = [
                self._test_api(int(row["id"]), chunks=False)
                for row in self.db.list_tests(active_only=False, limit=30)
            ]
        return result

    def _test_api(self, test_id: int, chunks: bool = True) -> dict[str, Any]:
        test = self.db.get_test(test_id)
        if test is None:
            return None
        entry = dict(test)
        config = json.loads(entry.pop("config_json"))
        entry["config"] = config
        state = sprt_state(
            config["sprt"], int(entry["wins"]), int(entry["draws"]), int(entry["losses"])
        )
        entry["sprt_state"] = state
        entry["url"] = self.public_test_url(test_id)
        entry["builds"] = [
            {
                "id": build["id"],
                "commit_sha": build["commit_sha"],
                "target": build["target"],
                "status": build["status"],
                "filename": build["filename"],
                "sha256": build["sha256"],
                "size": build["size"],
                "error": build["error"],
                "built_by": build["built_by"],
            }
            for build in self.db.builds_for_commits(
                (entry["base_sha"], entry["candidate_sha"])
            )
        ]
        if chunks:
            entry["chunks"] = self.db.test_chunks(test_id)
        return entry


class TTestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "TrioxideTest/1.0"

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if self.app.config.log_level >= 2:
            sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'",
        )

    def _send_bytes(
        self, status: int, body: bytes, content_type: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if headers:
            for name, value in headers.items():
                self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _html(self, status: int, text: str) -> None:
        self._send_bytes(status, text.encode("utf-8"), "text/html; charset=utf-8")

    def _text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        self._send_bytes(status, text.encode("utf-8"), content_type)

    def _error_json(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _read_body(self, limit: int) -> bytes:
        header = self.headers.get("Content-Length")
        if header is None:
            raise ValueError("Content-Length is required")
        try:
            length = int(header)
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if length < 0:
            raise ValueError("invalid Content-Length")
        if length > limit:
            raise PermissionError("request body too large")
        data = self.rfile.read(length) if length else b""
        if len(data) != length:
            raise ValueError("incomplete request body")
        return data

    def _read_json(self, limit: int | None = None) -> dict[str, Any]:
        body = self._read_body(limit or self.app.config.request_body_limit)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError("invalid JSON body") from error
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _bearer(self) -> str:
        header = self.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            return header[7:].strip()
        return self.headers.get("X-Admin-Token", "").strip()

    def _admin_authorized(self) -> bool:
        return self.app.admin_ok(self._bearer())

    def _worker_authorized(self) -> dict[str, Any] | None:
        return self.app.worker_from_token(self._bearer())

    def _rate_limit(self, key: str, limit: int, window: float = 60.0) -> bool:
        ip = self.app.client_ip(self)
        return self.app.rate.allow(f"{key}:{ip}", limit, window)

    def _dispatch(self, method: str) -> None:
        try:
            self.connection.settimeout(60.0)
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if method == "GET":
                self._handle_get(path, query)
            elif method == "HEAD":
                self._handle_get(path, query)
            elif method == "POST":
                self._handle_post(path)
            elif method == "PUT":
                self._handle_put(path)
            else:
                self._error_json(405, "method not allowed")
        except PermissionError as error:
            self._error_json(413, str(error))
        except ValueError as error:
            self._error_json(400, str(error))
        except BrokenPipeError:
            pass
        except Exception as error:  # noqa: BLE001
            self.app.note(f"request error on {self.path}: {error}")
            try:
                self._error_json(500, "internal server error")
            except Exception:
                pass

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def _handle_get(
        self, path: str, query: dict[str, list[str]]
    ) -> None:
        if path == "/healthz":
            self._json(200, {"ok": True, "time": now_ts()})
            return
        if not self._rate_limit("get", self.app.config.rate_limit_per_minute):
            self._error_json(429, "rate limit exceeded")
            return
        if path == "/":
            self._html(200, render_index(self.app))
            return
        if path == "/workers":
            self._html(200, render_workers(self.app))
            return
        if path == "/worker":
            self._html(200, render_worker_page(self.app))
            return
        if path in ("/worker/worker.py", "/worker/match.py"):
            filename = "worker.py" if path.endswith("worker.py") else "match.py"
            source = (
                Path(__file__).with_name("worker.py")
                if filename == "worker.py"
                else TOOLS_ROOT / "match.py"
            )
            if not source.is_file():
                self._error_json(404, "worker file is missing")
                return
            self._send_bytes(
                200, source.read_bytes(), "text/x-python; charset=utf-8",
                {"Content-Disposition": f'inline; filename="{filename}"'},
            )
            return
        if path == "/api/status":
            self._json(200, self.app.snapshot())
            return
        if path == "/api/tests":
            self._json(200, {"tests": [self.app._test_api(int(row["id"]), chunks=False) for row in self.app.db.list_tests(False, 100)]})
            return
        if path == "/api/workers":
            self._json(200, {"workers": self.app.snapshot()["workers"]})
            return
        if path == "/api/builds":
            self._json(200, {"builds": self.app.db.list_builds(200)})
            return
        match = re.match(r"^/api/tests/(\d+)$", path)
        if match:
            test = self.app._test_api(int(match.group(1)))
            if test is None:
                self._error_json(404, "test not found")
            else:
                self._json(200, {"test": test})
            return
        match = re.match(r"^/tests?/(\d+)$", path)
        if match:
            test_id = int(match.group(1))
            test = self.app._test_api(test_id)
            if test is None:
                self._error_json(404, "test not found")
            else:
                self._html(200, render_test(self.app, test))
            return
        match = re.match(r"^/test/(\d+)/pgn/(\d+)$", path)
        if match:
            test_id, chunk_id = int(match.group(1)), int(match.group(2))
            chunk = self.app.db.chunk_for_pgn(test_id, chunk_id)
            if chunk is None or not chunk["pgn_path"]:
                self._error_json(404, "pgn not found")
                return
            source = self.app.config.data_dir / chunk["pgn_path"]
            if not source.is_file():
                self._error_json(404, "pgn file missing")
                return
            body = source.read_bytes()
            self._send_bytes(
                200, body, "application/x-chess-pgn; charset=utf-8",
                {"Content-Disposition": f'inline; filename="test-{test_id}-chunk-{chunk_id}.pgn"'},
            )
            return
        match = re.match(r"^/api/worker/builds/(\d+)$", path)
        if match:
            self._handle_build_download(int(match.group(1)))
            return
        self._error_json(404, "not found")

    def _handle_build_download(self, build_id: int) -> None:
        worker = self._worker_authorized()
        if worker is None:
            self._error_json(401, "worker authentication required")
            return
        if not self._rate_limit("download", self.app.config.rate_limit_per_minute):
            self._error_json(429, "rate limit exceeded")
            return
        build = self.app.db.build_by_id(build_id)
        if build is None or build["status"] != "ready" or not build["rel_path"]:
            self._error_json(404, "build not found")
            return
        source = self.app.config.data_dir / build["rel_path"]
        if not source.is_file():
            self._error_json(404, "build artifact is missing")
            return
        size = source.stat().st_size
        self.send_response(200)
        self._common_headers()
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("X-Checksum-Sha256", build["sha256"])
        self.send_header(
            "Content-Disposition", f'attachment; filename="{build["filename"]}"'
        )
        self.end_headers()
        if self.command == "HEAD":
            return
        with source.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                self.wfile.write(block)

    def _handle_post(self, path: str) -> None:
        if path == "/api/worker/register":
            if not self._rate_limit(
                "register", self.app.config.registration_limit_per_hour, 3600.0
            ):
                self._error_json(429, "registration rate limit exceeded")
                return
            payload = self._read_json(128_000)
            now = now_ts()
            try:
                result = self.app.register_worker(
                    payload, self.app.client_ip(self), now
                )
            except PermissionError as error:
                self._error_json(403, str(error))
                return
            self._json(201, result)
            return
        if path == "/api/worker/heartbeat":
            worker = self._worker_authorized()
            if worker is None:
                self._error_json(401, "worker authentication required")
                return
            if not self._rate_limit("heartbeat", self.app.config.rate_limit_per_minute * 4):
                self._error_json(429, "rate limit exceeded")
                return
            if self.headers.get("Content-Length"):
                try:
                    self._read_json(64_000)
                except ValueError:
                    pass
            self.app.db.touch_worker(int(worker["id"]), now_ts(), self.app.client_ip(self))
            self._json(
                200,
                {
                    "ok": True,
                    "heartbeat_seconds": self.app.config.heartbeat_seconds,
                    "lease_seconds": self.app.config.lease_seconds,
                    "server_time": now_ts(),
                },
            )
            return
        if path == "/api/worker/claim":
            worker = self._worker_authorized()
            if worker is None:
                self._error_json(401, "worker authentication required")
                return
            if not self._rate_limit("claim", self.app.config.rate_limit_per_minute * 2):
                self._error_json(429, "rate limit exceeded")
                return
            if self.headers.get("Content-Length"):
                try:
                    self._read_json(64_000)
                except ValueError:
                    pass
            now = now_ts()
            self.app.db.touch_worker(int(worker["id"]), now, self.app.client_ip(self))
            claim = self.app.claim_for_worker(worker)
            self._json(200, claim)
            return
        match = re.match(r"^/api/worker/chunk/(\d+)/heartbeat$", path)
        if match:
            worker = self._worker_authorized()
            if worker is None:
                self._error_json(401, "worker authentication required")
                return
            if not self._rate_limit("chunk_heartbeat", self.app.config.rate_limit_per_minute * 4):
                self._error_json(429, "rate limit exceeded")
                return
            if self.headers.get("Content-Length"):
                try:
                    self._read_json(64_000)
                except ValueError:
                    pass
            now = now_ts()
            self.app.db.touch_worker(int(worker["id"]), now, self.app.client_ip(self))
            result = self.app.db.heartbeat_chunk(
                int(match.group(1)), int(worker["id"]),
                self.app.config.lease_seconds, now,
            )
            status = int(result.pop("http", 200))
            self._json(status, result)
            return
        match = re.match(r"^/api/worker/chunk/(\d+)/result$", path)
        if match:
            worker = self._worker_authorized()
            if worker is None:
                self._error_json(401, "worker authentication required")
                return
            if not self._rate_limit("result", self.app.config.rate_limit_per_minute * 2):
                self._error_json(429, "rate limit exceeded")
                return
            payload = self._read_json(self.app.config.result_body_limit)
            chunk_id = int(match.group(1))
            result = self.app.submit_result(worker, chunk_id, payload)
            status = int(result.pop("http", 200))
            if result.get("ok") and result.get("accepted"):
                now = now_ts()
                self.app.db.touch_worker(int(worker["id"]), now, self.app.client_ip(self))
            self._json(status, result)
            return
        if path == "/api/admin/invites":
            if not self._admin_authorized():
                self._error_json(401, "admin authentication required")
                return
            payload = self._read_json(64_000)
            try:
                max_uses = int(payload.get("max_uses", 1))
                hours = float(payload.get("expires_hours", 24))
            except (TypeError, ValueError) as error:
                raise ValueError("max_uses and expires_hours must be numbers") from error
            if not 1 <= max_uses <= 10000 or not 0.01 <= hours <= 24 * 365:
                raise ValueError("invite range is invalid")
            note = " ".join(str(payload.get("note", "")).split())[:200]
            code = secrets.token_urlsafe(18)
            now = now_ts()
            invite_id = self.app.db.create_invite(
                sha256_hex(code.encode("utf-8")), max_uses,
                now + hours * 3600, note, now,
            )
            self._json(
                201,
                {
                    "id": invite_id,
                    "invite": code,
                    "expires_at": now + hours * 3600,
                    "max_uses": max_uses,
                    "note": note,
                },
            )
            return
        if path == "/api/admin/tests":
            if not self._admin_authorized():
                self._error_json(401, "admin authentication required")
                return
            payload = self._read_json(256_000)
            try:
                test = self.app.create_test(payload)
            except GitError as error:
                self._error_json(502, str(error))
                return
            self._json(201, {"test": self.app._test_api(int(test["id"]))})
            return
        match = re.match(r"^/api/admin/tests/(\d+)/cancel$", path)
        if match:
            if not self._admin_authorized():
                self._error_json(401, "admin authentication required")
                return
            payload = {}
            if self.headers.get("Content-Length"):
                try:
                    payload = self._read_json(64_000)
                except ValueError:
                    payload = {}
            reason = " ".join(str(payload.get("reason", "cancelled by admin")).split())[:200]
            test = self.app.db.cancel_test(int(match.group(1)), reason, now_ts())
            if test is None:
                self._error_json(404, "test not found")
            else:
                self._json(200, {"test": self.app._test_api(int(test["id"]))})
            return
        if path == "/github/webhook":
            limit = 2_000_000
            try:
                body = self._read_body(limit)
            except ValueError as error:
                self._error_json(400, str(error))
                return
            event = self.headers.get("X-GitHub-Event", "")
            signature = self.headers.get("X-Hub-Signature-256", "")
            status, result = self.app.handle_webhook(event, signature, body)
            self._json(status, result)
            return
        self._error_json(404, "not found")

    def _handle_put(self, path: str) -> None:
        match = re.match(r"^/api/admin/builds/([^/]+)/([^/]+)$", path)
        if not match:
            self._error_json(404, "not found")
            return
        if not self._admin_authorized():
            self._error_json(401, "admin authentication required")
            return
        try:
            commit = validate_commit_sha(urllib.parse.unquote(match.group(1)))
            target = validate_target(urllib.parse.unquote(match.group(2)))
        except ValueError as error:
            self._error_json(400, str(error))
            return
        filename_header = self.headers.get("X-Filename", "")
        filename = filename_header.strip() or (
            "arsenic.exe" if target.startswith("windows-") else "arsenic"
        )
        try:
            filename = validate_filename(filename)
        except ValueError as error:
            self._error_json(400, str(error))
            return
        data = self._read_body(self.app.config.build_upload_limit)
        if not data:
            self._error_json(400, "empty artifact")
            return
        relative = Path("builds") / commit / target / filename
        destination = self.app.config.data_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        digest = sha256_hex(data)
        os.replace(temporary, destination)
        build_id = self.app.db.upsert_uploaded_build(
            commit, target, filename, relative.as_posix(), digest, len(data), now_ts()
        )
        self.app.builds.notify()
        self._json(
            200,
            {
                "id": build_id,
                "commit_sha": commit,
                "target": target,
                "filename": filename,
                "sha256": digest,
                "size": len(data),
                "status": "ready",
            },
        )


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

CSS = """
:root { color-scheme: dark; --bg: #0b0f0d; --panel: #111612; --line: #223022; --text: #e7efe4; --muted: #8b9a89; --lime: #b4e61d; --bad: #ff6b6b; --warn: #ffd166; }
* { box-sizing: border-box; }
body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }
a { color: var(--lime); text-decoration: none; }
a:hover { text-decoration: underline; }
header { display: flex; flex-wrap: wrap; align-items: center; gap: 1rem; padding: 1rem 1.5rem; border-bottom: 1px solid var(--line); background: #0d120e; }
.brand { font-weight: 750; letter-spacing: 0.02em; font-size: 1.2rem; display: flex; align-items: center; gap: 0.6rem; }
.mark { display: inline-flex; align-items: center; justify-content: center; width: 2rem; height: 2rem; border-radius: 0.4rem; background: var(--lime); color: #0b0f0d; font-weight: 800; font-size: 0.85rem; }
nav { display: flex; gap: 1rem; margin-left: auto; font-size: 0.95rem; }
main { max-width: 1180px; margin: 0 auto; padding: 1.25rem 1.5rem 3rem; }
h1, h2, h3 { line-height: 1.2; }
h2 { margin-top: 2rem; border-bottom: 1px solid var(--line); padding-bottom: 0.4rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.8rem; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 0.5rem; padding: 0.8rem 0.9rem; }
.card .value { font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.card .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
th, td { text-align: left; padding: 0.55rem 0.65rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
tr:hover td { background: #121913; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.85em; }
.status { display: inline-block; padding: 0.12rem 0.45rem; border-radius: 999px; font-size: 0.75rem; border: 1px solid var(--line); background: #162016; }
.status.passed { color: var(--lime); border-color: #3a4d16; }
.status.failed, .status.error { color: var(--bad); border-color: #5a2525; }
.status.running { color: #8bd3ff; border-color: #23465c; }
.status.pending, .status.building { color: var(--warn); border-color: #55431b; }
.muted { color: var(--muted); }
.bar { height: 0.45rem; background: #1a241b; border-radius: 999px; overflow: hidden; min-width: 120px; }
.bar > span { display: block; height: 100%; background: var(--lime); }
.sprtbar { position: relative; height: 0.55rem; background: #1a241b; border-radius: 999px; min-width: 160px; margin: 0.35rem 0; }
.sprtbar .mid { position: absolute; left: 50%; top: -0.2rem; bottom: -0.2rem; width: 1px; background: #52604f; }
.sprtbar .marker { position: absolute; top: -0.2rem; width: 0.35rem; height: 0.95rem; margin-left: -0.17rem; border-radius: 2px; background: var(--lime); }
pre { background: var(--panel); border: 1px solid var(--line); border-radius: 0.5rem; padding: 0.9rem; overflow-x: auto; font-size: 0.86rem; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.pill { background: #162016; border: 1px solid var(--line); border-radius: 0.35rem; padding: 0.1rem 0.35rem; font-size: 0.8rem; }
.small { font-size: 0.82rem; color: var(--muted); }
@media (max-width: 640px) { main { padding: 1rem 0.8rem 2rem; } header { padding: 0.8rem; } nav { margin-left: 0; } }
"""


def html_escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def status_badge(status: str) -> str:
    safe = html_escape(status)
    return f'<span class="status {safe}">{safe}</span>'


def layout(title: str, body: str, refresh: int | None = None) -> str:
    meta = (
        f'<meta http-equiv="refresh" content="{int(refresh)}">' if refresh else ""
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"{meta}<title>{html_escape(title)} | Trioxide Test</title>"
        f"<style>{CSS}</style></head><body>"
        "<header><div class=\"brand\"><span class=\"mark\">TT</span>Trioxide Test</div>"
        "<nav><a href=\"/\">Tests</a><a href=\"/workers\">Workers</a>"
        "<a href=\"/worker\">Run a worker</a></nav></header>"
        f"<main>{body}</main></body></html>"
    )


def commit_link(repo: str, sha: str) -> str:
    short = html_escape(sha[:12])
    if not repo:
        return f'<span class="mono">{short}</span>'
    return (
        f'<a class="mono" href="https://github.com/{html_escape(repo)}/commit/'
        f'{html_escape(sha)}">{short}</a>'
    )


def test_name_html(app: App, test: dict[str, Any]) -> str:
    name = html_escape(test["name"])
    link = f'<a href="/test/{int(test["id"])}">#{int(test["id"])}</a>'
    pr = ""
    if test.get("pr_url") and safe_http_url(test["pr_url"]):
        pr = (
            f' <a class="pill" href="{html_escape(test["pr_url"])}">PR'
            f'{" #" + str(test["pull_request"]) if test.get("pull_request") else ""}</a>'
        )
    return f'{link} {name}{pr}'


def sprt_bar_html(state: dict[str, Any]) -> str:
    lower = float(state["lower"])
    upper = float(state["upper"])
    llr = float(state["llr"])
    span = max(upper - lower, 1e-9)
    fraction = max(0.0, min(1.0, (llr - lower) / span))
    percent = fraction * 100.0
    return (
        f'<div class="sprtbar" title="lower {lower:+.2f}, upper {upper:+.2f}">'
        f'<span class="mid"></span>'
        f'<span class="marker" style="left:{percent:.1f}%"></span></div>'
        f'<span class="small">LLR {llr:+.2f} ({lower:+.2f} .. {upper:+.2f})</span>'
    )


def render_index(app: App) -> str:
    snap = app.snapshot()
    counts = snap["counts"]
    online = sum(1 for worker in snap["workers"] if worker["online"])
    cards = (
        '<div class="cards">'
        f'<div class="card"><div class="value">{counts["active_tests"]}</div><div class="label">active tests</div></div>'
        f'<div class="card"><div class="value">{online}/{counts["workers"]}</div><div class="label">workers online</div></div>'
        f'<div class="card"><div class="value">{counts["games"]:,}</div><div class="label">games played</div></div>'
        f'<div class="card"><div class="value">{counts["tests"]}</div><div class="label">total tests</div></div>'
        "</div>"
    )
    active_rows = []
    for test in snap["active_tests"]:
        config = test["config"]
        state = test["sprt_state"]
        progress = min(100.0, 100.0 * test["games"] / max(1, config["max_games"]))
        active_rows.append(
            "<tr>"
            f"<td>{test_name_html(app, test)}</td>"
            f"<td>{status_badge(test['status'])}</td>"
            f"<td>{commit_link(app.config.github_repo, test['base_sha'])} → "
            f"{commit_link(app.config.github_repo, test['candidate_sha'])}</td>"
            f"<td>{test['games']} / {config['max_games']}<div class=\"bar\"><span style=\"width:{progress:.1f}%\"></span></div></td>"
            f"<td>{test['wins']}/{test['draws']}/{test['losses']}</td>"
            f"<td>{sprt_bar_html(state)}</td>"
            f"</tr>"
        )
    if not active_rows:
        active_rows.append('<tr><td colspan="6" class="muted">No active tests.</td></tr>')
    recent_rows = []
    for test in snap["recent_tests"][:15]:
        config = test["config"]
        recent_rows.append(
            "<tr>"
            f"<td>{test_name_html(app, test)}</td>"
            f"<td>{status_badge(test['status'])}</td>"
            f"<td>{test['games']} / {config['max_games']}</td>"
            f"<td>{test['wins']}/{test['draws']}/{test['losses']}</td>"
            f"<td class='mono'>{test['llr']:+.2f}</td>"
            f"<td class='muted'>{format_time_ago(test['last_activity'])}</td>"
            "</tr>"
        )
    if not recent_rows:
        recent_rows.append('<tr><td colspan="6" class="muted">No tests yet.</td></tr>')
    body = (
        f"{cards}"
        "<h2>Active tests</h2><div class=\"table-wrap\"><table>"
        "<tr><th>Test</th><th>Status</th><th>Commits</th><th>Games</th>"
        "<th>W/D/L</th><th>SPRT</th></tr>"
        + "".join(active_rows)
        + "</table></div>"
        "<h2>Recent tests</h2><div class=\"table-wrap\"><table>"
        "<tr><th>Test</th><th>Status</th><th>Games</th><th>W/D/L</th>"
        "<th>LLR</th><th>Activity</th></tr>"
        + "".join(recent_rows)
        + "</table></div>"
        "<h2>Setup</h2>"
        "<p class=\"muted\">Workers download signed engine builds, play chunks with "
        "the matching harness, and submit results. See <a href=\"/worker\">Run a worker</a> "
        "for setup, or use <code>python3 tools/ttest/cli.py invite</code> on the server.</p>"
    )
    return layout("Tests", body, refresh=15)


def render_test(app: App, test: dict[str, Any]) -> str:
    config = test["config"]
    state = test["sprt_state"]
    progress = min(100.0, 100.0 * test["games"] / max(1, config["max_games"]))
    repo = app.config.github_repo
    pr_html = ""
    if test.get("pr_url") and safe_http_url(test["pr_url"]):
        pr_html = f'<p><a class="pill" href="{html_escape(test["pr_url"])}">Pull request</a> {html_escape(test.get("pr_title", ""))}</p>'
    builds_rows = []
    for build in test["builds"]:
        role = "baseline" if build["commit_sha"] == test["base_sha"] else "candidate"
        checksum = html_escape(build["sha256"][:16]) if build["sha256"] else ""
        error = html_escape(build["error"]) if build["error"] else ""
        builds_rows.append(
            "<tr>"
            f"<td>{role}</td><td>{commit_link(repo, build['commit_sha'])}</td>"
            f"<td class=\"mono\">{html_escape(build['target'])}</td>"
            f"<td>{status_badge(build['status'])}</td>"
            f"<td class=\"mono\">{checksum}</td>"
            f"<td>{format_size(int(build['size'] or 0))}</td>"
            f"<td class=\"small\">{error}</td>"
            "</tr>"
        )
    if not builds_rows:
        builds_rows.append('<tr><td colspan="7" class="muted">No builds recorded.</td></tr>')
    chunk_rows = []
    for chunk in test.get("chunks", []):
        pgn = ""
        if chunk["pgn_path"]:
            pgn = f'<a href="/test/{int(test["id"])}/pgn/{int(chunk["id"])}">PGN</a>'
        chunk_rows.append(
            "<tr>"
            f"<td>{int(chunk['idx']) + 1}</td>"
            f"<td>{status_badge(chunk['status'])}</td>"
            f"<td>{html_escape(chunk.get('worker_name') or '')}</td>"
            f"<td>{int(chunk['games'])}</td>"
            f"<td>{int(chunk['candidate_wins'])}/{int(chunk['draws'])}/{int(chunk['baseline_wins'])}</td>"
            f"<td class=\"small\">{html_escape(chunk.get('error') or '')}</td>"
            f"<td>{pgn}</td>"
            "</tr>"
        )
    if not chunk_rows:
        chunk_rows.append('<tr><td colspan="7" class="muted">No chunks yet.</td></tr>')
    options_text = json.dumps(config["options"], sort_keys=True)
    promotion = ""
    if test.get("promoted_at"):
        promotion = "<p>Merged automatically after passing SPRT.</p>"
    elif test.get("promotion_note"):
        promotion = f"<p class=\"small\">{html_escape(test['promotion_note'])}</p>"
    body = (
        f"<h1>Test #{int(test['id'])}: {html_escape(test['name'])}</h1>"
        f"{pr_html}"
        f"<p>{status_badge(test['status'])} "
        f"<span class=\"muted\">started {format_time_ago(test.get('started_at'))}, "
        f"activity {format_time_ago(test.get('last_activity'))}</span></p>"
        f"{promotion}"
        "<div class=\"cards\">"
        f"<div class=\"card\"><div class=\"value\">{test['games']} / {config['max_games']}</div><div class=\"label\">games</div></div>"
        f"<div class=\"card\"><div class=\"value\">{test['wins']}/{test['draws']}/{test['losses']}</div><div class=\"label\">candidate W/D/L</div></div>"
        f"<div class=\"card\"><div class=\"value\">{state['llr']:+.2f}</div><div class=\"label\">LLR</div></div>"
        f"<div class=\"card\"><div class=\"value\">{html_escape(json.dumps(config['control']))}</div><div class=\"label\">control</div></div>"
        "</div>"
        f"<div class=\"bar\" style=\"margin-top:1rem\"><span style=\"width:{progress:.1f}%\"></span></div>"
        f"<p>{sprt_bar_html(state)}</p>"
        f"<p class=\"small\">SPRT Elo {config['sprt']['elo0']:g} to {config['sprt']['elo1']:g}, "
        f"alpha {config['sprt']['alpha']:g}, beta {config['sprt']['beta']:g}, "
        f"chunk {config['chunk_games']} games. Options: <code>{html_escape(options_text)}</code>. "
        f"Finish reason: {html_escape(test.get('finish_reason') or '')}.</p>"
        "<h2>Commits and builds</h2>"
        f"<p>Baseline {commit_link(repo, test['base_sha'])} "
        f"({html_escape(test.get('base_ref') or '')}) → "
        f"Candidate {commit_link(repo, test['candidate_sha'])} "
        f"({html_escape(test.get('candidate_ref') or '')})</p>"
        "<div class=\"table-wrap\"><table>"
        "<tr><th>Role</th><th>Commit</th><th>Target</th><th>Status</th>"
        "<th>Checksum</th><th>Size</th><th>Error</th></tr>"
        + "".join(builds_rows)
        + "</table></div>"
        "<h2>Chunks</h2><div class=\"table-wrap\"><table>"
        "<tr><th>#</th><th>Status</th><th>Worker</th><th>Games</th>"
        "<th>W/D/L</th><th>Error</th><th>PGN</th></tr>"
        + "".join(chunk_rows)
        + "</table></div>"
        "<p class=\"small\"><a href=\"/\">Back to tests</a></p>"
    )
    refresh = None if test["status"] in TERMINAL_STATUSES else 10
    return layout(f"Test #{int(test['id'])}", body, refresh=refresh)


def render_workers(app: App) -> str:
    snap = app.snapshot()
    rows = []
    for worker in snap["workers"]:
        state = "online" if worker["online"] else "offline"
        rows.append(
            "<tr>"
            f"<td>{html_escape(worker['name'])}</td>"
            f"<td class=\"mono\">{html_escape(worker['target'])}</td>"
            f"<td>{int(worker['cpu_count'])} / {int(worker['concurrency'])}</td>"
            f"<td>{status_badge(state)}</td>"
            f"<td>{format_time_ago(worker['last_seen'])}</td>"
            f"<td>{int(worker['chunks_done'])}</td>"
            f"<td>{int(worker['games_done'])}</td>"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="7" class="muted">No workers registered yet.</td></tr>')
    body = (
        "<h1>Workers</h1>"
        "<div class=\"table-wrap\"><table>"
        "<tr><th>Name</th><th>Target</th><th>CPUs / slots</th><th>Status</th>"
        "<th>Last seen</th><th>Chunks</th><th>Games</th></tr>"
        + "".join(rows)
        + "</table></div>"
        "<p class=\"small\">Workers need an invite code created by an admin. "
        "See <a href=\"/worker\">Run a worker</a>.</p>"
    )
    return layout("Workers", body, refresh=15)


def render_worker_page(app: App) -> str:
    base = html_escape(app.config.public_url.rstrip("/"))
    body = (
        "<h1>Run a worker</h1>"
        "<p>A worker downloads the built binaries for its platform, plays chunks "
        "of games with the Trioxide Test harness, and submits results. Python 3.9+ "
        "is required. Keep the worker running while it is connected.</p>"
        "<h2>Install files</h2>"
        "<p>On Linux or macOS:</p>"
        f"<pre><code>mkdir -p ~/.ttest-worker\n"
        f"curl -fsSL {base}/worker/worker.py -o ~/.ttest-worker/worker.py\n"
        f"curl -fsSL {base}/worker/match.py -o ~/.ttest-worker/match.py</code></pre>"
        "<p>On Windows PowerShell:</p>"
        f"<pre><code>New-Item -ItemType Directory -Force -Path $HOME\\.ttest-worker\n"
        f"Invoke-WebRequest {base}/worker/worker.py -OutFile $HOME\\.ttest-worker\\worker.py\n"
        f"Invoke-WebRequest {base}/worker/match.py -OutFile $HOME\\.ttest-worker\\match.py</code></pre>"
        "<h2>Start it</h2>"
        f"<pre><code>python3 ~/.ttest-worker/worker.py --server {base} "
        "--invite YOUR_INVITE_CODE --name my-device --work-dir ~/.ttest-worker</code></pre>"
        "<p>On Windows replace <code>python3</code> with <code>py</code>. "
        "Use <code>--concurrency N</code> to run multiple chunks at once and "
        "<code>--target linux-x64</code> to override the detected platform if needed. "
        "The worker stores its credentials under <code>--work-dir</code> and reuses "
        "them on later starts, so the invite code is only needed once.</p>"
        "<h2>Platforms</h2>"
        "<p>Workers detect targets such as <code>linux-x64</code>, "
        "<code>linux-arm64</code>, <code>windows-x64</code>, <code>macos-arm64</code>, "
        "and <code>macos-x64</code>. The server automatically builds "
        f"<code>{html_escape(', '.join(app.auto_targets))}</code> from git commits; "
        "artifacts for other targets must be uploaded by an admin.</p>"
    )
    return layout("Run a worker", body)


def create_server(config: Config) -> http.server.ThreadingHTTPServer:
    app = App(config)
    server = http.server.ThreadingHTTPServer((config.host, config.port), TTestHandler)
    server.daemon_threads = True
    server.app = app  # type: ignore[attr-defined]
    return server


def config_from_env(argv: list[str] | None = None) -> Config:
    env = os.environ
    parser = argparse.ArgumentParser(description="Trioxide Test server")
    parser.add_argument("--host", default=env.get("TTEST_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(env.get("TTEST_PORT", "8180")))
    parser.add_argument("--data-dir", type=Path, default=Path(env.get("TTEST_DATA_DIR", "/opt/ttest/data")))
    parser.add_argument("--repo", type=Path, default=Path(env.get("TTEST_REPO", "/opt/ttest/arsenic")))
    parser.add_argument("--repo-url", default=env.get("TTEST_REPO_URL", "https://github.com/HuntedByTheIRS/arsenic.git"))
    parser.add_argument("--public-url", default=env.get("TTEST_PUBLIC_URL", "https://ttest.spectoria.dev"))
    parser.add_argument("--github-repo", default=env.get("TTEST_GITHUB_REPO", "HuntedByTheIRS/arsenic"))
    parser.add_argument("--github-label", default=env.get("TTEST_GITHUB_LABEL", "ttest"))
    parser.add_argument("--merge-method", choices=("merge", "squash", "rebase"), default=env.get("TTEST_MERGE_METHOD", "merge"))
    parser.add_argument("--build-target", action="append", default=None, help="target to build automatically (repeatable)")
    parser.add_argument("--no-auto-promote", action="store_true")
    parser.add_argument("--no-trust-proxy", action="store_true")
    parser.add_argument("--open-registration", action="store_true")
    parser.add_argument("--no-build-thread", action="store_true")
    parser.add_argument("--lease-seconds", type=int, default=int(env.get("TTEST_LEASE_SECONDS", "3600")))
    parser.add_argument("--heartbeat-seconds", type=int, default=int(env.get("TTEST_HEARTBEAT_SECONDS", "30")))
    parser.add_argument("--default-control", default=env.get("TTEST_DEFAULT_CONTROL", "depth:5"))
    parser.add_argument("--default-max-games", type=int, default=int(env.get("TTEST_DEFAULT_MAX_GAMES", "2000")))
    parser.add_argument("--default-chunk-games", type=int, default=int(env.get("TTEST_DEFAULT_CHUNK_GAMES", "20")))
    parser.add_argument("--build-image", default=env.get("TTEST_BUILD_IMAGE", ""))
    parser.add_argument("--log-level", type=int, default=int(env.get("TTEST_LOG_LEVEL", "1")))
    args = parser.parse_args(argv)
    targets = args.build_target
    if targets is None:
        raw_targets = env.get("TTEST_AUTO_TARGETS", env.get("TTEST_BUILD_TARGETS", ""))
        targets = [item.strip() for item in raw_targets.split(",") if item.strip()]
    auto_promote = not args.no_auto_promote and env.get("TTEST_AUTO_PROMOTE", "1") not in ("0", "false", "False")
    trust_proxy = not args.no_trust_proxy and env.get("TTEST_TRUST_PROXY", "1") not in ("0", "false", "False")
    config = Config(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        repo=args.repo,
        repo_url=args.repo_url,
        public_url=args.public_url.rstrip("/"),
        admin_token=env.get("TTEST_ADMIN_TOKEN", ""),
        github_secret=env.get("TTEST_GITHUB_WEBHOOK_SECRET", ""),
        github_token=env.get("TTEST_GITHUB_TOKEN", ""),
        github_repo=args.github_repo,
        github_label=args.github_label,
        auto_promote=auto_promote,
        merge_method=args.merge_method,
        trust_proxy=trust_proxy,
        open_registration=args.open_registration,
        auto_build_targets=tuple(validate_target(item) for item in targets),
        lease_seconds=args.lease_seconds,
        heartbeat_seconds=args.heartbeat_seconds,
        default_control=args.default_control,
        default_max_games=args.default_max_games,
        default_chunk_games=args.default_chunk_games,
        build_image=args.build_image,
        start_background=not args.no_build_thread,
        log_level=args.log_level,
    )
    normalize_control(config.default_control)
    return config


def main(argv: list[str] | None = None) -> int:
    config = config_from_env(argv)
    if not config.admin_token:
        print("warning: TTEST_ADMIN_TOKEN is not set; admin API is disabled", file=sys.stderr)
    if not config.github_secret:
        print("warning: TTEST_GITHUB_WEBHOOK_SECRET is not set; webhooks are disabled", file=sys.stderr)
    server = create_server(config)
    host, port = server.server_address[:2]
    print(f"Trioxide Test listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.app.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    sys.exit(main())
