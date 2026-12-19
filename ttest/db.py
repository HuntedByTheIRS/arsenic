"""SQLite persistence for Trioxide Test."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .stats import sprt_state

TERMINAL_STATUSES = frozenset(
    {"passed", "failed", "inconclusive", "cancelled", "error"}
)


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.path), check_same_thread=False, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        schema = (Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8")
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(schema)
            columns = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(nnue_candidates)")
            }
            if columns and "public_path" not in columns:
                self.conn.execute(
                    "ALTER TABLE nnue_candidates ADD COLUMN public_path TEXT NOT NULL DEFAULT ''"
                )
            self.conn.execute(
                "INSERT OR IGNORE INTO nnue_state(id, created_at, updated_at) "
                "VALUES (1, 0, 0)"
            )
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def create_user(
        self,
        username: str,
        email: str,
        password_hash: str,
        role: str,
        status: str,
        now: float,
        approved_by: str = "",
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO users(username, email, password_hash, role, status, "
                "created_at, approved_at, approved_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    username,
                    email,
                    password_hash,
                    role,
                    status,
                    now,
                    now if status == "active" else None,
                    approved_by,
                ),
            )
            return int(cursor.lastrowid)

    def user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            return self._dict(row)

    def user_by_username(self, username: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()
            return self._dict(row)

    def list_users(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT u.*, "
                "(SELECT COUNT(*) FROM workers w WHERE w.user_id = u.id) AS worker_count, "
                "(SELECT COUNT(*) FROM workers w WHERE w.user_id = u.id AND w.status = 'pending') AS pending_workers, "
                "(SELECT COUNT(*) FROM worker_tokens t WHERE t.user_id = u.id AND t.revoked_at IS NULL) AS key_count, "
                "(SELECT COUNT(*) FROM tests t WHERE t.user_id = u.id) AS test_count "
                "FROM users u ORDER BY (u.status = 'pending') DESC, u.created_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def set_user_status(
        self,
        user_id: int,
        status: str,
        approved_by: str,
        now: float,
    ) -> None:
        with self.lock, self.conn:
            if status == "active":
                self.conn.execute(
                    "UPDATE users SET status = ?, approved_at = COALESCE(approved_at, ?), "
                    "approved_by = ? WHERE id = ?",
                    (status, now, approved_by, user_id),
                )
            else:
                self.conn.execute(
                    "UPDATE users SET status = ? WHERE id = ?", (status, user_id)
                )

    def set_user_role(self, user_id: int, role: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE users SET role = ? WHERE id = ?", (role, user_id)
            )

    def set_user_password(self, user_id: int, password_hash: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (password_hash, user_id),
            )

    def set_last_login(self, user_id: int, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?", (now, user_id)
            )

    def active_admin_count(self, exclude_id: int | None = None) -> int:
        with self.lock:
            if exclude_id is None:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS n FROM users WHERE role = 'admin' AND status = 'active'"
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS n FROM users WHERE role = 'admin' "
                    "AND status = 'active' AND id != ?",
                    (exclude_id,),
                ).fetchone()
            return int(row["n"])

    # ------------------------------------------------------------------
    # Worker tokens
    # ------------------------------------------------------------------
    def create_worker_token(
        self, user_id: int, label: str, token_hash: str, now: float
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO worker_tokens(user_id, label, token_hash, created_at) "
                "VALUES (?, ?, ?, ?)",
                (user_id, label, token_hash, now),
            )
            return int(cursor.lastrowid)

    def worker_token_by_hash(self, token_hash: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM worker_tokens WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            return self._dict(row)

    def touch_worker_token(self, token_id: int, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE worker_tokens SET last_used_at = ? WHERE id = ?",
                (now, token_id),
            )

    def list_worker_tokens(self, user_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, label, created_at, last_used_at, revoked_at "
                "FROM worker_tokens WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def revoke_worker_token(
        self, token_id: int, user_id: int, now: float
    ) -> bool:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "UPDATE worker_tokens SET revoked_at = ? "
                "WHERE id = ? AND user_id = ? AND revoked_at IS NULL",
                (now, token_id, user_id),
            )
            return cursor.rowcount > 0

    def revoke_worker_tokens_for_user(self, user_id: int, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE worker_tokens SET revoked_at = ? "
                "WHERE user_id = ? AND revoked_at IS NULL",
                (now, user_id),
            )

    def disable_user_workers(self, user_id: int) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE workers SET status = 'disabled' "
                "WHERE user_id = ? AND status != 'disabled'",
                (user_id,),
            )

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------
    def create_worker(
        self,
        user_id: int,
        name: str,
        secret_hash: str,
        target: str,
        cpu_count: int,
        concurrency: int,
        version: str,
        ip: str,
        status: str,
        now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO workers(user_id, name, secret_hash, target, cpu_count, "
                "concurrency, version, ip, created_at, last_seen, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    user_id, name, secret_hash, target, cpu_count, concurrency,
                    version, ip, now, now, status,
                ),
            )
            return int(cursor.lastrowid)

    def worker_by_secret_hash(self, secret_hash: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT w.*, u.username AS owner, u.status AS owner_status "
                "FROM workers w JOIN users u ON u.id = w.user_id "
                "WHERE w.secret_hash = ?",
                (secret_hash,),
            ).fetchone()
            return self._dict(row)

    def worker_by_id(self, worker_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT w.*, u.username AS owner, u.status AS owner_status "
                "FROM workers w JOIN users u ON u.id = w.user_id WHERE w.id = ?",
                (worker_id,),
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

    def set_worker_status(self, worker_id: int, status: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE workers SET status = ? WHERE id = ?", (status, worker_id)
            )

    def list_workers(self, include_pending: bool = True) -> list[dict[str, Any]]:
        with self.lock:
            where = "" if include_pending else "WHERE w.status = 'approved'"
            rows = self.conn.execute(
                "SELECT w.id, w.user_id, w.name, w.target, w.cpu_count, w.concurrency, "
                "w.version, w.created_at, w.last_seen, w.status, w.chunks_done, "
                "w.games_done, u.username AS owner, u.status AS owner_status "
                f"FROM workers w JOIN users u ON u.id = w.user_id {where} "
                "ORDER BY (w.status = 'pending') DESC, w.last_seen DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def user_workers(self, user_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, name, target, cpu_count, concurrency, version, created_at, "
                "last_seen, status, chunks_done, games_done "
                "FROM workers WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def worker_counts(self) -> dict[str, int]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM workers GROUP BY status"
            ).fetchall()
            result = {"pending": 0, "approved": 0, "disabled": 0}
            for row in rows:
                result[row["status"]] = int(row["n"])
            return result

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------
    def audit(
        self,
        username: str,
        action: str,
        detail: str,
        ip: str,
        user_id: int | None,
        now: float,
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO audit_log(created_at, user_id, username, action, detail, ip) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (now, user_id, username[:64], action[:64], detail[:1000], ip[:64]),
            )

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Builds
    # ------------------------------------------------------------------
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
        self, build_id: int, filename: str, rel_path: str, digest: str,
        size: int, now: float, built_by: str = "server",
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

    def requeue_build(self, build_id: int, now: float) -> bool:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "UPDATE builds SET status = 'queued', error = '', updated_at = ? "
                "WHERE id = ? AND status IN ('error','queued')",
                (now, build_id),
            )
            return cursor.rowcount > 0

    def upsert_uploaded_build(
        self, commit_sha: str, target: str, filename: str, rel_path: str,
        digest: str, size: int, now: float,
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

    def builds_for_commits(self, commits: tuple[str, ...]) -> list[dict[str, Any]]:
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
                "SELECT * FROM builds ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def create_test(self, fields: dict[str, Any], now: float) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO tests(name, user_id, base_sha, candidate_sha, base_ref, "
                "candidate_ref, pull_request, pr_url, pr_title, pr_author, config_json, "
                "status, created_at, last_activity) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (
                    fields["name"],
                    fields.get("user_id"),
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
                "SELECT t.*, u.username AS owner FROM tests t "
                "LEFT JOIN users u ON u.id = t.user_id WHERE t.id = ?",
                (test_id,),
            ).fetchone()
            return self._dict(row)

    def list_tests(
        self,
        active_only: bool = False,
        limit: int = 100,
        user_id: int | None = None,
        finished_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = []
        args: list[Any] = []
        if active_only:
            clauses.append(
                "t.status NOT IN ('passed','failed','inconclusive','cancelled','error')"
            )
        if finished_only:
            clauses.append(
                "t.status IN ('passed','failed','inconclusive','cancelled','error')"
            )
        if user_id is not None:
            clauses.append("t.user_id = ?")
            args.append(user_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(limit)
        with self.lock:
            rows = self.conn.execute(
                "SELECT t.*, u.username AS owner FROM tests t "
                f"LEFT JOIN users u ON u.id = t.user_id{where} "
                "ORDER BY t.id DESC LIMIT ?",
                args,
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

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------
    def claim_chunk(
        self, worker_id: int, target: str, lease_seconds: int,
        max_attempts: int, now: float,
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
                    seed = int.from_bytes(
                        __import__("secrets").token_bytes(4), "big"
                    ) & 0x7FFFFFFF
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
        self, chunk_id: int, worker_id: int, error: str,
        max_attempts: int, now: float,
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
        self, chunk_id: int, worker_id: int, wins: int, draws: int, losses: int,
        pgn_rel: str, now: float,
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
                "SELECT c.*, w.name AS worker_name, w.user_id AS worker_user_id, "
                "u.username AS worker_owner "
                "FROM chunks c LEFT JOIN workers w ON w.id = c.worker_id "
                "LEFT JOIN users u ON u.id = w.user_id WHERE c.test_id = ? "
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

    # ------------------------------------------------------------------
    # NNUE training
    # ------------------------------------------------------------------
    def create_nnue_trainer(
        self, user_id: int, name: str, secret_hash: str, device: str,
        gpu_name: str, version: str, ip: str, status: str, now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO nnue_trainers(user_id, name, secret_hash, device, "
                "gpu_name, version, ip, created_at, last_seen, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    user_id, name, secret_hash, device[:64], gpu_name[:128],
                    version[:32], ip, now, now, status,
                ),
            )
            return int(cursor.lastrowid)

    def nnue_trainer_by_secret_hash(self, secret_hash: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT t.*, u.username AS owner, u.status AS owner_status "
                "FROM nnue_trainers t JOIN users u ON u.id = t.user_id "
                "WHERE t.secret_hash = ?",
                (secret_hash,),
            ).fetchone()
            return self._dict(row)

    def nnue_trainer_by_id(self, trainer_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT t.*, u.username AS owner, u.status AS owner_status "
                "FROM nnue_trainers t JOIN users u ON u.id = t.user_id "
                "WHERE t.id = ?",
                (trainer_id,),
            ).fetchone()
            return self._dict(row)

    def touch_nnue_trainer(
        self, trainer_id: int, now: float, ip: str | None = None
    ) -> None:
        with self.lock, self.conn:
            if ip is not None:
                self.conn.execute(
                    "UPDATE nnue_trainers SET last_seen = ?, ip = ? WHERE id = ?",
                    (now, ip, trainer_id),
                )
            else:
                self.conn.execute(
                    "UPDATE nnue_trainers SET last_seen = ? WHERE id = ?",
                    (now, trainer_id),
                )

    def set_nnue_trainer_status(self, trainer_id: int, status: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE nnue_trainers SET status = ? WHERE id = ?",
                (status, trainer_id),
            )

    def list_nnue_trainers(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT t.id, t.user_id, t.name, t.device, t.gpu_name, t.version, "
                "t.created_at, t.last_seen, t.status, t.tasks_done, t.positions_done, "
                "t.last_error, u.username AS owner, u.status AS owner_status "
                "FROM nnue_trainers t JOIN users u ON u.id = t.user_id "
                "ORDER BY (t.status = 'pending') DESC, t.last_seen DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def user_nnue_trainers(self, user_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, name, device, gpu_name, version, created_at, last_seen, "
                "status, tasks_done, positions_done, last_error "
                "FROM nnue_trainers WHERE user_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def nnue_trainer_counts(self) -> dict[str, int]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM nnue_trainers GROUP BY status"
            ).fetchall()
            result = {"pending": 0, "approved": 0, "disabled": 0}
            for row in rows:
                result[row["status"]] = int(row["n"])
            return result

    def get_nnue_state(self) -> dict[str, Any]:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_state WHERE id = 1"
            ).fetchone()
            if row is None:
                with self.conn:
                    self.conn.execute(
                        "INSERT INTO nnue_state(id, created_at, updated_at) "
                        "VALUES (1, 0, 0)"
                    )
                row = self.conn.execute(
                    "SELECT * FROM nnue_state WHERE id = 1"
                ).fetchone()
            assert row is not None
            return dict(row)

    def update_nnue_state(
        self, fields: dict[str, Any], now: float | None = None
    ) -> dict[str, Any]:
        allowed = {
            "status", "hidden", "version", "round_id", "dataset_path",
            "dataset_positions", "target_submissions", "learning_rate",
            "weight_decay", "batch_size", "epochs", "seed", "weights_path",
            "weights_sha256", "nnue_path", "manifest_path", "published_url",
            "last_error",
        }
        updates = []
        args: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"invalid nnue state field: {key}")
            updates.append(f"{key} = ?")
            args.append(value)
        if now is not None:
            updates.append("updated_at = ?")
            args.append(now)
        if updates:
            with self.lock, self.conn:
                self.conn.execute(
                    f"UPDATE nnue_state SET {', '.join(updates)} WHERE id = 1",
                    args,
                )
        return self.get_nnue_state()

    def create_nnue_round(
        self, version: int, base_version: int, target_submissions: int,
        dataset_positions: int, now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO nnue_rounds(version, base_version, status, "
                "target_submissions, dataset_positions, created_at) "
                "VALUES (?, ?, 'collecting', ?, ?, ?)",
                (version, base_version, target_submissions, dataset_positions, now),
            )
            return int(cursor.lastrowid)

    def get_nnue_round(self, round_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_rounds WHERE id = ?", (round_id,)
            ).fetchone()
            return self._dict(row)

    def list_nnue_rounds(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM nnue_rounds ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def update_nnue_round(
        self, round_id: int, fields: dict[str, Any]
    ) -> dict[str, Any] | None:
        allowed = {
            "status", "submissions", "positions", "train_loss", "avg_seconds",
            "weights_path", "nnue_sha256", "weights_sha256", "metadata_json",
            "completed_at",
        }
        updates = []
        args: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"invalid nnue round field: {key}")
            updates.append(f"{key} = ?")
            args.append(value)
        if updates:
            with self.lock, self.conn:
                args.append(round_id)
                self.conn.execute(
                    f"UPDATE nnue_rounds SET {', '.join(updates)} WHERE id = ?",
                    args,
                )
        return self.get_nnue_round(round_id)

    def cancel_nnue_rounds(self, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE nnue_rounds SET status = 'cancelled', completed_at = ? "
                "WHERE status IN ('collecting', 'settling')",
                (now,),
            )
            self.conn.execute(
                "UPDATE nnue_tasks SET status = 'cancelled', lease_expires = NULL "
                "WHERE status IN ('available', 'leased')"
            )

    def create_nnue_tasks(
        self, round_id: int, version: int,
        shards: list[tuple[int, int]], now: float,
    ) -> list[int]:
        ids: list[int] = []
        with self.lock, self.conn:
            for start, end in shards:
                cursor = self.conn.execute(
                    "INSERT INTO nnue_tasks(round_id, version, start_line, end_line, "
                    "positions, status, created_at) VALUES (?, ?, ?, ?, ?, 'available', ?)",
                    (round_id, version, start, end, end - start, now),
                )
                ids.append(int(cursor.lastrowid))
        return ids

    def nnue_task_by_id(self, task_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT t.*, r.version AS round_version, r.base_version, "
                "r.status AS round_status, r.dataset_positions "
                "FROM nnue_tasks t JOIN nnue_rounds r ON r.id = t.round_id "
                "WHERE t.id = ?",
                (task_id,),
            ).fetchone()
            return self._dict(row)

    def list_nnue_tasks(
        self, round_id: int | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self.lock:
            if round_id is None:
                rows = self.conn.execute(
                    "SELECT t.*, tr.name AS trainer_name, u.username AS owner, "
                    "r.version AS round_version, r.status AS round_status "
                    "FROM nnue_tasks t JOIN nnue_rounds r ON r.id = t.round_id "
                    "LEFT JOIN nnue_trainers tr ON tr.id = t.trainer_id "
                    "LEFT JOIN users u ON u.id = tr.user_id "
                    "ORDER BY t.id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT t.*, tr.name AS trainer_name, u.username AS owner, "
                    "r.version AS round_version, r.status AS round_status "
                    "FROM nnue_tasks t JOIN nnue_rounds r ON r.id = t.round_id "
                    "LEFT JOIN nnue_trainers tr ON tr.id = t.trainer_id "
                    "LEFT JOIN users u ON u.id = tr.user_id "
                    "WHERE t.round_id = ? ORDER BY t.id",
                    (round_id,),
                ).fetchall()
            return [dict(row) for row in rows]

    def claim_nnue_task(
        self, trainer_id: int, lease_seconds: int, now: float
    ) -> dict[str, Any] | None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE nnue_tasks SET status = 'available', trainer_id = NULL, "
                "lease_expires = NULL, attempts = attempts + 1, "
                "error = 'lease expired' "
                "WHERE status = 'leased' AND lease_expires IS NOT NULL "
                "AND lease_expires < ?",
                (now,),
            )
            row = self.conn.execute(
                "SELECT t.id FROM nnue_tasks t JOIN nnue_rounds r ON r.id = t.round_id "
                "WHERE t.status = 'available' AND r.status = 'collecting' "
                "ORDER BY t.id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            task_id = int(row["id"])
            self.conn.execute(
                "UPDATE nnue_tasks SET status = 'leased', trainer_id = ?, "
                "lease_expires = ?, started_at = COALESCE(started_at, ?), "
                "attempts = attempts + 1, error = '' WHERE id = ?",
                (trainer_id, now + lease_seconds, now, task_id),
            )
        return self.nnue_task_by_id(task_id)

    def heartbeat_nnue_task(
        self, task_id: int, trainer_id: int, lease_seconds: int, now: float
    ) -> dict[str, Any]:
        with self.lock:
            task = self.nnue_task_by_id(task_id)
            if task is None:
                return {"ok": False, "http": 404, "error": "task not found"}
            if task["trainer_id"] != trainer_id:
                return {"ok": False, "http": 409, "error": "task belongs to another trainer"}
            if task["status"] == "done":
                return {"ok": True, "cancel": True, "reason": "task already done"}
            if task["status"] == "cancelled" or task["round_status"] != "collecting":
                return {"ok": True, "cancel": True, "reason": "training round closed"}
            if task["status"] != "leased":
                return {"ok": False, "http": 409, "error": "task is not leased"}
            with self.conn:
                self.conn.execute(
                    "UPDATE nnue_tasks SET lease_expires = ? WHERE id = ?",
                    (now + lease_seconds, task_id),
                )
            return {"ok": True, "cancel": False}

    def fail_nnue_task(
        self, task_id: int, trainer_id: int, error: str, now: float
    ) -> dict[str, Any]:
        with self.lock, self.conn:
            task = self.nnue_task_by_id(task_id)
            if task is None:
                return {"ok": False, "http": 404, "error": "task not found"}
            if task["trainer_id"] != trainer_id:
                return {"ok": False, "http": 409, "error": "task belongs to another trainer"}
            if task["status"] != "leased":
                return {"ok": True, "accepted": False, "reason": task["status"]}
            self.conn.execute(
                "UPDATE nnue_tasks SET status = 'available', trainer_id = NULL, "
                "lease_expires = NULL, error = ? WHERE id = ?",
                (error[:1000], task_id),
            )
            self.conn.execute(
                "UPDATE nnue_trainers SET last_error = ? WHERE id = ?",
                (error[:1000], trainer_id),
            )
            return {"ok": True, "accepted": True}

    def complete_nnue_task(
        self, task_id: int, trainer_id: int, positions: int,
        train_loss: float, seconds: float, device: str, gpu_name: str,
        weights_path: str, now: float,
    ) -> dict[str, Any]:
        with self.lock, self.conn:
            task = self.nnue_task_by_id(task_id)
            if task is None:
                return {"ok": False, "http": 404, "error": "task not found"}
            if task["status"] == "cancelled":
                return {"ok": True, "accepted": False, "reason": "cancelled"}
            if task["status"] == "done":
                return {"ok": False, "http": 409, "error": "task already finished"}
            if task["status"] != "leased" or task["trainer_id"] != trainer_id:
                return {"ok": False, "http": 409, "error": "task is not leased to this trainer"}
            round_row = self.get_nnue_round(int(task["round_id"]))
            if round_row is None:
                return {"ok": False, "http": 404, "error": "round not found"}
            if round_row["status"] != "collecting":
                return {"ok": True, "accepted": False, "reason": "round closed"}
            self.conn.execute(
                "UPDATE nnue_tasks SET status = 'done', finished_at = ?, "
                "lease_expires = NULL, error = '' WHERE id = ?",
                (now, task_id),
            )
            self.conn.execute(
                "INSERT INTO nnue_submissions(task_id, round_id, trainer_id, version, "
                "positions, train_loss, seconds, device, gpu_name, weights_path, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task_id, task["round_id"], trainer_id, task["version"],
                    positions, train_loss, seconds, device[:32], gpu_name[:128],
                    weights_path, now,
                ),
            )
            self.conn.execute(
                "UPDATE nnue_trainers SET tasks_done = tasks_done + 1, "
                "positions_done = positions_done + ?, last_error = '' WHERE id = ?",
                (positions, trainer_id),
            )
            self.conn.execute(
                "UPDATE nnue_rounds SET submissions = submissions + 1, "
                "positions = positions + ? WHERE id = ?",
                (positions, task["round_id"]),
            )
            updated = self.get_nnue_round(int(task["round_id"]))
            assert updated is not None
            ready_to_finalize = False
            if (
                updated["status"] == "collecting"
                and int(updated["submissions"]) >= int(updated["target_submissions"])
            ):
                cursor = self.conn.execute(
                    "UPDATE nnue_rounds SET status = 'settling' "
                    "WHERE id = ? AND status = 'collecting'",
                    (task["round_id"],),
                )
                ready_to_finalize = cursor.rowcount > 0
            return {
                "ok": True,
                "accepted": True,
                "task_id": task_id,
                "round": self.get_nnue_round(int(task["round_id"])),
                "ready_to_finalize": ready_to_finalize,
            }

    def nnue_round_submissions(self, round_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT s.*, t.name AS trainer_name, u.username AS owner "
                "FROM nnue_submissions s "
                "JOIN nnue_trainers t ON t.id = s.trainer_id "
                "JOIN users u ON u.id = t.user_id "
                "WHERE s.round_id = ? ORDER BY s.id",
                (round_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Offline NNUE network submissions
    # ------------------------------------------------------------------
    def create_nnue_candidate(
        self, user_id: int, username: str, filename: str, sha256: str,
        size: int, hidden: int, path: str, public_path: str,
        metadata_json: str, notes: str, now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO nnue_candidates(user_id, username, filename, "
                "sha256, size, hidden, path, public_path, metadata_json, notes, "
                "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "'pending', ?)",
                (
                    user_id, username, filename, sha256, size, hidden, path,
                    public_path, metadata_json, notes, now,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def nnue_candidate_by_id(self, candidate_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_candidates WHERE id = ?", (candidate_id,)
            ).fetchone()
            return self._dict(row)

    def list_nnue_candidates(
        self, limit: int = 100, status: str | None = None,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        with self.lock:
            conditions: list[str] = []
            params: list[Any] = []
            if status:
                conditions.append("status = ?")
                params.append(status)
            if user_id is not None:
                conditions.append("user_id = ?")
                params.append(user_id)
            where = " WHERE " + " AND ".join(conditions) if conditions else ""
            params.append(limit)
            rows = self.conn.execute(
                "SELECT * FROM nnue_candidates" + where + " ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(row) for row in rows]

    def update_nnue_candidate_review(
        self, candidate_id: int, status: str, reviewer: str,
        review_note: str, now: float,
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE nnue_candidates SET status = ?, reviewer = ?, "
                "review_note = ?, reviewed_at = ? WHERE id = ?",
                (status, reviewer, review_note, now, candidate_id),
            )

    def counts(self) -> dict[str, int]:
        with self.lock:
            tests = self.conn.execute("SELECT COUNT(*) AS n FROM tests").fetchone()["n"]
            active = self.conn.execute(
                "SELECT COUNT(*) AS n FROM tests WHERE status NOT IN "
                "('passed','failed','inconclusive','cancelled','error')"
            ).fetchone()["n"]
            users = self.conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
            pending_users = self.conn.execute(
                "SELECT COUNT(*) AS n FROM users WHERE status = 'pending'"
            ).fetchone()["n"]
            games = self.conn.execute(
                "SELECT COALESCE(SUM(games), 0) AS n FROM tests"
            ).fetchone()["n"]
            builds = self.conn.execute("SELECT COUNT(*) AS n FROM builds").fetchone()["n"]
        worker_counts = self.worker_counts()
        return {
            "tests": int(tests),
            "active_tests": int(active),
            "users": int(users),
            "pending_users": int(pending_users),
            "workers": sum(worker_counts.values()),
            "pending_workers": worker_counts.get("pending", 0),
            "approved_workers": worker_counts.get("approved", 0),
            "games": int(games),
            "builds": int(builds),
        }
