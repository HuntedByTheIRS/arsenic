"""SQLite persistence for Trioxide Test."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .selfplay_quality import merge_quality_summaries, parse_quality_json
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
            self._ensure_column(
                "nnue_candidates", "public_path",
                "ALTER TABLE nnue_candidates ADD COLUMN public_path TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "tests", "pentanomial_json",
                "ALTER TABLE tests ADD COLUMN pentanomial_json TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "chunks", "pair_counts_json",
                "ALTER TABLE chunks ADD COLUMN pair_counts_json TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "nnue_candidates", "parent_sha256",
                "ALTER TABLE nnue_candidates ADD COLUMN parent_sha256 TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "nnue_candidates", "lineage_json",
                "ALTER TABLE nnue_candidates ADD COLUMN lineage_json TEXT NOT NULL DEFAULT '[]'",
            )
            self._ensure_column(
                "tests", "stage_index",
                "ALTER TABLE tests ADD COLUMN stage_index INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "tests", "stage_results_json",
                "ALTER TABLE tests ADD COLUMN stage_results_json TEXT NOT NULL DEFAULT '[]'",
            )
            self._ensure_column(
                "chunks", "stage",
                "ALTER TABLE chunks ADD COLUMN stage INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "workers", "cpu_model",
                "ALTER TABLE workers ADD COLUMN cpu_model TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "workers", "bench_nps",
                "ALTER TABLE workers ADD COLUMN bench_nps INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "chunks", "nodes",
                "ALTER TABLE chunks ADD COLUMN nodes INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "chunks", "elapsed_ms",
                "ALTER TABLE chunks ADD COLUMN elapsed_ms INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "selfplay_batches", "binary_path",
                "ALTER TABLE selfplay_batches ADD COLUMN binary_path TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_batches", "binary_sha256",
                "ALTER TABLE selfplay_batches ADD COLUMN binary_sha256 TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_batches", "binary_bytes",
                "ALTER TABLE selfplay_batches ADD COLUMN binary_bytes INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "selfplay_batches", "recipe_json",
                "ALTER TABLE selfplay_batches ADD COLUMN recipe_json TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_batches", "openings_sha256",
                "ALTER TABLE selfplay_batches ADD COLUMN openings_sha256 TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_batches", "worker_version",
                "ALTER TABLE selfplay_batches ADD COLUMN worker_version TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_batches", "board_duplicate_groups",
                "ALTER TABLE selfplay_batches ADD COLUMN board_duplicate_groups INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "selfplay_batches", "board_duplicate_lines",
                "ALTER TABLE selfplay_batches ADD COLUMN board_duplicate_lines INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "selfplay_batches", "board_conflict_groups",
                "ALTER TABLE selfplay_batches ADD COLUMN board_conflict_groups INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "selfplay_batches", "quality_json",
                "ALTER TABLE selfplay_batches ADD COLUMN quality_json TEXT NOT NULL DEFAULT ''",
            )
            self._ensure_column(
                "selfplay_state", "quality_json",
                "ALTER TABLE selfplay_state ADD COLUMN quality_json TEXT NOT NULL DEFAULT ''",
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO nnue_state(id, created_at, updated_at) "
                "VALUES (1, 0, 0)"
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO selfplay_state(id, created_at, updated_at) "
                "VALUES (1, 0, 0)"
            )
            self.conn.commit()

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        columns = {
            row["name"]
            for row in self.conn.execute(f"PRAGMA table_info({table})")
        }
        if columns and column not in columns:
            self.conn.execute(ddl)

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
        cpu_model: str = "",
        bench_nps: int = 0,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO workers(user_id, name, secret_hash, target, cpu_count, "
                "concurrency, version, ip, created_at, last_seen, status, "
                "cpu_model, bench_nps) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    user_id, name, secret_hash, target, cpu_count, concurrency,
                    version, ip, now, now, status, cpu_model, bench_nps,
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
                "w.version, w.cpu_model, w.bench_nps, w.created_at, w.last_seen, "
                "w.status, w.chunks_done, "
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
                        "SELECT SUM(games) AS assigned FROM chunks "
                        "WHERE test_id = ? AND status NOT IN ('failed','cancelled') "
                        "AND stage = ?",
                        (test["id"], int(test.get("stage_index") or 0)),
                    ).fetchone()
                    count_row = self.conn.execute(
                        "SELECT COUNT(*) AS count FROM chunks WHERE test_id = ?",
                        (test["id"],),
                    ).fetchone()
                    assigned = int(totals["assigned"] or 0)
                    max_games = int(config["max_games"])
                    if assigned >= max_games:
                        continue
                    chunk_games = min(int(config["chunk_games"]), max_games - assigned)
                    next_index = int(count_row["count"])
                    seed = int.from_bytes(
                        __import__("secrets").token_bytes(4), "big"
                    ) & 0x7FFFFFFF
                    cursor = self.conn.execute(
                        "INSERT INTO chunks(test_id, idx, games, seed, status, worker_id, "
                        "lease_expires, created_at, started_at, stage) "
                        "VALUES (?, ?, ?, ?, 'leased', ?, ?, ?, ?, ?)",
                        (
                            test["id"], next_index, chunk_games, seed, worker_id,
                            now + lease_seconds, now, now,
                            int(test.get("stage_index") or 0),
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

    def _aggregate_pair_counts(self, test_id: int, stage: int = 0) -> str:
        rows = self.conn.execute(
            "SELECT games, pair_counts_json FROM chunks "
            "WHERE test_id = ? AND status = 'done' AND games > 0 AND stage = ?",
            (test_id, stage),
        ).fetchall()
        if not rows:
            return ""
        totals = [0, 0, 0, 0, 0]
        games = 0
        for row in rows:
            raw = row["pair_counts_json"] or ""
            if not raw:
                return ""
            try:
                counts = json.loads(raw)
            except ValueError:
                return ""
            if not isinstance(counts, list) or len(counts) != 5:
                return ""
            for index in range(5):
                totals[index] += int(counts[index])
            games += int(row["games"] or 0)
        if sum(totals) * 2 != games:
            return ""
        return json.dumps(totals)

    def submit_chunk_result(
        self, chunk_id: int, worker_id: int, wins: int, draws: int, losses: int,
        pgn_rel: str, now: float, pair_counts: list[int] | None = None,
        nodes: int = 0, elapsed_ms: int = 0,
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
            stage_index = int(test.get("stage_index") or 0)
            if int(chunk.get("stage") or 0) != stage_index:
                self.conn.execute(
                    "UPDATE chunks SET status = 'cancelled' WHERE id = ?", (chunk_id,)
                )
                return {
                    "ok": True,
                    "accepted": False,
                    "reason": "stage_finished",
                    "stage": stage_index,
                }
            if games != int(chunk["games"]):
                return {
                    "ok": False,
                    "http": 400,
                    "error": f"expected {chunk['games']} games, got {games}",
                }
            self.conn.execute(
                "UPDATE chunks SET status = 'done', finished_at = ?, candidate_wins = ?, "
                "draws = ?, baseline_wins = ?, pgn_path = ?, error = '', "
                "pair_counts_json = ?, nodes = ?, elapsed_ms = ? WHERE id = ?",
                (
                    now, wins, draws, losses, pgn_rel,
                    json.dumps(pair_counts) if pair_counts is not None else "",
                    nodes, elapsed_ms, chunk_id,
                ),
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
            stage_advanced = False
            stage_results_update: str | None = None
            if state["decision"] == "accept_h1":
                stages = config.get("stages") or []
                if stages and stage_index + 1 < len(stages):
                    try:
                        stage_results = json.loads(
                            test.get("stage_results_json") or "[]"
                        )
                    except ValueError:
                        stage_results = []
                    if not isinstance(stage_results, list):
                        stage_results = []
                    stage_results.append(
                        {
                            "index": stage_index,
                            "name": stages[stage_index].get("name", f"stage-{stage_index + 1}"),
                            "games": total_games,
                            "wins": total_wins,
                            "draws": total_draws,
                            "losses": total_losses,
                            "llr": state["llr"],
                            "elo": state["elo"],
                            "control": stages[stage_index].get("control", config.get("control")),
                        }
                    )
                    next_stage = stages[stage_index + 1]
                    config["control"] = next_stage["control"]
                    config["sprt"] = next_stage["sprt"]
                    config["max_games"] = next_stage["max_games"]
                    config["chunk_games"] = next_stage["chunk_games"]
                    new_stage_index = stage_index + 1
                    self.conn.execute(
                        "UPDATE tests SET games = 0, wins = 0, draws = 0, losses = 0, "
                        "llr = 0, status = 'running', finish_reason = 'stage_passed', "
                        "finished_at = NULL, last_activity = ?, config_json = ?, "
                        "stage_index = ?, stage_results_json = ?, pentanomial_json = '' "
                        "WHERE id = ?",
                        (
                            now, json.dumps(config, sort_keys=True), new_stage_index,
                            json.dumps(stage_results), test["id"],
                        ),
                    )
                    self.conn.execute(
                        "UPDATE chunks SET status = 'cancelled' WHERE test_id = ? "
                        "AND stage = ? AND status IN ('available','leased')",
                        (test["id"], stage_index),
                    )
                    stage_advanced = True
                else:
                    new_status = "passed"
                    finish_reason = "sprt_accept_h1"
                    finished_at = now
                    if stages:
                        try:
                            final_results = json.loads(
                                test.get("stage_results_json") or "[]"
                            )
                        except ValueError:
                            final_results = []
                        if not isinstance(final_results, list):
                            final_results = []
                        final_results.append(
                            {
                                "index": stage_index,
                                "name": stages[stage_index].get(
                                    "name", f"stage-{stage_index + 1}"
                                ),
                                "games": total_games,
                                "wins": total_wins,
                                "draws": total_draws,
                                "losses": total_losses,
                                "llr": state["llr"],
                                "elo": state["elo"],
                                "control": stages[stage_index].get(
                                    "control", config.get("control")
                                ),
                            }
                        )
                        stage_results_update = json.dumps(final_results)
            elif state["decision"] == "accept_h0":
                new_status = "failed"
                finish_reason = "sprt_accept_h0"
                finished_at = now
            elif total_games >= int(config["max_games"]):
                new_status = "inconclusive"
                finish_reason = "max_games"
                finished_at = now
            if not stage_advanced:
                self.conn.execute(
                    "UPDATE tests SET games = ?, wins = ?, draws = ?, losses = ?, llr = ?, "
                    "status = ?, finish_reason = ?, finished_at = ?, last_activity = ?, "
                    "started_at = COALESCE(started_at, ?), pentanomial_json = ?, "
                    "stage_results_json = ? WHERE id = ?",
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
                        self._aggregate_pair_counts(test["id"], stage_index),
                        stage_results_update
                        if stage_results_update is not None
                        else (test.get("stage_results_json") or "[]"),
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
                "stage_advanced": stage_advanced,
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
                "w.cpu_count AS worker_cpu_count, w.cpu_model AS worker_cpu_model, "
                "w.bench_nps AS worker_bench_nps, "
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
            "hidden", "version", "dataset_positions", "weights_path",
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

    # ------------------------------------------------------------------
    # Offline NNUE network submissions
    # ------------------------------------------------------------------
    def create_nnue_candidate(
        self, user_id: int, username: str, filename: str, sha256: str,
        size: int, hidden: int, path: str, public_path: str,
        metadata_json: str, notes: str, now: float,
        parent_sha256: str = "", lineage_json: str = "[]",
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO nnue_candidates(user_id, username, filename, "
                "sha256, size, hidden, path, public_path, metadata_json, notes, "
                "status, created_at, parent_sha256, lineage_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    user_id, username, filename, sha256, size, hidden, path,
                    public_path, metadata_json, notes, now, parent_sha256,
                    lineage_json,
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

    def nnue_candidates_by_sha(self, sha256: str) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM nnue_candidates WHERE sha256 = ? ORDER BY id",
                (sha256,),
            ).fetchall()
            return [dict(row) for row in rows]

    def nnue_candidate_by_sha(self, sha256: str) -> dict[str, Any] | None:
        rows = self.nnue_candidates_by_sha(sha256)
        return rows[-1] if rows else None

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

    def create_telemetry_run(
        self, label: str, commit_sha: str, target: str, depth: int,
        positions: int, summary_json: str, positions_json: str,
        created_by: str, now: float,
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO telemetry_runs(label, commit_sha, target, depth, "
                "positions, summary_json, positions_json, created_by, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    label[:128], commit_sha, target, depth, positions,
                    summary_json, positions_json, created_by[:64], now,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def telemetry_run_by_id(self, run_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM telemetry_runs WHERE id = ?", (run_id,)
            ).fetchone()
            return self._dict(row)

    def list_telemetry_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM telemetry_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def create_bisect(self, fields: dict[str, Any], now: float) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO bisects(name, user_id, good_sha, bad_sha, low_sha, "
                "high_sha, target, config_json, status, steps_json, created_at, "
                "started_at, last_activity) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', '[]', ?, ?, ?)",
                (
                    fields.get("name", ""),
                    fields.get("user_id"),
                    fields["good_sha"],
                    fields["bad_sha"],
                    fields["low_sha"],
                    fields["high_sha"],
                    fields.get("target", ""),
                    json.dumps(fields["config"], sort_keys=True),
                    now,
                    now,
                    now,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def get_bisect(self, bisect_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM bisects WHERE id = ?", (bisect_id,)
            ).fetchone()
            return self._dict(row)

    def bisect_by_test_id(self, test_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM bisects WHERE current_test_id = ? AND status = 'running'",
                (test_id,),
            ).fetchone()
            return self._dict(row)

    def list_bisects(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM bisects ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def update_bisect(
        self, bisect_id: int, fields: dict[str, Any], now: float
    ) -> None:
        allowed = {
            "low_sha", "high_sha", "current_test_id", "steps_json",
            "first_bad_sha", "finish_reason", "status", "finished_at",
        }
        updates = ["last_activity = ?"]
        args: list[Any] = [now]
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"invalid bisect field: {key}")
            updates.append(f"{key} = ?")
            args.append(value)
        args.append(bisect_id)
        with self.lock, self.conn:
            self.conn.execute(
                f"UPDATE bisects SET {', '.join(updates)} WHERE id = ?", args
            )

    def create_nnue_tournament(
        self, fields: dict[str, Any], matches: list[tuple[int, int]], now: float
    ) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO nnue_tournaments(name, user_id, base_ref, base_sha, "
                "config_json, network_ids_json, status, created_at, started_at, "
                "last_activity) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)",
                (
                    fields.get("name", ""),
                    fields.get("user_id"),
                    fields.get("base_ref", "main"),
                    fields["base_sha"],
                    json.dumps(fields["config"], sort_keys=True),
                    json.dumps(fields["network_ids"]),
                    now,
                    now,
                    now,
                ),
            )
            assert cursor.lastrowid is not None
            tournament_id = int(cursor.lastrowid)
            for index, (network_a, network_b) in enumerate(matches):
                self.conn.execute(
                    "INSERT INTO nnue_tournament_matches(tournament_id, idx, "
                    "network_a, network_b, status, created_at) "
                    "VALUES (?, ?, ?, ?, 'pending', ?)",
                    (tournament_id, index, network_a, network_b, now),
                )
            return tournament_id

    def get_nnue_tournament(self, tournament_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_tournaments WHERE id = ?", (tournament_id,)
            ).fetchone()
            return self._dict(row)

    def list_nnue_tournaments(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM nnue_tournaments ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def update_nnue_tournament(
        self, tournament_id: int, fields: dict[str, Any], now: float
    ) -> None:
        allowed = {
            "status", "current_match_id", "finished_at",
        }
        updates = ["last_activity = ?"]
        args: list[Any] = [now]
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"invalid nnue tournament field: {key}")
            updates.append(f"{key} = ?")
            args.append(value)
        args.append(tournament_id)
        with self.lock, self.conn:
            self.conn.execute(
                f"UPDATE nnue_tournaments SET {', '.join(updates)} WHERE id = ?",
                args,
            )

    def nnue_tournament_matches(self, tournament_id: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM nnue_tournament_matches WHERE tournament_id = ? "
                "ORDER BY idx",
                (tournament_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def nnue_tournament_match_by_id(self, match_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_tournament_matches WHERE id = ?", (match_id,)
            ).fetchone()
            return self._dict(row)

    def nnue_tournament_match_by_test_id(self, test_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT m.*, t.config_json AS tournament_config_json, "
                "t.status AS tournament_status, t.name AS tournament_name, "
                "t.network_ids_json AS tournament_network_ids_json, "
                "t.base_sha AS tournament_base_sha "
                "FROM nnue_tournament_matches m "
                "JOIN nnue_tournaments t ON t.id = m.tournament_id "
                "WHERE m.test_id = ?",
                (test_id,),
            ).fetchone()
            return self._dict(row)

    def next_pending_nnue_tournament_match(
        self, tournament_id: int
    ) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM nnue_tournament_matches WHERE tournament_id = ? "
                "AND status = 'pending' ORDER BY idx LIMIT 1",
                (tournament_id,),
            ).fetchone()
            return self._dict(row)

    def update_nnue_tournament_match(
        self, match_id: int, fields: dict[str, Any]
    ) -> None:
        allowed = {"test_id", "status", "result_json", "finished_at"}
        updates = []
        args: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"invalid nnue tournament match field: {key}")
            updates.append(f"{key} = ?")
            args.append(value)
        if not updates:
            return
        args.append(match_id)
        with self.lock, self.conn:
            self.conn.execute(
                f"UPDATE nnue_tournament_matches SET {', '.join(updates)} WHERE id = ?",
                args,
            )

    # ------------------------------------------------------------------
    # Distributed self-play positions
    # ------------------------------------------------------------------
    def get_selfplay_state(self) -> dict[str, Any]:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM selfplay_state WHERE id = 1"
            ).fetchone()
            if row is None:
                with self.conn:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO selfplay_state(id, created_at, updated_at) "
                        "VALUES (1, 0, 0)"
                    )
                row = self.conn.execute(
                    "SELECT * FROM selfplay_state WHERE id = 1"
                ).fetchone()
            return dict(row)

    def expire_selfplay_claims(self, cutoff: float, now: float) -> int:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "UPDATE selfplay_batches SET status = 'expired', "
                "error = 'claim expired', completed_at = ? "
                "WHERE status = 'claimed' AND created_at < ?",
                (now, cutoff),
            )
            return int(cursor.rowcount)

    def active_selfplay_claims(self, user_id: int) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM selfplay_batches "
                "WHERE user_id = ? AND status = 'claimed'",
                (int(user_id),),
            ).fetchone()
            return int(row["n"]) if row is not None else 0

    def requeue_selfplay_batch(self, batch_id: int) -> bool:
        with self.lock, self.conn:
            cursor = self.conn.execute(
                "UPDATE selfplay_batches SET status = 'claimed', error = '', "
                "positions = 0, added = 0, duplicates = 0, "
                "board_duplicate_groups = 0, board_duplicate_lines = 0, "
                "board_conflict_groups = 0, bytes = 0, "
                "shard_path = '', shard_sha256 = '', binary_path = '', "
                "binary_sha256 = '', binary_bytes = 0, recipe_json = '', "
                "openings_sha256 = '', worker_version = '', duration_ms = 0, "
                "quality_json = '', completed_at = NULL "
                "WHERE id = ? AND status IN ('failed', 'expired')",
                (int(batch_id),),
            )
            return int(cursor.rowcount) > 0

    def claim_selfplay_batch(
        self,
        user_id: int,
        username: str,
        games: int,
        now: float,
        worker_name: str = "",
        worker_threads: int = 0,
        cpu_model: str = "",
    ) -> dict[str, Any]:
        with self.lock, self.conn:
            state = self.conn.execute(
                "SELECT next_seed FROM selfplay_state WHERE id = 1"
            ).fetchone()
            seed = int(state["next_seed"] or 1) if state is not None else 1
            self.conn.execute(
                "INSERT OR IGNORE INTO selfplay_state(id, created_at, updated_at) "
                "VALUES (1, 0, 0)"
            )
            self.conn.execute(
                "UPDATE selfplay_state SET next_seed = ? WHERE id = 1", (seed + 1,)
            )
            cursor = self.conn.execute(
                "INSERT INTO selfplay_batches("
                "user_id, username, seed, games, status, worker_name, "
                "worker_threads, cpu_model, created_at"
                ") VALUES (?, ?, ?, ?, 'claimed', ?, ?, ?, ?)",
                (
                    user_id, username, seed, games, worker_name[:64],
                    max(0, int(worker_threads)), cpu_model[:128], now,
                ),
            )
            batch_id = int(cursor.lastrowid)
        row = self.selfplay_batch_by_id(batch_id)
        assert row is not None
        return row

    def selfplay_batch_by_id(self, batch_id: int) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM selfplay_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            return self._dict(row)

    def selfplay_existing_keys(self, keys: list[str]) -> set[str]:
        existing: set[str] = set()
        unique = list(dict.fromkeys(keys))
        with self.lock:
            for offset in range(0, len(unique), 400):
                chunk = unique[offset:offset + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"SELECT key FROM selfplay_keys WHERE key IN ({placeholders})",
                    chunk,
                ).fetchall()
                existing.update(str(row["key"]) for row in rows)
        return existing

    def accept_selfplay_batch(
        self,
        batch_id: int,
        keys: list[str],
        positions: int,
        added: int,
        duplicates: int,
        raw_bytes: int,
        shard_path: str,
        shard_sha256: str,
        games: int,
        duration_ms: int,
        worker_name: str,
        worker_threads: int,
        cpu_model: str,
        now: float,
        binary_path: str = "",
        binary_sha256: str = "",
        binary_bytes: int = 0,
        recipe_json: str = "",
        openings_sha256: str = "",
        worker_version: str = "",
        board_duplicate_groups: int = 0,
        board_duplicate_lines: int = 0,
        board_conflict_groups: int = 0,
        quality_json: str = "",
    ) -> dict[str, Any]:
        with self.lock, self.conn:
            for offset in range(0, len(keys), 400):
                chunk = keys[offset:offset + 400]
                self.conn.executemany(
                    "INSERT OR IGNORE INTO selfplay_keys(key, batch_id) VALUES (?, ?)",
                    [(key, batch_id) for key in chunk],
                )
            state_row = self.conn.execute(
                "SELECT quality_json FROM selfplay_state WHERE id = 1"
            ).fetchone()
            current_quality = parse_quality_json(
                state_row["quality_json"] if state_row is not None else ""
            )
            batch_quality = parse_quality_json(quality_json)
            merged_quality = merge_quality_summaries(current_quality, batch_quality)
            merged_quality_json = (
                json.dumps(merged_quality, sort_keys=True, separators=(",", ":"))
                if merged_quality else ""
            )
            stored_quality = (
                quality_json[:65536] if isinstance(quality_json, str) else ""
            )
            self.conn.execute(
                "UPDATE selfplay_batches SET status = 'accepted', games = ?, "
                "positions = ?, added = ?, duplicates = ?, bytes = ?, "
                "board_duplicate_groups = ?, board_duplicate_lines = ?, "
                "board_conflict_groups = ?, "
                "shard_path = ?, shard_sha256 = ?, "
                "binary_path = ?, binary_sha256 = ?, binary_bytes = ?, "
                "recipe_json = ?, openings_sha256 = ?, worker_version = ?, "
                "duration_ms = ?, worker_name = ?, worker_threads = ?, "
                "cpu_model = ?, quality_json = ?, error = '', completed_at = ? "
                "WHERE id = ?",
                (
                    games, positions, added, duplicates, raw_bytes,
                    max(0, int(board_duplicate_groups)),
                    max(0, int(board_duplicate_lines)),
                    max(0, int(board_conflict_groups)),
                    shard_path, shard_sha256, binary_path, binary_sha256,
                    max(0, int(binary_bytes)), recipe_json[:4096],
                    openings_sha256[:64], worker_version[:64],
                    max(0, int(duration_ms)),
                    worker_name[:64], max(0, int(worker_threads)),
                    cpu_model[:128], stored_quality, now, batch_id,
                ),
            )
            self.conn.execute(
                "UPDATE selfplay_state SET version = version + 1, "
                "positions = positions + ?, bytes = bytes + ?, "
                "shards = shards + ?, batches = batches + 1, games = games + ?, "
                "duplicates = duplicates + ?, quality_json = ?, "
                "updated_at = ? WHERE id = 1",
                (
                    added, raw_bytes if added > 0 else 0,
                    1 if added > 0 and shard_path else 0, games, duplicates,
                    merged_quality_json, now,
                ),
            )
            row = self.conn.execute(
                "SELECT * FROM selfplay_state WHERE id = 1"
            ).fetchone()
            assert row is not None
            return dict(row)

    def fail_selfplay_batch(self, batch_id: int, error: str, now: float) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE selfplay_batches SET status = 'failed', error = ?, "
                "completed_at = ? WHERE id = ? AND status = 'claimed'",
                (str(error)[:1000], now, batch_id),
            )

    def update_selfplay_batch_shard(
        self,
        batch_id: int,
        shard_path: str,
        shard_sha256: str,
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE selfplay_batches SET shard_path = ?, shard_sha256 = ?, "
                "binary_path = '', binary_sha256 = '', binary_bytes = 0 WHERE id = ?",
                (shard_path, shard_sha256, batch_id),
            )

    def update_selfplay_shard_binary(
        self,
        batch_id: int,
        binary_path: str,
        binary_sha256: str,
        binary_bytes: int,
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE selfplay_batches SET binary_path = ?, binary_sha256 = ?, "
                "binary_bytes = ? WHERE id = ?",
                (binary_path, binary_sha256, max(0, int(binary_bytes)), batch_id),
            )

    def list_selfplay_batches(
        self, limit: int = 100, status: str | None = None,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if status:
            clauses.append("status = ?")
            args.append(status)
        if user_id is not None:
            clauses.append("user_id = ?")
            args.append(int(user_id))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(max(1, min(int(limit), 500)))
        with self.lock:
            rows = self.conn.execute(
                f"SELECT * FROM selfplay_batches{where} ORDER BY id DESC LIMIT ?",
                args,
            ).fetchall()
            return [dict(row) for row in rows]

    def selfplay_quality_batches(
        self, limit: int = 20, before_id: int | None = None
    ) -> tuple[list[dict[str, Any]], bool]:
        clauses = ["status = 'accepted'", "quality_json != ''"]
        args: list[Any] = []
        if before_id is not None:
            clauses.append("id < ?")
            args.append(int(before_id))
        args.append(max(1, min(int(limit), 100)) + 1)
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, username, seed, games, positions, added, duplicates, "
                "bytes, shard_sha256, recipe_json, openings_sha256, "
                "worker_version, worker_name, worker_threads, cpu_model, "
                "duration_ms, quality_json, completed_at "
                "FROM selfplay_batches WHERE " + " AND ".join(clauses) +
                " ORDER BY id DESC LIMIT ?",
                args,
            ).fetchall()
        has_more = len(rows) > max(1, min(int(limit), 100))
        return [dict(row) for row in rows[:max(1, min(int(limit), 100))]], has_more

    def selfplay_snapshot(self, contributor_limit: int = 50) -> dict[str, Any]:
        """Read state, shard rows, and contributor data under one lock hold."""
        with self.lock:
            state_row = self.conn.execute(
                "SELECT * FROM selfplay_state WHERE id = 1"
            ).fetchone()
            assert state_row is not None
            shard_rows = self.conn.execute(
                "SELECT id, username, added AS positions, bytes, shard_path, "
                "shard_sha256, binary_path, binary_sha256, binary_bytes, "
                "recipe_json, openings_sha256, worker_version, "
                "created_at, completed_at "
                "FROM selfplay_batches WHERE status = 'accepted' "
                "AND shard_path != '' ORDER BY id ASC"
            ).fetchall()
            contributor_rows = self.conn.execute(
                "SELECT username, COUNT(*) AS batches, COALESCE(SUM(games), 0) AS games, "
                "COALESCE(SUM(positions), 0) AS positions, "
                "COALESCE(SUM(added), 0) AS added, "
                "COALESCE(SUM(duplicates), 0) AS duplicates, MAX(completed_at) AS last_at "
                "FROM selfplay_batches WHERE status = 'accepted' "
                "GROUP BY username ORDER BY added DESC, last_at DESC LIMIT ?",
                (max(1, min(int(contributor_limit), 100)),),
            ).fetchall()
            total = self.conn.execute(
                "SELECT COUNT(DISTINCT username) AS n FROM selfplay_batches "
                "WHERE status = 'accepted'"
            ).fetchone()
            return {
                "state": dict(state_row),
                "shards": [dict(row) for row in shard_rows],
                "contributors": [dict(row) for row in contributor_rows],
                "contributor_count": int(total["n"]) if total is not None else 0,
            }

    def selfplay_contributors(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT username, COUNT(*) AS batches, COALESCE(SUM(games), 0) AS games, "
                "COALESCE(SUM(positions), 0) AS positions, "
                "COALESCE(SUM(added), 0) AS added, "
                "COALESCE(SUM(duplicates), 0) AS duplicates, MAX(completed_at) AS last_at "
                "FROM selfplay_batches WHERE status = 'accepted' "
                "GROUP BY username ORDER BY added DESC, last_at DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def selfplay_shards(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, username, added AS positions, bytes, shard_path, "
                "shard_sha256, binary_path, binary_sha256, binary_bytes, "
                "recipe_json, openings_sha256, worker_version, "
                "created_at, completed_at "
                "FROM selfplay_batches WHERE status = 'accepted' "
                "AND shard_path != '' ORDER BY id ASC"
            ).fetchall()
            return [dict(row) for row in rows]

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