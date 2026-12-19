"""Core Trioxide Test service: accounts, workers, tests, webhooks."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import nnue
from .auth import hash_password, token_hash
from .builds import BuildManager
from .config import Config, host_target
from .db import TERMINAL_STATUSES, Database
from .github import GitHubClient, GitHubError
from .repo import GitError, GitRepo
from .stats import llr_chart, llr_history, sprt_state
from .utils import now_ts, safe_http_url, sha256_hex
from .validation import (
    ValidationError,
    normalize_test_config,
    validate_filename,
    validate_ref,
    validate_target,
)


class ServiceError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class TTestService:
    def __init__(
        self,
        config: Config,
        db: Database | None = None,
        repo: GitRepo | None = None,
        github: GitHubClient | None = None,
        builds: BuildManager | None = None,
    ) -> None:
        self.config = config
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        (self.config.data_dir / "pgns").mkdir(parents=True, exist_ok=True)
        self.db = db or Database(config.data_dir / "ttest.sqlite3")
        self.repo = repo or GitRepo(config.repo, config.repo_url)
        self.github = github or GitHubClient(config.github_token, config.github_repo)
        self.builds = builds or BuildManager(config, self.db, self.repo)
        self.auto_targets = config.effective_auto_targets()
        if config.start_background:
            self.builds.start()

    def close(self) -> None:
        self.builds.stop()
        self.db.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def target(self) -> str:
        return host_target()

    def public_test_url(self, test_id: int) -> str:
        return f"{self.config.public_url.rstrip('/')}/tests/{test_id}"

    def note(self, message: str) -> None:
        if self.config.log_level >= 1:
            print(f"[ttest] {message}", file=sys.stderr, flush=True)

    def audit(
        self, username: str, action: str, detail: str, ip: str = "",
        user_id: int | None = None, now: float | None = None,
    ) -> None:
        self.db.audit(
            username, action, detail, ip, user_id, now if now is not None else now_ts()
        )

    def online_window(self) -> int:
        return max(
            self.config.online_window_seconds, self.config.heartbeat_seconds * 4
        )

    # ------------------------------------------------------------------
    # Accounts and user management
    # ------------------------------------------------------------------
    def create_user(
        self, username: str, password: str, email: str = "",
        role: str = "user", status: str = "active", approved_by: str = "system",
    ) -> dict[str, Any]:
        from .validation import validate_email, validate_password, validate_username

        username = validate_username(username)
        email = validate_email(email)
        password = validate_password(password)
        now = now_ts()
        user_id = self.db.create_user(
            username, email, hash_password(password), role, status, now, approved_by
        )
        user = self.db.user_by_id(user_id)
        assert user is not None
        return user

    def set_user_status(
        self, user_id: int, status: str, actor: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        user = self.db.user_by_id(user_id)
        if user is None:
            raise ServiceError(404, "user not found")
        if status not in ("active", "disabled", "pending"):
            raise ServiceError(400, "invalid user status")
        if status != "active" and user["role"] == "admin":
            if self.db.active_admin_count(exclude_id=user_id) == 0:
                raise ServiceError(400, "cannot disable the last active administrator")
        self.db.set_user_status(user_id, status, actor["username"], now_ts())
        if status == "disabled":
            self.db.revoke_worker_tokens_for_user(user_id, now_ts())
            self.db.disable_user_workers(user_id)
        action = {"active": "user.approve", "disabled": "user.disable", "pending": "user.pending"}[status]
        self.audit(
            actor["username"], action, f"user #{user_id} {user['username']} -> {status}",
            ip, actor["id"],
        )
        updated = self.db.user_by_id(user_id)
        assert updated is not None
        return updated

    def set_user_role(
        self, user_id: int, role: str, actor: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        user = self.db.user_by_id(user_id)
        if user is None:
            raise ServiceError(404, "user not found")
        if role not in ("user", "admin"):
            raise ServiceError(400, "invalid role")
        if role == "user" and user["role"] == "admin":
            if self.db.active_admin_count(exclude_id=user_id) == 0:
                raise ServiceError(400, "cannot demote the last active administrator")
        self.db.set_user_role(user_id, role)
        self.audit(
            actor["username"], "user.role",
            f"user #{user_id} {user['username']} -> {role}", ip, actor["id"],
        )
        updated = self.db.user_by_id(user_id)
        assert updated is not None
        return updated

    # ------------------------------------------------------------------
    # Worker registration and authentication
    # ------------------------------------------------------------------
    def register_worker(
        self, payload: dict[str, Any], ip: str, now: float | None = None
    ) -> dict[str, Any]:
        now = now if now is not None else now_ts()
        name = " ".join(str(payload.get("name", "")).split())[:64] or "worker"
        try:
            target = validate_target(str(payload.get("target", "")))
        except ValidationError as error:
            raise ServiceError(400, str(error)) from error
        try:
            cpu_count = int(payload.get("cpu_count", 1))
            concurrency = int(payload.get("concurrency", 1))
        except (TypeError, ValueError) as error:
            raise ServiceError(400, "cpu_count and concurrency must be integers") from error
        if not 1 <= cpu_count <= 1024 or not 1 <= concurrency <= 64:
            raise ServiceError(400, "cpu_count or concurrency out of range")
        version = str(payload.get("version", ""))[:32]
        key = str(payload.get("key") or payload.get("invite") or "").strip()
        if not key:
            raise ServiceError(403, "a worker key is required; create one in your account page")
        token = self.db.worker_token_by_hash(token_hash(key))
        if token is None or token["revoked_at"] is not None:
            raise ServiceError(403, "worker key is invalid or revoked")
        owner = self.db.user_by_id(int(token["user_id"]))
        if owner is None or owner["status"] != "active":
            raise ServiceError(403, "the account owning this worker key is not active")
        self.db.touch_worker_token(int(token["id"]), now)
        secret = secrets.token_urlsafe(32)
        status = "approved" if self.config.auto_approve_workers else "pending"
        worker_id = self.db.create_worker(
            int(owner["id"]), name, token_hash(secret), target, cpu_count,
            concurrency, version, ip, status, now,
        )
        self.audit(
            owner["username"], "worker.register",
            f"worker #{worker_id} {name} ({target}) {status}", ip, int(owner["id"]), now,
        )
        return {
            "worker_id": worker_id,
            "secret": secret,
            "status": status,
            "heartbeat_seconds": self.config.heartbeat_seconds,
            "server_time": now,
        }

    def worker_for_token(self, secret: str) -> dict[str, Any] | None:
        if not secret:
            return None
        return self.db.worker_by_secret_hash(token_hash(secret))

    def worker_heartbeat(
        self, worker: dict[str, Any], ip: str, now: float | None = None
    ) -> dict[str, Any]:
        now = now if now is not None else now_ts()
        self.db.touch_worker(int(worker["id"]), now, ip)
        if worker["status"] == "disabled" or worker["owner_status"] != "active":
            raise ServiceError(403, "worker disabled")
        return {
            "ok": True,
            "worker_status": worker["status"],
            "heartbeat_seconds": self.config.heartbeat_seconds,
            "lease_seconds": self.config.lease_seconds,
            "server_time": now,
        }

    def claim_for_worker(self, worker: dict[str, Any]) -> dict[str, Any]:
        if worker["owner_status"] != "active":
            raise ServiceError(403, "account is not active")
        if worker["status"] == "pending":
            raise ServiceError(403, "worker pending approval")
        if worker["status"] != "approved":
            raise ServiceError(403, "worker disabled")
        now = now_ts()
        claimed = self.db.claim_chunk(
            int(worker["id"]), worker["target"],
            self.config.lease_seconds, self.config.max_chunk_attempts, now,
        )
        if claimed is None:
            return {
                "chunk": None,
                "retry_after_seconds": 10,
                "worker_status": worker["status"],
            }
        chunk = claimed["chunk"]
        test = claimed["test"]
        config = claimed["config"]
        builds: dict[str, Any] = {}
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
            "worker_status": worker["status"],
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
        except (TypeError, ValueError):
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

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def create_test(
        self, params: dict[str, Any], actor_user: dict[str, Any] | None = None,
        actor: str = "admin", ip: str = "",
    ) -> dict[str, Any]:
        try:
            config = normalize_test_config(params, self.config)
            base_ref = validate_ref(
                str(params.get("base_ref", params.get("base", "main")))
            )
            candidate_raw = params.get("candidate_ref", params.get("candidate"))
            if candidate_raw is None or not str(candidate_raw).strip():
                raise ValidationError("candidate_ref is required")
            candidate_ref = validate_ref(str(candidate_raw))
        except ValidationError as error:
            raise ServiceError(400, str(error)) from error
        try:
            base_sha = self.repo.resolve_ref(base_ref)
            candidate_sha = self.repo.resolve_ref(candidate_ref)
        except GitError as error:
            raise ServiceError(502, str(error)) from error
        if candidate_sha == base_sha:
            raise ServiceError(400, "base and candidate resolve to the same commit")
        pull_request = params.get("pull_request")
        if pull_request is not None and pull_request != "":
            try:
                pull_request = int(pull_request)
            except (TypeError, ValueError) as error:
                raise ServiceError(400, "pull_request must be an integer") from error
            if pull_request <= 0:
                raise ServiceError(400, "pull_request must be positive")
        else:
            pull_request = None
        name = " ".join(str(params.get("name", "")).split())[:200]
        if not name:
            name = f"{candidate_ref} vs {base_ref}"
        pr_url = str(params.get("pr_url", "")).strip()[:300]
        if pr_url and safe_http_url(pr_url) is None:
            pr_url = ""
        if not pr_url and pull_request is not None:
            pr_url = f"https://github.com/{self.config.github_repo}/pull/{pull_request}"
        pr_title = " ".join(str(params.get("pr_title", "")).split())[:200]
        pr_author = str(params.get("pr_author", "")).strip()[:64]
        user_id = int(actor_user["id"]) if actor_user else None
        owner_username = str(params.get("owner_username", "")).strip()
        if user_id is None and owner_username:
            owner = self.db.user_by_username(owner_username)
            if owner is not None:
                user_id = int(owner["id"])
        now = now_ts()
        fields = {
            "name": name,
            "user_id": user_id,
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
        assert test is not None
        self.audit(
            actor_user["username"] if actor_user else actor,
            "test.create", f"test #{test_id} {name}", ip,
            int(actor_user["id"]) if actor_user else None, now,
        )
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
                    self.audit(
                        "system", "test.promote",
                        f"test #{test['id']} PR #{number} merged automatically",
                    )
                except GitHubError as error:
                    self.db.set_promotion_result(
                        int(test["id"]), False, f"auto-merge failed: {error}", now_ts()
                    )
                    lines.append(f"Auto-merge failed: {error}")
            self.github.comment(number, "\n".join(lines))
        except Exception as error:  # noqa: BLE001
            self.note(f"GitHub notification failed on test finish: {error}")

    def cancel_test(
        self, test_id: int, reason: str, actor_user: dict[str, Any] | None = None,
        actor: str = "system", ip: str = "",
    ) -> dict[str, Any]:
        previous = self.db.get_test(test_id)
        if previous is None:
            raise ServiceError(404, "test not found")
        was_active = previous["status"] not in TERMINAL_STATUSES
        test = self.db.cancel_test(test_id, reason, now_ts())
        assert test is not None
        if was_active:
            self.audit(
                actor_user["username"] if actor_user else actor,
                "test.cancel", f"test #{test_id}: {reason[:200]}", ip,
                int(actor_user["id"]) if actor_user else None,
            )
            self.notify_test_finished(test)
        return test

    def serialize_test(
        self, test_id: int, chunks: bool = True
    ) -> dict[str, Any] | None:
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
        entry["state"] = state["decision"]
        entry["url"] = self.public_test_url(test_id)
        max_games = int(config.get("max_games", 0)) or 1
        entry["progress_percent"] = min(100.0, entry["games"] / max_games * 100.0)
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
            chunk_list = self.db.test_chunks(test_id)
            for chunk in chunk_list:
                if chunk.get("pgn_path"):
                    chunk["pgn_url"] = f"/tests/{test_id}/pgn/{chunk['id']}"
            entry["chunks"] = chunk_list
            series = llr_history(chunk_list, config["sprt"])
            entry["llr_history"] = series
            entry["llr_chart"] = llr_chart(series, state)
        return entry

    def list_tests_view(
        self, active_only: bool = False, finished_only: bool = False,
        limit: int = 100, user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        rows = self.db.list_tests(
            active_only=active_only, limit=limit, user_id=user_id,
            finished_only=finished_only,
        )
        result = []
        for row in rows:
            item = self.serialize_test(int(row["id"]), chunks=False)
            if item is not None:
                item["owner"] = row.get("owner")
                result.append(item)
        return result

    def list_workers_view(self, include_pending: bool = True) -> list[dict[str, Any]]:
        now = now_ts()
        window = self.online_window()
        workers = self.db.list_workers(include_pending=include_pending)
        for worker in workers:
            worker["online"] = (now - float(worker["last_seen"])) < window
        return workers

    def snapshot(self) -> dict[str, Any]:
        now = now_ts()
        return {
            "server": {
                "name": "Trioxide Test",
                "time": now,
                "public_url": self.config.public_url,
                "github_repo": self.config.github_repo,
                "host_target": self.target,
                "auto_targets": list(self.auto_targets),
                "github_enabled": self.github.enabled,
                "auto_promote": self.config.auto_promote,
                "registration_enabled": self.config.registration_enabled,
            },
            "counts": self.db.counts(),
            "workers": self.list_workers_view(include_pending=True),
            "active_tests": self.list_tests_view(active_only=True, limit=100),
            "recent_tests": self.list_tests_view(limit=30),
        }

    # ------------------------------------------------------------------
    # Webhook
    # ------------------------------------------------------------------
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

    def _handle_pull_request(
        self, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", ""))
        pr = payload.get("pull_request")
        if not isinstance(pr, dict):
            return 400, {"error": "missing pull_request"}
        try:
            number = int(pr.get("number", payload.get("number", 0)))
        except (TypeError, ValueError):
            return 400, {"error": "missing PR number"}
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
        if len(head_sha) != 40 or len(base_sha) != 40:
            return 400, {"error": "missing PR commits"}
        try:
            int(head_sha, 16)
            int(base_sha, 16)
        except ValueError:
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
            "owner_username": str(user.get("login", "")),
        }
        try:
            test = self.create_test(params, actor="webhook")
        except ServiceError as error:
            self.note(f"webhook test creation failed: {error.message}")
            return error.status if error.status >= 400 else 400, {"error": error.message}
        return 202, {"test_id": test["id"], "status": test["status"]}

    # ------------------------------------------------------------------
    # Admin actions
    # ------------------------------------------------------------------
    def retry_build(self, build_id: int, actor: dict[str, Any], ip: str = "") -> dict[str, Any]:
        build = self.db.build_by_id(build_id)
        if build is None:
            raise ServiceError(404, "build not found")
        if not self.db.requeue_build(build_id, now_ts()):
            raise ServiceError(400, "build cannot be retried in its current state")
        self.builds.notify()
        self.audit(
            actor["username"], "build.retry", f"build #{build_id} {build['commit_sha'][:12]}",
            ip, actor["id"],
        )
        updated = self.db.build_by_id(build_id)
        assert updated is not None
        return updated

    def store_uploaded_build(
        self, commit: str, target: str, filename: str, data: bytes, actor_username: str,
        user_id: int | None, ip: str = "",
    ) -> dict[str, Any]:
        from .validation import validate_commit_sha, validate_filename

        commit = validate_commit_sha(commit)
        target = validate_target(target)
        filename = validate_filename(filename)
        if not data:
            raise ServiceError(400, "empty artifact")
        relative = Path("builds") / commit / target / filename
        destination = self.config.data_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        digest = sha256_hex(data)
        os.replace(temporary, destination)
        build_id = self.db.upsert_uploaded_build(
            commit, target, filename, relative.as_posix(), digest, len(data), now_ts()
        )
        self.builds.notify()
        self.audit(
            actor_username, "build.upload",
            f"build #{build_id} {commit[:12]} {target} {filename} {len(data)} bytes",
            ip, user_id,
        )
        return {
            "id": build_id,
            "commit_sha": commit,
            "target": target,
            "filename": filename,
            "sha256": digest,
            "size": len(data),
            "status": "ready",
        }

    # ------------------------------------------------------------------
    # NNUE remote training
    # ------------------------------------------------------------------
    def _nnue_root(self) -> Path:
        root = self.config.data_dir / "nnue"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def register_nnue_trainer(
        self, payload: dict[str, Any], ip: str, now: float | None = None
    ) -> dict[str, Any]:
        now = now if now is not None else now_ts()
        name = " ".join(str(payload.get("name", "")).split())[:64] or "nnue-trainer"
        device = str(payload.get("device", "auto")).strip().lower()
        if device not in ("auto", "cuda", "cpu"):
            device = "auto"
        gpu_name = str(payload.get("gpu_name", ""))[:128]
        version = str(payload.get("version", ""))[:32]
        key = str(payload.get("key") or payload.get("invite") or "").strip()
        if not key:
            raise ServiceError(403, "a worker key is required; create one in your account page")
        token = self.db.worker_token_by_hash(token_hash(key))
        if token is None or token["revoked_at"] is not None:
            raise ServiceError(403, "worker key is invalid or revoked")
        owner = self.db.user_by_id(int(token["user_id"]))
        if owner is None or owner["status"] != "active":
            raise ServiceError(403, "the account owning this worker key is not active")
        self.db.touch_worker_token(int(token["id"]), now)
        secret = secrets.token_urlsafe(32)
        status = "approved" if self.config.auto_approve_trainers else "pending"
        trainer_id = self.db.create_nnue_trainer(
            int(owner["id"]), name, token_hash(secret), device, gpu_name,
            version, ip, status, now,
        )
        self.audit(
            owner["username"], "nnue_trainer.register",
            f"trainer #{trainer_id} {name} ({device}{' ' + gpu_name if gpu_name else ''}) {status}",
            ip, int(owner["id"]), now,
        )
        return {
            "trainer_id": trainer_id,
            "secret": secret,
            "status": status,
            "heartbeat_seconds": self.config.heartbeat_seconds,
            "server_time": now,
        }

    def nnue_trainer_for_token(self, secret: str) -> dict[str, Any] | None:
        if not secret:
            return None
        return self.db.nnue_trainer_by_secret_hash(token_hash(secret))

    def nnue_trainer_heartbeat(
        self, trainer: dict[str, Any], ip: str, now: float | None = None
    ) -> dict[str, Any]:
        now = now if now is not None else now_ts()
        self.db.touch_nnue_trainer(int(trainer["id"]), now, ip)
        if trainer["status"] == "disabled" or trainer["owner_status"] != "active":
            raise ServiceError(403, "trainer disabled")
        return {
            "ok": True,
            "trainer_status": trainer["status"],
            "heartbeat_seconds": self.config.heartbeat_seconds,
            "lease_seconds": self.config.lease_seconds,
            "server_time": now,
        }

    def claim_for_nnue_trainer(self, trainer: dict[str, Any]) -> dict[str, Any]:
        if trainer["owner_status"] != "active":
            raise ServiceError(403, "account is not active")
        if trainer["status"] == "pending":
            raise ServiceError(403, "trainer pending approval")
        if trainer["status"] != "approved":
            raise ServiceError(403, "trainer disabled")
        state = self.db.get_nnue_state()
        if state["status"] != "running":
            return {
                "task": None,
                "retry_after_seconds": 10,
                "state_status": state["status"],
                "trainer_status": trainer["status"],
            }
        now = now_ts()
        task = self.db.claim_nnue_task(
            int(trainer["id"]), self.config.lease_seconds, now
        )
        if task is None:
            return {
                "task": None,
                "retry_after_seconds": 5 if state.get("round_id") else 10,
                "state_status": state["status"],
                "trainer_status": trainer["status"],
            }
        if state["status"] != "running":
            self.db.fail_nnue_task(
                int(task["id"]), int(trainer["id"]), "training paused", now
            )
            return {"task": None, "retry_after_seconds": 10, "state_status": state["status"]}
        return {
            "task": {
                "id": task["id"],
                "round_id": task["round_id"],
                "round_version": task["round_version"],
                "base_version": task["version"],
                "start_line": task["start_line"],
                "end_line": task["end_line"],
                "positions": task["positions"],
            },
            "weights": {
                "path": f"/api/nnue/weights/{task['version']}",
                "sha256": state["weights_sha256"],
                "hidden": state["hidden"],
            },
            "dataset": {"path": f"/api/nnue/tasks/{task['id']}/data"},
            "config": {
                "hidden": state["hidden"],
                "learning_rate": state["learning_rate"],
                "weight_decay": state["weight_decay"],
                "batch_size": state["batch_size"],
                "epochs": state["epochs"],
                "seed": int(state["seed"]) + int(task["id"]),
            },
            "lease_seconds": self.config.lease_seconds,
            "trainer_status": trainer["status"],
        }

    def nnue_task_heartbeat(
        self, trainer: dict[str, Any], task_id: int, now: float | None = None
    ) -> dict[str, Any]:
        if trainer["owner_status"] != "active" or trainer["status"] != "approved":
            raise ServiceError(403, "trainer is not approved")
        now = now if now is not None else now_ts()
        self.db.touch_nnue_trainer(int(trainer["id"]), now)
        result = self.db.heartbeat_nnue_task(
            task_id, int(trainer["id"]), self.config.lease_seconds, now
        )
        status = int(result.pop("http", 200))
        if status != 200:
            raise ServiceError(status, str(result.get("error", "task error")))
        return result

    def nnue_task_fail(
        self, trainer: dict[str, Any], task_id: int, error: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        if trainer["owner_status"] != "active" or trainer["status"] != "approved":
            raise ServiceError(403, "trainer is not approved")
        result = self.db.fail_nnue_task(
            task_id, int(trainer["id"]), error,
            now if now is not None else now_ts(),
        )
        status = int(result.pop("http", 200))
        if status != 200:
            raise ServiceError(status, str(result.get("error", "task error")))
        return result

    def nnue_weights_file(self, version: int) -> Path:
        path = self._nnue_root() / f"weights-v{int(version)}.npz"
        if not path.is_file():
            raise ServiceError(404, "weights version not found")
        return path

    def nnue_dataset_slice(
        self, trainer: dict[str, Any], task_id: int
    ) -> tuple[str, int]:
        if trainer["owner_status"] != "active" or trainer["status"] != "approved":
            raise ServiceError(403, "trainer is not approved")
        task = self.db.nnue_task_by_id(task_id)
        if task is None:
            raise ServiceError(404, "task not found")
        if task["trainer_id"] != int(trainer["id"]):
            raise ServiceError(409, "task belongs to another trainer")
        if task["status"] != "leased":
            raise ServiceError(409, "task is not leased")
        state = self.db.get_nnue_state()
        if not state["dataset_path"]:
            raise ServiceError(404, "dataset is not configured")
        path = self.config.data_dir / state["dataset_path"]
        if not path.is_file():
            raise ServiceError(404, "dataset file is missing")
        lines = path.read_text(encoding="utf-8").splitlines()
        start = int(task["start_line"])
        end = int(task["end_line"])
        if start < 0 or end > len(lines) or start >= end:
            raise ServiceError(500, "task range is outside the dataset")
        return "\n".join(lines[start:end]) + "\n", end - start

    def submit_nnue_result(
        self, trainer: dict[str, Any], task_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if trainer["owner_status"] != "active" or trainer["status"] != "approved":
            raise ServiceError(403, "trainer is not approved")
        now = now_ts()
        task = self.db.nnue_task_by_id(task_id)
        if task is None:
            raise ServiceError(404, "task not found")
        if task["trainer_id"] != int(trainer["id"]):
            raise ServiceError(409, "task belongs to another trainer")
        if task["status"] == "cancelled":
            return {"ok": True, "accepted": False, "reason": "cancelled"}
        if task["status"] == "done":
            raise ServiceError(409, "task already finished")
        if task["status"] != "leased":
            raise ServiceError(409, "task is not leased to this trainer")
        state = self.db.get_nnue_state()
        try:
            positions = int(payload.get("positions", task["positions"]))
            train_loss = float(payload.get("train_loss"))
            seconds = float(payload.get("seconds"))
        except (TypeError, ValueError) as error:
            raise ServiceError(400, "positions, train_loss, and seconds must be numbers") from error
        if positions != int(task["positions"]):
            raise ServiceError(
                400, f"expected {task['positions']} positions, got {positions}"
            )
        if not math.isfinite(train_loss) or train_loss < 0:
            raise ServiceError(400, "train_loss must be a finite non-negative number")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ServiceError(400, "seconds must be a positive number")
        device = str(payload.get("device", "unknown"))[:32]
        gpu_name = str(payload.get("gpu_name", ""))[:128]
        encoded = payload.get("weights_npz_b64")
        if not isinstance(encoded, str) or not encoded:
            raise ServiceError(400, "weights_npz_b64 is required")
        if len(encoded) > self.config.nnue_result_limit:
            raise ServiceError(413, "weight payload exceeds the upload limit")
        try:
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
        except (binascii.Error, ValueError, UnicodeEncodeError) as error:
            raise ServiceError(400, "weights_npz_b64 is not valid base64") from error
        if len(raw) > self.config.nnue_result_limit:
            raise ServiceError(413, "weight archive exceeds the upload limit")
        try:
            weights = nnue.load_weights_bytes(raw)
        except nnue.NnueError as error:
            raise ServiceError(400, str(error)) from error
        if nnue.weights_hidden(weights) != int(state["hidden"]):
            raise ServiceError(
                400,
                f"weights hidden size {nnue.weights_hidden(weights)} does not match "
                f"model hidden size {state['hidden']}",
            )
        relative = (
            Path("nnue") / "submissions" / f"round-{task['round_id']}"
            / f"task-{task_id}.npz"
        )
        weights_path = self.config.data_dir / relative
        nnue.save_weights(weights_path, weights)
        try:
            result = self.db.complete_nnue_task(
                task_id, int(trainer["id"]), positions, train_loss, seconds,
                device, gpu_name, relative.as_posix(), now,
            )
        except Exception:
            weights_path.unlink(missing_ok=True)
            raise
        status = int(result.pop("http", 200))
        if status != 200 or not result.get("ok"):
            weights_path.unlink(missing_ok=True)
            raise ServiceError(status, str(result.get("error", "could not record result")))
        if not result.get("accepted"):
            weights_path.unlink(missing_ok=True)
            return result
        round_completed = False
        if result.get("ready_to_finalize"):
            try:
                self._finalize_nnue_round(int(task["round_id"]), now)
                round_completed = True
            except Exception as error:  # noqa: BLE001
                self.db.update_nnue_round(
                    int(task["round_id"]), {"status": "error", "metadata_json": json.dumps({"error": str(error)})}
                )
                self.db.update_nnue_state(
                    {"last_error": f"round finalize failed: {error}"}, now
                )
                self.note(f"NNUE round finalization failed: {error}")
        updated_state = self.db.get_nnue_state()
        updated_round = self.db.get_nnue_round(int(task["round_id"]))
        return {
            "ok": True,
            "accepted": True,
            "task_id": task_id,
            "round_completed": round_completed,
            "version": updated_state["version"],
            "state_status": updated_state["status"],
            "round": self._nnue_round_view(updated_round) if updated_round else None,
        }

    def _split_nnue_shards(self, positions: int, target: int) -> list[tuple[int, int]]:
        base, remainder = divmod(int(positions), int(target))
        shards: list[tuple[int, int]] = []
        start = 0
        for index in range(int(target)):
            count = base + (1 if index < remainder else 0)
            end = start + count
            shards.append((start, end))
            start = end
        return shards

    def _start_nnue_round(self, state: dict[str, Any], now: float) -> dict[str, Any]:
        version = int(state["version"]) + 1
        positions = int(state["dataset_positions"])
        target = int(state["target_submissions"])
        if positions < 2 or target < 1 or target > positions:
            raise ServiceError(
                400, "dataset must have at least two positions and at least one shard per position"
            )
        round_id = self.db.create_nnue_round(
            version, int(state["version"]), target, positions, now
        )
        shards = self._split_nnue_shards(positions, target)
        self.db.create_nnue_tasks(round_id, int(state["version"]), shards, now)
        updated = self.db.update_nnue_state({"round_id": round_id}, now)
        return updated

    def nnue_start_fresh(
        self, dataset_text: str, options: dict[str, Any],
        actor: dict[str, Any], ip: str = "",
        initial_nnue: bytes | None = None,
    ) -> dict[str, Any]:
        try:
            hidden = int(options.get("hidden", 256))
            target = int(options.get("target_submissions", 2))
            learning_rate = float(options.get("learning_rate", 0.001))
            weight_decay = float(options.get("weight_decay", 0.0001))
            batch_size = int(options.get("batch_size", 1024))
            epochs = int(options.get("epochs", 1))
            seed = int(options.get("seed", 20261219))
        except (TypeError, ValueError) as error:
            raise ServiceError(400, "training settings must be numbers") from error
        uploaded_weights = None
        if initial_nnue is not None:
            try:
                uploaded_weights = nnue.parse_nnue_bytes(initial_nnue)
            except nnue.NnueError as error:
                raise ServiceError(400, f"invalid initial NNUE file: {error}") from error
            hidden = nnue.weights_hidden(uploaded_weights)
        if not 1 <= hidden <= nnue.MAX_HIDDEN:
            raise ServiceError(400, f"hidden must be between 1 and {nnue.MAX_HIDDEN}")
        if not 1 <= target <= 64:
            raise ServiceError(400, "target_submissions must be between 1 and 64")
        if not 0.0 < learning_rate <= 1.0:
            raise ServiceError(400, "learning_rate must be in (0, 1]")
        if not 0.0 <= weight_decay <= 1.0:
            raise ServiceError(400, "weight_decay must be in [0, 1]")
        if not 2 <= batch_size <= 65536:
            raise ServiceError(400, "batch_size must be between 2 and 65536")
        if not 1 <= epochs <= 100:
            raise ServiceError(400, "epochs must be between 1 and 100")
        try:
            lines = nnue.clean_dataset(dataset_text)
        except nnue.NnueError as error:
            raise ServiceError(400, str(error)) from error
        if len(lines) < 2:
            raise ServiceError(400, "dataset needs at least two positions")
        if target > len(lines):
            raise ServiceError(
                400, f"target_submissions ({target}) cannot exceed dataset positions ({len(lines)})"
            )
        now = now_ts()
        root = self._nnue_root()
        dataset_relative = Path("nnue") / "dataset.txt"
        dataset_path = self.config.data_dir / dataset_relative
        nnue.write_text_atomic(dataset_path, "\n".join(lines) + "\n")
        self.db.cancel_nnue_rounds(now)
        weights_relative = Path("nnue") / "weights-v0.npz"
        weights_path = self.config.data_dir / weights_relative
        publish_error = ""
        local_published = root / "published"
        if uploaded_weights is not None:
            weights = uploaded_weights
            weights_sha = nnue.save_weights(weights_path, weights)
            assert initial_nnue is not None
            nnue.write_bytes_atomic(local_published / "arsenic-v0.nnue", initial_nnue)
            nnue.write_bytes_atomic(local_published / "arsenic.nnue", initial_nnue)
            weights_blob = weights_path.read_bytes()
            nnue.write_bytes_atomic(local_published / "weights-v0.npz", weights_blob)
            nnue_sha = hashlib.sha256(initial_nnue).hexdigest()
            manifest = nnue.build_manifest(
                version=0,
                hidden=hidden,
                dataset_positions=len(lines),
                submissions=0,
                train_loss=None,
                avg_seconds=None,
                nnue_sha256=nnue_sha,
                nnue_size=len(initial_nnue),
                weights_sha256=weights_sha,
                weights_size=len(weights_blob),
                saturation=nnue.quantize_weights(weights)[4],
                contributors=["uploaded initial network"],
                created_at=now,
                public_url=self.config.nnue_public_url,
                status="uploaded",
            )
            manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            nnue.write_text_atomic(local_published / "manifest.json", manifest_text)
            try:
                self.config.nnue_publish_dir.mkdir(parents=True, exist_ok=True)
                nnue.write_bytes_atomic(
                    self.config.nnue_publish_dir / "arsenic-v0.nnue", initial_nnue
                )
                nnue.write_bytes_atomic(
                    self.config.nnue_publish_dir / "arsenic.nnue", initial_nnue
                )
                nnue.write_bytes_atomic(
                    self.config.nnue_publish_dir / "weights-v0.npz", weights_blob
                )
                nnue.write_text_atomic(
                    self.config.nnue_publish_dir / "manifest.json", manifest_text
                )
            except OSError as error:
                publish_error = f"cannot publish initial network to {self.config.nnue_publish_dir}: {error}"
                self.note(f"NNUE publish failed: {error}")
        else:
            weights = nnue.init_weights(hidden, seed)
            weights_sha = nnue.save_weights(weights_path, weights)
        initial_fields: dict[str, Any] = {
            "nnue_path": "",
            "manifest_path": "",
            "published_url": "",
            "last_error": publish_error,
        }
        if uploaded_weights is not None:
            initial_fields = {
                "nnue_path": (local_published / "arsenic.nnue").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "manifest_path": (local_published / "manifest.json").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "published_url": self.config.nnue_public_url,
                "last_error": publish_error,
            }
        state = self.db.update_nnue_state(
            {
                "status": "running",
                "hidden": hidden,
                "version": 0,
                "round_id": None,
                "dataset_path": dataset_relative.as_posix(),
                "dataset_positions": len(lines),
                "target_submissions": target,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
                "weights_path": weights_relative.as_posix(),
                "weights_sha256": weights_sha,
                **initial_fields,
            },
            now,
        )
        state = self._start_nnue_round(state, now)
        self.audit(
            actor["username"], "nnue.start",
            f"fresh run hidden={hidden} target={target} positions={len(lines)} "
            f"lr={learning_rate} batch={batch_size} epochs={epochs} seed={seed} "
            f"initial={'uploaded' if uploaded_weights is not None else 'random'}",
            ip, int(actor["id"]), now,
        )
        return state

    def nnue_pause(
        self, actor: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        state = self.db.get_nnue_state()
        if state["status"] == "disabled":
            raise ServiceError(400, "training is not configured")
        now = now_ts()
        updated = self.db.update_nnue_state(
            {"status": "paused", "last_error": ""}, now
        )
        self.audit(
            actor["username"], "nnue.pause",
            f"paused at version {state['version']}", ip, int(actor["id"]), now,
        )
        return updated

    def nnue_resume(
        self, actor: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        state = self.db.get_nnue_state()
        if state["status"] == "disabled" or not state["dataset_path"]:
            raise ServiceError(400, "start training with a dataset first")
        now = now_ts()
        collecting = False
        if state["round_id"] is not None:
            round_row = self.db.get_nnue_round(int(state["round_id"]))
            collecting = bool(round_row and round_row["status"] == "collecting")
        if not collecting:
            state = self._start_nnue_round(state, now)
        updated = self.db.update_nnue_state(
            {"status": "running", "last_error": ""}, now
        )
        self.audit(
            actor["username"], "nnue.resume",
            f"resumed at version {updated['version']}", ip, int(actor["id"]), now,
        )
        return updated

    def set_nnue_trainer_status(
        self, trainer_id: int, status: str, actor: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        if status not in ("approved", "disabled", "pending"):
            raise ServiceError(400, "invalid trainer status")
        trainer = self.db.nnue_trainer_by_id(trainer_id)
        if trainer is None:
            raise ServiceError(404, "trainer not found")
        self.db.set_nnue_trainer_status(trainer_id, status)
        self.audit(
            actor["username"], f"nnue_trainer.{status}",
            f"trainer #{trainer_id} {trainer['name']} ({trainer['owner']}) -> {status}",
            ip, int(actor["id"]),
        )
        updated = self.db.nnue_trainer_by_id(trainer_id)
        assert updated is not None
        return updated

    def _finalize_nnue_round(self, round_id: int, now: float) -> None:
        round_row = self.db.get_nnue_round(round_id)
        if round_row is None:
            raise ServiceError(404, "round not found")
        submissions = self.db.nnue_round_submissions(round_id)
        if not submissions:
            raise ServiceError(500, "round has no submissions")
        state = self.db.get_nnue_state()
        entries: list[tuple[dict[str, Any], float]] = []
        total_positions = 0
        weighted_loss = 0.0
        weighted_seconds = 0.0
        contributors: list[str] = []
        for submission in submissions:
            path = self.config.data_dir / submission["weights_path"]
            weights = nnue.load_weights(path)
            if nnue.weights_hidden(weights) != int(state["hidden"]):
                raise ServiceError(500, "submitted weights do not match the model hidden size")
            positions_value = float(submission["positions"])
            entries.append((weights, positions_value))
            total_positions += int(submission["positions"])
            weighted_loss += float(submission["train_loss"]) * positions_value
            weighted_seconds += float(submission["seconds"])
            label = f"{submission['owner']}/{submission['trainer_name']}"
            if label not in contributors:
                contributors.append(label)
        averaged = nnue.average_weights(entries)
        for submission in submissions:
            try:
                (self.config.data_dir / submission["weights_path"]).unlink(missing_ok=True)
            except OSError:
                pass
        version = int(round_row["version"])
        root = self._nnue_root()
        weights_relative = Path("nnue") / f"weights-v{version}.npz"
        weights_path = self.config.data_dir / weights_relative
        weights_sha = nnue.save_weights(weights_path, averaged)
        nnue_bytes, saturation = nnue.serialize_nnue(averaged)
        weights_blob = weights_path.read_bytes()
        nnue_sha = hashlib.sha256(nnue_bytes).hexdigest()
        train_loss = weighted_loss / max(total_positions, 1)
        avg_seconds = weighted_seconds / len(submissions)
        manifest = nnue.build_manifest(
            version=version,
            hidden=int(state["hidden"]),
            dataset_positions=int(state["dataset_positions"]),
            submissions=len(submissions),
            train_loss=train_loss,
            avg_seconds=avg_seconds,
            nnue_sha256=nnue_sha,
            nnue_size=len(nnue_bytes),
            weights_sha256=weights_sha,
            weights_size=len(weights_blob),
            saturation=saturation,
            contributors=contributors,
            created_at=now,
            public_url=self.config.nnue_public_url,
            status="published",
        )
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        publish_error = self._write_nnue_artifacts(
            version, nnue_bytes, weights_blob, manifest_text
        )
        local_published = root / "published"
        self.db.update_nnue_round(
            round_id,
            {
                "status": "completed",
                "positions": total_positions,
                "train_loss": train_loss,
                "avg_seconds": avg_seconds,
                "weights_path": weights_relative.as_posix(),
                "nnue_sha256": nnue_sha,
                "weights_sha256": weights_sha,
                "metadata_json": json.dumps(
                    {
                        "manifest": manifest,
                        "publish_error": publish_error,
                    },
                    sort_keys=True,
                ),
                "completed_at": now,
            },
        )
        next_round_id: int | None = None
        updated_state = self.db.update_nnue_state(
            {
                "version": version,
                "weights_path": weights_relative.as_posix(),
                "weights_sha256": weights_sha,
                "nnue_path": (local_published / "arsenic.nnue").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "manifest_path": (local_published / "manifest.json").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "published_url": self.config.nnue_public_url,
                "last_error": publish_error,
            },
            now,
        )
        if updated_state["status"] == "running":
            updated_state = self._start_nnue_round(updated_state, now)
            next_round_id = updated_state["round_id"]
        else:
            updated_state = self.db.update_nnue_state({"round_id": None}, now)
        self.audit(
            "system", "nnue.round",
            f"version {version} published with {len(submissions)} submissions "
            f"from {total_positions} positions (loss {train_loss:.6f})"
            + (f"; next round #{next_round_id}" if next_round_id else ""),
            "", None, now,
        )

    def _write_nnue_artifacts(
        self, version: int, nnue_bytes: bytes, weights_blob: bytes,
        manifest_text: str,
    ) -> str:
        root = self._nnue_root()
        local_published = root / "published"
        publish_dir = self.config.nnue_publish_dir
        local_published.mkdir(parents=True, exist_ok=True)
        nnue.write_bytes_atomic(local_published / f"arsenic-v{version}.nnue", nnue_bytes)
        nnue.write_bytes_atomic(local_published / "arsenic.nnue", nnue_bytes)
        nnue.write_bytes_atomic(local_published / f"weights-v{version}.npz", weights_blob)
        nnue.write_text_atomic(local_published / "manifest.json", manifest_text)
        publish_error = ""
        try:
            publish_dir.mkdir(parents=True, exist_ok=True)
            nnue.write_bytes_atomic(publish_dir / f"arsenic-v{version}.nnue", nnue_bytes)
            nnue.write_bytes_atomic(publish_dir / "arsenic.nnue", nnue_bytes)
            nnue.write_bytes_atomic(publish_dir / f"weights-v{version}.npz", weights_blob)
            nnue.write_text_atomic(publish_dir / "manifest.json", manifest_text)
        except OSError as error:
            publish_error = f"cannot publish to {publish_dir}: {error}"
            self.note(f"NNUE publish failed: {error}")
        self._prune_nnue_versions(local_published, self.config.nnue_keep_versions)
        self._prune_nnue_versions(root, self.config.nnue_keep_versions)
        if not publish_error:
            try:
                self._prune_nnue_versions(publish_dir, self.config.nnue_keep_versions)
            except OSError as error:
                self.note(f"NNUE publish prune failed: {error}")
        return publish_error

    def _prune_nnue_versions(self, directory: Path, keep: int) -> None:
        if keep <= 0 or not directory.is_dir():
            return
        by_version: dict[int, list[Path]] = {}
        for path in directory.iterdir():
            match = re.match(r"^(?:arsenic|weights)-v(\d+)\.(?:nnue|npz)$", path.name)
            if match and path.is_file():
                by_version.setdefault(int(match.group(1)), []).append(path)
        keep_versions = set(sorted(by_version)[-keep:])
        for version, paths in by_version.items():
            if version in keep_versions:
                continue
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _nnue_round_view(self, round_row: dict[str, Any] | None) -> dict[str, Any] | None:
        if round_row is None:
            return None
        view = dict(round_row)
        try:
            view["metadata"] = json.loads(view.get("metadata_json") or "{}")
        except ValueError:
            view["metadata"] = {}
        return view

    def nnue_state_view(self) -> dict[str, Any]:
        state = self.db.get_nnue_state()
        round_row = None
        if state.get("round_id") is not None:
            round_row = self.db.get_nnue_round(int(state["round_id"]))
        counts = self.db.nnue_trainer_counts()
        trainers = self.db.list_nnue_trainers()
        now = now_ts()
        window = self.online_window()
        for trainer in trainers:
            trainer["online"] = (now - float(trainer["last_seen"])) < window
        rounds = [self._nnue_round_view(row) for row in self.db.list_nnue_rounds(30)]
        manifest: dict[str, Any] = {}
        if state.get("manifest_path"):
            manifest = nnue.parse_manifest(self.config.data_dir / state["manifest_path"])
        tasks: list[dict[str, Any]] = []
        if state.get("round_id") is not None:
            tasks = self.db.list_nnue_tasks(round_id=int(state["round_id"]))
        nnue_exists = bool(state.get("nnue_path")) and (
            self.config.data_dir / state["nnue_path"]
        ).is_file()
        trainer_assets = (
            self.config.nnue_train_script.is_file()
            and self.config.nnue_requirements_path.is_file()
        )
        return {
            "trainer_available": trainer_assets,
            "state": state,
            "round": self._nnue_round_view(round_row),
            "rounds": [row for row in rounds if row],
            "trainers": trainers,
            "trainer_counts": counts,
            "tasks": tasks,
            "manifest": manifest,
            "nnue_exists": nnue_exists,
            "publish_dir": str(self.config.nnue_publish_dir),
            "public_url": self.config.nnue_public_url,
        }

    def nnue_local_nnue_path(self) -> Path | None:
        state = self.db.get_nnue_state()
        if not state.get("nnue_path"):
            return None
        path = self.config.data_dir / state["nnue_path"]
        return path if path.is_file() else None

    def nnue_submitter_for_key(self, key: str) -> dict[str, Any]:
        if not key:
            raise ServiceError(401, "provide an account worker key in Authorization: Bearer")
        token = self.db.worker_token_by_hash(token_hash(key.strip()))
        if token is None:
            raise ServiceError(401, "worker key is invalid")
        if token["revoked_at"] is not None:
            raise ServiceError(401, "worker key has been revoked")
        owner = self.db.user_by_id(int(token["user_id"]))
        if owner is None:
            raise ServiceError(401, "worker key owner was not found")
        if owner["status"] == "pending":
            raise ServiceError(
                403, "account is pending administrator approval before submissions are allowed"
            )
        if owner["status"] != "active":
            raise ServiceError(403, f"account is {owner['status']}; submissions are not allowed")
        self.db.touch_worker_token(int(token["id"]), now_ts())
        return owner

    def submit_nnue_candidate(
        self, payload: dict[str, Any], owner: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        encoded = payload.get("nnue_b64")
        if not isinstance(encoded, str) or not encoded:
            raise ServiceError(400, "nnue_b64 is required")
        try:
            blob = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ServiceError(400, "nnue_b64 is not valid base64") from error
        limit = min(self.config.nnue_result_limit, 4 * 1024 * 1024)
        if len(blob) > limit:
            raise ServiceError(413, "NNUE network exceeds the upload limit")
        try:
            weights = nnue.parse_nnue_bytes(blob)
        except nnue.NnueError as error:
            raise ServiceError(400, f"invalid NNUE network: {error}") from error
        hidden = nnue.weights_hidden(weights)
        raw_name = Path(str(payload.get("filename") or "network.nnue")).name
        try:
            filename = validate_filename(raw_name)
        except ValidationError:
            filename = "network.nnue"
        if len(filename) > 128:
            filename = filename[-128:]
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ServiceError(400, "metadata must be a JSON object")
        sha = hashlib.sha256(blob).hexdigest()
        notes = str(payload.get("notes") or metadata.get("notes", ""))[:2000]
        normalized = self.normalize_nnue_metadata(metadata, hidden, sha, len(blob))
        normalized["notes"] = notes
        metadata_json = json.dumps(normalized, sort_keys=True)
        if len(metadata_json) > 32 * 1024:
            raise ServiceError(400, "metadata is too large")
        now = now_ts()
        safe_user = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(owner["username"]))[:48] or "user"
        timestamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"arsenic-{safe_user}-{timestamp}"
        potential_dir = self.config.nnue_potential_dir
        public_name = f"{stem}.nnue"
        suffix = 2
        while (potential_dir / public_name).exists():
            public_name = f"{stem}-{suffix}.nnue"
            suffix += 1
        public_relative = Path("potential") / public_name
        relative = Path("nnue") / "candidates" / f"candidate-{secrets.token_hex(12)}.nnue"
        internal_target = self.config.data_dir / relative
        try:
            nnue.write_bytes_atomic(internal_target, blob)
            candidate_id = self.db.create_nnue_candidate(
                int(owner["id"]), str(owner["username"]), filename, sha, len(blob),
                hidden, relative.as_posix(), public_relative.as_posix(),
                metadata_json, notes, now,
            )
        except OSError as error:
            internal_target.unlink(missing_ok=True)
            raise ServiceError(500, f"cannot store network submission: {error}") from error
        self.audit(
            str(owner["username"]), "nnue.submit",
            f"candidate #{candidate_id} {filename} hidden={hidden} sha={sha[:16]} "
            "stored privately pending review",
            ip, int(owner["id"]), now,
        )
        row = self.db.nnue_candidate_by_id(candidate_id)
        assert row is not None
        return row

    def list_nnue_candidates(
        self, limit: int = 100, status: str | None = None,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        rows = self.db.list_nnue_candidates(limit, status, user_id)
        for row in rows:
            try:
                row["metadata"] = json.loads(row.get("metadata_json") or "{}")
            except ValueError:
                row["metadata"] = {}
        return rows

    def nnue_candidate_path(self, candidate_id: int) -> Path | None:
        row = self.db.nnue_candidate_by_id(candidate_id)
        if row is None:
            return None
        path = self.config.data_dir / row["path"]
        return path if path.is_file() else None

    def review_nnue_candidate(
        self, candidate_id: int, status: str, actor: dict[str, Any],
        note: str = "", ip: str = "",
    ) -> dict[str, Any]:
        if status not in ("pending", "accepted", "rejected"):
            raise ServiceError(400, "invalid review status")
        row = self.db.nnue_candidate_by_id(candidate_id)
        if row is None:
            raise ServiceError(404, "submission not found")
        note = str(note).strip()[:1000]
        now = now_ts()
        self.db.update_nnue_candidate_review(
            candidate_id, status, str(actor["username"]), note, now
        )
        if row.get("public_path"):
            public_target = self.config.nnue_publish_dir / row["public_path"]
            try:
                if status == "accepted":
                    internal = self.config.data_dir / row["path"]
                    if internal.is_file():
                        nnue.write_bytes_atomic(public_target, internal.read_bytes())
                else:
                    public_target.unlink(missing_ok=True)
            except OSError as error:
                self.note(f"NNUE potential file update failed: {error}")
        self.audit(
            str(actor["username"]), "nnue.review",
            f"candidate #{candidate_id} {row['filename']} -> {status}"
            + (f" ({note})" if note else ""),
            ip, int(actor["id"]), now,
        )
        updated = self.db.nnue_candidate_by_id(candidate_id)
        assert updated is not None
        return updated

    def promote_nnue_candidate(
        self, candidate_id: int, actor: dict[str, Any],
        note: str = "", ip: str = "", verified: bool = False,
    ) -> dict[str, Any]:
        if not verified:
            raise ServiceError(
                400, "confirm that you tested this network in a match before promoting it"
            )
        row = self.db.nnue_candidate_by_id(candidate_id)
        if row is None:
            raise ServiceError(404, "submission not found")
        if row["status"] != "accepted":
            raise ServiceError(400, "accept the submission before promoting it")
        source = self.config.data_dir / row["path"]
        if not source.is_file():
            raise ServiceError(404, "submission file not found")
        blob = source.read_bytes()
        try:
            weights = nnue.parse_nnue_bytes(blob)
        except nnue.NnueError as error:
            raise ServiceError(400, f"invalid NNUE network: {error}") from error
        hidden = nnue.weights_hidden(weights)
        sha = hashlib.sha256(blob).hexdigest()
        try:
            stored_metadata = json.loads(row.get("metadata_json") or "{}")
        except ValueError:
            stored_metadata = {}
        if not isinstance(stored_metadata, dict):
            stored_metadata = {}
        metadata = self.normalize_nnue_metadata(
            stored_metadata, hidden, sha, len(blob)
        )
        note = str(note or row.get("review_note") or "").strip()[:1000]
        now = now_ts()
        state = self.db.get_nnue_state()
        version = max(int(state.get("version") or 0), 0) + 1
        root = self._nnue_root()
        local_published = root / "published"
        local_published.mkdir(parents=True, exist_ok=True)
        weights_relative = Path("nnue") / f"weights-v{version}.npz"
        weights_path = self.config.data_dir / weights_relative
        weights_sha = nnue.save_weights(weights_path, weights)
        weights_blob = weights_path.read_bytes()
        positions = int(metadata.get("positions") or 0) or int(
            state.get("dataset_positions") or 0
        )
        manifest = nnue.build_manifest(
            version=version,
            hidden=hidden,
            dataset_positions=positions,
            submissions=1,
            train_loss=None,
            avg_seconds=metadata.get("train_seconds"),
            nnue_sha256=sha,
            nnue_size=len(blob),
            weights_sha256=weights_sha,
            weights_size=len(weights_blob),
            saturation=metadata.get("saturation", {}),
            contributors=[str(row["username"])],
            created_at=now,
            public_url=self.config.nnue_public_url,
            status="official",
            validation_loss=metadata.get("validation_loss"),
            quantized_loss=metadata.get("quantized_loss"),
            source_submission=int(row["id"]),
            promoted_by=str(actor["username"]),
        )
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        publish_error = self._write_nnue_artifacts(
            version, blob, weights_blob, manifest_text
        )
        if publish_error:
            raise ServiceError(503, publish_error)
        if row.get("public_path"):
            try:
                (self.config.nnue_publish_dir / row["public_path"]).unlink(
                    missing_ok=True
                )
            except OSError as error:
                self.note(f"NNUE potential cleanup failed: {error}")
        self.db.update_nnue_candidate_review(
            candidate_id, "promoted", str(actor["username"]), note, now
        )
        self.db.update_nnue_state(
            {
                "version": version,
                "hidden": hidden,
                "dataset_positions": positions,
                "weights_path": weights_relative.as_posix(),
                "weights_sha256": weights_sha,
                "nnue_path": (local_published / "arsenic.nnue").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "manifest_path": (local_published / "manifest.json").relative_to(
                    self.config.data_dir
                ).as_posix(),
                "published_url": self.config.nnue_public_url,
                "last_error": "",
            },
            now,
        )
        self.audit(
            str(actor["username"]), "nnue.promote",
            f"candidate #{candidate_id} {row['filename']} -> official v{version}"
            + (f" ({note})" if note else ""),
            ip, int(actor["id"]), now,
        )
        return manifest

    @staticmethod
    def _metadata_number(value: Any, *, integer: bool = False) -> float | int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        return int(number) if integer else number

    def normalize_nnue_metadata(
        self, metadata: dict[str, Any], hidden: int, sha256: str, size: int
    ) -> dict[str, Any]:
        validation = metadata.get("validation_loss", metadata.get("train_loss"))
        dataset_raw = metadata.get("dataset")
        if isinstance(dataset_raw, dict):
            dataset = {
                "name": str(dataset_raw.get("name", ""))[:128],
                "size": int(self._metadata_number(dataset_raw.get("size"), integer=True) or 0),
            }
        elif isinstance(dataset_raw, str):
            dataset = {"name": dataset_raw[:128], "size": 0}
        else:
            dataset = {"name": "", "size": 0}
        init_raw = metadata.get("init_net")
        if isinstance(init_raw, dict):
            init_net: dict[str, str] | None = {
                "name": str(init_raw.get("name", ""))[:128],
                "sha256": str(init_raw.get("sha256", ""))[:64],
            }
        elif isinstance(init_raw, str) and init_raw:
            init_net = {"name": init_raw[:128], "sha256": ""}
        else:
            init_net = None
        saturation_raw = metadata.get("saturation")
        saturation: dict[str, int] = {}
        if isinstance(saturation_raw, dict):
            for key in nnue.WEIGHT_KEYS:
                number = self._metadata_number(saturation_raw.get(key), integer=True)
                if number is not None:
                    saturation[key] = int(number)
        positions = self._metadata_number(
            metadata.get("positions", metadata.get("dataset_positions")),
            integer=True,
        ) or 0
        return {
            "format": "TROXNNUE",
            "format_version": nnue.FORMAT_VERSION,
            "inputs": nnue.INPUTS,
            "hidden": int(hidden),
            "sha256": sha256,
            "size": int(size),
            "validation_loss": self._metadata_number(validation),
            "quantized_loss": self._metadata_number(metadata.get("quantized_loss")),
            "positions": int(positions),
            "epochs": self._metadata_number(metadata.get("epochs"), integer=True),
            "batch_size": self._metadata_number(metadata.get("batch_size"), integer=True),
            "learning_rate": self._metadata_number(metadata.get("learning_rate")),
            "weight_decay": self._metadata_number(metadata.get("weight_decay")),
            "val_fraction": self._metadata_number(metadata.get("val_fraction")),
            "seed": self._metadata_number(metadata.get("seed"), integer=True),
            "device": str(metadata.get("device", ""))[:32],
            "cpu_fraction": self._metadata_number(metadata.get("cpu_fraction")),
            "threads": self._metadata_number(metadata.get("threads"), integer=True),
            "float_quantized_correlation": self._metadata_number(
                metadata.get("float_quantized_correlation")
            ),
            "train_seconds": self._metadata_number(metadata.get("train_seconds")),
            "positions_per_s": self._metadata_number(metadata.get("positions_per_s")),
            "dataset": dataset,
            "init_net": init_net,
            "saturation": saturation,
            "match_evidence": str(metadata.get("match_evidence", ""))[:2000],
            "tool": str(metadata.get("tool", ""))[:64],
            "created_at": str(metadata.get("created_at", ""))[:64],
            "notes": str(metadata.get("notes", ""))[:2000],
        }

    def nnue_local_manifest_path(self) -> Path | None:
        state = self.db.get_nnue_state()
        if not state.get("manifest_path"):
            return None
        path = self.config.data_dir / state["manifest_path"]
        return path if path.is_file() else None
