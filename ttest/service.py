"""Core Trioxide Test service: accounts, workers, tests, webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any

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
