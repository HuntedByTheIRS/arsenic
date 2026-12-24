"""Core Trioxide Test service: accounts, workers, tests, webhooks."""

from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import nnue, selfplay, telemetry
from .auth import hash_password, token_hash
from .builds import BuildManager
from .config import Config, SOURCE_ROOT, host_target
from .db import TERMINAL_STATUSES, Database
from .github import GitHubClient, GitHubError
from .repo import GitError, GitRepo
from .selfplay_quality import (
    QualityAccumulator,
    compact_quality_summary,
    parse_quality_json,
)
from .stats import (
    elo_chart,
    elo_from_score,
    elo_progression,
    hardware_normalized_metrics,
    llr_chart,
    llr_history,
    normalize_pair_counts,
    pentanomial_state,
    score_fraction,
    sprt_state,
)
from .utils import now_ts, safe_http_url, sha256_file, sha256_hex
from .validation import (
    ValidationError,
    normalize_test_config,
    validate_filename,
    validate_ref,
    validate_target,
)


SELFPLAY_INDEX_PAGE_SIZE = 128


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
        self._selfplay_lock = threading.Lock()
        try:
            self._migrate_selfplay_axcp_manifest()
            self._backfill_selfplay_axcp()
            self._migrate_selfplay_to_axcp_only()
            self._write_selfplay_publish()
        except OSError as error:
            self.note(f"selfplay publish init skipped: {error}")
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
        cpu_model = " ".join(str(payload.get("cpu_model", "")).split())[:128]
        try:
            bench_nps = int(payload.get("bench_nps", 0) or 0)
        except (TypeError, ValueError) as error:
            raise ServiceError(400, "bench_nps must be an integer") from error
        if not 0 <= bench_nps <= 10**12:
            raise ServiceError(400, "bench_nps is out of range")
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
            cpu_model=cpu_model, bench_nps=bench_nps,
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
        claimed_test = self.db.get_test(int(test["id"]))
        if claimed_test is None:
            raise ServiceError(404, "test not found")
        response: dict[str, Any] = {
            "chunk": {
                "id": chunk["id"],
                "index": chunk["idx"],
                "games": chunk["games"],
                "seed": chunk["seed"],
                "test_id": test["id"],
                "stage": chunk.get("stage", 0),
            },
            "test": {
                "id": test["id"],
                "name": test["name"],
                "base_sha": test["base_sha"],
                "candidate_sha": test["candidate_sha"],
                "config": config,
                "stage_index": test.get("stage_index", 0),
            },
            "builds": builds,
            "lease_seconds": self.config.lease_seconds,
            "worker_status": worker["status"],
        }
        tournament_match = self.db.nnue_tournament_match_by_test_id(int(test["id"]))
        if tournament_match is not None:
            candidate_net = self.nnue_network_descriptor(int(tournament_match["network_a"]))
            baseline_net = self.nnue_network_descriptor(int(tournament_match["network_b"]))
            if candidate_net is not None and baseline_net is not None:
                response["networks"] = {
                    "candidate": candidate_net,
                    "baseline": baseline_net,
                }
        return response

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
        pair_counts: list[int] | None = None
        raw_pairs = payload.get("pair_results", payload.get("pair_counts"))
        if raw_pairs is not None:
            if not isinstance(raw_pairs, (list, tuple, dict)):
                return {"ok": False, "http": 400, "error": "pair_results must have five counts"}
            try:
                pair_counts = normalize_pair_counts(raw_pairs)
            except ValueError as error:
                return {"ok": False, "http": 400, "error": str(error)}
            pairs = sum(pair_counts)
            if pairs * 2 != games:
                return {
                    "ok": False, "http": 400,
                    "error": "pair_results must describe games in pairs of two",
                }
        try:
            nodes = int(payload.get("nodes", 0) or 0)
            elapsed_ms = int(payload.get("elapsed_ms", 0) or 0)
        except (TypeError, ValueError):
            return {"ok": False, "http": 400, "error": "nodes and elapsed_ms must be integers"}
        if nodes < 0 or elapsed_ms < 0:
            return {"ok": False, "http": 400, "error": "nodes and elapsed_ms cannot be negative"}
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
            chunk_id, int(worker["id"]), wins, draws, losses, pgn_rel, now,
            pair_counts=pair_counts, nodes=nodes, elapsed_ms=elapsed_ms,
        )
        if result.get("ok") and result.get("finished") and result.get("accepted"):
            self.notify_test_finished(result.get("test"))
            self.advance_bisect_for_test(result.get("test"))
            self.advance_nnue_tournament_for_test(result.get("test"))
        return result

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def create_test(
        self, params: dict[str, Any], actor_user: dict[str, Any] | None = None,
        actor: str = "admin", ip: str = "", allow_same_commit: bool = False,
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
        if candidate_sha == base_sha and not allow_same_commit:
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
            self.advance_bisect_for_test(test)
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
        raw_pairs = entry.pop("pentanomial_json", "") or ""
        pair_counts = None
        if raw_pairs:
            try:
                pair_counts = normalize_pair_counts(json.loads(raw_pairs))
            except (ValueError, TypeError):
                pair_counts = None
        try:
            stage_results = json.loads(entry.pop("stage_results_json", "[]") or "[]")
        except ValueError:
            stage_results = []
        if not isinstance(stage_results, list):
            stage_results = []
        stages = config.get("stages") or []
        stage_index = int(entry.get("stage_index") or 0)
        entry["stage_index"] = stage_index
        entry["stage_count"] = len(stages) if stages else 1
        entry["stage_name"] = (
            str(stages[stage_index].get("name", f"stage-{stage_index + 1}"))
            if stages and 0 <= stage_index < len(stages) else ""
        )
        entry["stage_results"] = stage_results
        state = sprt_state(
            config["sprt"], int(entry["wins"]), int(entry["draws"]), int(entry["losses"]),
            pair_counts=pair_counts,
        )
        entry["sprt_state"] = state
        entry["pentanomial"] = (
            pentanomial_state(pair_counts) if pair_counts is not None else None
        )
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
            for chunk in chunk_list:
                raw_chunk_pairs = chunk.get("pair_counts_json") or ""
                if raw_chunk_pairs:
                    try:
                        chunk["pair_counts"] = normalize_pair_counts(
                            json.loads(raw_chunk_pairs)
                        )
                    except (ValueError, TypeError):
                        chunk["pair_counts"] = None
                else:
                    chunk["pair_counts"] = None
            samples = []
            for chunk in chunk_list:
                metrics = hardware_normalized_metrics(
                    int(chunk.get("nodes") or 0),
                    int(chunk.get("elapsed_ms") or 0),
                    int(chunk.get("worker_cpu_count") or 1),
                    int(chunk.get("worker_bench_nps") or 0),
                )
                chunk["hardware"] = metrics
                if metrics["nps"] is not None:
                    samples.append(metrics)
            entry["hardware"] = {
                "samples": len(samples),
                "nps": (
                    sum(item["nps"] for item in samples) / len(samples)
                    if samples else None
                ),
                "nps_per_core": (
                    sum(item["nps_per_core"] for item in samples) / len(samples)
                    if samples else None
                ),
            }
            elo_series = elo_progression(chunk_list, config["sprt"])
            entry["elo_history"] = elo_series
            entry["elo_chart"] = elo_chart(elo_series)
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
            bench = int(worker.get("bench_nps") or 0)
            cores = max(1, int(worker.get("cpu_count") or 1))
            worker["nps_per_core"] = bench / cores if bench > 0 else None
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
    # NNUE publishing and submissions
    # ------------------------------------------------------------------
    def _nnue_root(self) -> Path:
        root = self.config.data_dir / "nnue"
        root.mkdir(parents=True, exist_ok=True)
        return root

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

    def nnue_state_view(self) -> dict[str, Any]:
        state = self.db.get_nnue_state()
        manifest: dict[str, Any] = {}
        if state.get("manifest_path"):
            manifest = nnue.parse_manifest(self.config.data_dir / state["manifest_path"])
        nnue_exists = bool(state.get("nnue_path")) and (
            self.config.data_dir / state["nnue_path"]
        ).is_file()
        helper_assets = (
            self.config.nnue_helper_script.is_file()
            and self.config.nnue_requirements_path.is_file()
        )
        return {
            "trainer_available": helper_assets,
            "state": state,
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
        limit = self.config.nnue_upload_limit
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
        normalized = self.normalize_nnue_metadata(metadata, weights, sha, len(blob))
        normalized["notes"] = notes
        parent_sha = normalized.get("parent_sha256") or ""
        lineage = self.resolve_nnue_lineage(parent_sha) if parent_sha else []
        normalized["parent_sha256"] = parent_sha
        normalized["lineage"] = lineage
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
                parent_sha256=parent_sha,
                lineage_json=json.dumps(lineage),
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
            try:
                row["lineage"] = json.loads(row.get("lineage_json") or "[]")
            except ValueError:
                row["lineage"] = []
            if not row["lineage"] and isinstance(row["metadata"], dict):
                row["lineage"] = row["metadata"].get("lineage", []) or []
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
        tactics_verified: bool = False,
    ) -> dict[str, Any]:
        if not verified:
            raise ServiceError(
                400, "confirm that you tested this network in a match before promoting it"
            )
        if not tactics_verified:
            raise ServiceError(
                400,
                "confirm that the tactics gate passed for this network before promoting it",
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
            stored_metadata, weights, sha, len(blob)
        )
        metadata["lineage"] = stored_metadata.get("lineage", []) or []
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
            format_version=nnue.network_format_version(weights),
            output_buckets=(
                nnue.network_output_buckets(weights)
                if nnue.network_format_version(weights) in (4, 5)
                else None
            ),
            eval_scale_q8=(
                nnue.network_eval_scale_q8(weights)
                if nnue.network_format_version(weights) in (4, 5)
                else None
            ),
            king_buckets=(
                nnue.network_king_buckets(weights)
                if nnue.network_format_version(weights) == 5
                else None
            ),
            king_bucket_layout=(
                nnue.network_king_bucket_layout(weights)
                if nnue.network_format_version(weights) == 5
                else None
            ),
            parent_sha256=str(metadata.get("parent_sha256") or ""),
            lineage=metadata.get("lineage") or None,
        )
        manifest["promotion_evidence"] = {
            "match_verified": True,
            "tactics_gate_passed": True,
            "tactics_tool": "tools/tactics.py",
        }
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
            " [match verified, tactics gate passed]"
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
        self, metadata: dict[str, Any], weights: dict[str, Any], sha256: str, size: int
    ) -> dict[str, Any]:
        hidden = nnue.weights_hidden(weights)
        format_version = nnue.network_format_version(weights)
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
        parent_sha = self._normalize_sha(
            metadata.get("parent_sha256")
            or metadata.get("parent_net")
            or (init_net or {}).get("sha256", "")
        )
        match_results = self._normalize_match_results(
            metadata.get("match_results", metadata.get("matches"))
        )
        saturation_raw = metadata.get("saturation")
        saturation: dict[str, int] = {}
        if isinstance(saturation_raw, dict):
            for key in nnue.SATURATION_KEYS:
                number = self._metadata_number(saturation_raw.get(key), integer=True)
                if number is not None:
                    saturation[key] = int(number)
        positions = self._metadata_number(
            metadata.get("positions", metadata.get("dataset_positions")),
            integer=True,
        ) or 0
        normalized: dict[str, Any] = {
            "format": "TROXNNUE",
            "format_version": format_version,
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
            "parent_sha256": parent_sha,
            "lineage": [],
            "match_results": match_results,
            "saturation": saturation,
            "match_evidence": str(metadata.get("match_evidence", ""))[:2000],
            "tool": str(metadata.get("tool", ""))[:64],
            "created_at": str(metadata.get("created_at", ""))[:64],
            "notes": str(metadata.get("notes", ""))[:2000],
        }
        if format_version in (4, 5):
            normalized["output_buckets"] = nnue.network_output_buckets(weights)
            normalized["eval_scale_q8"] = nnue.network_eval_scale_q8(weights)
            normalized["wdl"] = self._metadata_number(metadata.get("wdl"))
            normalized["superbatches"] = self._metadata_number(
                metadata.get("superbatches"), integer=True
            )
            normalized["batches_per_superbatch"] = self._metadata_number(
                metadata.get("batches_per_superbatch"), integer=True
            )
            if format_version == 5:
                normalized["king_buckets"] = nnue.network_king_buckets(weights)
                normalized["king_bucket_layout"] = nnue.network_king_bucket_layout(
                    weights
                )
        return normalized

    @staticmethod
    def _normalize_sha(value: Any) -> str:
        text = str(value or "").strip().lower()
        if len(text) == 64 and all(char in "0123456789abcdef" for char in text):
            return text
        return ""

    def _normalize_match_results(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        results: list[dict[str, Any]] = []
        for item in raw[:20]:
            if not isinstance(item, dict):
                continue
            wins = self._metadata_number(item.get("wins"), integer=True) or 0
            draws = self._metadata_number(item.get("draws"), integer=True) or 0
            losses = self._metadata_number(item.get("losses"), integer=True) or 0
            games = self._metadata_number(item.get("games"), integer=True)
            if games is None:
                games = wins + draws + losses
            entry = {
                "opponent_sha256": self._normalize_sha(
                    item.get("opponent_sha256", item.get("opponent_net", ""))
                ),
                "opponent": str(item.get("opponent", item.get("opponent_name", "")))[:128],
                "games": int(games),
                "wins": int(wins),
                "draws": int(draws),
                "losses": int(losses),
                "elo": self._metadata_number(item.get("elo")),
                "score": self._metadata_number(item.get("score")),
                "control": str(item.get("control", ""))[:64],
                "notes": str(item.get("notes", ""))[:500],
            }
            if entry["games"] < 0 or min(entry["wins"], entry["draws"], entry["losses"]) < 0:
                continue
            results.append(entry)
        return results

    def official_nnue_sha256(self) -> str:
        state = self.db.get_nnue_state()
        if state.get("manifest_path"):
            manifest = nnue.parse_manifest(self.config.data_dir / state["manifest_path"])
            sha = self._normalize_sha(manifest.get("sha256", {}).get("nnue", ""))
            if sha:
                return sha
        if state.get("nnue_path"):
            path = self.config.data_dir / state["nnue_path"]
            if path.is_file():
                return nnue.sha256_file(path)
        return ""

    def resolve_nnue_lineage(self, parent_sha256: str) -> list[dict[str, Any]]:
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current = self._normalize_sha(parent_sha256)
        official_sha = self.official_nnue_sha256()
        while current and current not in seen and len(chain) < 50:
            seen.add(current)
            row = self.db.nnue_candidate_by_sha(current)
            is_official = current == official_sha
            if row is not None:
                entry: dict[str, Any] = {
                    "sha256": current,
                    "kind": "official" if is_official else "candidate",
                    "id": int(row["id"]),
                    "username": str(row.get("username", "")),
                    "filename": str(row.get("filename", "")),
                    "status": str(row.get("status", "")),
                }
                next_sha = str(row.get("parent_sha256") or "")
                if not next_sha:
                    try:
                        stored = json.loads(row.get("metadata_json") or "{}")
                    except ValueError:
                        stored = {}
                    next_sha = str(stored.get("parent_sha256") or "") if isinstance(stored, dict) else ""
            elif is_official:
                entry = {
                    "sha256": current,
                    "kind": "official",
                    "id": None,
                    "username": "",
                    "filename": "arsenic.nnue",
                    "status": "official",
                }
                next_sha = ""
            else:
                entry = {
                    "sha256": current,
                    "kind": "unknown",
                    "id": None,
                    "username": "",
                    "filename": "",
                    "status": "unknown",
                }
                next_sha = ""
            chain.append(entry)
            current = self._normalize_sha(next_sha)
        chain.reverse()
        return chain

    def nnue_lineage_view(self, sha256: str) -> dict[str, Any] | None:
        sha = self._normalize_sha(sha256)
        if not sha:
            return None
        rows = self.db.nnue_candidates_by_sha(sha)
        if not rows and sha != self.official_nnue_sha256():
            return None
        candidates = []
        match_results: list[dict[str, Any]] = []
        ancestors: list[dict[str, Any]] = []
        for row in rows:
            try:
                metadata = json.loads(row.get("metadata_json") or "{}")
            except ValueError:
                metadata = {}
            try:
                lineage = json.loads(row.get("lineage_json") or "[]")
            except ValueError:
                lineage = []
            if not lineage and isinstance(metadata, dict):
                lineage = metadata.get("lineage", []) or []
            candidates.append(
                {
                    "id": int(row["id"]),
                    "sha256": row["sha256"],
                    "filename": row["filename"],
                    "username": row["username"],
                    "status": row["status"],
                    "parent_sha256": row.get("parent_sha256", ""),
                    "lineage": lineage,
                }
            )
            if not ancestors and lineage:
                ancestors = lineage
            if isinstance(metadata, dict):
                match_results.extend(metadata.get("match_results", []) or [])
        if not ancestors:
            ancestors = self.resolve_nnue_lineage(
                str(rows[-1].get("parent_sha256") or "") if rows else ""
            )
        return {
            "sha256": sha,
            "official": sha == self.official_nnue_sha256(),
            "ancestors": ancestors,
            "candidates": candidates,
            "match_results": match_results,
        }

    def nnue_network_descriptor(self, network_id: int) -> dict[str, Any] | None:
        if int(network_id) == 0:
            path = self.nnue_local_nnue_path()
            if path is None:
                state = self.db.get_nnue_state()
                if state.get("nnue_path"):
                    candidate = self.config.data_dir / state["nnue_path"]
                    path = candidate if candidate.is_file() else None
            if path is None:
                return None
            digest = self.official_nnue_sha256() or nnue.sha256_file(path)
            return {
                "id": 0,
                "filename": "arsenic.nnue",
                "sha256": digest,
                "size": path.stat().st_size,
                "download_path": "/api/worker/nnue/0",
                "official": True,
            }
        row = self.db.nnue_candidate_by_id(int(network_id))
        if row is None or row["status"] not in ("accepted", "promoted"):
            return None
        path = self.config.data_dir / row["path"]
        if not path.is_file():
            return None
        digest = str(row.get("sha256") or nnue.sha256_file(path))
        return {
            "id": int(row["id"]),
            "filename": f"arsenic-net-{int(row['id'])}.nnue",
            "sha256": digest,
            "size": path.stat().st_size,
            "download_path": f"/api/worker/nnue/{int(row['id'])}",
            "official": False,
            "filename_original": row["filename"],
            "hidden": int(row["hidden"]),
        }

    def nnue_network_path(self, network_id: int) -> Path | None:
        if int(network_id) == 0:
            path = self.nnue_local_nnue_path()
            if path is not None:
                return path
            state = self.db.get_nnue_state()
            if state.get("nnue_path"):
                candidate = self.config.data_dir / state["nnue_path"]
                if candidate.is_file():
                    return candidate
            return None
        row = self.db.nnue_candidate_by_id(int(network_id))
        if row is None or row["status"] not in ("accepted", "promoted"):
            return None
        path = self.config.data_dir / row["path"]
        return path if path.is_file() else None

    def serialize_nnue_tournament(self, row: dict[str, Any]) -> dict[str, Any]:
        entry = dict(row)
        try:
            entry["config"] = json.loads(entry.pop("config_json", "{}") or "{}")
        except ValueError:
            entry["config"] = {}
        try:
            network_ids = json.loads(entry.pop("network_ids_json", "[]") or "[]")
        except ValueError:
            network_ids = []
        if not isinstance(network_ids, list):
            network_ids = []
        entry["network_ids"] = [int(item) for item in network_ids]
        matches = self.db.nnue_tournament_matches(int(row["id"]))
        parsed_matches = []
        standings: dict[int, dict[str, Any]] = {
            int(network_id): {
                "network_id": int(network_id),
                "games": 0, "wins": 0, "draws": 0, "losses": 0, "score": 0.0,
            }
            for network_id in network_ids
        }
        for match in matches:
            item = dict(match)
            try:
                result = json.loads(item.pop("result_json", "{}") or "{}")
            except ValueError:
                result = {}
            item["result"] = result if isinstance(result, dict) else {}
            parsed_matches.append(item)
            if item["status"] != "done" or not item["result"]:
                continue
            games = int(item["result"].get("games") or 0)
            wins = int(item["result"].get("wins") or 0)
            draws = int(item["result"].get("draws") or 0)
            losses = int(item["result"].get("losses") or 0)
            for network, game_wins, game_losses in (
                (int(item["network_a"]), wins, losses),
                (int(item["network_b"]), losses, wins),
            ):
                stats = standings.setdefault(
                    network,
                    {
                        "network_id": network, "games": 0, "wins": 0,
                        "draws": 0, "losses": 0, "score": 0.0,
                    },
                )
                stats["games"] += games
                stats["wins"] += game_wins
                stats["draws"] += draws
                stats["losses"] += game_losses
                stats["score"] += game_wins + 0.5 * draws
        table = []
        for stats in standings.values():
            score = stats["score"] / stats["games"] if stats["games"] else 0.0
            table.append(
                {
                    **stats,
                    "score_fraction": score,
                    "score_pct": score * 100.0,
                    "elo": elo_from_score(score),
                }
            )
        table.sort(key=lambda item: (-item["score"], -item["wins"], item["network_id"]))
        entry["matches"] = parsed_matches
        entry["standings"] = table
        entry["match_count"] = len(parsed_matches)
        entry["completed_matches"] = sum(
            1 for item in parsed_matches if item["status"] == "done"
        )
        return entry

    def create_nnue_tournament(
        self, params: dict[str, Any], actor_user: dict[str, Any] | None = None,
        actor: str = "admin", ip: str = "",
    ) -> dict[str, Any]:
        try:
            base_ref = validate_ref(str(params.get("base_ref", "main")))
            config = normalize_test_config(params, self.config)
        except ValidationError as error:
            raise ServiceError(400, str(error)) from error
        raw_ids = params.get("network_ids")
        if isinstance(raw_ids, str):
            raw_ids = [item.strip() for item in raw_ids.split(",") if item.strip()]
        if not isinstance(raw_ids, list) or not 2 <= len(raw_ids) <= 16:
            raise ServiceError(400, "network_ids must list between 2 and 16 networks")
        network_ids: list[int] = []
        for item in raw_ids:
            if item == "official":
                item = 0
            try:
                network_ids.append(int(item))
            except (TypeError, ValueError) as error:
                raise ServiceError(400, "network ids must be integers or 'official'") from error
        if len(set(network_ids)) != len(network_ids):
            raise ServiceError(400, "network_ids must be unique")
        for network_id in network_ids:
            if self.nnue_network_descriptor(network_id) is None:
                raise ServiceError(400, f"network {network_id} is not available for testing")
        try:
            base_sha = self.repo.resolve_ref(base_ref)
        except GitError as error:
            raise ServiceError(502, str(error)) from error
        name = " ".join(str(params.get("name", "")).split())[:200]
        if not name:
            name = f"NNUE tournament {base_sha[:8]}"
        matches: list[tuple[int, int]] = []
        for left in range(len(network_ids)):
            for right in range(left + 1, len(network_ids)):
                matches.append((network_ids[left], network_ids[right]))
        now = now_ts()
        tournament_id = self.db.create_nnue_tournament(
            {
                "name": name,
                "user_id": int(actor_user["id"]) if actor_user else None,
                "base_ref": base_ref,
                "base_sha": base_sha,
                "config": config,
                "network_ids": network_ids,
            },
            matches,
            now,
        )
        self.audit(
            actor_user["username"] if actor_user else actor,
            "nnue.tournament.create",
            f"tournament #{tournament_id} {name} networks {network_ids}",
            ip, int(actor_user["id"]) if actor_user else None, now,
        )
        self._schedule_nnue_tournament_match(tournament_id, actor)
        row = self.db.get_nnue_tournament(tournament_id)
        assert row is not None
        return self.serialize_nnue_tournament(row)

    def _schedule_nnue_tournament_match(
        self, tournament_id: int, actor: str = "tournament"
    ) -> None:
        row = self.db.get_nnue_tournament(tournament_id)
        if row is None or row["status"] != "running":
            return
        match = self.db.next_pending_nnue_tournament_match(tournament_id)
        now = now_ts()
        if match is None:
            self.db.update_nnue_tournament(
                tournament_id,
                {
                    "status": "completed", "current_match_id": None,
                    "finished_at": now,
                },
                now,
            )
            return
        owner = None
        if row.get("user_id"):
            owner = self.db.user_by_id(int(row["user_id"]))
        config = json.loads(row["config_json"])
        try:
            test = self.create_test(
                {
                    "name": (
                        f"NNUE tournament #{tournament_id} match {int(match['idx']) + 1}: "
                        f"net {match['network_a']} vs net {match['network_b']}"
                    ),
                    "base_ref": row["base_sha"],
                    "candidate_ref": row["base_sha"],
                    "owner_username": owner["username"] if owner else "",
                    **config,
                },
                actor=actor,
                allow_same_commit=True,
            )
        except ServiceError as error:
            self.db.update_nnue_tournament_match(
                int(match["id"]),
                {
                    "status": "error",
                    "result_json": json.dumps({"error": error.message}),
                    "finished_at": now,
                },
            )
            self.db.update_nnue_tournament(
                tournament_id,
                {
                    "status": "error", "current_match_id": None,
                    "finished_at": now,
                },
                now,
            )
            return
        self.db.update_nnue_tournament_match(
            int(match["id"]), {"test_id": int(test["id"]), "status": "running"}
        )
        self.db.update_nnue_tournament(
            tournament_id, {"current_match_id": int(match["id"])}, now
        )

    def advance_nnue_tournament_for_test(
        self, test: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if test is None:
            return None
        match = self.db.nnue_tournament_match_by_test_id(int(test["id"]))
        if match is None:
            return None
        if match["status"] in ("done", "cancelled", "error"):
            return None
        now = now_ts()
        result = {
            "test_id": int(test["id"]),
            "status": str(test.get("status", "")),
            "games": int(test.get("games") or 0),
            "wins": int(test.get("wins") or 0),
            "draws": int(test.get("draws") or 0),
            "losses": int(test.get("losses") or 0),
            "llr": float(test.get("llr") or 0.0),
            "finish_reason": str(test.get("finish_reason", "")),
        }
        self.db.update_nnue_tournament_match(
            int(match["id"]),
            {
                "status": "done",
                "result_json": json.dumps(result),
                "finished_at": now,
            },
        )
        tournament_id = int(match["tournament_id"])
        self.db.update_nnue_tournament(
            tournament_id, {"current_match_id": None}, now
        )
        self._schedule_nnue_tournament_match(tournament_id)
        updated = self.db.get_nnue_tournament(tournament_id)
        return self.serialize_nnue_tournament(updated) if updated else None

    def list_nnue_tournaments(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            self.serialize_nnue_tournament(row)
            for row in self.db.list_nnue_tournaments(limit)
        ]

    def get_nnue_tournament(self, tournament_id: int) -> dict[str, Any] | None:
        row = self.db.get_nnue_tournament(tournament_id)
        return self.serialize_nnue_tournament(row) if row else None

    def cancel_nnue_tournament(
        self, tournament_id: int, reason: str = "cancelled", actor: str = "admin",
        ip: str = "",
    ) -> dict[str, Any]:
        row = self.db.get_nnue_tournament(tournament_id)
        if row is None:
            raise ServiceError(404, "tournament not found")
        now = now_ts()
        if row["status"] == "running":
            for match in self.db.nnue_tournament_matches(tournament_id):
                if match["status"] == "pending":
                    self.db.update_nnue_tournament_match(
                        int(match["id"]),
                        {
                            "status": "cancelled",
                            "result_json": json.dumps({"error": reason}),
                            "finished_at": now,
                        },
                    )
                elif match["status"] == "running" and match.get("test_id"):
                    try:
                        self.cancel_test(
                            int(match["test_id"]), f"tournament cancelled: {reason}",
                            actor=actor, ip=ip,
                        )
                    except ServiceError:
                        pass
            self.db.update_nnue_tournament(
                tournament_id,
                {
                    "status": "cancelled", "current_match_id": None,
                    "finished_at": now,
                },
                now,
            )
            self.audit(
                actor, "nnue.tournament.cancel",
                f"tournament #{tournament_id}: {reason[:200]}", ip,
            )
        updated = self.get_nnue_tournament(tournament_id)
        assert updated is not None
        return updated

    def serialize_bisect(self, row: dict[str, Any]) -> dict[str, Any]:
        entry = dict(row)
        try:
            entry["config"] = json.loads(entry.pop("config_json", "{}") or "{}")
        except ValueError:
            entry["config"] = {}
        try:
            entry["steps"] = json.loads(entry.pop("steps_json", "[]") or "[]")
        except ValueError:
            entry["steps"] = []
        if entry.get("current_test_id"):
            test = self.db.get_test(int(entry["current_test_id"]))
            entry["current_test"] = self.serialize_test(
                int(entry["current_test_id"]), chunks=False
            ) if test is not None else None
        return entry

    def create_bisect(
        self, params: dict[str, Any], actor_user: dict[str, Any] | None = None,
        actor: str = "admin", ip: str = "",
    ) -> dict[str, Any]:
        try:
            good_ref = validate_ref(str(params.get("good_ref", params.get("good", ""))))
            bad_ref = validate_ref(str(params.get("bad_ref", params.get("bad", ""))))
            config = normalize_test_config(params, self.config)
            target = validate_target(str(params["target"])) if params.get("target") else ""
        except ValidationError as error:
            raise ServiceError(400, str(error)) from error
        try:
            good_sha = self.repo.resolve_ref(good_ref)
            bad_sha = self.repo.resolve_ref(bad_ref)
            if good_sha == bad_sha:
                raise ServiceError(400, "good and bad revisions resolve to the same commit")
            self.repo.commits_between(good_sha, bad_sha)
        except GitError as error:
            raise ServiceError(400, str(error)) from error
        name = " ".join(str(params.get("name", "")).split())[:200]
        if not name:
            name = f"bisect {good_sha[:8]}..{bad_sha[:8]}"
        now = now_ts()
        bisect_id = self.db.create_bisect(
            {
                "name": name,
                "user_id": int(actor_user["id"]) if actor_user else None,
                "good_sha": good_sha,
                "bad_sha": bad_sha,
                "low_sha": good_sha,
                "high_sha": bad_sha,
                "target": target,
                "config": config,
            },
            now,
        )
        self.audit(
            actor_user["username"] if actor_user else actor,
            "bisect.create", f"bisect #{bisect_id} {name}", ip,
            int(actor_user["id"]) if actor_user else None, now,
        )
        self._schedule_bisect_probe(bisect_id, actor)
        row = self.db.get_bisect(bisect_id)
        assert row is not None
        return self.serialize_bisect(row)

    def _schedule_bisect_probe(self, bisect_id: int, actor: str = "bisect") -> None:
        row = self.db.get_bisect(bisect_id)
        if row is None or row["status"] != "running":
            return
        now = now_ts()
        low = row["low_sha"]
        high = row["high_sha"]
        try:
            commits = self.repo.commits_between(low, high)
            # Probe the lower middle to avoid retesting the upper bound.
            mid = commits[(len(commits) - 1) // 2]
            base = self.repo.parent_of(mid)
        except GitError as error:
            self.db.update_bisect(
                bisect_id,
                {
                    "status": "error", "current_test_id": None,
                    "finish_reason": str(error)[:500], "finished_at": now,
                },
                now,
            )
            return
        owner = None
        if row.get("user_id"):
            owner = self.db.user_by_id(int(row["user_id"]))
        try:
            test = self.create_test(
                {
                    "name": f"bisect #{bisect_id}: {mid[:12]} vs {base[:12]}",
                    "base_ref": base,
                    "candidate_ref": mid,
                    "owner_username": owner["username"] if owner else "",
                    **json.loads(row["config_json"]),
                },
                actor=actor,
            )
        except ServiceError as error:
            self.db.update_bisect(
                bisect_id,
                {
                    "status": "error", "current_test_id": None,
                    "finish_reason": error.message[:500], "finished_at": now,
                },
                now,
            )
            return
        self.db.update_bisect(bisect_id, {"current_test_id": int(test["id"])}, now)

    def advance_bisect_for_test(self, test: dict[str, Any] | None) -> dict[str, Any] | None:
        if test is None:
            return None
        row = self.db.bisect_by_test_id(int(test["id"]))
        if row is None:
            return None
        bisect_id = int(row["id"])
        now = now_ts()
        try:
            steps = json.loads(row.get("steps_json") or "[]")
        except ValueError:
            steps = []
        if not isinstance(steps, list):
            steps = []
        status = str(test.get("status", ""))
        steps.append(
            {
                "test_id": int(test["id"]),
                "candidate_sha": test.get("candidate_sha", ""),
                "base_sha": test.get("base_sha", ""),
                "status": status,
                "games": int(test.get("games") or 0),
                "wins": int(test.get("wins") or 0),
                "draws": int(test.get("draws") or 0),
                "losses": int(test.get("losses") or 0),
                "llr": float(test.get("llr") or 0.0),
                "finished_at": test.get("finished_at"),
            }
        )
        steps_json = json.dumps(steps)
        if status not in ("passed", "failed"):
            self.db.update_bisect(
                bisect_id,
                {
                    "steps_json": steps_json, "current_test_id": None,
                    "status": "error", "finish_reason": f"probe {status}",
                    "finished_at": now,
                },
                now,
            )
            updated = self.db.get_bisect(bisect_id)
            return self.serialize_bisect(updated) if updated else None
        low = row["low_sha"]
        high = row["high_sha"]
        mid = str(test.get("candidate_sha", ""))
        if status == "passed":
            low = mid
        else:
            high = mid
        if low == high:
            self.db.update_bisect(
                bisect_id,
                {
                    "low_sha": low, "high_sha": high, "steps_json": steps_json,
                    "current_test_id": None, "status": "completed",
                    "finish_reason": "not_reproduced", "first_bad_sha": "",
                    "finished_at": now,
                },
                now,
            )
        else:
            try:
                parent = self.repo.parent_of(high)
            except GitError:
                parent = ""
            if parent == low:
                self.db.update_bisect(
                    bisect_id,
                    {
                        "low_sha": low, "high_sha": high, "steps_json": steps_json,
                        "current_test_id": None, "status": "completed",
                        "finish_reason": "first_bad", "first_bad_sha": high,
                        "finished_at": now,
                    },
                    now,
                )
            else:
                self.db.update_bisect(
                    bisect_id,
                    {
                        "low_sha": low, "high_sha": high, "steps_json": steps_json,
                        "current_test_id": None,
                    },
                    now,
                )
                self._schedule_bisect_probe(bisect_id)
        updated = self.db.get_bisect(bisect_id)
        return self.serialize_bisect(updated) if updated else None

    def list_bisects(self, limit: int = 100) -> list[dict[str, Any]]:
        return [self.serialize_bisect(row) for row in self.db.list_bisects(limit)]

    def get_bisect(self, bisect_id: int) -> dict[str, Any] | None:
        row = self.db.get_bisect(bisect_id)
        return self.serialize_bisect(row) if row else None

    def cancel_bisect(
        self, bisect_id: int, reason: str = "cancelled", actor: str = "admin", ip: str = ""
    ) -> dict[str, Any]:
        row = self.db.get_bisect(bisect_id)
        if row is None:
            raise ServiceError(404, "bisect not found")
        if row["status"] == "running":
            now = now_ts()
            if row.get("current_test_id"):
                try:
                    self.cancel_test(
                        int(row["current_test_id"]), f"bisect cancelled: {reason}",
                        actor=actor, ip=ip,
                    )
                except ServiceError:
                    pass
            self.db.update_bisect(
                bisect_id,
                {
                    "status": "cancelled", "current_test_id": None,
                    "finish_reason": reason[:500], "finished_at": now,
                },
                now,
            )
            self.audit(actor, "bisect.cancel", f"bisect #{bisect_id}: {reason[:200]}", ip)
        updated = self.get_bisect(bisect_id)
        assert updated is not None
        return updated

    def serialize_telemetry_run(self, row: dict[str, Any]) -> dict[str, Any]:
        entry = dict(row)
        try:
            summary = json.loads(entry.pop("summary_json", "{}") or "{}")
        except ValueError:
            summary = {}
        try:
            positions = json.loads(entry.pop("positions_json", "[]") or "[]")
        except ValueError:
            positions = []
        entry["summary"] = summary
        entry["rates"] = telemetry.telemetry_rates(summary)
        entry["positions_detail"] = positions
        return entry

    def store_telemetry_run(
        self, payload: dict[str, Any], actor_username: str = "admin", ip: str = ""
    ) -> dict[str, Any]:
        from .validation import validate_commit_sha

        commit_raw = str(payload.get("commit_sha") or "").strip()
        commit = ""
        if commit_raw:
            try:
                commit = validate_commit_sha(commit_raw)
            except ValidationError as error:
                raise ServiceError(400, str(error)) from error
        target_raw = str(payload.get("target") or "").strip()
        target = ""
        if target_raw:
            try:
                target = validate_target(target_raw)
            except ValidationError as error:
                raise ServiceError(400, str(error)) from error
        text = payload.get("output")
        if text is None:
            text = payload.get("benchstats")
        positions: list[dict[str, Any]] = []
        depth = 0
        if isinstance(text, str) and text.strip():
            try:
                parsed = telemetry.parse_benchstats(text)
            except ValueError as error:
                raise ServiceError(400, str(error)) from error
            summary = parsed["summary"]
            counters = telemetry.normalize_summary(summary["counters"])
            positions = parsed["positions"]
            depth = int(summary["depth"])
            position_count = int(summary["positions"])
        else:
            try:
                counters = telemetry.normalize_summary(
                    payload.get("summary", payload.get("counters"))
                )
            except ValueError as error:
                raise ServiceError(400, str(error)) from error
            try:
                depth = int(payload.get("depth", 0))
            except (TypeError, ValueError) as error:
                raise ServiceError(400, "depth must be an integer") from error
            position_count = int(payload.get("positions", 0) or 0)
        if not 0 <= depth <= 64:
            raise ServiceError(400, "depth must be between 0 and 64")
        label = " ".join(str(payload.get("label") or "").split())[:128]
        now = now_ts()
        run_id = self.db.create_telemetry_run(
            label, commit, target, depth, position_count,
            json.dumps(counters, sort_keys=True), json.dumps(positions),
            actor_username, now,
        )
        self.audit(
            actor_username, "telemetry.import",
            f"run #{run_id} {label or commit[:12] or 'benchstats'} depth {depth}",
            ip,
        )
        row = self.db.telemetry_run_by_id(run_id)
        assert row is not None
        return self.serialize_telemetry_run(row)

    def list_telemetry_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        return [
            self.serialize_telemetry_run(row)
            for row in self.db.list_telemetry_runs(limit)
        ]

    def telemetry_comparison(
        self, baseline_id: int, candidate_id: int
    ) -> dict[str, Any]:
        base_row = self.db.telemetry_run_by_id(baseline_id)
        cand_row = self.db.telemetry_run_by_id(candidate_id)
        if base_row is None or cand_row is None:
            raise ServiceError(404, "telemetry run not found")
        base = self.serialize_telemetry_run(base_row)
        cand = self.serialize_telemetry_run(cand_row)
        result = telemetry.compare_telemetry(base["summary"], cand["summary"])
        result["baseline_run"] = {
            "id": base["id"], "label": base["label"],
            "commit_sha": base["commit_sha"], "target": base["target"],
            "depth": base["depth"], "positions": base["positions"],
        }
        result["candidate_run"] = {
            "id": cand["id"], "label": cand["label"],
            "commit_sha": cand["commit_sha"], "target": cand["target"],
            "depth": cand["depth"], "positions": cand["positions"],
        }
        return result

    def nnue_local_manifest_path(self) -> Path | None:
        state = self.db.get_nnue_state()
        if not state.get("manifest_path"):
            return None
        path = self.config.data_dir / state["manifest_path"]
        return path if path.is_file() else None

    # ------------------------------------------------------------------
    # Distributed self-play positions
    # ------------------------------------------------------------------
    def selfplay_recipe(self) -> dict[str, Any]:
        return {
            "engine": "arsenic",
            "eval": "handcrafted",
            "depth": 4,
            "label_depth": 6,
            "label_nodes": 0,
            "label_endgame_depth": 0,
            "label_endgame_pieces": 0,
            "label_interval": 1,
            "positions_per_game": 32,
            "skip_plies": 8,
            "random_plies": 8,
            "random_move_permille": 20,
            "openings": "openings_random.txt",
            "wdl": 0.0,
            "eval_scale": 400.0,
        }

    def selfplay_contributor_for_key(self, key: str) -> dict[str, Any]:
        if not key:
            raise ServiceError(
                401, "provide an account worker key in Authorization: Bearer"
            )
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
                403,
                "account is pending administrator approval before self-play "
                "contributions are allowed",
            )
        if owner["status"] != "active":
            raise ServiceError(
                403,
                f"account is {owner['status']}; self-play contributions are not allowed",
            )
        self.db.touch_worker_token(int(token["id"]), now_ts())
        return owner

    def _selfplay_root(self) -> Path:
        return self.config.selfplay_publish_dir

    def _ensure_selfplay_publish_space(self, extra_bytes: int) -> None:
        root = self.config.selfplay_publish_dir
        if root == Path("/mnt/storage") or Path("/mnt/storage") in root.parents:
            if not os.path.ismount("/mnt/storage"):
                raise OSError("/mnt/storage is not mounted; refusing to write self-play data")
        probe = root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        required = max(0, int(extra_bytes)) + max(0, int(self.config.selfplay_min_free_bytes))
        if free < required:
            raise OSError(
                f"insufficient free space under {probe}: {free} bytes free, "
                f"{required} bytes required"
            )

    def selfplay_manifest(self) -> dict[str, Any]:
        manifest_path = self._selfplay_root() / "manifest.json"
        if manifest_path.is_file():
            try:
                published = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                published = None
            if isinstance(published, dict):
                return published
        return self._manifest_from_snapshot(self.db.selfplay_snapshot())

    def _selfplay_axcp_binary(self) -> Path | None:
        name = "axcp.exe" if os.name == "nt" else "axcp"
        candidates: list[Path] = []
        override = os.environ.get("TTEST_AXCP_BINARY")
        if override:
            candidates.append(Path(override))
        candidates.append(SOURCE_ROOT / "build" / "axcp" / name)
        for candidate in candidates:
            if candidate.is_file() and (
                os.name == "nt" or os.access(candidate, os.X_OK)
            ):
                return candidate
        return None

    def _selfplay_axcp_manifest(self) -> dict[str, Any] | None:
        path = self._selfplay_root() / "axcp" / "manifest.json"
        if not path.is_file():
            return None
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(manifest, dict) or manifest.get("format") != "axcp":
            return None
        version = int(manifest.get("version") or 0)
        if version == 1 and isinstance(manifest.get("shards"), list):
            return manifest
        if version == 2 and isinstance(manifest.get("shard_pages"), list):
            return manifest
        return None

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any], compact: bool = False) -> tuple[str, int]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if compact:
            text = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
        else:
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        data = text.encode("utf-8")
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
        return hashlib.sha256(data).hexdigest(), len(data)

    def _write_axcp_page(
        self, path: Path, relative: str, schema_id: int, shards: list[dict[str, Any]]
    ) -> dict[str, Any]:
        positions = sum(int(entry.get("positions") or 0) for entry in shards)
        payload = {
            "format": "axcp-shard-page",
            "version": 1,
            "schema_id": schema_id,
            "shards": shards,
            "positions": positions,
        }
        text = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
        data = text.encode("utf-8")
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
        return {
            "file": relative,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "shards": len(shards),
            "positions": positions,
        }

    def _write_axcp_shard_pages(
        self, shards: list[dict[str, Any]], schema_id: int
    ) -> list[dict[str, Any]]:
        index_dir = self._selfplay_root() / "axcp" / "index"
        index_dir.mkdir(parents=True, exist_ok=True)
        descriptors: list[dict[str, Any]] = []
        for page_index, start in enumerate(
            range(0, len(shards), SELFPLAY_INDEX_PAGE_SIZE), 1
        ):
            chunk = shards[start : start + SELFPLAY_INDEX_PAGE_SIZE]
            name = f"shard-page-{page_index:06d}.json"
            descriptors.append(
                self._write_axcp_page(
                    index_dir / name, f"index/{name}", schema_id, chunk
                )
            )
        keep = {Path(entry["file"]).name for entry in descriptors}
        for stale in index_dir.glob("shard-page-*.json"):
            if stale.name not in keep:
                stale.unlink(missing_ok=True)
        return descriptors

    @staticmethod
    def _axcp_shard_batch_id(entry: dict[str, Any]) -> int | None:
        name = Path(str(entry.get("file") or "")).name
        if not name.startswith("shard-") or not name.endswith(".axcp"):
            return None
        stem = name[len("shard-") : -len(".axcp")]
        batch_text, _, suffix = stem.partition("-")
        if (
            len(batch_text) != 6
            or not batch_text.isdigit()
            or (suffix and not suffix.isdigit())
        ):
            return None
        return int(batch_text)

    @staticmethod
    def _axcp_batch_provenance(row: dict[str, Any]) -> dict[str, Any]:
        recipe_json = str(row.get("recipe_json") or "")
        return {
            "recipe_sha256": (
                hashlib.sha256(recipe_json.encode("utf-8")).hexdigest()
                if recipe_json else ""
            ),
            "openings_sha256": str(row.get("openings_sha256") or ""),
            "worker_version": str(row.get("worker_version") or ""),
            "contributor": str(row.get("username") or row.get("contributor") or ""),
            "created_at": float(
                row.get("completed_at") or row.get("created_at") or 0.0
            ),
        }

    def _axcp_provenance_map(self) -> dict[int, dict[str, Any]]:
        return {
            int(row["id"]): self._axcp_batch_provenance(row)
            for row in self.db.selfplay_shards()
        }

    @classmethod
    def _enrich_axcp_shard(
        cls, entry: dict[str, Any], provenance: dict[int, dict[str, Any]]
    ) -> dict[str, Any]:
        batch_id = cls._axcp_shard_batch_id(entry)
        if batch_id is None or batch_id not in provenance:
            return dict(entry)
        enriched = dict(entry)
        enriched.update(provenance[batch_id])
        return enriched

    def _migrate_selfplay_axcp_manifest(self) -> dict[str, Any] | None:
        axcp_root = self._selfplay_root() / "axcp"
        manifest_path = axcp_root / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(manifest, dict) or manifest.get("format") != "axcp":
            return None
        version = int(manifest.get("version") or 0)
        provenance = self._axcp_provenance_map()
        if version == 2 and isinstance(manifest.get("shard_pages"), list):
            if not provenance:
                return manifest
            schema_id = int(manifest.get("schema_id") or 0)
            pages = manifest.get("shard_pages") or []
            new_pages: list[Any] = []
            changed = False
            for descriptor in pages:
                if not isinstance(descriptor, dict):
                    new_pages.append(descriptor)
                    continue
                relative = str(descriptor.get("file") or "")
                page_path = axcp_root / relative
                if not relative or not page_path.is_file():
                    new_pages.append(descriptor)
                    continue
                try:
                    page = json.loads(page_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    new_pages.append(descriptor)
                    continue
                raw_shards = page.get("shards") if isinstance(page, dict) else None
                if not isinstance(raw_shards, list):
                    new_pages.append(descriptor)
                    continue
                enriched = [
                    self._enrich_axcp_shard(entry, provenance)
                    if isinstance(entry, dict) else entry
                    for entry in raw_shards
                ]
                if enriched == raw_shards:
                    new_pages.append(descriptor)
                    continue
                new_pages.append(
                    self._write_axcp_page(page_path, relative, schema_id, enriched)
                )
                changed = True
            if not changed:
                return manifest
            updated = dict(manifest)
            updated["shard_pages"] = new_pages
            self._write_json_atomic(manifest_path, updated)
            return updated
        if version != 1 or not isinstance(manifest.get("shards"), list):
            return None
        shards = [
            self._enrich_axcp_shard(entry, provenance)
            for entry in manifest["shards"]
            if isinstance(entry, dict)
        ]
        schema_id = int(manifest.get("schema_id") or 0)
        migrated = {
            "format": "axcp",
            "version": 2,
            "schema_id": schema_id,
            "models": list(manifest.get("models") or []),
            "shard_pages": self._write_axcp_shard_pages(shards, schema_id),
            "positions": sum(int(entry.get("positions") or 0) for entry in shards),
            "shard_bytes": sum(int(entry.get("bytes") or 0) for entry in shards),
        }
        self._write_json_atomic(manifest_path, migrated)
        return migrated

    def _write_selfplay_axcp_batch(
        self,
        batch_id: int,
        lines: list[str],
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        binary = self._selfplay_axcp_binary()
        if binary is None or not lines:
            return None
        root = self._selfplay_root()
        axcp_root = root / "axcp"
        temporary = root / f".axcp-batch-{batch_id}.tmp.{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        try:
            payload = ("\n".join(lines) + "\n").encode("utf-8")
            command = [str(binary), "pack", "--input", "-", "--dataset", str(temporary)]
            existing_manifest = self._selfplay_axcp_manifest()
            if existing_manifest is not None:
                models = existing_manifest.get("models")
                if isinstance(models, list):
                    for entry in models:
                        if not isinstance(entry, dict):
                            continue
                        relative = str(entry.get("file") or "")
                        if (
                            not relative
                            or relative.startswith("/")
                            or ".." in Path(relative).parts
                        ):
                            continue
                        model_path = axcp_root / relative
                        if model_path.is_file():
                            command.extend(["--model", str(model_path)])
                            break
            result = subprocess.run(
                command,
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=300,
                check=False,
            )
            if result.returncode != 0:
                detail = result.stderr.decode("utf-8", "replace").strip()
                raise OSError(f"axcp pack failed: {detail}")
            temporary_manifest = json.loads(
                (temporary / "manifest.json").read_text(encoding="utf-8")
            )
            if temporary_manifest.get("format") != "axcp":
                raise OSError("axcp pack produced an unexpected manifest")
            schema_id = int(temporary_manifest.get("schema_id") or 0)
            axcp_root.mkdir(parents=True, exist_ok=True)
            (axcp_root / "models").mkdir(parents=True, exist_ok=True)
            (axcp_root / "shards").mkdir(parents=True, exist_ok=True)
            manifest = self._migrate_selfplay_axcp_manifest()
            if manifest is None:
                manifest = {
                    "format": "axcp",
                    "version": 2,
                    "schema_id": schema_id,
                    "models": [],
                    "shard_pages": [],
                    "positions": 0,
                    "shard_bytes": 0,
                }
            elif int(manifest.get("schema_id") or 0) != schema_id:
                raise OSError(
                    f"AXCP dataset schema {manifest.get('schema_id')} does not match {schema_id}"
                )
            models = manifest.get("models")
            if not isinstance(models, list):
                models = []
                manifest["models"] = models
            known_models = {
                str(entry.get("sha256") or ""): entry
                for entry in models if isinstance(entry, dict)
            }
            for entry in temporary_manifest.get("models", []):
                if not isinstance(entry, dict):
                    continue
                relative = str(entry.get("file") or "")
                if not relative or relative.startswith("/") or ".." in Path(relative).parts:
                    raise OSError(f"invalid AXCP model path {relative!r}")
                source = temporary / relative
                destination = axcp_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = str(entry.get("sha256") or "")
                if digest not in known_models:
                    if not destination.is_file() or sha256_file(destination) != digest:
                        if destination.exists():
                            destination.unlink()
                        shutil.copy2(source, destination)
                    models.append(dict(entry))
                    known_models[digest] = entry
            new_shards = [
                entry for entry in temporary_manifest.get("shards", [])
                if isinstance(entry, dict)
            ]
            appended: list[dict[str, Any]] = []
            for index, entry in enumerate(new_shards):
                suffix = "" if len(new_shards) == 1 else f"-{index}"
                relative = f"shards/shard-{batch_id:06d}{suffix}.axcp"
                source_relative = str(entry.get("file") or "")
                source = temporary / source_relative
                if not source.is_file():
                    raise OSError(f"missing AXCP shard {source_relative!r}")
                destination = axcp_root / relative
                os.replace(source, destination)
                shard_entry = dict(entry)
                shard_entry["file"] = relative
                if provenance:
                    shard_entry.update(provenance)
                else:
                    row = self.db.selfplay_batch_by_id(batch_id)
                    if row is not None:
                        shard_entry.update(self._axcp_batch_provenance(row))
                appended.append(shard_entry)
            pages = manifest.get("shard_pages")
            if not isinstance(pages, list):
                pages = []
                manifest["shard_pages"] = pages
            for shard_entry in appended:
                last_page: list[dict[str, Any]] = []
                if pages:
                    last_descriptor = pages[-1]
                    last_path = axcp_root / str(last_descriptor.get("file") or "")
                    if last_path.is_file():
                        last_page = list(
                            json.loads(last_path.read_text(encoding="utf-8")).get("shards", [])
                        )
                replaced: dict[str, Any] | None = None
                for existing in last_page:
                    if existing.get("file") == shard_entry.get("file"):
                        replaced = existing
                        last_page[last_page.index(existing)] = shard_entry
                        break
                if pages and len(last_page) < SELFPLAY_INDEX_PAGE_SIZE:
                    if replaced is None:
                        last_page.append(shard_entry)
                    pages[-1] = self._write_axcp_page(
                        last_path,
                        str(last_descriptor.get("file") or ""),
                        schema_id,
                        last_page,
                    )
                elif replaced is not None:
                    pages[-1] = self._write_axcp_page(
                        last_path,
                        str(last_descriptor.get("file") or ""),
                        schema_id,
                        last_page,
                    )
                else:
                    page_index = len(pages) + 1
                    name = f"shard-page-{page_index:06d}.json"
                    pages.append(
                        self._write_axcp_page(
                            axcp_root / "index" / name,
                            f"index/{name}",
                            schema_id,
                            [shard_entry],
                        )
                    )
                if replaced is not None:
                    manifest["shard_bytes"] = int(manifest.get("shard_bytes") or 0) - int(
                        replaced.get("bytes") or 0
                    )
                manifest["shard_bytes"] = int(manifest.get("shard_bytes") or 0) + int(
                    shard_entry.get("bytes") or 0
                )
            manifest["positions"] = sum(
                int(descriptor.get("positions") or 0) for descriptor in pages
                if isinstance(descriptor, dict)
            )
            self._write_json_atomic(axcp_root / "manifest.json", manifest)
            if not appended:
                return None
            first = appended[0]
            return {
                "file": str(first.get("file") or ""),
                "sha256": str(first.get("sha256") or ""),
                "bytes": sum(int(entry.get("bytes") or 0) for entry in appended),
                "positions": sum(int(entry.get("positions") or 0) for entry in appended),
                "shards": len(appended),
            }
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _selfplay_axcp_shard_map(
        self, manifest: dict[str, Any] | None
    ) -> dict[str, dict[str, Any]]:
        if not manifest:
            return {}
        axcp_root = self._selfplay_root() / "axcp"
        items: list[dict[str, Any]] = []
        if int(manifest.get("version") or 0) == 1:
            items = [
                entry for entry in manifest.get("shards", []) if isinstance(entry, dict)
            ]
        else:
            for descriptor in manifest.get("shard_pages", []):
                if not isinstance(descriptor, dict):
                    continue
                page_path = axcp_root / str(descriptor.get("file") or "")
                if not page_path.is_file():
                    continue
                try:
                    page = json.loads(page_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                raw_shards = page.get("shards") if isinstance(page, dict) else None
                if isinstance(raw_shards, list):
                    items.extend(entry for entry in raw_shards if isinstance(entry, dict))
        return {
            str(entry.get("file") or ""): entry
            for entry in items
            if entry.get("file")
        }

    def _backfill_selfplay_axcp(self) -> None:
        if self._selfplay_axcp_binary() is None:
            return
        root = self._selfplay_root()
        state = self.db.get_selfplay_state()
        manifest = self._migrate_selfplay_axcp_manifest()
        if (
            manifest is not None
            and int(manifest.get("positions") or 0) == int(state.get("positions") or 0)
        ):
            return
        existing_batches: set[int] = set()
        for relative in self._selfplay_axcp_shard_map(manifest):
            name = Path(relative).name
            if not name.startswith("shard-") or not name.endswith(".axcp"):
                continue
            stem = name[len("shard-") : -len(".axcp")]
            batch_text, _, suffix = stem.partition("-")
            if (
                len(batch_text) != 6
                or not batch_text.isdigit()
                or (suffix and not suffix.isdigit())
            ):
                continue
            existing_batches.add(int(batch_text))
        for row in self.db.selfplay_shards():
            batch_id = int(row["id"])
            if batch_id in existing_batches:
                continue
            legacy_relative = str(row.get("shard_path") or "")
            if not legacy_relative.endswith(".txt.gz"):
                continue
            shard_path = root / legacy_relative
            if not legacy_relative or not shard_path.is_file() or shard_path.stat().st_size <= 0:
                continue
            try:
                with gzip.open(shard_path, "rt", encoding="utf-8") as archive:
                    lines = [
                        line for line in archive.read().splitlines() if line.strip()
                    ]
                if lines:
                    self._write_selfplay_axcp_batch(batch_id, lines)
            except Exception as error:  # noqa: BLE001
                self.note(
                    f"selfplay AXCP backfill skipped for shard {batch_id}: {error}"
                )

    def _migrate_selfplay_to_axcp_only(self) -> None:
        root = self._selfplay_root()
        legacy_shards = root / "shards"
        has_legacy = (
            (legacy_shards.is_dir() and any(legacy_shards.glob("shard-*.txt.gz")))
            or (legacy_shards.is_dir() and any(legacy_shards.glob("shard-*.data.gz")))
            or (root / "index" / "legacy").is_dir()
            or (root / "arsenic-selfplay.txt.gz").is_file()
            or (root / "arsenic-selfplay.data.gz").is_file()
        )
        rows = self.db.selfplay_shards()
        needs_db_update = any(
            int(row.get("positions") or 0) > 0
            and not str(row.get("shard_path") or "").startswith("axcp/")
            for row in rows
        )
        if not has_legacy and not needs_db_update:
            return
        manifest = self._migrate_selfplay_axcp_manifest()
        if manifest is None:
            return
        axcp_by_batch: dict[int, list[tuple[str, dict[str, Any]]]] = {}
        for relative, entry in self._selfplay_axcp_shard_map(manifest).items():
            name = Path(relative).name
            if not name.startswith("shard-") or not name.endswith(".axcp"):
                continue
            stem = name[len("shard-") : -len(".axcp")]
            batch_text, _, suffix = stem.partition("-")
            if (
                len(batch_text) != 6
                or not batch_text.isdigit()
                or (suffix and not suffix.isdigit())
            ):
                continue
            axcp_by_batch.setdefault(int(batch_text), []).append((relative, entry))
        pending: list[int] = []
        unrecoverable: list[int] = []
        for row in rows:
            batch_id = int(row["id"])
            if int(row.get("positions") or 0) <= 0 or batch_id in axcp_by_batch:
                continue
            relative = str(row.get("shard_path") or "")
            legacy_path = root / relative
            if (
                relative.endswith(".txt.gz")
                and legacy_path.is_file()
                and legacy_path.stat().st_size > 0
            ):
                pending.append(batch_id)
            else:
                unrecoverable.append(batch_id)
        if pending:
            self.note(
                "selfplay AXCP migration kept legacy files: missing AXCP shards for "
                f"batches {pending[:5]}"
            )
            return
        for batch_id in unrecoverable:
            self.db.update_selfplay_batch_shard(batch_id, "", "")
        if unrecoverable:
            self.note(
                "selfplay AXCP migration cleared accepted batches with missing legacy "
                f"shards: {unrecoverable[:5]}"
            )
        for row in rows:
            batch_id = int(row["id"])
            if int(row.get("positions") or 0) <= 0:
                continue
            entries = axcp_by_batch.get(batch_id)
            if not entries:
                continue
            relative, entry = entries[0]
            db_path = f"axcp/{relative}"
            if (
                str(row.get("shard_path") or "") != db_path
                or row.get("binary_path")
                or row.get("binary_sha256")
                or int(row.get("binary_bytes") or 0)
            ):
                self.db.update_selfplay_batch_shard(
                    batch_id, db_path, str(entry.get("sha256") or "")
                )
        if has_legacy:
            if legacy_shards.is_dir():
                for pattern in ("shard-*.txt.gz", "shard-*.data.gz"):
                    for path in legacy_shards.glob(pattern):
                        path.unlink(missing_ok=True)
                try:
                    legacy_shards.rmdir()
                except OSError:
                    pass
            legacy_index = root / "index" / "legacy"
            if legacy_index.is_dir():
                shutil.rmtree(legacy_index, ignore_errors=True)
            index_root = root / "index"
            if index_root.is_dir():
                try:
                    index_root.rmdir()
                except OSError:
                    pass
            for name in ("arsenic-selfplay.txt.gz", "arsenic-selfplay.data.gz"):
                path = root / name
                if path.is_file():
                    path.unlink(missing_ok=True)

    def _write_contributors_file(self, entries: list[dict[str, Any]]) -> str:
        root = self.config.selfplay_publish_dir
        root.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "ars-selfplay-contributors",
            "version": 1,
            "contributors": entries,
        }
        text = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
        path = root / "contributors.json"
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
        return f"{self.config.public_url.rstrip('/')}/selfplay/contributors.json"

    def _manifest_from_snapshot(
        self, snapshot: dict[str, Any]
    ) -> dict[str, Any]:
        state = snapshot["state"]
        contributors = snapshot["contributors"]
        public_url = self.config.public_url.rstrip("/")
        publish_url = self.config.selfplay_public_url.rstrip("/")
        contributor_entries = [
            {
                "username": row["username"],
                "batches": int(row["batches"]),
                "games": int(row["games"]),
                "positions": int(row["positions"]),
                "added": int(row["added"]),
                "duplicates": int(row["duplicates"]),
                "last_at": row["last_at"],
            }
            for row in contributors
        ]
        contributors_url = self._write_contributors_file(contributor_entries)
        axcp_manifest = self._selfplay_axcp_manifest() or {}
        axcp_models: list[dict[str, Any]] = []
        raw_axcp_models = axcp_manifest.get("models")
        if isinstance(raw_axcp_models, list):
            axcp_models = [
                entry for entry in raw_axcp_models if isinstance(entry, dict)
            ]
        axcp_shards: list[dict[str, Any]] = []
        raw_axcp_shards = axcp_manifest.get("shards")
        if isinstance(raw_axcp_shards, list):
            axcp_shards = [
                entry for entry in raw_axcp_shards if isinstance(entry, dict)
            ]
        axcp_pages = axcp_manifest.get("shard_pages")
        if isinstance(axcp_pages, list):
            axcp_page_entries = [
                entry for entry in axcp_pages if isinstance(entry, dict)
            ]
            axcp_positions = int(axcp_manifest.get("positions") or 0)
            axcp_bytes = int(axcp_manifest.get("shard_bytes") or 0)
            axcp_shards_count = sum(
                int(entry.get("shards") or 0) for entry in axcp_page_entries
            )
        else:
            axcp_positions = sum(
                int(entry.get("positions") or 0) for entry in axcp_shards
            )
            axcp_bytes = sum(int(entry.get("bytes") or 0) for entry in axcp_shards)
            axcp_shards_count = len(axcp_shards)
        axcp_manifest_path = self._selfplay_root() / "axcp" / "manifest.json"
        dataset_sha256 = (
            sha256_file(axcp_manifest_path) if axcp_manifest_path.is_file() else ""
        )
        return {
            "format": "ARSELFPLAY",
            "format_version": 3,
            "version": int(state["version"]),
            "positions": axcp_positions if axcp_manifest else int(state["positions"]),
            "bytes": axcp_bytes if axcp_manifest else int(state["bytes"]),
            "shards_count": axcp_shards_count if axcp_manifest else int(state["shards"]),
            "batches": int(state["batches"]),
            "games": int(state["games"]),
            "duplicates": int(state["duplicates"]),
            "created_at": state["created_at"],
            "updated_at": state["updated_at"],
            "axcp_format": "axcp",
            "axcp_format_version": int(axcp_manifest.get("version") or 1) if axcp_manifest else 1,
            "axcp_schema_id": int(axcp_manifest.get("schema_id") or 0) if axcp_manifest else 0,
            "axcp_positions": axcp_positions,
            "axcp_bytes": axcp_bytes,
            "axcp_shards_count": axcp_shards_count,
            "axcp_manifest_url": f"{publish_url}/axcp/manifest.json",
            "axcp_models": [
                {
                    "file": str(entry.get("file") or ""),
                    "sha256": str(entry.get("sha256") or ""),
                    "bytes": int(entry.get("bytes") or 0),
                    "url": f"{publish_url}/axcp/{str(entry.get('file') or '').lstrip('/')}",
                }
                for entry in axcp_models if isinstance(entry, dict)
            ],
            "manifest_url": f"{publish_url}/manifest.json",
            "worker_script_url": self.config.raw_github_url(
                "ttest/selfplay_worker.py"
            ),
            "openings_url": f"{public_url}/worker/openings_random.txt",
            "dataset_sha256": dataset_sha256,
            "quality": compact_quality_summary(
                parse_quality_json(state.get("quality_json") or "")
            ),
            "quality_url": f"{public_url}/api/selfplay/quality",
            "recipe": self.selfplay_recipe(),
            "contributors_total": int(snapshot.get("contributor_count") or 0),
            "contributors": contributor_entries[:20],
            "contributors_url": contributors_url,
        }

    @staticmethod
    def attach_selfplay_quality(batch: dict[str, Any]) -> dict[str, Any]:
        decorated = dict(batch)
        decorated["quality"] = parse_quality_json(
            str(batch.get("quality_json") or "")
        )
        return decorated

    def selfplay_state_view(self) -> dict[str, Any]:
        snapshot = self.db.selfplay_snapshot(contributor_limit=20)
        state = snapshot["state"]
        return {
            "state": state,
            "manifest": self.selfplay_manifest(),
            "quality": parse_quality_json(str(state.get("quality_json") or "")),
            "batches": [
                self.attach_selfplay_quality(row)
                for row in self.db.list_selfplay_batches(
                    limit=100, status="accepted"
                )
            ],
            "contributors": snapshot["contributors"],
            "worker_available": self.config.selfplay_worker_script.is_file(),
            "openings_available": self.config.selfplay_openings_path.is_file(),
            "recipe": self.selfplay_recipe(),
            "batch_games": int(self.config.selfplay_batch_games),
            "max_batch_games": int(self.config.selfplay_max_batch_games),
            "upload_limit": int(self.config.selfplay_upload_limit),
            "dataset_dir": str(self._selfplay_root()),
            "publish_url": self.config.selfplay_public_url.rstrip("/"),
        }

    def claim_selfplay_batch(
        self, payload: dict[str, Any], owner: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        raw_games = payload.get("games", self.config.selfplay_batch_games)
        if isinstance(raw_games, bool):
            raise ValidationError("games must be a positive integer")
        try:
            games = int(raw_games)
        except (TypeError, ValueError) as error:
            raise ValidationError("games must be a positive integer") from error
        if games < 1:
            raise ValidationError("games must be a positive integer")
        max_games = max(1, int(self.config.selfplay_max_batch_games))
        requested_games = games
        games = min(games, max_games)
        worker_name = " ".join(str(payload.get("worker_name") or "").split())[:64]
        cpu_model = " ".join(str(payload.get("cpu_model") or "").split())[:128]
        raw_threads = payload.get("worker_threads", payload.get("threads", 0))
        try:
            worker_threads = max(0, int(raw_threads or 0))
        except (TypeError, ValueError):
            worker_threads = 0
        now = now_ts()
        with self._selfplay_lock:
            self.db.expire_selfplay_claims(
                now - max(60, int(self.config.selfplay_claim_ttl)), now
            )
            active_claims = self.db.active_selfplay_claims(int(owner["id"]))
            if active_claims >= max(1, int(self.config.selfplay_max_active_claims)):
                raise ServiceError(
                    429,
                    "too many active self-play claims; submit unfinished batches "
                    "or wait for them to expire",
                )
            batch = self.db.claim_selfplay_batch(
                int(owner["id"]), str(owner["username"]), games, now,
                worker_name=worker_name, worker_threads=worker_threads,
                cpu_model=cpu_model,
            )
            state = self.db.get_selfplay_state()
        public_url = self.config.public_url.rstrip("/")
        self.audit(
            str(owner["username"]), "selfplay.claim",
            f"batch #{int(batch['id'])} seed {int(batch['seed'])} games={games}",
            ip, int(owner["id"]), now,
        )
        return {
            "batch_id": int(batch["id"]),
            "seed": int(batch["seed"]),
            "games": int(batch["games"]),
            "requested_games": requested_games,
            "games_clamped": int(batch["games"]) < requested_games,
            "recipe": self.selfplay_recipe(),
            "openings_sha256": (
                sha256_file(self.config.selfplay_openings_path)
                if self.config.selfplay_openings_path.is_file() else ""
            ),
            "submit_url": f"{public_url}/api/selfplay/submit",
            "manifest_url": f"{public_url}/selfplay/manifest.json",
            "axcp_manifest_url": f"{public_url}/selfplay/axcp/manifest.json",
            "openings_url": f"{public_url}/worker/openings_random.txt",
            "dataset": {
                "version": int(state["version"]),
                "positions": int(state["positions"]),
                "shards": int(state["shards"]),
            },
            "server_time": now,
        }

    def requeue_selfplay_batch(self, batch_id: int, actor: str, ip: str = "") -> None:
        batch = self.db.selfplay_batch_by_id(batch_id)
        if batch is None:
            raise ServiceError(404, "self-play batch not found")
        with self._selfplay_lock:
            if not self.db.requeue_selfplay_batch(batch_id):
                raise ServiceError(409, "only failed or expired batches can be requeued")
        self.audit(actor, "selfplay.requeue", f"batch #{batch_id}", ip)
        return None

    def submit_selfplay_batch(
        self, payload: dict[str, Any], owner: dict[str, Any], ip: str = ""
    ) -> dict[str, Any]:
        raw_batch = payload.get("batch_id")
        if isinstance(raw_batch, bool):
            raise ValidationError("batch_id must be a positive integer")
        try:
            batch_id = int(raw_batch)
        except (TypeError, ValueError) as error:
            raise ValidationError("batch_id must be a positive integer") from error
        if batch_id < 1:
            raise ValidationError("batch_id must be a positive integer")
        encoded = payload.get("data_gzip_b64")
        if not isinstance(encoded, str) or not encoded:
            raise ValidationError("data_gzip_b64 is required")
        try:
            blob = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValidationError("data_gzip_b64 is not valid base64") from error
        if len(blob) > int(self.config.selfplay_upload_limit):
            raise ServiceError(413, "self-play submission exceeds the upload limit")
        raw_duration = payload.get("duration_ms", 0)
        try:
            duration_ms = max(0, int(raw_duration or 0))
        except (TypeError, ValueError):
            duration_ms = 0
        worker_name = " ".join(str(payload.get("worker_name") or "").split())[:64]
        cpu_model = " ".join(str(payload.get("cpu_model") or "").split())[:128]
        worker_version = " ".join(str(payload.get("worker_version") or "").split())[:64]
        try:
            worker_threads = max(0, int(payload.get("worker_threads", payload.get("threads", 0)) or 0))
        except (TypeError, ValueError):
            worker_threads = 0

        with self._selfplay_lock:
            batch = self.db.selfplay_batch_by_id(batch_id)
            if batch is None:
                raise ServiceError(404, "self-play batch not found")
            if int(batch["user_id"]) != int(owner["id"]):
                raise ServiceError(403, "batch belongs to another account")
            if batch["status"] == "accepted":
                state = self.db.get_selfplay_state()
                return {
                    "status": "accepted",
                    "replayed": True,
                    "batch": self._selfplay_batch_summary(batch),
                    "dataset": self._selfplay_dataset_summary(state),
                }
            if batch["status"] != "claimed":
                raise ServiceError(409, f"self-play batch is {batch['status']}")
            now = now_ts()
            try:
                raw_seed = payload.get("seed")
                if raw_seed is not None:
                    if isinstance(raw_seed, bool):
                        raise ValidationError("seed does not match the claimed batch")
                    try:
                        seed = int(raw_seed)
                    except (TypeError, ValueError) as error:
                        raise ValidationError("seed does not match the claimed batch") from error
                    if seed != int(batch["seed"]):
                        raise ValidationError("seed does not match the claimed batch")
                raw_games = payload.get("games", batch["games"])
                if isinstance(raw_games, bool):
                    raise ValidationError("games must be a non-negative integer")
                try:
                    games = int(raw_games)
                except (TypeError, ValueError) as error:
                    raise ValidationError("games must be a non-negative integer") from error
                if games < 0 or games > int(batch["games"]):
                    raise ValidationError("games exceeds the claimed batch size")
                recipe = self.selfplay_recipe()
                text = selfplay.read_gzip_text(blob, int(self.config.selfplay_text_limit))
                max_positions = max(
                    1024, int(batch["games"]) * max(1, int(self.config.selfplay_max_positions_per_game))
                )
                global_cap = int(self.config.selfplay_max_positions)
                if global_cap > 0:
                    max_positions = min(global_cap, max_positions)
                quality_accumulator = QualityAccumulator()
                parsed, board_stats = selfplay.parse_submission_text_with_stats(
                    text,
                    max_positions=max_positions,
                    quality=quality_accumulator,
                )
                if not parsed:
                    raise ValidationError("submission contains no positions")
                keys = [item[0] for item in parsed]
                existing = self.db.selfplay_existing_keys(keys)
                new_items = [item for item in parsed if item[0] not in existing]
                positions = len(parsed)
                added = len(new_items)
                duplicates = positions - added
                shard_relative = ""
                raw_bytes = 0
                shard_sha = ""
                normalized_lines: list[str] = []
                recipe_json = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
                openings_path = self.config.selfplay_openings_path
                openings_sha = sha256_file(openings_path) if openings_path.is_file() else ""
                resolved_worker_name = worker_name or str(batch.get("worker_name") or "")
                resolved_worker_threads = worker_threads or int(batch.get("worker_threads") or 0)
                resolved_cpu_model = cpu_model or str(batch.get("cpu_model") or "")
                resolved_worker_version = worker_version or str(batch.get("worker_version") or "")
                quality = quality_accumulator.summary(provenance={
                    "recipe": recipe,
                    "openings_sha256": openings_sha,
                    "worker": {
                        "name": resolved_worker_name,
                        "version": resolved_worker_version,
                        "threads": resolved_worker_threads,
                        "cpu_model": resolved_cpu_model,
                    },
                })
                batch_quality_json = json.dumps(
                    quality, sort_keys=True, separators=(",", ":")
                )
                if new_items:
                    normalized_lines = [item[1] for item in new_items]
                    raw_bytes = sum(
                        len(line.encode("utf-8")) + 1 for line in normalized_lines
                    )
                    estimated_bytes = raw_bytes + len(normalized_lines) * 32
                    self._ensure_selfplay_publish_space(estimated_bytes)
                    batch_provenance = {
                        "recipe_sha256": hashlib.sha256(
                            recipe_json.encode("utf-8")
                        ).hexdigest(),
                        "openings_sha256": openings_sha,
                        "worker_version": (
                            worker_version or str(batch.get("worker_version") or "")
                        ),
                        "contributor": str(owner["username"]),
                        "created_at": float(now),
                    }
                    published = self._write_selfplay_axcp_batch(
                        batch_id, normalized_lines, provenance=batch_provenance
                    )
                    if published is None:
                        raise OSError("AXCP self-play publisher is unavailable")
                    shard_relative = f"axcp/{published['file']}"
                    shard_sha = str(published["sha256"])
                try:
                    state = self.db.accept_selfplay_batch(
                        batch_id=batch_id,
                        keys=[item[0] for item in new_items],
                        positions=positions,
                        added=added,
                        duplicates=duplicates,
                        raw_bytes=raw_bytes,
                        shard_path=shard_relative,
                        shard_sha256=shard_sha,
                        recipe_json=recipe_json,
                        openings_sha256=openings_sha,
                        worker_version=resolved_worker_version,
                        board_duplicate_groups=board_stats["board_duplicate_groups"],
                        board_duplicate_lines=board_stats["board_duplicate_lines"],
                        board_conflict_groups=board_stats["board_conflict_groups"],
                        games=games,
                        duration_ms=duration_ms,
                        worker_name=resolved_worker_name,
                        worker_threads=resolved_worker_threads,
                        cpu_model=resolved_cpu_model,
                        quality_json=batch_quality_json,
                        now=now,
                    )
                except Exception:
                    raise
                try:
                    self._write_selfplay_publish()
                except Exception as error:  # noqa: BLE001
                    self.note(f"selfplay publish warning: {error}")
            except (ValidationError, selfplay.PositionFormatError) as error:
                self.db.fail_selfplay_batch(batch_id, str(error), now)
                raise ValidationError(str(error)) from error
            except Exception:
                raise
        self.audit(
            str(owner["username"]), "selfplay.submit",
            f"batch #{batch_id} seed {int(batch['seed'] or 0)} positions={positions} "
            f"added={added} duplicates={duplicates} "
            f"board_duplicates={board_stats['board_duplicate_lines']}",
            ip, int(owner["id"]), now,
        )
        updated = self.db.selfplay_batch_by_id(batch_id) or batch
        return {
            "status": "accepted",
            "replayed": False,
            "batch": self._selfplay_batch_summary(updated),
            "dataset": self._selfplay_dataset_summary(state),
        }

    @staticmethod
    def _selfplay_dataset_summary(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "version": int(state["version"]),
            "positions": int(state["positions"]),
            "bytes": int(state["bytes"]),
            "shards": int(state["shards"]),
            "batches": int(state["batches"]),
            "games": int(state["games"]),
            "duplicates": int(state["duplicates"]),
            "updated_at": state["updated_at"],
        }

    @staticmethod
    def _selfplay_batch_summary(batch: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": int(batch["id"]),
            "seed": int(batch["seed"]),
            "games": int(batch["games"]),
            "positions": int(batch["positions"]),
            "added": int(batch["added"]),
            "duplicates": int(batch["duplicates"]),
            "board_duplicate_groups": int(batch.get("board_duplicate_groups") or 0),
            "board_duplicate_lines": int(batch.get("board_duplicate_lines") or 0),
            "board_conflict_groups": int(batch.get("board_conflict_groups") or 0),
            "bytes": int(batch["bytes"]),
            "shard_sha256": batch["shard_sha256"],
            "duration_ms": int(batch["duration_ms"]),
            "quality": parse_quality_json(str(batch.get("quality_json") or "")),
        }

    def _write_selfplay_publish(self) -> None:
        root = self.config.selfplay_publish_dir
        root.mkdir(parents=True, exist_ok=True)
        snapshot = self.db.selfplay_snapshot()
        manifest = self._manifest_from_snapshot(snapshot)
        manifest_tmp = root / f"manifest.json.tmp.{os.getpid()}"
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(manifest_tmp, root / "manifest.json")

    def selfplay_axcp_path(self, relative: str) -> Path | None:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            return None
        path = self.config.selfplay_publish_dir / "axcp" / relative_path
        return path if path.is_file() else None

    def selfplay_contributors_path(self) -> Path | None:
        path = self.config.selfplay_publish_dir / "contributors.json"
        return path if path.is_file() else None