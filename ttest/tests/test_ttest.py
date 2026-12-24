"""Tests for the Trioxide Test web application."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import re
import struct
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttest import nnue  # noqa: E402
from ttest.app import create_app  # noqa: E402
from ttest.builds import BuildManager  # noqa: E402
from ttest.config import Config, host_target  # noqa: E402
from ttest.repo import GitError  # noqa: E402
from ttest.service import TTestService  # noqa: E402
from ttest.stats import (  # noqa: E402
    elo_chart, elo_progression, normalize_pair_counts, pentanomial_state,
    sprt_state,
)
from ttest.validation import (  # noqa: E402
    ValidationError, normalize_control, parse_option_lines, validate_target,
)

BASE_SHA = "1" * 40
CANDIDATE_SHA = "2" * 40
BASE2_SHA = "3" * 40
CANDIDATE2_SHA = "4" * 40


class FakeRepo:
    def __init__(self) -> None:
        self.linear: list[str] = []
        self.refs = {
            "main": BASE_SHA,
            BASE_SHA: BASE_SHA,
            "candidate": CANDIDATE_SHA,
            CANDIDATE_SHA: CANDIDATE_SHA,
            "next": CANDIDATE2_SHA,
            "pull/1/head": CANDIDATE_SHA,
            "pull/2/head": CANDIDATE2_SHA,
            "pull/5/head": CANDIDATE_SHA,
            "pull/6/head": CANDIDATE_SHA,
            "pull/7/head": CANDIDATE_SHA,
            "pull/8/head": CANDIDATE_SHA,
            "other": BASE2_SHA,
        }

    def resolve_ref(self, ref: str) -> str:
        if ref in self.refs:
            return self.refs[ref]
        if ref in self.linear:
            return ref
        raise GitError(f"ref {ref} was not found")

    def parent_of(self, sha: str) -> str:
        if sha in self.linear:
            index = self.linear.index(sha)
            if index > 0:
                return self.linear[index - 1]
        raise GitError(f"commit {sha[:12]} has no parent")

    def commits_between(self, good: str, bad: str) -> list[str]:
        if good in self.linear and bad in self.linear:
            start = self.linear.index(good)
            end = self.linear.index(bad)
            if end > start:
                return self.linear[start + 1:end + 1]
        raise GitError("no commits found between the good and bad revisions")

    def worktree_add(self, directory: Path, sha: str) -> None:
        raise AssertionError("build thread is disabled in tests")

    def worktree_remove(self, directory: Path) -> None:
        return None


class FakeGitHub:
    def __init__(self) -> None:
        self.enabled = True
        self.statuses: list[dict[str, Any]] = []
        self.comments: list[tuple[int, str]] = []
        self.merges: list[tuple[int, str]] = []
        self.fail_merge = False

    def update_status(self, sha: str, state: str, description: str, target_url: str, context: str = "ttest") -> None:
        self.statuses.append(
            {"sha": sha, "state": state, "description": description, "url": target_url}
        )

    def comment(self, number: int, body: str) -> None:
        self.comments.append((number, body))

    def merge(self, number: int, method: str = "merge") -> None:
        if self.fail_merge:
            from ttest.github import GitHubError

            raise GitHubError("merge blocked")
        self.merges.append((number, method))


class TTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.config = Config(
            host="127.0.0.1",
            port=8180,
            threads=2,
            data_dir=self.data_dir,
            repo=self.data_dir / "repo",
            public_url="http://testserver",
            secret_key="test-secret-key",
            admin_token="admin-token",
            github_secret="webhook-secret",
            github_token="fake",
            auto_promote=True,
            secure_cookies=False,
            start_background=False,
            lease_seconds=600,
            heartbeat_seconds=30,
            request_body_limit=1_000_000,
            result_body_limit=6_000_000,
            build_upload_limit=1024 * 1024,
            nnue_upload_limit=1024 * 1024,
            nnue_publish_dir=self.data_dir / "published-nnue",
            nnue_public_url="https://files.example/arsenic-nnue",
            selfplay_publish_dir=self.data_dir / "published-selfplay",
            selfplay_public_url="https://files.example/arsenic-dataset",
        )
        self.repo = FakeRepo()
        self.github = FakeGitHub()
        from ttest.db import Database

        self.db = Database(self.data_dir / "ttest.sqlite3")
        builds = BuildManager(self.config, self.db, self.repo)
        self.service = TTestService(
            self.config, db=self.db, repo=self.repo, github=self.github, builds=builds
        )
        self.app = create_app(self.config, self.service)
        self.app.testing = True
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.service.close()
        self.tmp.cleanup()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def csrf(self, client: Any | None = None) -> str:
        client = client or self.client
        with client.session_transaction() as session:
            token = session.get("csrf_token")
        if not token:
            client.get("/login")
            with client.session_transaction() as session:
                token = session.get("csrf_token")
        assert token
        return str(token)

    def post_form(self, client: Any, path: str, data: dict[str, Any], **kwargs: Any) -> Any:
        payload = {"csrf_token": self.csrf(client)}
        payload.update(data)
        return client.post(path, data=payload, **kwargs)

    def make_user(self, username: str, password: str = "password123", role: str = "user", status: str = "active") -> dict[str, Any]:
        return self.service.create_user(username, password, f"{username}@example.com", role, status)

    def login(self, client: Any, username: str, password: str = "password123") -> Any:
        client.get("/login")
        response = self.post_form(client, "/login", {"username": username, "password": password})
        return response

    def make_admin_client(self) -> Any:
        if self.db.user_by_username("admin") is None:
            self.make_user("admin", "adminpass123", "admin")
        client = self.app.test_client()
        response = self.login(client, "admin", "adminpass123")
        self.assertEqual(response.status_code, 302)
        return client

    def create_test_via_api(self, base: str = "main", candidate: str = "candidate", **overrides: Any) -> dict[str, Any]:
        payload = {
            "base_ref": base,
            "candidate_ref": candidate,
            "time_control": "depth:1",
            "max_games": 10,
            "chunk_games": 2,
            "elo0": 0.0,
            "elo1": 5.0,
            "alpha": 0.05,
            "beta": 0.05,
        }
        payload.update(overrides)
        response = self.client.post(
            "/api/admin/tests", json=payload, headers={"Authorization": "Bearer admin-token"}
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()["test"]

    def upload_build(self, commit: str, target: str, data: bytes = b"binary") -> dict[str, Any]:
        response = self.client.put(
            f"/api/admin/builds/{commit}/{target}",
            data=data,
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def register_worker(
        self, key: str, name: str = "test-worker", target: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "target": target or host_target(),
            "cpu_count": 4,
            "concurrency": 2,
            "version": "2.0",
            "key": key,
        }
        if extra:
            payload.update(extra)
        response = self.client.post("/api/worker/register", json=payload)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()

    def worker_headers(self, secret: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {secret}"}

    def make_worker_ready(self, username: str = "worker") -> tuple[dict[str, Any], dict[str, str], Any]:
        user = self.make_user(username)
        token = self.service.db
        from ttest.auth import token_hash

        raw_key = f"ttw_{username}_key"
        token.create_worker_token(user["id"], "test key", token_hash(raw_key), 1.0)
        worker = self.register_worker(raw_key)
        admin = self.make_admin_client()
        response = self.post_form(
            admin, f"/admin/workers/{worker['worker_id']}/approve", {}
        )
        self.assertEqual(response.status_code, 302)
        return worker, self.worker_headers(worker["secret"]), admin

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def test_registration_approval_login_and_logout(self) -> None:
        response = self.client.get("/register")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Create an account", response.data)
        response = self.post_form(
            self.client,
            "/register",
            {
                "username": "newuser",
                "email": "new@example.com",
                "password": "supersecret1",
                "password_confirm": "supersecret1",
            },
        )
        self.assertEqual(response.status_code, 302)
        user = self.db.user_by_username("newuser")
        assert user is not None
        self.assertEqual(user["status"], "pending")
        self.assertNotIn("supersecret1", user["password_hash"])

        response = self.post_form(
            self.client, "/login", {"username": "newuser", "password": "supersecret1"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"waiting for administrator approval", response.data)

        admin = self.make_admin_client()
        response = self.post_form(admin, f"/admin/users/{user['id']}/approve", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.user_by_id(user["id"])["status"], "active")

        response = self.login(self.client, "newuser", "supersecret1")
        self.assertEqual(response.status_code, 302)
        response = self.client.get("/account")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Worker keys", response.data)
        response = self.post_form(self.client, "/logout", {})
        self.assertEqual(response.status_code, 302)
        response = self.client.get("/account")
        self.assertEqual(response.status_code, 302)

    def test_registration_validation_and_csrf(self) -> None:
        self.client.get("/register")
        response = self.client.post(
            "/register",
            data={
                "username": "bad",
                "password": "short",
                "password_confirm": "short",
            },
        )
        self.assertEqual(response.status_code, 400)
        response = self.post_form(
            self.client,
            "/register",
            {
                "username": "bad",
                "password": "short",
                "password_confirm": "short",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"at least 10 characters", response.data)
        response = self.post_form(
            self.client,
            "/register",
            {
                "username": "validname",
                "password": "supersecret1",
                "password_confirm": "differentpass",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"passwords do not match", response.data)
        self.make_user("taken")
        response = self.post_form(
            self.client,
            "/register",
            {
                "username": "taken",
                "password": "supersecret1",
                "password_confirm": "supersecret1",
            },
        )
        self.assertIn(b"already registered", response.data)

    def test_admin_panel_access_and_user_management(self) -> None:
        user = self.make_user("regular")
        client = self.app.test_client()
        self.login(client, "regular")
        response = client.get("/admin")
        self.assertEqual(response.status_code, 403)
        admin = self.make_admin_client()
        for path in ("/admin", "/admin/users", "/admin/workers", "/admin/tests", "/admin/builds", "/admin/audit"):
            response = admin.get(path)
            self.assertEqual(response.status_code, 200, path)
        pending = self.make_user("pending", status="pending")
        response = self.post_form(admin, f"/admin/users/{pending['id']}/approve", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.user_by_id(pending["id"])["status"], "active")
        response = self.post_form(admin, f"/admin/users/{pending['id']}/promote", {})
        self.assertEqual(self.db.user_by_id(pending["id"])["role"], "admin")
        response = self.post_form(admin, f"/admin/users/{pending['id']}/demote", {})
        self.assertEqual(self.db.user_by_id(pending["id"])["role"], "user")
        response = self.post_form(admin, f"/admin/users/{pending['id']}/disable", {})
        self.assertEqual(self.db.user_by_id(pending["id"])["status"], "disabled")
        response = self.post_form(admin, f"/admin/users/{pending['id']}/enable", {})
        self.assertEqual(self.db.user_by_id(pending["id"])["status"], "active")
        # Admin cannot disable themselves.
        admin_user = self.db.user_by_username("admin")
        assert admin_user is not None
        response = self.post_form(admin, f"/admin/users/{admin_user['id']}/disable", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.user_by_id(admin_user["id"])["status"], "active")

    def test_worker_registration_approval_and_chunk_lifecycle(self) -> None:
        worker, headers, admin = self.make_worker_ready("alice")
        # pending workers cannot claim
        pending_user = self.make_user("bob")
        from ttest.auth import token_hash

        self.db.create_worker_token(pending_user["id"], "key", token_hash("bob-key"), 1.0)
        pending = self.register_worker("bob-key", name="pending-worker")
        self.assertEqual(pending["status"], "pending")
        response = self.client.post(
            "/api/worker/claim", headers=self.worker_headers(pending["secret"])
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.get_json().get("status"), "pending")
        response = self.client.post(
            "/api/worker/heartbeat", headers=self.worker_headers(pending["secret"])
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["worker_status"], "pending")

        test = self.create_test_via_api()
        target = host_target()
        build_candidate = self.upload_build(CANDIDATE_SHA, target, b"candidate-binary")
        build_base = self.upload_build(BASE_SHA, target, b"base-binary")

        response = self.client.post("/api/worker/claim", headers=headers)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        claim = response.get_json()
        self.assertIsNotNone(claim["chunk"])
        self.assertEqual(claim["chunk"]["games"], 2)
        chunk_id = claim["chunk"]["id"]
        self.assertEqual(claim["builds"]["candidate"]["sha256"], build_candidate["sha256"])

        response = self.client.get(
            claim["builds"]["candidate"]["download_path"], headers=headers
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b"candidate-binary")
        self.assertEqual(response.headers["X-Checksum-Sha256"], build_candidate["sha256"])

        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/heartbeat", headers=headers
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()["cancel"])

        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0, "pgn": "[Event x]\n1. e4 *\n"},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        result = response.get_json()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["test"]["games"], 2)
        self.assertEqual(result["test"]["wins"], 2)
        detail = self.client.get(f"/api/tests/{test['id']}").get_json()["test"]
        self.assertEqual(len(detail["chunks"]), 1)
        self.assertEqual(detail["chunks"][0]["status"], "done")
        self.assertTrue(detail["chunks"][0]["pgn_url"])
        pgn = self.client.get(detail["chunks"][0]["pgn_url"])
        self.assertEqual(pgn.status_code, 200)
        self.assertIn(b"1. e4", pgn.data)

        # Duplicate submission rejected.
        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0},
        )
        self.assertEqual(response.status_code, 409)

    def test_worker_result_validation_and_lease_recovery(self) -> None:
        worker, headers, admin = self.make_worker_ready("carol")
        self.create_test_via_api()
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        chunk_id = claim["chunk"]["id"]
        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={"games": 5, "wins": 1, "draws": 1, "losses": 1},
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={"games": 2, "wins": -1, "draws": 1, "losses": 2},
        )
        self.assertEqual(response.status_code, 400)
        # Fail chunk enough times to mark it failed.
        for _ in range(self.config.max_chunk_attempts):
            response = self.client.post(f"/api/worker/claim", headers=headers)
            claim = response.get_json()
            if not claim.get("chunk"):
                break
            response = self.client.post(
                f"/api/worker/chunk/{claim['chunk']['id']}/result",
                headers=headers,
                json={"error": "harness broke"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()["accepted"])
        detail = self.service.db.test_chunks(1)
        self.assertTrue(any(c["status"] == "failed" or c["attempts"] >= 1 for c in detail))

    def test_test_owner_can_cancel_and_others_cannot(self) -> None:
        owner = self.make_user("owner")
        other = self.make_user("other")
        owner_client = self.app.test_client()
        self.login(owner_client, "owner")
        owner_client.get("/tests/new")
        response = self.post_form(
            owner_client,
            "/tests/new",
            {
                "name": "Form test",
                "base_ref": "main",
                "candidate_ref": "candidate",
                "time_control": "depth:2",
                "max_games": "10",
                "chunk_games": "2",
                "elo0": "0",
                "elo1": "5",
                "alpha": "0.05",
                "beta": "0.05",
                "options_text": "Hash=32\nThreads=1",
                "a_options_text": "",
                "b_options_text": "",
            },
        )
        self.assertEqual(response.status_code, 302)
        test = self.service.db.list_tests(limit=1)[0]
        self.assertEqual(test["user_id"], owner["id"])
        self.assertEqual(json.loads(test["config_json"])["options"], {"Hash": "32", "Threads": "1"})

        other_client = self.app.test_client()
        self.login(other_client, "other")
        response = self.post_form(other_client, f"/tests/{test['id']}/cancel", {})
        self.assertEqual(response.status_code, 403)
        response = self.post_form(owner_client, f"/tests/{test['id']}/cancel", {"reason": "no longer needed"})
        self.assertEqual(response.status_code, 302)
        updated = self.service.db.get_test(test["id"])
        self.assertEqual(updated["status"], "cancelled")
        self.assertIn("no longer needed", updated["finish_reason"])

    def test_create_test_validation(self) -> None:
        headers = {"Authorization": "Bearer admin-token"}
        response = self.client.post(
            "/api/admin/tests", json={}, headers=headers
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/admin/tests",
            json={"base_ref": "main", "candidate_ref": "candidate", "time_control": "bogus"},
            headers=headers,
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/admin/tests",
            json={
                "base_ref": "main",
                "candidate_ref": "main",
                "time_control": "depth:1",
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/admin/tests",
            json={
                "base_ref": "main",
                "candidate_ref": "candidate",
                "time_control": "depth:1",
                "elo0": 5,
                "elo1": 1,
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/admin/tests",
            json={
                "base_ref": "main",
                "candidate_ref": "candidate",
                "time_control": "depth:1",
                "options": {"Bad\nName": "1"},
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 400)

    def test_admin_api_auth_and_user_creation(self) -> None:
        response = self.client.get("/api/admin/users")
        self.assertEqual(response.status_code, 401)
        response = self.client.post(
            "/api/admin/users",
            json={
                "username": "cliuser",
                "password": "longpassword1",
                "role": "admin",
                "status": "active",
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 201)
        user = self.db.user_by_username("cliuser")
        assert user is not None
        self.assertEqual(user["role"], "admin")
        self.assertEqual(user["status"], "active")
        response = self.client.post(
            "/api/admin/users",
            json={"username": "x", "password": "longpassword1"},
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        self.assertIn("counts", response.get_json())

    def webhook(self, payload: dict[str, Any], event: str = "pull_request") -> Any:
        body = json.dumps(payload).encode("utf-8")
        signature = "sha256=" + hmac.new(
            b"webhook-secret", body, hashlib.sha256
        ).hexdigest()
        return self.client.post(
            "/github/webhook",
            data=body,
            headers={
                "X-GitHub-Event": event,
                "X-Hub-Signature-256": signature,
                "Content-Type": "application/json",
            },
        )

    def pr_payload(self, action: str, number: int = 5, head_sha: str = CANDIDATE_SHA, labels: list[str] | None = None) -> dict[str, Any]:
        label_names = ["ttest"] if labels is None else labels
        return {
            "action": action,
            "number": number,
            "repository": {"full_name": "HuntedByTheIRS/arsenic"},
            "label": {"name": label_names[0] if label_names else ""},
            "pull_request": {
                "number": number,
                "draft": False,
                "title": "Faster eval",
                "html_url": f"https://github.com/HuntedByTheIRS/arsenic/pull/{number}",
                "head": {"sha": head_sha, "ref": "feature"},
                "base": {"sha": BASE_SHA, "ref": "main"},
                "labels": [{"name": name} for name in label_names],
                "user": {"login": "alice"},
            },
        }

    def test_webhook_creation_dedup_cancel_and_update(self) -> None:
        response = self.webhook(self.pr_payload("opened"))
        self.assertEqual(response.status_code, 202, response.get_data(as_text=True))
        test_id = response.get_json()["test_id"]
        test = self.service.db.get_test(test_id)
        self.assertEqual(test["pull_request"], 5)
        self.assertEqual(test["pr_author"], "alice")
        # Duplicate ignored.
        response = self.webhook(self.pr_payload("opened"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json().get("ignored"), "duplicate")
        # Missing label ignored.
        response = self.webhook(self.pr_payload("opened", number=6, head_sha=CANDIDATE_SHA, labels=[]))
        self.assertEqual(response.get_json().get("ignored"), "label missing")
        # Synchronize with new head cancels previous and creates new.
        response = self.webhook(self.pr_payload("synchronize", head_sha=CANDIDATE2_SHA))
        self.assertEqual(response.status_code, 202)
        new_id = response.get_json()["test_id"]
        self.assertNotEqual(new_id, test_id)
        self.assertEqual(self.service.db.get_test(test_id)["status"], "cancelled")
        # Closed cancels active tests.
        response = self.webhook(self.pr_payload("closed", head_sha=CANDIDATE2_SHA))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.db.get_test(new_id)["status"], "cancelled")
        # Bad signature rejected.
        response = self.client.post(
            "/github/webhook",
            data=b"{}",
            headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": "sha256=bad"},
        )
        self.assertEqual(response.status_code, 401)

    def test_passing_test_promotes_pr(self) -> None:
        response = self.webhook(self.pr_payload("opened", number=7, head_sha=CANDIDATE_SHA))
        self.assertEqual(response.status_code, 202)
        test_id = response.get_json()["test_id"]
        self.service.db.get_test(test_id)
        # Configure the test to need only a few wins to accept H1.
        self.db.conn.execute(
            "UPDATE tests SET config_json = ? WHERE id = ?",
            (
                json.dumps(
                    {
                        "control": {"depth": 1},
                        "options": {},
                        "a_options": {},
                        "b_options": {},
                        "sprt": {"elo0": 0.0, "elo1": 400.0, "alpha": 0.05, "beta": 0.05},
                        "max_games": 10,
                        "chunk_games": 6,
                    }
                ),
                test_id,
            ),
        )
        self.db.conn.commit()
        worker, headers, admin = self.make_worker_ready("dave")
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        chunk_id = claim["chunk"]["id"]
        state = sprt_state({"elo0": 0.0, "elo1": 400.0, "alpha": 0.05, "beta": 0.05}, 6, 0, 0)
        self.assertEqual(state["decision"], "accept_h1")
        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={"games": 6, "wins": 6, "draws": 0, "losses": 0},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["finished"])
        updated = self.service.db.get_test(test_id)
        self.assertEqual(updated["status"], "passed")
        self.assertTrue(updated["promoted_at"])
        self.assertIn((7, "merge"), self.github.merges)
        self.assertTrue(any("passed SPRT" in body for _, body in self.github.comments))

    def test_auto_promotion_failure_recorded(self) -> None:
        self.github.fail_merge = True
        response = self.webhook(self.pr_payload("opened", number=8, head_sha=CANDIDATE_SHA))
        test_id = response.get_json()["test_id"]
        self.db.conn.execute(
            "UPDATE tests SET config_json = ? WHERE id = ?",
            (
                json.dumps(
                    {
                        "control": {"depth": 1},
                        "options": {},
                        "a_options": {},
                        "b_options": {},
                        "sprt": {"elo0": 0.0, "elo1": 400.0, "alpha": 0.05, "beta": 0.05},
                        "max_games": 10,
                        "chunk_games": 6,
                    }
                ),
                test_id,
            ),
        )
        self.db.conn.commit()
        worker, headers, admin = self.make_worker_ready("erin")
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={"games": 6, "wins": 6, "draws": 0, "losses": 0},
        )
        self.assertEqual(response.status_code, 200)
        updated = self.service.db.get_test(test_id)
        self.assertEqual(updated["status"], "passed")
        self.assertIsNone(updated["promoted_at"])
        self.assertIn("auto-merge failed", updated["promotion_note"])

    def test_admin_builds_upload_retry_and_pages(self) -> None:
        admin = self.make_admin_client()
        response = admin.get("/admin/builds")
        self.assertEqual(response.status_code, 200)
        from io import BytesIO

        response = self.post_form(
            admin,
            "/admin/builds/upload",
            {
                "commit_sha": BASE2_SHA,
                "target": "windows-x64",
                "filename": "arsenic.exe",
                "artifact": (BytesIO(b"exe-bytes"), "arsenic.exe"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        build = self.db.ready_build(BASE2_SHA, "windows-x64")
        assert build is not None
        self.assertEqual(build["filename"], "arsenic.exe")
        self.assertEqual(build["sha256"], hashlib.sha256(b"exe-bytes").hexdigest())
        self.db.fail_build(build["id"], "bad build", 2.0)
        response = self.post_form(admin, f"/admin/builds/{build['id']}/retry", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.build_by_id(build["id"])["status"], "queued")

    def test_stats_parity_validation_and_worker_helpers(self) -> None:
        state = sprt_state(
            {"elo0": 0.0, "elo1": 5.0, "alpha": 0.05, "beta": 0.05}, 110, 200, 90
        )
        self.assertGreater(state["llr"], 0)
        self.assertIn(state["decision"], ("continue", "accept_h0", "accept_h1"))
        self.assertEqual(normalize_control("depth:5"), {"depth": 5})
        self.assertEqual(normalize_control("movetime:100"), {"movetime": 100})
        self.assertEqual(normalize_control("tc:10+0.1"), {"tc": "10+0.1"})
        with self.assertRaises(ValidationError):
            normalize_control("bogus")
        self.assertEqual(parse_option_lines("Hash=32\n# comment\nThreads=1\n", "opt"), {"Hash": "32", "Threads": "1"})
        with self.assertRaises(ValidationError):
            parse_option_lines("broken line", "opt")
        self.assertEqual(validate_target("Linux-X64"), "linux-x64")
        # Parity with the shared match harness SPRT implementation when importable.
        match_path = ROOT / "tools" / "match.py"
        if match_path.is_file():
            spec = importlib.util.spec_from_file_location("ttest_match_tools", match_path)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            reference = module.Sprt(0.0, 5.0, 0.05, 0.05)
            for _ in range(110):
                reference.add_score(1.0)
            for _ in range(200):
                reference.add_score(0.5)
            for _ in range(90):
                reference.add_score(0.0)
            self.assertAlmostEqual(state["llr"], reference.llr, places=9)
            counts = module.pair_score_counts([
                {"game": 1, "winner": "A"}, {"game": 2, "winner": "A"},
                {"game": 3, "winner": "A"}, {"game": 4, "winner": "B"},
            ])
            self.assertEqual(counts, [0, 0, 1, 0, 1])
        from ttest.worker import Worker, parse_pair_results, parse_summary

        self.assertEqual(parse_summary("Games: 4\nfoo wins: 1, draws: 2, bar wins: 1\n"), (1, 2, 1))
        with self.assertRaises(Exception):
            parse_summary("nothing useful")
        self.assertEqual(
            parse_pair_results(
                "Pair results: 0-2: 1, 0.5-1.5: 2, 1-1: 0, 1.5-0.5: 0, 2-0: 3\n"
            ),
            [1, 2, 0, 0, 3],
        )
        self.assertIsNone(parse_pair_results("no pairs"))

    def test_pentanomial_stats_and_elo_progression(self) -> None:
        self.assertEqual(normalize_pair_counts([1, 2, 0, 0, 1]), [1, 2, 0, 0, 1])
        self.assertEqual(
            normalize_pair_counts({"0": 1, "0.5": 2, "1": 0, "1.5": 0, "2": 1}),
            [1, 2, 0, 0, 1],
        )
        with self.assertRaises(ValueError):
            normalize_pair_counts([1, 2, 3])
        with self.assertRaises(ValueError):
            normalize_pair_counts([1, -1, 0, 0, 0])
        state = pentanomial_state([2, 1, 4, 1, 2])
        self.assertEqual(state["pairs"], 10)
        self.assertEqual(state["games"], 20)
        self.assertAlmostEqual(state["score"], 0.5)
        self.assertAlmostEqual(state["elo"], 0.0)
        self.assertGreater(state["variance"], 0.0)
        self.assertGreater(state["elo_error"], 0.0)
        self.assertLess(state["elo_ci_low"], 0.0)
        self.assertGreater(state["elo_ci_high"], 0.0)
        uneven = pentanomial_state([0, 0, 1, 1, 8])
        self.assertGreater(uneven["score"], 0.5)
        self.assertLess(uneven["variance"], pentanomial_state([5, 0, 0, 0, 5])["variance"])
        empty = pentanomial_state([0, 0, 0, 0, 0])
        self.assertEqual(empty["pairs"], 0)
        self.assertIsNone(empty["elo"])
        # End-to-end pair results on a chunk.
        worker, headers, admin = self.make_worker_ready("penta")
        self.create_test_via_api()
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        chunk_id = claim["chunk"]["id"]
        response = self.client.post(
            f"/api/worker/chunk/{chunk_id}/result",
            headers=headers,
            json={
                "games": 2, "wins": 1, "draws": 1, "losses": 0,
                "pair_results": [0, 0, 1, 0, 0],
            },
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        detail = self.client.get("/api/tests/1").get_json()["test"]
        self.assertEqual(detail["pentanomial"]["pair_counts"], [0, 0, 1, 0, 0])
        self.assertAlmostEqual(detail["pentanomial"]["score"], 0.5)
        self.assertEqual(detail["chunks"][0]["pair_counts"], [0, 0, 1, 0, 0])
        self.assertTrue(detail["elo_history"])
        self.assertTrue(detail["elo_chart"]["has_data"])
        progression = elo_progression(detail["chunks"])
        self.assertEqual(progression[0]["method"], "pentanomial")
        self.assertTrue(elo_chart(progression)["has_data"])
        # Mismatched pair totals are rejected.
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        if claim.get("chunk"):
            response = self.client.post(
                f"/api/worker/chunk/{claim['chunk']['id']}/result",
                headers=headers,
                json={"games": 2, "wins": 1, "draws": 1, "losses": 0,
                      "pair_results": [1, 1, 0, 0, 0]},
            )
            self.assertEqual(response.status_code, 400)

    def test_automatic_nnue_tournament(self) -> None:
        from ttest.worker import Worker
        import base64

        admin = self.make_admin_client()
        user = self.make_user("netplayer")
        from ttest.auth import token_hash

        raw_key = "ttw_tournament_key"
        self.db.create_worker_token(user["id"], "tournament", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}
        blobs: list[bytes] = []
        ids: list[int] = []
        for seed in (21, 22):
            blob, _ = nnue.serialize_nnue(nnue.init_weights(8, seed))
            blobs.append(blob)
            response = self.client.post(
                "/api/nnue/submit",
                json={
                    "filename": f"net-{seed}.nnue",
                    "nnue_b64": base64.b64encode(blob).decode(),
                    "metadata": {"positions": 10},
                },
                headers=headers,
            )
            self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
            candidate_id = response.get_json()["id"]
            ids.append(candidate_id)
            self.post_form(admin, f"/admin/nnue/candidates/{candidate_id}/accept", {})
        worker, worker_headers, _ = self.make_worker_ready("tourney")
        response = self.client.post(
            "/api/admin/nnue/tournaments",
            json={
                "name": "round robin",
                "base_ref": "main",
                "network_ids": ids,
                "time_control": "depth:1",
                "max_games": 2,
                "chunk_games": 2,
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        tournament = response.get_json()["tournament"]
        tournament_id = tournament["id"]
        self.assertEqual(tournament["status"], "running")
        self.assertEqual(tournament["match_count"], 1)
        self.assertEqual(tournament["matches"][0]["network_a"], ids[0])
        self.assertEqual(tournament["matches"][0]["network_b"], ids[1])
        test_id = tournament["matches"][0]["test_id"]
        test = self.db.get_test(test_id)
        self.assertEqual(test["base_sha"], BASE_SHA)
        self.assertEqual(test["candidate_sha"], BASE_SHA)
        self.upload_build(BASE_SHA, host_target(), b"tournament-build")
        claim = self.client.post("/api/worker/claim", headers=worker_headers).get_json()
        self.assertEqual(claim["test"]["id"], test_id)
        networks = claim["networks"]
        self.assertEqual(networks["candidate"]["id"], ids[0])
        self.assertEqual(networks["baseline"]["id"], ids[1])
        download = self.client.get(
            networks["candidate"]["download_path"], headers=worker_headers
        )
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, blobs[0])
        self.assertEqual(
            download.headers["X-Checksum-Sha256"], networks["candidate"]["sha256"]
        )
        self.assertEqual(
            self.client.get(networks["candidate"]["download_path"]).status_code, 401
        )
        dummy = Worker.__new__(Worker)
        dummy.match_script = ROOT / "tools" / "match.py"
        command = dummy.build_match_command(
            {"control": {"depth": 1}, "options": {}, "a_options": {}, "b_options": {}},
            {"games": 2, "seed": 1}, Path("/tmp/a"), Path("/tmp/b"),
            Path("/tmp/out.pgn"),
            networks={"candidate": Path("/tmp/net1.nnue"), "baseline": Path("/tmp/net2.nnue")},
        )
        self.assertIn("EvalFile=/tmp/net1.nnue", command)
        self.assertIn("EvalFile=/tmp/net2.nnue", command)
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=worker_headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        final = self.client.get(
            f"/api/admin/nnue/tournaments/{tournament_id}",
            headers={"Authorization": "Bearer admin-token"},
        ).get_json()["tournament"]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["completed_matches"], 1)
        standings = {row["network_id"]: row for row in final["standings"]}
        self.assertEqual(standings[ids[0]]["games"], 2)
        self.assertEqual(standings[ids[0]]["wins"], 2)
        self.assertAlmostEqual(standings[ids[0]]["score_pct"], 100.0)
        self.assertEqual(standings[ids[1]]["losses"], 2)
        self.assertEqual(standings[ids[0]]["network_id"], final["standings"][0]["network_id"])
        response = self.client.post(
            "/api/admin/nnue/tournaments",
            json={
                "base_ref": "main", "network_ids": [ids[0], 9999],
                "time_control": "depth:1", "max_games": 2, "chunk_games": 2,
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 400)
        listed = self.client.get(
            "/api/admin/nnue/tournaments",
            headers={"Authorization": "Bearer admin-token"},
        ).get_json()["tournaments"]
        self.assertEqual(len(listed), 1)
        response = self.client.post(
            "/api/admin/nnue/tournaments",
            json={
                "base_ref": "main", "network_ids": ids, "time_control": "depth:1",
                "max_games": 2, "chunk_games": 2,
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        second = response.get_json()["tournament"]
        response = self.client.post(
            f"/api/admin/nnue/tournaments/{second['id']}/cancel",
            json={"reason": "no longer needed"},
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["tournament"]["status"], "cancelled")
        self.assertEqual(
            self.client.get(
                "/api/admin/nnue/tournaments/999",
                headers={"Authorization": "Bearer admin-token"},
            ).status_code,
            404,
        )

    def test_hardware_normalized_worker_metrics(self) -> None:
        from ttest.stats import hardware_normalized_metrics

        metrics = hardware_normalized_metrics(1_000_000, 500, 4, 4_000_000)
        self.assertAlmostEqual(metrics["nps"], 2_000_000.0)
        self.assertAlmostEqual(metrics["nps_per_core"], 500_000.0)
        self.assertAlmostEqual(metrics["bench_factor"], 0.5)
        self.assertIsNone(hardware_normalized_metrics(0, 500)["nps"])
        user = self.make_user("hardware")
        from ttest.auth import token_hash

        raw_key = "ttw_hw_key"
        self.db.create_worker_token(user["id"], "hw", token_hash(raw_key), 1.0)
        worker = self.register_worker(
            raw_key, name="hw-worker",
            extra={"cpu_model": "Test CPU 8-core", "bench_nps": 4_000_000},
        )
        self.assertEqual(worker["status"], "pending")
        admin = self.make_admin_client()
        self.post_form(admin, f"/admin/workers/{worker['worker_id']}/approve", {})
        headers = self.worker_headers(worker["secret"])
        self.create_test_via_api()
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={
                "games": 2, "wins": 1, "draws": 0, "losses": 1,
                "nodes": 1_000_000, "elapsed_ms": 500,
            },
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        detail = self.client.get("/api/tests/1").get_json()["test"]
        self.assertEqual(detail["hardware"]["samples"], 1)
        self.assertAlmostEqual(detail["hardware"]["nps"], 2_000_000.0)
        self.assertAlmostEqual(detail["hardware"]["nps_per_core"], 500_000.0)
        chunk = detail["chunks"][0]
        self.assertAlmostEqual(chunk["hardware"]["nps"], 2_000_000.0)
        self.assertEqual(chunk["worker_cpu_model"], "Test CPU 8-core")
        workers = self.client.get("/api/workers").get_json()["workers"]
        stored = next(item for item in workers if item["id"] == worker["worker_id"])
        self.assertEqual(stored["cpu_model"], "Test CPU 8-core")
        self.assertAlmostEqual(stored["nps_per_core"], 1_000_000.0)
        response = self.client.post(
            "/api/worker/register",
            json={
                "name": "bad-hw", "target": target, "cpu_count": 2,
                "concurrency": 1, "key": raw_key, "bench_nps": -5,
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_automatic_regression_bisection(self) -> None:
        commits = [f"{index + 10:040x}" for index in range(5)]
        self.repo.linear = commits
        for sha in commits:
            self.repo.refs[sha] = sha
        worker, headers, admin = self.make_worker_ready("bisecter")
        response = self.client.post(
            "/api/admin/bisects",
            json={
                "good_ref": commits[0],
                "bad_ref": commits[4],
                "name": "regression hunt",
                "time_control": "depth:1",
                "max_games": 2,
                "chunk_games": 2,
                "elo0": 0.0,
                "elo1": 1000.0,
                "alpha": 0.49,
                "beta": 0.49,
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        bisect = response.get_json()["bisect"]
        bisect_id = bisect["id"]
        self.assertEqual(bisect["status"], "running")
        self.assertEqual(bisect["current_test"]["candidate_sha"], commits[2])
        self.assertEqual(bisect["current_test"]["base_sha"], commits[1])
        target = host_target()
        for sha in commits:
            self.upload_build(sha, target, f"build-{sha[:4]}".encode())
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        self.assertEqual(claim["test"]["candidate_sha"], commits[2])
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={"games": 2, "wins": 0, "draws": 0, "losses": 2},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        mid = self.client.get(
            f"/api/admin/bisects/{bisect_id}",
            headers={"Authorization": "Bearer admin-token"},
        ).get_json()["bisect"]
        self.assertEqual(mid["status"], "running")
        self.assertEqual(mid["high_sha"], commits[2])
        self.assertEqual(mid["low_sha"], commits[0])
        self.assertEqual(len(mid["steps"]), 1)
        self.assertEqual(mid["current_test"]["candidate_sha"], commits[1])
        self.assertEqual(mid["current_test"]["base_sha"], commits[0])
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        self.assertEqual(claim["test"]["candidate_sha"], commits[1])
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        final = self.client.get(
            f"/api/admin/bisects/{bisect_id}",
            headers={"Authorization": "Bearer admin-token"},
        ).get_json()["bisect"]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["finish_reason"], "first_bad")
        self.assertEqual(final["first_bad_sha"], commits[2])
        self.assertEqual(len(final["steps"]), 2)
        self.assertIsNone(final["current_test_id"])
        listed = self.client.get(
            "/api/admin/bisects", headers={"Authorization": "Bearer admin-token"}
        ).get_json()["bisects"]
        self.assertEqual(len(listed), 1)
        # A second bisect can be cancelled while its first probe runs.
        response = self.client.post(
            "/api/admin/bisects",
            json={
                "good_ref": commits[0], "bad_ref": commits[4],
                "time_control": "depth:1", "max_games": 2, "chunk_games": 2,
            },
            headers={"Authorization": "Bearer admin-token"},
        )
        second = response.get_json()["bisect"]
        response = self.client.post(
            f"/api/admin/bisects/{second['id']}/cancel",
            json={"reason": "superseded"},
            headers={"Authorization": "Bearer admin-token"},
        )
        self.assertEqual(response.status_code, 200)
        cancelled = response.get_json()["bisect"]
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(
            self.client.get(
                "/api/admin/bisects/999",
                headers={"Authorization": "Bearer admin-token"},
            ).status_code,
            404,
        )

    def test_stc_ltc_stage_configuration_and_transition(self) -> None:
        worker, headers, admin = self.make_worker_ready("stager")
        strict_sprt = {"elo0": 0.0, "elo1": 1000.0, "alpha": 0.49, "beta": 0.49}
        test = self.create_test_via_api(
            stages=[
                {
                    "name": "stc", "control": "tc:10+0.1",
                    "max_games": 2, "chunk_games": 2, "sprt": strict_sprt,
                },
                {
                    "name": "ltc", "control": "tc:60+0.6",
                    "max_games": 2, "chunk_games": 2, "sprt": strict_sprt,
                },
            ]
        )
        self.assertEqual(test["config"]["control"], {"tc": "10+0.1"})
        self.assertEqual(len(test["config"]["stages"]), 2)
        self.assertEqual(test["stage_index"], 0)
        self.assertEqual(test["stage_count"], 2)
        self.assertEqual(test["stage_name"], "stc")
        target = host_target()
        self.upload_build(CANDIDATE_SHA, target)
        self.upload_build(BASE_SHA, target)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        self.assertEqual(claim["chunk"]["stage"], 0)
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0,
                  "pair_results": [0, 0, 0, 0, 1]},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertTrue(body["stage_advanced"])
        self.assertFalse(body["finished"])
        advanced = body["test"]
        self.assertEqual(advanced["status"], "running")
        self.assertEqual(advanced["stage_index"], 1)
        self.assertEqual(advanced["games"], 0)
        config = json.loads(advanced["config_json"])
        self.assertEqual(config["control"], {"tc": "60+0.6"})
        self.assertEqual(len(json.loads(advanced["stage_results_json"])), 1)
        claim = self.client.post("/api/worker/claim", headers=headers).get_json()
        self.assertEqual(claim["chunk"]["stage"], 1)
        self.assertEqual(claim["test"]["config"]["control"], {"tc": "60+0.6"})
        response = self.client.post(
            f"/api/worker/chunk/{claim['chunk']['id']}/result",
            headers=headers,
            json={"games": 2, "wins": 2, "draws": 0, "losses": 0,
                  "pair_results": [0, 0, 0, 0, 1]},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertTrue(body["finished"])
        self.assertEqual(body["test"]["status"], "passed")
        detail = self.client.get(f"/api/tests/{test['id']}").get_json()["test"]
        self.assertEqual(detail["stage_index"], 1)
        self.assertEqual(len(detail["stage_results"]), 2)
        self.assertEqual(detail["stage_results"][0]["name"], "stc")
        self.assertEqual(detail["stage_results"][1]["name"], "ltc")
        for bad_stages in ("notalist", [{"control": "bogus"}], [{}] * 9):
            response = self.client.post(
                "/api/admin/tests",
                json={
                    "base_ref": "main", "candidate_ref": "candidate",
                    "time_control": "depth:1", "stages": bad_stages,
                },
                headers={"Authorization": "Bearer admin-token"},
            )
            self.assertEqual(response.status_code, 400)

    def test_search_telemetry_import_and_comparison(self) -> None:
        from ttest.telemetry import parse_benchstats

        baseline_text = (
            "info string benchstats 1/2 depth 2 nodes 1000 quiescence_nodes 200 "
            "tt_probes 500 tt_hits 100 tt_cutoffs 5 cutoffs 50 first_move_cutoffs 30 "
            "null_move_attempts 20 null_move_successes 5 probcut_attempts 10 "
            "probcut_successes 2 lmr_reductions 40 lmr_researches 4\n"
            "info string benchstats 2/2 depth 2 nodes 2000 quiescence_nodes 400 "
            "tt_probes 900 tt_hits 180 tt_cutoffs 8 cutoffs 70 first_move_cutoffs 45 "
            "null_move_attempts 30 null_move_successes 9 probcut_attempts 12 "
            "probcut_successes 3 lmr_reductions 50 lmr_researches 5\n"
            "info string benchstats summary positions 2 depth 2 nodes 3000 "
            "quiescence_nodes 600 tt_probes 1400 tt_hits 280 tt_cutoffs 13 "
            "cutoffs 120 first_move_cutoffs 75 null_move_attempts 50 "
            "null_move_successes 14 probcut_attempts 22 probcut_successes 5 "
            "lmr_reductions 90 lmr_researches 9\n"
        )
        parsed = parse_benchstats(baseline_text)
        self.assertEqual(parsed["depth"], 2)
        self.assertEqual(parsed["positions_count"], 2)
        self.assertEqual(parsed["summary"]["counters"]["nodes"], 3000)
        with self.assertRaises(ValueError):
            parse_benchstats("not benchstats")
        headers = {"Authorization": "Bearer admin-token"}
        response = self.client.post(
            "/api/admin/telemetry",
            json={"label": "base", "commit_sha": BASE_SHA, "output": baseline_text},
            headers=headers,
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        base_run = response.get_json()["run"]
        self.assertEqual(base_run["summary"]["nodes"], 3000)
        self.assertAlmostEqual(base_run["rates"]["tt_hit_rate"], 0.2)
        candidate_text = baseline_text.replace(
            "cutoffs 120 first_move_cutoffs 75", "cutoffs 150 first_move_cutoffs 90"
        ).replace("nodes 3000", "nodes 2700")
        response = self.client.post(
            "/api/admin/telemetry",
            json={
                "label": "candidate", "commit_sha": CANDIDATE_SHA,
                "summary": {"nodes": 2700, "cutoffs": 150, "first_move_cutoffs": 90,
                            "tt_probes": 1400, "tt_hits": 300},
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        cand_run = response.get_json()["run"]
        response = self.client.get(
            f"/api/admin/telemetry/compare?baseline={base_run['id']}&candidate={cand_run['id']}",
            headers=headers,
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        comparison = response.get_json()
        self.assertEqual(comparison["counters"]["nodes"]["delta"], -300)
        self.assertAlmostEqual(comparison["counters"]["nodes"]["pct"], -10.0)
        self.assertEqual(comparison["counters"]["cutoffs"]["delta"], 30)
        self.assertGreater(comparison["rates"]["tt_hit_rate"]["delta"], 0.0)
        listed = self.client.get("/api/admin/telemetry", headers=headers).get_json()
        self.assertEqual(len(listed["runs"]), 2)
        self.assertEqual(
            self.client.get(
                "/api/admin/telemetry/compare?baseline=99&candidate=1", headers=headers
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/api/admin/telemetry", json={"summary": {}}, headers=headers).status_code,
            400,
        )
        unauthorized = self.client.get(
            "/api/admin/telemetry", headers={"Authorization": "Bearer wrong"}
        )
        self.assertEqual(unauthorized.status_code, 401)
        self.assertIn("admin authentication", unauthorized.get_data(as_text=True))

    def test_password_change(self) -> None:
        self.make_user("changer", "oldpassword1")
        client = self.app.test_client()
        self.login(client, "changer", "oldpassword1")
        client.get("/account")
        response = self.post_form(
            client,
            "/account/password",
            {
                "current_password": "wrongpass12",
                "new_password": "newpassword1",
                "new_password_confirm": "newpassword1",
            },
        )
        self.assertEqual(response.status_code, 302)
        # Old password still works because current password was rejected.
        fresh = self.app.test_client()
        self.assertEqual(
            self.login(fresh, "changer", "oldpassword1").status_code, 302
        )
        response = self.post_form(
            client,
            "/account/password",
            {
                "current_password": "oldpassword1",
                "new_password": "newpassword1",
                "new_password_confirm": "newpassword1",
            },
        )
        self.assertEqual(response.status_code, 302)
        fresh = self.app.test_client()
        response = self.login(fresh, "changer", "oldpassword1")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Invalid username or password", response.data)
        fresh = self.app.test_client()
        self.assertEqual(
            self.login(fresh, "changer", "newpassword1").status_code, 302
        )

    def test_disabling_user_disables_workers(self) -> None:
        worker, headers, admin = self.make_worker_ready("frank")
        response = self.client.post("/api/worker/heartbeat", headers=headers)
        self.assertEqual(response.status_code, 200)
        owner = self.db.user_by_username("frank")
        assert owner is not None
        response = self.post_form(admin, f"/admin/users/{owner['id']}/disable", {})
        self.assertEqual(response.status_code, 302)
        updated = self.db.worker_by_id(worker["worker_id"])
        self.assertEqual(updated["status"], "disabled")
        response = self.client.post("/api/worker/heartbeat", headers=headers)
        self.assertEqual(response.status_code, 403)

    def test_nnue_quantize_helpers_and_v4_roundtrip(self) -> None:
        weights = nnue.init_weights(6, 42)
        self.assertEqual(weights["feature_weights"].shape, (768, 6))
        blob, saturation = nnue.serialize_nnue(weights)
        self.assertEqual(blob[:8], b"TROXNNUE")
        self.assertEqual(struct.unpack("<III", blob[8:20]), (2, 768, 6))
        self.assertEqual(struct.unpack("<I", blob[-4:])[0], nnue.fnv1a32(blob[:-4]))
        self.assertEqual(set(saturation), set(nnue.WEIGHT_KEYS))
        with self.assertRaises(nnue.NnueError):
            nnue.load_weights_bytes(b"not an npz")
        parsed = nnue.parse_nnue_bytes(blob)
        self.assertEqual(parsed["feature_weights"].shape, (768, 6))
        for key in nnue.WEIGHT_KEYS:
            self.assertEqual(parsed[key].shape, weights[key].shape)
        corrupt = bytearray(blob)
        corrupt[64] ^= 0xFF
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(corrupt))

        v4 = nnue.init_weights(
            8, 7, version=4, output_buckets=4, eval_scale_q8=69526
        )
        blob4, saturation4 = nnue.serialize_nnue(v4)
        self.assertEqual(
            struct.unpack("<IIIII", blob4[8:28]),
            (4, 768, 8, 4, 69526),
        )
        self.assertEqual(struct.unpack("<I", blob4[-4:])[0], nnue.fnv1a32(blob4[:-4]))
        self.assertEqual(set(saturation4), set(nnue.V4_WEIGHT_KEYS))
        parsed4 = nnue.parse_nnue_bytes(blob4)
        self.assertEqual(nnue.network_format_version(parsed4), 4)
        self.assertEqual(nnue.weights_hidden(parsed4), 8)
        self.assertEqual(nnue.network_output_buckets(parsed4), 4)
        self.assertEqual(nnue.network_eval_scale_q8(parsed4), 69526)
        self.assertEqual(parsed4["output_weights"].shape, (4, 16))
        self.assertEqual(parsed4["output_biases"].shape, (4,))
        roundtrip, _ = nnue.serialize_nnue(parsed4)
        self.assertEqual(roundtrip, blob4)
        corrupt4 = bytearray(blob4)
        corrupt4[100] ^= 0xFF
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(corrupt4))

        prune_dir = self.data_dir / "prune"
        prune_dir.mkdir()
        for version in range(5):
            (prune_dir / f"arsenic-v{version}.nnue").write_bytes(b"x")
            (prune_dir / f"weights-v{version}.npz").write_bytes(b"x")
        self.service._prune_nnue_versions(prune_dir, 2)
        self.assertEqual(
            sorted(path.name for path in prune_dir.iterdir()),
            ["arsenic-v3.nnue", "arsenic-v4.nnue", "weights-v3.npz", "weights-v4.npz"],
        )

    def test_nnue_v5_quantize_helpers_and_roundtrip(self) -> None:
        layout = nnue.uniform_king_bucket_layout(8)
        self.assertEqual(layout, [entry // 4 for entry in range(32)])
        v5 = nnue.init_weights(
            6,
            19,
            version=5,
            output_buckets=4,
            eval_scale_q8=69526,
            king_buckets=8,
        )
        self.assertEqual(v5["feature_weights"].shape, (768 * 8, 6))
        self.assertEqual(nnue.network_king_buckets(v5), 8)
        self.assertEqual(nnue.network_king_bucket_layout(v5), layout)
        blob5, saturation5 = nnue.serialize_nnue(v5)
        self.assertEqual(
            struct.unpack("<IIIIII", blob5[8:32]),
            (5, 768, 6, 4, 69526, 8),
        )
        self.assertEqual(blob5[32:64], bytes(layout))
        self.assertEqual(
            len(blob5),
            64 + 768 * 8 * 6 * 2 + 6 * 2 + 4 * 2 * 6 * 2 + 4 * 4 + 4,
        )
        self.assertEqual(struct.unpack("<I", blob5[-4:])[0], nnue.fnv1a32(blob5[:-4]))
        self.assertEqual(set(saturation5), set(nnue.V4_WEIGHT_KEYS))
        parsed5 = nnue.parse_nnue_bytes(blob5)
        self.assertEqual(nnue.network_format_version(parsed5), 5)
        self.assertEqual(nnue.weights_hidden(parsed5), 6)
        self.assertEqual(nnue.network_output_buckets(parsed5), 4)
        self.assertEqual(nnue.network_eval_scale_q8(parsed5), 69526)
        self.assertEqual(nnue.network_king_buckets(parsed5), 8)
        self.assertEqual(nnue.network_king_bucket_layout(parsed5), layout)
        self.assertEqual(parsed5["feature_weights"].shape, (768 * 8, 6))
        self.assertEqual(parsed5["output_weights"].shape, (4, 12))
        self.assertEqual(parsed5["output_biases"].shape, (4,))
        self.assertEqual(parsed5["king_bucket_layout"].tolist(), layout)
        roundtrip5, _ = nnue.serialize_nnue(parsed5)
        self.assertEqual(roundtrip5, blob5)

        custom_layout = [7 - entry for entry in layout]
        custom = nnue.init_weights(
            6,
            21,
            version=5,
            output_buckets=2,
            eval_scale_q8=102400,
            king_buckets=8,
            bucket_layout=custom_layout,
        )
        blob_custom, _ = nnue.serialize_nnue(custom)
        self.assertEqual(blob_custom[32:64], bytes(custom_layout))
        parsed_custom = nnue.parse_nnue_bytes(blob_custom)
        self.assertEqual(
            nnue.network_king_bucket_layout(parsed_custom), custom_layout
        )

        with self.assertRaises(nnue.NnueError):
            nnue.init_weights(6, 1, version=5, king_buckets=17)
        with self.assertRaises(nnue.NnueError):
            nnue.init_weights(6, 1, version=5, king_buckets=8, bucket_layout=[0] * 32)
        mismatched = dict(v5, king_buckets=nnue.np.array(4, dtype=nnue.np.int32))
        with self.assertRaises(nnue.NnueError):
            nnue.validate_weights(mismatched)

        bad_layout = bytearray(blob5)
        bad_layout[32:64] = bytes([8] + layout[1:])
        struct.pack_into(
            "<I", bad_layout, len(bad_layout) - 4, nnue.fnv1a32(bytes(bad_layout[:-4]))
        )
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(bad_layout))
        duplicate_layout = bytearray(blob5)
        duplicate_layout[32:64] = bytes([0] * 32)
        struct.pack_into(
            "<I",
            duplicate_layout,
            len(duplicate_layout) - 4,
            nnue.fnv1a32(bytes(duplicate_layout[:-4])),
        )
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(duplicate_layout))
        bad_king_buckets = bytearray(blob5)
        struct.pack_into("<I", bad_king_buckets, 28, 17)
        struct.pack_into(
            "<I",
            bad_king_buckets,
            len(bad_king_buckets) - 4,
            nnue.fnv1a32(bytes(bad_king_buckets[:-4])),
        )
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(bad_king_buckets))
        truncated = blob5[:48]
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(truncated)
        corrupt5 = bytearray(blob5)
        corrupt5[100] ^= 0xFF
        with self.assertRaises(nnue.NnueError):
            nnue.parse_nnue_bytes(bytes(corrupt5))

    def test_nnue_lineage_metadata(self) -> None:
        admin = self.make_admin_client()
        user = self.make_user("lineage")
        from ttest.auth import token_hash
        import base64

        raw_key = "ttw_lineage_key"
        self.db.create_worker_token(user["id"], "lineage", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}
        base_blob, _ = nnue.serialize_nnue(nnue.init_weights(8, 11))
        base_sha = hashlib.sha256(base_blob).hexdigest()
        response = self.client.post(
            "/api/nnue/submit",
            json={
                "filename": "base.nnue",
                "nnue_b64": base64.b64encode(base_blob).decode(),
                "metadata": {"positions": 100},
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        base_id = response.get_json()["id"]
        self.post_form(admin, f"/admin/nnue/candidates/{base_id}/accept", {})
        child_blob, _ = nnue.serialize_nnue(nnue.init_weights(8, 12))
        child_sha = hashlib.sha256(child_blob).hexdigest()
        response = self.client.post(
            "/api/nnue/submit",
            json={
                "filename": "child.nnue",
                "nnue_b64": base64.b64encode(child_blob).decode(),
                "metadata": {
                    "positions": 200,
                    "init_net": {"name": "base.nnue", "sha256": base_sha},
                    "match_results": [
                        {
                            "opponent_sha256": base_sha, "opponent": "base",
                            "games": 20, "wins": 7, "draws": 10, "losses": 3,
                            "elo": 35.0, "control": "tc:10+0.1",
                        }
                    ],
                },
            },
            headers=headers,
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        child_id = response.get_json()["id"]
        row = self.db.nnue_candidate_by_id(child_id)
        self.assertEqual(row["parent_sha256"], base_sha)
        metadata = json.loads(row["metadata_json"])
        self.assertEqual(metadata["parent_sha256"], base_sha)
        self.assertEqual(len(metadata["lineage"]), 1)
        self.assertEqual(metadata["lineage"][0]["sha256"], base_sha)
        self.assertEqual(metadata["lineage"][0]["kind"], "candidate")
        self.assertEqual(metadata["match_results"][0]["elo"], 35.0)
        self.assertEqual(self.client.get(f"/api/nnue/lineage/{child_sha}").get_json()["candidates"], [])
        self.post_form(admin, f"/admin/nnue/candidates/{child_id}/accept", {})
        lineage = self.client.get(f"/api/nnue/lineage/{child_sha}")
        self.assertEqual(lineage.status_code, 200, lineage.get_data(as_text=True))
        body = lineage.get_json()
        self.assertEqual(body["ancestors"][0]["sha256"], base_sha)
        self.assertEqual([item["id"] for item in body["candidates"]], [child_id])
        self.assertEqual(body["match_results"][0]["games"], 20)
        self.assertEqual(self.client.get("/api/nnue/lineage/not-a-sha").status_code, 404)
        # Promoting records lineage in the manifest.
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{child_id}/promote",
            {"verified": "1", "tactics_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        manifest = json.loads(
            (self.config.data_dir / "nnue" / "published" / "manifest.json").read_text()
        )
        self.assertEqual(manifest["parent_sha256"], base_sha)
        self.assertEqual(manifest["lineage"][0]["sha256"], base_sha)

    def test_nnue_offline_submission_and_review(self) -> None:
        admin = self.make_admin_client()
        user = self.make_user("trainer")
        from ttest.auth import token_hash

        raw_key = "ttw_offline_submit_key"
        self.db.create_worker_token(user["id"], "offline", token_hash(raw_key), 1.0)
        starter = nnue.init_weights(10, 3)
        blob, _ = nnue.serialize_nnue(starter)
        import base64

        payload = {
            "filename": "my-net.nnue",
            "nnue_b64": base64.b64encode(blob).decode("ascii"),
            "metadata": {
                "validation_loss": 0.123,
                "positions": 20,
                "epochs": 2,
            },
            "notes": "trained on local games",
        }
        response = self.client.post("/api/nnue/submit", json=payload)
        self.assertEqual(response.status_code, 401)
        response = self.client.post(
            "/api/nnue/submit", json=payload,
            headers={"Authorization": "Bearer wrong-key"},
        )
        self.assertEqual(response.status_code, 401)
        headers = {"Authorization": f"Bearer {raw_key}"}
        response = self.client.post("/api/nnue/submit", json=payload, headers=headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual(body["status"], "pending")
        self.assertEqual(body["hidden"], 10)
        self.assertEqual(body["size"], len(blob))
        self.assertEqual(body["sha256"], hashlib.sha256(blob).hexdigest())
        candidate_id = body["id"]
        candidate = self.db.nnue_candidate_by_id(candidate_id)
        self.assertEqual(candidate["username"], "trainer")
        self.assertEqual(candidate["notes"], "trained on local games")
        public_path = self.config.nnue_publish_dir / candidate["public_path"]
        self.assertRegex(
            Path(candidate["public_path"]).name,
            r"^arsenic-trainer-\d{8}T\d{6}Z\.nnue$",
        )
        self.assertFalse(public_path.exists())
        path = self.service.nnue_candidate_path(candidate_id)
        self.assertIsNotNone(path)
        self.assertEqual(path.read_bytes(), blob)

        response = self.client.get("/admin/nnue")
        self.assertEqual(response.status_code, 302)
        page = admin.get("/admin/nnue")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Offline submissions", page.data)
        self.assertIn(b"my-net.nnue", page.data)
        download = admin.get(f"/admin/nnue/candidates/{candidate_id}/download")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, blob)
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/accept",
            {"note": "tested at depth 8"},
        )
        self.assertEqual(response.status_code, 302)
        accepted = self.db.nnue_candidate_by_id(candidate_id)
        self.assertEqual(accepted["status"], "accepted")
        self.assertEqual(accepted["reviewer"], "admin")
        self.assertEqual(accepted["review_note"], "tested at depth 8")
        self.assertTrue(public_path.is_file())
        self.assertEqual(public_path.read_bytes(), blob)
        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/reject", {"note": "no"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.nnue_candidate_by_id(candidate_id)["status"], "rejected")
        self.assertFalse(public_path.exists())
        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/pending", {}
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(public_path.exists())

        responses = self.app.test_client()
        self.login(responses, "trainer")
        account_page = responses.get("/account")
        self.assertEqual(account_page.status_code, 200)
        self.assertIn(b"My NNUE submissions", account_page.data)
        self.assertIn(b"my-net.nnue", account_page.data)

        pending_user = self.make_user("waiting", status="pending")
        pending_key = "ttw_pending_submit_key"
        self.db.create_worker_token(
            pending_user["id"], "offline", token_hash(pending_key), 1.0
        )
        response = self.client.post(
            "/api/nnue/submit", json=payload,
            headers={"Authorization": f"Bearer {pending_key}"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertIn("pending", response.get_json()["error"])

        broken = bytearray(blob)
        broken[64] ^= 0xFF
        bad_payload = dict(payload, nnue_b64=base64.b64encode(bytes(broken)).decode())
        response = self.client.post("/api/nnue/submit", json=bad_payload, headers=headers)
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/nnue/submit", json=dict(payload, metadata="nope"), headers=headers
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/nnue/submit", json=dict(payload, nnue_b64="!!!"), headers=headers
        )
        self.assertEqual(response.status_code, 400)

        tool = self.client.get("/worker/arsenic_nnue.py")
        self.assertEqual(tool.status_code, 200)
        self.assertIn(b"Offline NNUE helper", tool.data)
        self.assertIn(b"def submit_network", tool.data)
        self.assertNotIn(b"import torch", tool.data)
        requirements = self.client.get("/worker/nnue_requirements.txt")
        self.assertEqual(requirements.status_code, 200)
        self.assertIn(b"numpy", requirements.data)
        self.assertNotIn(b"torch", requirements.data)
        self.assertEqual(self.client.get("/worker/nnue_worker.py").status_code, 404)
        self.assertEqual(self.client.get("/worker/nnue_train.py").status_code, 404)
        self.assertEqual(self.client.post("/api/nnue/register", json={}).status_code, 404)
        self.assertEqual(self.client.post("/api/nnue/claim").status_code, 404)
        self.assertEqual(self.client.get("/api/nnue/weights/0").status_code, 404)

    def test_nnue_metadata_normalization_and_promotion(self) -> None:
        admin = self.make_admin_client()
        user = self.make_user("promoter")
        from ttest.auth import token_hash
        import base64

        raw_key = "ttw_offline_promote_key"
        self.db.create_worker_token(user["id"], "offline", token_hash(raw_key), 1.0)
        weights = nnue.init_weights(10, 5)
        blob, _ = nnue.serialize_nnue(weights)
        sha = hashlib.sha256(blob).hexdigest()
        payload = {
            "filename": "selfplay-net.nnue",
            "nnue_b64": base64.b64encode(blob).decode("ascii"),
            "metadata": {
                "validation_loss": 0.111,
                "quantized_loss": 0.222,
                "positions": 20,
                "epochs": 2,
                "learning_rate": 0.001,
                "batch_size": 64,
                "seed": 17,
                "val_fraction": 0.1,
                "device": "cuda",
                "float_quantized_correlation": 0.987,
                "match_evidence": "200 games vs embedded, 52.5%, +17 Elo",
                "dataset": {"name": "selfplay.txt", "size": 20},
                "init_net": {"name": "arsenic.nnue", "sha256": "abc"},
                "ignored": "dropped",
            },
            "notes": "promotion candidate",
        }
        headers = {"Authorization": f"Bearer {raw_key}"}
        response = self.client.post("/api/nnue/submit", json=payload, headers=headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        candidate_id = response.get_json()["id"]
        candidate = self.db.nnue_candidate_by_id(candidate_id)
        assert candidate is not None
        meta = json.loads(candidate["metadata_json"])
        self.assertEqual(meta["format"], "TROXNNUE")
        self.assertEqual(meta["format_version"], 2)
        self.assertEqual(meta["inputs"], 768)
        self.assertEqual(meta["hidden"], 10)
        self.assertEqual(meta["sha256"], sha)
        self.assertEqual(meta["validation_loss"], 0.111)
        self.assertEqual(meta["quantized_loss"], 0.222)
        self.assertEqual(meta["positions"], 20)
        self.assertEqual(meta["seed"], 17)
        self.assertEqual(meta["batch_size"], 64)
        self.assertEqual(meta["learning_rate"], 0.001)
        self.assertEqual(meta["val_fraction"], 0.1)
        self.assertAlmostEqual(meta["float_quantized_correlation"], 0.987)
        self.assertEqual(
            meta["match_evidence"], "200 games vs embedded, 52.5%, +17 Elo"
        )
        self.assertEqual(meta["dataset"], {"name": "selfplay.txt", "size": 20})
        self.assertEqual(meta["init_net"], {"name": "arsenic.nnue", "sha256": "abc"})
        self.assertNotIn("ignored", meta)

        public_path = self.config.nnue_publish_dir / candidate["public_path"]
        self.assertFalse(public_path.is_file())
        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "too early", "verified": "1", "tactics_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        dropped = self.db.nnue_candidate_by_id(candidate_id)
        assert dropped is not None
        self.assertEqual(dropped["status"], "pending")
        self.assertFalse((self.config.nnue_publish_dir / "arsenic.nnue").exists())

        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/accept", {"note": "tested"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertTrue(public_path.is_file())
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "forgot the match checkbox", "verified": "", "tactics_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        unverified = self.db.nnue_candidate_by_id(candidate_id)
        assert unverified is not None
        self.assertEqual(unverified["status"], "accepted")
        self.assertFalse((self.config.nnue_publish_dir / "arsenic.nnue").exists())
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "forgot the tactics checkbox", "verified": "1", "tactics_verified": ""},
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"tactics gate passed", response.data)
        no_tactics = self.db.nnue_candidate_by_id(candidate_id)
        assert no_tactics is not None
        self.assertEqual(no_tactics["status"], "accepted")
        self.assertFalse((self.config.nnue_publish_dir / "arsenic.nnue").exists())
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {
                "note": "stronger at depth 10, tactics gate passed",
                "verified": "1",
                "tactics_verified": "1",
            },
        )
        self.assertEqual(response.status_code, 302)
        promoted = self.db.nnue_candidate_by_id(candidate_id)
        assert promoted is not None
        self.assertEqual(promoted["status"], "promoted")
        self.assertEqual(
            promoted["review_note"], "stronger at depth 10, tactics gate passed"
        )
        self.assertFalse(public_path.exists())
        published = self.config.nnue_publish_dir
        self.assertEqual((published / "arsenic.nnue").read_bytes(), blob)
        self.assertEqual((published / "arsenic-v1.nnue").read_bytes(), blob)
        manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["status"], "official")
        self.assertEqual(manifest["validation_loss"], 0.111)
        self.assertEqual(manifest["quantized_loss"], 0.222)
        self.assertEqual(manifest["contributors"], ["promoter"])
        self.assertEqual(manifest["source_submission"], candidate_id)
        self.assertEqual(manifest["promoted_by"], "admin")
        self.assertEqual(manifest["sha256"]["nnue"], sha)
        self.assertEqual(
            manifest["promotion_evidence"],
            {
                "match_verified": True,
                "tactics_gate_passed": True,
                "tactics_tool": "tools/tactics.py",
            },
        )
        audit_log = self.db.list_audit(limit=20)
        self.assertTrue(
            any(
                entry["action"] == "nnue.promote"
                and "tactics gate passed" in entry["detail"]
                for entry in audit_log
            )
        )
        self.assertIn("nnue_versioned", manifest["files"])
        self.assertIn("weights", manifest["files"])
        self.assertTrue((published / "weights-v1.npz").is_file())
        self.assertEqual(
            manifest["sha256"]["weights"],
            hashlib.sha256((published / "weights-v1.npz").read_bytes()).hexdigest(),
        )
        self.assertIsNone(manifest["train_loss"])
        state = self.db.get_nnue_state()
        self.assertEqual(state["version"], 1)
        self.assertEqual(state["hidden"], 10)
        self.assertEqual(state["weights_path"], "nnue/weights-v1.npz")
        self.assertTrue((self.data_dir / state["weights_path"]).is_file())
        self.assertTrue(
            (self.data_dir / "nnue" / "published" / "manifest.json").is_file()
        )
        self.assertTrue((self.data_dir / "nnue" / "published" / "weights-v1.npz").is_file())
        page = self.client.get("/nnue")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Validation loss", page.data)
        self.assertIn(
            b"https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/tools/nnue/arsenic_nnue.py",
            page.data,
        )
        self.assertIn(b"python3 build.py net", page.data)
        self.assertIn(b"public-selfplay.axcp", page.data)
        self.assertEqual(page.data.count(b"Train on the public dataset"), 1)
        self.assertIn(b"0.111000", page.data)
        manifest_response = self.client.get("/nnue/manifest.json")
        self.assertEqual(manifest_response.status_code, 200)
        self.assertEqual(manifest_response.get_json()["version"], 1)
        download = self.client.get("/nnue/weights/arsenic.nnue")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, blob)

    def test_nnue_v4_offline_submission_and_promotion(self) -> None:
        admin = self.make_admin_client()
        user = self.make_user("bulletuser")
        from ttest.auth import token_hash
        import base64

        raw_key = "ttw_v4_submit_key"
        self.db.create_worker_token(user["id"], "offline", token_hash(raw_key), 1.0)
        weights = nnue.init_weights(
            8, 11, version=4, output_buckets=4, eval_scale_q8=69526
        )
        blob, _ = nnue.serialize_nnue(weights)
        payload = {
            "filename": "bullet-v4.nnue",
            "nnue_b64": base64.b64encode(blob).decode("ascii"),
            "metadata": {
                "validation_loss": 0.031,
                "positions": 1200,
                "wdl": 0.0,
                "superbatches": 20,
                "batches_per_superbatch": 3,
                "device": "cuda",
                "tool": "Bullet",
            },
            "notes": "trained with Bullet",
        }
        headers = {"Authorization": f"Bearer {raw_key}"}
        response = self.client.post("/api/nnue/submit", json=payload, headers=headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        candidate_id = response.get_json()["id"]
        candidate = self.db.nnue_candidate_by_id(candidate_id)
        assert candidate is not None
        meta = json.loads(candidate["metadata_json"])
        self.assertEqual(meta["format_version"], 4)
        self.assertEqual(meta["hidden"], 8)
        self.assertEqual(meta["output_buckets"], 4)
        self.assertEqual(meta["eval_scale_q8"], 69526)
        self.assertEqual(meta["wdl"], 0.0)
        self.assertEqual(meta["tool"], "Bullet")
        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/accept", {"note": "tested"}
        )
        self.assertEqual(response.status_code, 302)
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "v4 verified", "verified": "1", "tactics_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        published = self.config.nnue_publish_dir
        self.assertEqual((published / "arsenic.nnue").read_bytes(), blob)
        manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(manifest["format_version"], 4)
        self.assertEqual(manifest["output_buckets"], 4)
        self.assertEqual(manifest["eval_scale_q8"], 69526)
        self.assertEqual(manifest["hidden"], 8)
        loaded = nnue.load_weights(published / "weights-v1.npz")
        self.assertEqual(nnue.network_format_version(loaded), 4)
        self.assertEqual(nnue.network_output_buckets(loaded), 4)
        page = self.client.get("/nnue")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"https://files.example/arsenic-nnue/arsenic.nnue", page.data)

    def test_nnue_v5_offline_submission_and_promotion(self) -> None:
        admin = self.make_admin_client()
        user = self.make_user("bulleter")
        from ttest.auth import token_hash
        import base64

        raw_key = "ttw_v5_submit_key"
        self.db.create_worker_token(user["id"], "offline", token_hash(raw_key), 1.0)
        weights = nnue.init_weights(
            8,
            11,
            version=5,
            output_buckets=4,
            eval_scale_q8=69526,
            king_buckets=8,
        )
        layout = nnue.uniform_king_bucket_layout(8)
        blob, _ = nnue.serialize_nnue(weights)
        payload = {
            "filename": "bullet-v5.nnue",
            "nnue_b64": base64.b64encode(blob).decode("ascii"),
            "metadata": {
                "validation_loss": 0.029,
                "positions": 1200,
                "wdl": 0.0,
                "superbatches": 10,
                "batches_per_superbatch": 1980,
                "device": "cuda",
                "tool": "Bullet",
            },
            "notes": "trained with Bullet v5",
        }
        headers = {"Authorization": f"Bearer {raw_key}"}
        response = self.client.post("/api/nnue/submit", json=payload, headers=headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        candidate_id = response.get_json()["id"]
        candidate = self.db.nnue_candidate_by_id(candidate_id)
        assert candidate is not None
        meta = json.loads(candidate["metadata_json"])
        self.assertEqual(meta["format_version"], 5)
        self.assertEqual(meta["hidden"], 8)
        self.assertEqual(meta["output_buckets"], 4)
        self.assertEqual(meta["eval_scale_q8"], 69526)
        self.assertEqual(meta["king_buckets"], 8)
        self.assertEqual(meta["king_bucket_layout"], layout)
        self.assertEqual(meta["wdl"], 0.0)
        self.assertEqual(meta["superbatches"], 10)
        self.assertEqual(meta["batches_per_superbatch"], 1980)
        self.assertEqual(meta["tool"], "Bullet")
        response = self.post_form(
            admin, f"/admin/nnue/candidates/{candidate_id}/accept", {"note": "tested"}
        )
        self.assertEqual(response.status_code, 302)
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "v5 verified", "verified": "1", "tactics_verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        published = self.config.nnue_publish_dir
        self.assertEqual((published / "arsenic.nnue").read_bytes(), blob)
        manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(manifest["format_version"], 5)
        self.assertEqual(manifest["output_buckets"], 4)
        self.assertEqual(manifest["eval_scale_q8"], 69526)
        self.assertEqual(manifest["king_buckets"], 8)
        self.assertEqual(manifest["king_bucket_layout"], layout)
        self.assertEqual(manifest["hidden"], 8)
        loaded = nnue.load_weights(published / "weights-v1.npz")
        self.assertEqual(nnue.network_format_version(loaded), 5)
        self.assertEqual(nnue.network_output_buckets(loaded), 4)
        self.assertEqual(nnue.network_king_buckets(loaded), 8)
        self.assertEqual(nnue.network_king_bucket_layout(loaded), layout)
        self.assertEqual(loaded["feature_weights"].shape, (768 * 8, 8))
        page = self.client.get("/nnue")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"https://files.example/arsenic-nnue/arsenic.nnue", page.data)

        broken = bytearray(blob)
        broken[100] ^= 0xFF
        bad_payload = dict(payload, nnue_b64=base64.b64encode(bytes(broken)).decode())
        response = self.client.post("/api/nnue/submit", json=bad_payload, headers=headers)
        self.assertEqual(response.status_code, 400)

    def test_selfplay_dataset_distribution_and_offline_download(self) -> None:
        import base64
        import gzip

        from ttest.auth import token_hash

        admin = self.make_admin_client()
        user = self.make_user("contributor")
        raw_key = "ttw_selfplay_key"
        self.db.create_worker_token(user["id"], "selfplay", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}

        page = self.client.get("/selfplay")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Public position dataset", page.data)
        self.assertIn(b"Download worker script", page.data)
        self.assertIn(
            b"https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/selfplay_worker.py",
            page.data,
        )
        self.assertIn(b"python3 build.py net", page.data)
        script = self.client.get("/worker/selfplay_worker.py")
        self.assertEqual(script.status_code, 200)
        self.assertIn("attachment", script.headers.get("Content-Disposition", ""))
        self.assertIn(b"distributed self-play worker", script.data)
        openings = self.client.get("/worker/openings_random.txt")
        self.assertEqual(openings.status_code, 200)
        self.assertTrue(openings.data.strip())
        manifest = self.client.get("/selfplay/manifest.json").get_json()
        self.assertEqual(
            manifest["worker_script_url"],
            "https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/selfplay_worker.py",
        )
        self.assertEqual(manifest["format"], "ARSELFPLAY")
        self.assertEqual(manifest["positions"], 0)
        self.assertEqual(manifest["shards_count"], 0)
        self.assertEqual(manifest["recipe"]["label_depth"], 6)
        self.assertEqual(manifest["recipe"]["label_endgame_depth"], 0)
        self.assertEqual(manifest["recipe"]["label_endgame_pieces"], 0)
        self.assertEqual(manifest["recipe"]["random_move_permille"], 20)
        self.assertEqual(self.client.get("/selfplay/arsenic-selfplay.txt.gz").status_code, 404)
        self.assertEqual(self.client.get("/selfplay/arsenic-selfplay.data.gz").status_code, 404)

        response = self.client.post("/api/selfplay/claim", json={})
        self.assertEqual(response.status_code, 401)
        pending = self.make_user("pending_sp", status="pending")
        self.db.create_worker_token(pending["id"], "p", token_hash("pending-sp-key"), 1.0)
        response = self.client.post(
            "/api/selfplay/claim", json={},
            headers={"Authorization": "Bearer pending-sp-key"},
        )
        self.assertEqual(response.status_code, 403)

        response = self.client.post(
            "/api/selfplay/claim",
            json={"games": 5, "worker_name": "box", "worker_threads": 4},
            headers=headers,
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        claim = response.get_json()
        self.assertEqual(claim["seed"], 1)
        self.assertEqual(claim["games"], 5)
        self.assertEqual(claim["recipe"]["depth"], 4)
        self.assertEqual(claim["recipe"]["positions_per_game"], 32)
        self.assertEqual(claim["recipe"]["random_plies"], 8)
        self.assertEqual(claim["recipe"]["random_move_permille"], 20)
        self.assertIn("/api/selfplay/submit", claim["submit_url"])
        batch_id = claim["batch_id"]

        response = self.client.post(
            "/api/selfplay/claim", json={"games": 50000}, headers=headers
        )
        self.assertEqual(response.status_code, 201)
        capped = response.get_json()
        self.assertEqual(capped["games"], self.config.selfplay_max_batch_games)
        bad_batch = capped["batch_id"]
        bad_payload = {
            "batch_id": bad_batch,
            "seed": capped["seed"],
            "games": 1,
            "data_gzip_b64": base64.b64encode(
                gzip.compress(b"not a position line\n", mtime=0)
            ).decode("ascii"),
        }
        response = self.client.post(
            "/api/selfplay/submit", json=bad_payload, headers=headers
        )
        self.assertEqual(response.status_code, 400)
        bad_row = self.db.selfplay_batch_by_id(bad_batch)
        assert bad_row is not None
        self.assertEqual(bad_row["status"], "failed")
        self.assertIn("line 1", bad_row["error"])

        lines = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3 | -12 | 1/2-1/2",
        ]
        payload = {
            "batch_id": batch_id,
            "seed": claim["seed"],
            "games": 5,
            "positions": 2,
            "duration_ms": 1234,
            "data_gzip_b64": base64.b64encode(
                gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
            ).decode("ascii"),
        }
        response = self.client.post(
            "/api/selfplay/submit", json=payload, headers=headers
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        accepted = response.get_json()
        self.assertFalse(accepted["replayed"])
        self.assertEqual(accepted["batch"]["positions"], 2)
        self.assertEqual(accepted["batch"]["added"], 2)
        self.assertEqual(accepted["batch"]["duplicates"], 0)
        self.assertEqual(accepted["dataset"]["positions"], 2)
        self.assertEqual(accepted["dataset"]["shards"], 1)
        self.assertEqual(accepted["dataset"]["version"], 1)

        response = self.client.post(
            "/api/selfplay/submit", json=payload, headers=headers
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["replayed"])
        self.assertEqual(self.db.get_selfplay_state()["positions"], 2)

        other = self.make_user("other_sp")
        self.db.create_worker_token(other["id"], "o", token_hash("other-sp-key"), 1.0)
        response = self.client.post(
            "/api/selfplay/claim", json={"games": 2}, headers=headers
        )
        third = response.get_json()
        foreign = {
            "batch_id": third["batch_id"],
            "seed": third["seed"],
            "games": 2,
            "data_gzip_b64": base64.b64encode(
                gzip.compress((lines[0] + "\n").encode(), mtime=0)
            ).decode("ascii"),
        }
        response = self.client.post(
            "/api/selfplay/submit", json=foreign,
            headers={"Authorization": "Bearer other-sp-key"},
        )
        self.assertEqual(response.status_code, 403)

        third_line = "8/p5p1/3k4/2n1r3/3KB3/2P5/P7/4R3 w - - 5 45 | 0 | 0-1"
        payload = {
            "batch_id": third["batch_id"],
            "seed": third["seed"],
            "games": 2,
            "data_gzip_b64": base64.b64encode(
                gzip.compress((("\n".join(lines + [third_line])) + "\n").encode(), mtime=0)
            ).decode("ascii"),
        }
        response = self.client.post(
            "/api/selfplay/submit", json=payload, headers=headers
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        second = response.get_json()
        self.assertEqual(second["batch"]["positions"], 3)
        self.assertEqual(second["batch"]["added"], 1)
        self.assertEqual(second["batch"]["duplicates"], 2)
        self.assertEqual(second["dataset"]["positions"], 3)
        self.assertEqual(second["dataset"]["shards"], 2)
        self.assertEqual(second["dataset"]["version"], 2)

        manifest = self.client.get("/selfplay/manifest.json").get_json()
        self.assertEqual(manifest["positions"], 3)
        self.assertEqual(manifest["shards_count"], 2)
        self.assertEqual(manifest["format_version"], 3)
        self.assertEqual(manifest["bytes"], manifest["axcp_bytes"])
        self.assertNotIn("shards", manifest)
        self.assertNotIn("legacy_shard_pages", manifest)
        self.assertNotIn("download_url", manifest)
        self.assertNotIn("binary_download_url", manifest)
        self.assertNotIn("binary_format", manifest)
        self.assertEqual(len(manifest["dataset_sha256"]), 64)
        self.assertNotIn("publish_dir", manifest)
        self.assertEqual(manifest["contributors_total"], 1)
        self.assertEqual(
            self.client.get("/selfplay/contributors.json").status_code,
            200,
        )
        self.assertEqual(manifest["axcp_format"], "axcp")
        self.assertEqual(manifest["axcp_schema_id"], 4)
        self.assertEqual(manifest["axcp_positions"], 3)
        self.assertEqual(manifest["axcp_shards_count"], 2)
        self.assertEqual(
            manifest["axcp_manifest_url"],
            "https://files.example/arsenic-dataset/axcp/manifest.json",
        )
        axcp_manifest = self.client.get("/selfplay/axcp/manifest.json").get_json()
        self.assertEqual(axcp_manifest["format"], "axcp")
        self.assertEqual(axcp_manifest["version"], 2)
        self.assertEqual(axcp_manifest["positions"], 3)
        self.assertNotIn("shards", axcp_manifest)
        self.assertEqual(len(axcp_manifest["shard_pages"]), 1)
        axcp_page = self.client.get(
            "/selfplay/axcp/index/shard-page-000001.json"
        ).get_json()
        axcp_shards = axcp_page["shards"]
        self.assertEqual(len(axcp_shards), 2)
        self.assertEqual(axcp_shards[0]["file"], "shards/shard-000001.axcp")
        self.assertEqual(
            self.client.get("/selfplay/axcp/shards/shard-000001.axcp").status_code,
            200,
        )
        axcp_model = axcp_manifest["models"][0]
        self.assertEqual(
            self.client.get(
                f"/selfplay/axcp/models/{axcp_model['file'].split('/')[-1]}"
            ).status_code,
            200,
        )
        self.assertTrue(
            (self.config.selfplay_publish_dir / "axcp" / "manifest.json").is_file()
        )
        self.assertTrue(
            (self.config.selfplay_publish_dir / "axcp" / axcp_shards[1]["file"]).is_file()
        )
        axcp_root = self.config.selfplay_publish_dir / "axcp"
        existing_shard = axcp_root / axcp_shards[0]["file"]
        before_mtime = existing_shard.stat().st_mtime_ns
        broken_manifest = dict(axcp_manifest)
        broken_manifest["positions"] = 0
        (axcp_root / "manifest.json").write_text(
            json.dumps(broken_manifest), encoding="utf-8"
        )
        self.service._backfill_selfplay_axcp()
        self.assertEqual(existing_shard.stat().st_mtime_ns, before_mtime)
        (axcp_root / "manifest.json").write_text(
            json.dumps(axcp_manifest), encoding="utf-8"
        )
        import subprocess as _sp
        verify = _sp.run(
            [
                str(self.service._selfplay_axcp_binary()),
                "verify",
                "--dataset",
                str(self.config.selfplay_publish_dir / "axcp"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)
        self.assertIn("verified", verify.stdout)
        published = self.config.selfplay_publish_dir
        saved_manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(saved_manifest["positions"], 3)
        self.assertEqual(saved_manifest["version"], 2)
        self.assertFalse((published / "arsenic-selfplay.txt.gz").exists())
        self.assertFalse((published / "arsenic-selfplay.data.gz").exists())
        self.assertFalse((published / "shards").exists())
        self.assertFalse((published / "index" / "legacy").exists())
        self.assertEqual(self.client.get("/selfplay/arsenic-selfplay.txt.gz").status_code, 404)
        self.assertEqual(self.client.get(f"/selfplay/shards/{batch_id}.txt.gz").status_code, 404)
        self.assertEqual(self.client.get("/selfplay/arsenic-selfplay.data.gz").status_code, 404)
        self.assertEqual(self.client.get(f"/selfplay/shards/{batch_id}.data.gz").status_code, 404)

        admin_page = admin.get("/admin/selfplay")
        self.assertEqual(admin_page.status_code, 200)
        self.assertIn(b"Self-play dataset", admin_page.data)
        self.assertIn(b"contributor", admin_page.data)
        public_page = self.client.get("/selfplay")
        self.assertEqual(public_page.status_code, 200)
        self.assertIn(b"/selfplay/axcp/shards/shard-000001.axcp", public_page.data)

        account_client = self.app.test_client()
        self.login(account_client, "contributor")
        account_page = account_client.get("/account")
        self.assertEqual(account_page.status_code, 200)
        self.assertIn(b"My self-play contributions", account_page.data)
        self.assertIn(b"contributor", account_page.data)

    def test_selfplay_quality_metrics_storage_api_and_ui(self) -> None:
        import base64
        import gzip
        import math
        from unittest import mock

        from ttest import selfplay_quality as quality_module
        from ttest.auth import token_hash

        admin = self.make_admin_client()
        user = self.make_user("quality_user")
        raw_key = "ttw_quality_key"
        self.db.create_worker_token(user["id"], "q", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}

        def fake_publish(
            batch_id: int,
            lines: list[str],
            provenance: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            return {
                "file": f"shards/shard-{batch_id:06d}.axcp",
                "sha256": "a" * 64,
                "bytes": len(lines) * 120,
                "positions": len(lines),
                "shards": 1,
            }

        first_claim = self.client.post(
            "/api/selfplay/claim",
            json={"games": 5, "worker_name": "box-a", "worker_threads": 8,
                  "cpu_model": "Test CPU"},
            headers=headers,
        ).get_json()
        lines = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 | 29999 | 1-0",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1 | -29999 | 0-1",
            "8/p5p1/3k4/2n1r3/3KB3/2P5/P7/4R3 w - - 5 45 | 0 | 0.25",
        ]
        payload = {
            "batch_id": first_claim["batch_id"],
            "seed": first_claim["seed"],
            "games": 5,
            "duration_ms": 4321,
            "worker_name": "box-a",
            "worker_version": "9.9",
            "worker_threads": 8,
            "cpu_model": "Test CPU",
            "data_gzip_b64": base64.b64encode(
                gzip.compress(
                    ("\n".join(lines + [lines[0]]) + "\n").encode(), mtime=0
                )
            ).decode("ascii"),
        }
        with mock.patch.object(
            self.service, "_write_selfplay_axcp_batch", side_effect=fake_publish
        ):
            response = self.client.post(
                "/api/selfplay/submit", json=payload, headers=headers
            )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        accepted = response.get_json()
        batch = accepted["batch"]
        self.assertEqual(batch["positions"], 3)
        self.assertEqual(batch["added"], 3)
        self.assertEqual(batch["board_duplicate_groups"], 1)
        self.assertEqual(batch["board_duplicate_lines"], 1)
        self.assertEqual(batch["board_conflict_groups"], 1)
        quality = batch["quality"]
        self.assertEqual(quality["positions"], 3)
        self.assertEqual(quality["score"]["mean"], 10008.0)
        self.assertEqual(quality["score"]["abs_mean"], 10008.0)
        self.assertEqual(quality["score"]["min"], 0)
        self.assertEqual(quality["score"]["max"], 29999)
        self.assertEqual(quality["score"]["thresholds"]["400"], 1)
        self.assertEqual(quality["score"]["thresholds"]["10000"], 1)
        self.assertEqual(quality["score"]["percentiles"]["p50"], 25)
        self.assertEqual(quality["score"]["percentiles"]["p75"], 29999)
        self.assertEqual(quality["clip"]["count"], 1)
        self.assertEqual(quality["clip"]["positive"], 1)
        self.assertEqual(quality["clip"]["negative"], 0)
        self.assertEqual(quality["clip"]["rate"], 1 / 3)
        self.assertEqual(quality["clip"]["raw_max_abs"], 29999)
        self.assertEqual(quality["results"]["white_win"], 2)
        self.assertEqual(quality["results"]["black_win"], 0)
        self.assertEqual(quality["results"]["draw"], 0)
        self.assertEqual(quality["results"]["numeric"], 1)
        self.assertEqual(quality["results"]["mean"], 0.75)
        expected = lambda score: 1.0 / (1.0 + math.exp(-score / 400.0))
        brier = (
            (expected(25) - 1.0) ** 2
            + (expected(29999) - 1.0) ** 2
            + (expected(0) - 0.25) ** 2
        ) / 3.0
        self.assertAlmostEqual(quality["calibration"]["brier"], brier, places=6)
        self.assertGreater(quality["calibration"]["log_loss"], 0.0)
        self.assertEqual(quality["pieces"]["mean"], 16.0)
        self.assertEqual(quality["pieces"]["min"], 6)
        self.assertEqual(quality["pieces"]["max"], 32)
        self.assertAlmostEqual(quality["pieces"]["le16_rate"], 2 / 3)
        self.assertAlmostEqual(quality["pieces"]["ge28_rate"], 1 / 3)
        self.assertEqual(quality["pieces"]["histogram"][6], 1)
        self.assertEqual(quality["pieces"]["histogram"][10], 1)
        self.assertEqual(quality["pieces"]["histogram"][32], 1)
        self.assertEqual(quality["material"]["total_sum"], 12050)
        self.assertAlmostEqual(quality["material"]["diff_mean"], 10 / 3)
        self.assertAlmostEqual(quality["material"]["abs_diff_mean"], 10 / 3)
        self.assertEqual(quality["material"]["min_total"], 2000)
        self.assertEqual(quality["material"]["max_total"], 8000)
        self.assertEqual(quality["board_duplicates"]["unique_boards"], 3)
        self.assertEqual(quality["board_duplicates"]["duplicate_records"], 0)
        self.assertEqual(quality["board_duplicates"]["duplicate_groups"], 0)
        self.assertEqual(quality["board_duplicates"]["conflict_groups"], 0)
        self.assertEqual(quality["board_duplicates"]["duplicate_rate"], 0.0)
        self.assertEqual(quality["provenance"]["worker"]["name"], "box-a")
        self.assertEqual(quality["provenance"]["worker"]["version"], "9.9")
        self.assertEqual(quality["provenance"]["worker"]["threads"], 8)
        self.assertEqual(quality["provenance"]["recipe"]["depth"], 4)
        self.assertIn("openings_sha256", quality["provenance"])

        stored = self.db.selfplay_batch_by_id(first_claim["batch_id"])
        assert stored is not None
        self.assertTrue(stored["quality_json"])
        self.assertEqual(
            quality_module.parse_quality_json(stored["quality_json"])["positions"],
            3,
        )

        second_claim = self.client.post(
            "/api/selfplay/claim",
            json={"games": 1, "worker_name": "box-b", "worker_threads": 2},
            headers=headers,
        ).get_json()
        second_line = (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 10 | 1/2-1/2"
        )
        second_payload = {
            "batch_id": second_claim["batch_id"],
            "seed": second_claim["seed"],
            "games": 1,
            "worker_name": "box-b",
            "worker_version": "9.9",
            "worker_threads": 2,
            "data_gzip_b64": base64.b64encode(
                gzip.compress((second_line + "\n").encode(), mtime=0)
            ).decode("ascii"),
        }
        with mock.patch.object(
            self.service, "_write_selfplay_axcp_batch", side_effect=fake_publish
        ):
            response = self.client.post(
                "/api/selfplay/submit", json=second_payload, headers=headers
            )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))

        manifest = self.client.get("/selfplay/manifest.json").get_json()
        self.assertEqual(manifest["quality"]["covered_batches"], 2)
        self.assertEqual(manifest["quality"]["covered_positions"], 4)
        self.assertAlmostEqual(manifest["quality"]["score_mean"], 7508.5)
        self.assertAlmostEqual(manifest["quality"]["clip_rate"], 0.25)
        self.assertEqual(
            manifest["quality_url"], "http://testserver/api/selfplay/quality"
        )
        self.assertNotIn("batches", manifest["quality"])
        self.assertNotIn("histogram", manifest["quality"])
        self.assertLess(len(json.dumps(manifest["quality"])), 2000)

        response = self.client.get("/api/selfplay/quality")
        self.assertEqual(response.status_code, 200)
        first_page = response.get_json()
        self.assertEqual(first_page["aggregate"]["positions"], 4)
        self.assertEqual(first_page["aggregate"]["batch_count"], 2)
        self.assertEqual(len(first_page["batches"]), 2)
        self.assertFalse(first_page["has_more"])
        self.assertIsNone(first_page["next_before_id"])
        newest = first_page["batches"][0]
        self.assertEqual(newest["id"], second_claim["batch_id"])
        self.assertEqual(newest["worker"]["name"], "box-b")
        self.assertEqual(newest["quality"]["score"]["mean"], 10.0)
        self.assertEqual(newest["recipe"]["depth"], 4)

        paged = self.client.get("/api/selfplay/quality?limit=1").get_json()
        self.assertEqual(len(paged["batches"]), 1)
        self.assertEqual(paged["batches"][0]["id"], second_claim["batch_id"])
        self.assertTrue(paged["has_more"])
        next_page = self.client.get(
            f"/api/selfplay/quality?limit=1&before_id={paged['next_before_id']}"
        ).get_json()
        self.assertEqual(next_page["batches"][0]["id"], first_claim["batch_id"])
        self.assertFalse(next_page["has_more"])
        self.assertIsNone(next_page["next_before_id"])
        self.assertEqual(
            self.client.get("/selfplay/quality.json").status_code, 200
        )
        status = self.client.get("/api/selfplay/status").get_json()
        self.assertEqual(status["quality"]["covered_positions"], 4)

        for bad_query in ("limit=0", "limit=101", "limit=abc", "before_id=x", "before_id=0"):
            self.assertEqual(
                self.client.get(f"/api/selfplay/quality?{bad_query}").status_code,
                400,
                bad_query,
            )

        admin_page = admin.get("/admin/selfplay")
        self.assertEqual(admin_page.status_code, 200)
        self.assertIn(b"Dataset quality", admin_page.data)
        self.assertIn(b"quality_user", admin_page.data)
        self.assertIn(b"Brier", admin_page.data)
        public_page = self.client.get("/selfplay")
        self.assertEqual(public_page.status_code, 200)
        self.assertIn(b"Dataset quality", public_page.data)
        self.assertIn(b"Brier", public_page.data)
        self.assertIn(b"/api/selfplay/quality", public_page.data)

        zero_acc = quality_module.QualityAccumulator()
        zero_acc.add(0, "draw", 0.5, "board-zero", 4, 0, 0)
        hundred_acc = quality_module.QualityAccumulator()
        hundred_acc.add(100, "draw", 0.5, "board-hundred", 4, 0, 0)
        merged_zero = quality_module.merge_quality_summaries(
            zero_acc.summary(), hundred_acc.summary()
        )
        self.assertEqual(merged_zero["score"]["min"], 0)
        self.assertEqual(merged_zero["score"]["max"], 100)
        self.assertEqual(merged_zero["material"]["min_total"], 0)
        self.assertEqual(merged_zero["material"]["max_total"], 0)

        with self.db.lock, self.db.conn:                                                     
            self.db.conn.execute(                                                            
                "UPDATE selfplay_batches SET quality_json = '{bad' WHERE id = ?",            
                (first_claim["batch_id"],),                                                  
            )
            self.db.conn.execute(
                "UPDATE selfplay_state SET quality_json = '{bad' WHERE id = 1"
            )
        corrupt = self.client.get("/api/selfplay/quality?limit=100").get_json()
        self.assertEqual(corrupt["aggregate"], {})
        entries = {entry["id"]: entry for entry in corrupt["batches"]}
        self.assertEqual(entries[first_claim["batch_id"]]["quality"], {})
        corrupt_row = self.db.selfplay_batch_by_id(first_claim["batch_id"])
        assert corrupt_row is not None
        self.assertEqual(corrupt_row["quality_json"], "{bad")

    def test_selfplay_quality_schema_migration(self) -> None:
        import sqlite3

        from ttest.db import Database
        from ttest.selfplay_quality import QualityAccumulator

        old_path = self.data_dir / "old-quality.sqlite3"
        conn = sqlite3.connect(str(old_path))
        conn.executescript(
            """
            CREATE TABLE selfplay_state (
              id INTEGER PRIMARY KEY CHECK (id = 1),
              version INTEGER NOT NULL DEFAULT 0,
              positions INTEGER NOT NULL DEFAULT 0,
              bytes INTEGER NOT NULL DEFAULT 0,
              shards INTEGER NOT NULL DEFAULT 0,
              batches INTEGER NOT NULL DEFAULT 0,
              games INTEGER NOT NULL DEFAULT 0,
              duplicates INTEGER NOT NULL DEFAULT 0,
              next_seed INTEGER NOT NULL DEFAULT 1,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
            );
            CREATE TABLE selfplay_batches (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER NOT NULL,
              username TEXT NOT NULL,
              seed INTEGER NOT NULL,
              games INTEGER NOT NULL DEFAULT 0,
              positions INTEGER NOT NULL DEFAULT 0,
              added INTEGER NOT NULL DEFAULT 0,
              duplicates INTEGER NOT NULL DEFAULT 0,
              bytes INTEGER NOT NULL DEFAULT 0,
              shard_path TEXT NOT NULL DEFAULT '',
              shard_sha256 TEXT NOT NULL DEFAULT '',
              binary_path TEXT NOT NULL DEFAULT '',
              binary_sha256 TEXT NOT NULL DEFAULT '',
              binary_bytes INTEGER NOT NULL DEFAULT 0,
              recipe_json TEXT NOT NULL DEFAULT '',
              openings_sha256 TEXT NOT NULL DEFAULT '',
              worker_version TEXT NOT NULL DEFAULT '',
              status TEXT NOT NULL DEFAULT 'claimed',
              duration_ms INTEGER NOT NULL DEFAULT 0,
              worker_name TEXT NOT NULL DEFAULT '',
              worker_threads INTEGER NOT NULL DEFAULT 0,
              cpu_model TEXT NOT NULL DEFAULT '',
              error TEXT NOT NULL DEFAULT '',
              created_at REAL NOT NULL,
              completed_at REAL
            );
            INSERT INTO selfplay_state(
              id, version, positions, bytes, shards, batches, games, duplicates,
              next_seed, created_at, updated_at
            ) VALUES (1, 1, 5, 120, 1, 1, 2, 0, 3, 1, 2);
            INSERT INTO selfplay_batches(
              user_id, username, seed, games, positions, added, duplicates, bytes,
              shard_path, shard_sha256, status, created_at, completed_at
            ) VALUES (
              1, 'legacy', 1, 2, 5, 5, 0, 120, 'axcp/shards/shard-000001.axcp',
              'abc', 'accepted', 1, 2
            );
            """
        )
        conn.commit()
        conn.close()

        migrated = Database(old_path)
        try:
            for table in ("selfplay_state", "selfplay_batches"):
                columns = {
                    row["name"]
                    for row in migrated.conn.execute(f"PRAGMA table_info({table})")
                }
                self.assertIn("quality_json", columns, table)
            legacy = migrated.selfplay_batch_by_id(1)
            assert legacy is not None
            self.assertEqual(legacy["username"], "legacy")
            self.assertEqual(legacy["quality_json"], "")
            state = migrated.get_selfplay_state()
            self.assertEqual(state["quality_json"], "")
            rows, has_more = migrated.selfplay_quality_batches()
            self.assertEqual(rows, [])
            self.assertFalse(has_more)

            batch = migrated.claim_selfplay_batch(1, "new", 1, 10.0)
            accumulator = QualityAccumulator()
            accumulator.add(
                score=50, result_kind="white_win", result_value=1.0,
                board_key="8/8/8/8/8/8/8/K6k w", pieces=4,
                material_total=0, material_diff=0,
            )
            quality = accumulator.summary()
            merged = migrated.accept_selfplay_batch(
                batch_id=int(batch["id"]),
                keys=["k1"], positions=1, added=1, duplicates=0, raw_bytes=20,
                shard_path="axcp/shards/shard-000002.axcp",
                shard_sha256="def", recipe_json="{}", openings_sha256="",
                worker_version="", games=1, duration_ms=1, worker_name="",
                worker_threads=1, cpu_model="", now=11.0,
                quality_json=json.dumps(quality),
            )
            self.assertEqual(merged["positions"], 6)
            self.assertEqual(merged["batches"], 2)
            aggregate = json.loads(merged["quality_json"])
            self.assertEqual(aggregate["positions"], 1)
            self.assertEqual(aggregate["batch_count"], 1)
            old_row = migrated.selfplay_batch_by_id(1)
            assert old_row is not None
            self.assertEqual(old_row["quality_json"], "")
            quality_rows, _ = migrated.selfplay_quality_batches()
            self.assertEqual(len(quality_rows), 1)
            self.assertEqual(int(quality_rows[0]["id"]), int(batch["id"]))
        finally:
            migrated.close()

    def test_selfplay_index_pages_and_axcp_manifest_migration(self) -> None:
        from unittest import mock

        from ttest import service as service_module

        axcp_root = self.config.selfplay_publish_dir / "axcp"
        axcp_root.mkdir(parents=True, exist_ok=True)
        model_sha = "a" * 64
        axcp_entries = [
            {
                "file": f"shards/shard-{index:06d}.axcp",
                "sha256": f"{index:064x}",
                "bytes": 100 * index,
                "positions": index,
                "frames": 1,
                "shard_id": f"{index:016x}",
                "model": model_sha,
            }
            for index in range(1, 4)
        ]
        manifest_path = axcp_root / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "format": "axcp",
                "version": 1,
                "schema_id": 2,
                "models": [
                    {
                        "file": f"models/{model_sha}.axcpm",
                        "sha256": model_sha,
                        "bytes": 195664,
                    }
                ],
                "shards": axcp_entries,
                "positions": 6,
            }),
            encoding="utf-8",
        )
        with mock.patch.object(service_module, "SELFPLAY_INDEX_PAGE_SIZE", 2):
            migrated = self.service._migrate_selfplay_axcp_manifest()
            assert migrated is not None
            self.assertEqual(migrated["version"], 2)
            self.assertEqual(migrated["positions"], 6)
            self.assertEqual(len(migrated["shard_pages"]), 2)
            self.assertEqual(
                [page["shards"] for page in migrated["shard_pages"]],
                [2, 1],
            )
            first_page = axcp_root / "index" / "shard-page-000001.json"
            self.assertTrue(first_page.is_file())
            first_mtime = first_page.stat().st_mtime_ns
            self.service._migrate_selfplay_axcp_manifest()
            self.assertEqual(first_page.stat().st_mtime_ns, first_mtime)
            page = json.loads(first_page.read_text(encoding="utf-8"))
            self.assertEqual(page["format"], "axcp-shard-page")
            self.assertEqual(page["positions"], 3)

    def test_selfplay_axcp_manifest_adds_provenance(self) -> None:
        import time

        axcp_root = self.config.selfplay_publish_dir / "axcp"
        axcp_root.mkdir(parents=True, exist_ok=True)
        user = self.make_user("prov_user")
        batch = self.db.claim_selfplay_batch(
            int(user["id"]), "prov_user", 1, 50.0
        )
        batch_id = int(batch["id"])
        self.db.accept_selfplay_batch(
            batch_id=batch_id,
            keys=[],
            positions=1,
            added=1,
            duplicates=0,
            raw_bytes=10,
            shard_path=f"axcp/shards/shard-{batch_id:06d}.axcp",
            shard_sha256="d" * 64,
            games=1,
            duration_ms=5,
            worker_name="box",
            worker_threads=2,
            cpu_model="cpu",
            now=123.5,
            recipe_json='{"depth":4,"label_depth":6}',
            openings_sha256="c" * 64,
            worker_version="1.7",
        )
        schema_id = 2
        model_sha = "a" * 64
        shard_entry = {
            "file": f"shards/shard-{batch_id:06d}.axcp",
            "sha256": "d" * 64,
            "bytes": 100,
            "positions": 1,
            "frames": 1,
            "shard_id": f"{batch_id:016x}",
            "model": model_sha,
        }
        page_payload = {
            "format": "axcp-shard-page",
            "version": 1,
            "schema_id": schema_id,
            "shards": [shard_entry],
            "positions": 1,
        }
        page_text = json.dumps(page_payload, separators=(",", ":"), sort_keys=True) + "\n"
        page_bytes = page_text.encode("utf-8")
        page_path = axcp_root / "index" / "shard-page-000001.json"
        page_path.parent.mkdir(parents=True, exist_ok=True)
        page_path.write_bytes(page_bytes)
        manifest = {
            "format": "axcp",
            "version": 2,
            "schema_id": schema_id,
            "models": [
                {
                    "file": f"models/{model_sha}.axcpm",
                    "sha256": model_sha,
                    "bytes": 195664,
                }
            ],
            "shard_pages": [
                {
                    "file": "index/shard-page-000001.json",
                    "sha256": hashlib.sha256(page_bytes).hexdigest(),
                    "bytes": len(page_bytes),
                    "shards": 1,
                    "positions": 1,
                }
            ],
            "positions": 1,
        }
        manifest_path = axcp_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        migrated = self.service._migrate_selfplay_axcp_manifest()
        assert migrated is not None
        page = json.loads(page_path.read_text(encoding="utf-8"))
        entry = page["shards"][0]
        self.assertEqual(entry["contributor"], "prov_user")
        self.assertEqual(entry["worker_version"], "1.7")
        self.assertEqual(entry["openings_sha256"], "c" * 64)
        self.assertEqual(
            entry["recipe_sha256"],
            hashlib.sha256(b'{"depth":4,"label_depth":6}').hexdigest(),
        )
        self.assertEqual(entry["created_at"], 123.5)
        updated_page_bytes = page_path.read_bytes()
        descriptor = migrated["shard_pages"][0]
        self.assertEqual(descriptor["bytes"], len(updated_page_bytes))
        self.assertEqual(
            descriptor["sha256"], hashlib.sha256(updated_page_bytes).hexdigest()
        )
        before_mtime = page_path.stat().st_mtime_ns
        time.sleep(0.01)
        again = self.service._migrate_selfplay_axcp_manifest()
        assert again is not None
        self.assertEqual(page_path.stat().st_mtime_ns, before_mtime)
        self.assertEqual(again["shard_pages"], migrated["shard_pages"])

    def test_selfplay_validation_claims_and_retry_semantics(self) -> None:
        import base64
        import gzip
        import time
        from unittest import mock

        from ttest import selfplay as sp
        from ttest.auth import token_hash

        rejected = [
            "8/8/8/8/8/8/8/PPPPPPPP w - - 0 1 | 0 | 1-0",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 999999999999999999999 | 1-0",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.123456",
            "4k3/8/8/8/8/8/8/4RK2 w - - 0 1 | 0 | 1-0",
            "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1 | 0 | 1-0",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 3 | 0 | 1-0",
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1 | 0 | 1-0",
            "P7/8/8/8/8/8/8/K6k w - - 0 1 | 0 | 1-0",
        ]
        for line in rejected:
            with self.assertRaises(sp.PositionFormatError, msg=line):
                sp.parse_position_line(line)
        legal_check = "4r1k1/8/8/8/8/8/8/4K3 w - - 0 1 | 0 | 1-0"
        sp.parse_position_line(legal_check)
        key_a, _ = sp.parse_position_line(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 | 0 | 1-0"
        )
        key_b, _ = sp.parse_position_line(
            "r3k2r/8/8/8/8/8/8/R3K2R w QKkq - 0 1 | 0 | 1-0"
        )
        self.assertEqual(key_a, key_b)
        with self.assertRaises(sp.PositionFormatError):
            sp.parse_submission_text(
                "\n".join([
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 1-0",
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 0 | 1-0",
                ]),
                max_positions=1,
            )

        user = self.make_user("sp_valid")
        raw_key = "ttw_sp_valid"
        self.db.create_worker_token(user["id"], "sp", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}
        first_line = (
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0"
        )
        compressed = base64.b64encode(
            gzip.compress((first_line + "\n").encode(), mtime=0)
        ).decode("ascii")

        claim = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        ).get_json()
        bad_seed = self.client.post(
            "/api/selfplay/submit",
            json={
                "batch_id": claim["batch_id"], "seed": "abc",
                "games": 1, "data_gzip_b64": compressed,
            },
            headers=headers,
        )
        self.assertEqual(bad_seed.status_code, 400)
        row = self.db.selfplay_batch_by_id(claim["batch_id"])
        assert row is not None
        self.assertEqual(row["status"], "failed")
        status = self.client.get("/api/selfplay/worker-status", headers=headers)
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.get_json()["username"], "sp_valid")

        self.config.selfplay_max_positions = 2
        claim = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        ).get_json()
        lines = [
            first_line,
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3 | -12 | 1/2-1/2",
            "8/p5p1/3k4/2n1r3/3KB3/2P5/P7/4R3 w - - 5 45 | 0 | 0-1",
        ]
        too_many = self.client.post(
            "/api/selfplay/submit",
            json={
                "batch_id": claim["batch_id"], "seed": claim["seed"], "games": 1,
                "data_gzip_b64": base64.b64encode(
                    gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
                ).decode("ascii"),
            },
            headers=headers,
        )
        self.assertEqual(too_many.status_code, 400)
        self.assertIn("maximum", too_many.get_json()["error"])
        self.config.selfplay_max_positions = 500000

        claim = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        ).get_json()
        with mock.patch.object(
            self.service, "_write_selfplay_axcp_batch", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                self.service.submit_selfplay_batch(
                    {
                        "batch_id": claim["batch_id"], "seed": claim["seed"], "games": 1,
                        "data_gzip_b64": compressed,
                    },
                    user, "127.0.0.1",
                )
        row = self.db.selfplay_batch_by_id(claim["batch_id"])
        assert row is not None
        self.assertEqual(row["status"], "claimed")
        submitted = self.client.post(
            "/api/selfplay/submit",
            json={
                "batch_id": claim["batch_id"], "seed": claim["seed"], "games": 1,
                "data_gzip_b64": compressed,
            },
            headers=headers,
        )
        self.assertEqual(submitted.status_code, 201, submitted.get_data(as_text=True))
        shard = (
            self.config.selfplay_publish_dir
            / "axcp"
            / "shards"
            / f"shard-{claim['batch_id']:06d}.axcp"
        )
        self.assertTrue(shard.is_file())
        self.assertFalse((self.config.selfplay_publish_dir / "shards").exists())

        self.config.selfplay_claim_ttl = 60
        claimed_ids = []
        for _ in range(4):
            response = self.client.post(
                "/api/selfplay/claim", json={"games": 1}, headers=headers
            )
            self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
            claimed_ids.append(response.get_json()["batch_id"])
        quota = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        )
        self.assertEqual(quota.status_code, 429)
        with self.db.lock, self.db.conn:
            self.db.conn.execute(
                "UPDATE selfplay_batches SET created_at = ? WHERE id = ?",
                (time.time() - 3600, claimed_ids[0]),
            )
        after_expiry = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        )
        self.assertEqual(after_expiry.status_code, 201)
        expired = self.db.selfplay_batch_by_id(claimed_ids[0])
        assert expired is not None
        self.assertEqual(expired["status"], "expired")

    def test_selfplay_board_level_dedup_metrics(self) -> None:
        import base64
        import gzip

        from ttest import selfplay as sp
        from ttest.auth import token_hash

        line_first = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 | 12 | 1-0"
        line_castling = "r3k2r/8/8/8/8/8/8/R3K2R w KQ - 5 12 | -40 | 0-1"
        line_other = "4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1 | 7 | 1/2-1/2"
        self.assertEqual(
            sp.nnue_board_key("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
            sp.nnue_board_key("r3k2r/8/8/8/8/8/8/R3K2R w KQ - 5 12"),
        )
        self.assertEqual(
            sp.nnue_board_key("4k3/8/8/3p4/8/8/4P3/4K3 w KQkq e3 12 34"),
            sp.nnue_board_key("4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1"),
        )
        parsed, stats = sp.parse_submission_text_with_stats(
            "\n".join([line_first, line_castling, line_other])
        )
        self.assertEqual(len(parsed), 2)
        self.assertEqual(stats["board_duplicate_groups"], 1)
        self.assertEqual(stats["board_duplicate_lines"], 1)
        self.assertEqual(stats["board_conflict_groups"], 1)

        user = self.make_user("sp_board")
        raw_key = "ttw_sp_board"
        self.db.create_worker_token(user["id"], "sp", token_hash(raw_key), 1.0)
        headers = {"Authorization": f"Bearer {raw_key}"}
        claim = self.client.post(
            "/api/selfplay/claim", json={"games": 1}, headers=headers
        ).get_json()
        payload = {
            "batch_id": claim["batch_id"],
            "seed": claim["seed"],
            "games": 1,
            "worker_version": "1.7",
            "data_gzip_b64": base64.b64encode(
                gzip.compress(
                    ("\n".join([line_first, line_castling, line_other]) + "\n").encode(),
                    mtime=0,
                )
            ).decode("ascii"),
        }
        response = self.client.post(
            "/api/selfplay/submit", json=payload, headers=headers
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        accepted = response.get_json()
        self.assertEqual(accepted["batch"]["positions"], 2)
        self.assertEqual(accepted["batch"]["added"], 2)
        self.assertEqual(accepted["batch"]["duplicates"], 0)
        self.assertEqual(accepted["batch"]["board_duplicate_groups"], 1)
        self.assertEqual(accepted["batch"]["board_duplicate_lines"], 1)
        self.assertEqual(accepted["batch"]["board_conflict_groups"], 1)
        row = self.db.selfplay_batch_by_id(claim["batch_id"])
        assert row is not None
        self.assertEqual(row["board_duplicate_groups"], 1)
        self.assertEqual(row["board_duplicate_lines"], 1)
        self.assertEqual(row["board_conflict_groups"], 1)
        self.assertEqual(self.db.get_selfplay_state()["positions"], 2)
        page = self.client.get(
            "/selfplay/axcp/index/shard-page-000001.json"
        ).get_json()
        entry = page["shards"][0]
        self.assertEqual(entry["contributor"], "sp_board")
        self.assertEqual(entry["worker_version"], "1.7")
        self.assertEqual(len(entry["recipe_sha256"]), 64)
        self.assertEqual(len(entry["openings_sha256"]), 64)
        self.assertGreater(entry["created_at"], 0.0)

    def test_selfplay_incremental_shards_and_binary_download_helper(self) -> None:
        import gzip
        import http.server
        import subprocess
        import threading

        all_lines = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25 | 1-0",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3 | -12 | 1/2-1/2",
            "8/p5p1/3k4/2n1r3/3KB3/2P5/P7/4R3 w - - 5 45 | 0 | 0-1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 10 | 1/2-1/2",
        ]
        shard_lines = [all_lines[:2], all_lines[2:3], all_lines[3:4]]
        with tempfile.TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            files: dict[str, bytes] = {}
            axcp_model = b"AXCPMODEL-TEST"
            axcp_model_sha = hashlib.sha256(axcp_model).hexdigest()
            axcp_model_rel = f"models/{axcp_model_sha}.axcpm"
            files["/axcp/" + axcp_model_rel] = axcp_model
            axcp_entries: list[dict[str, Any]] = []
            for batch_id, lines in enumerate(shard_lines, 1):
                blob = f"axcp-shard-{batch_id}".encode()
                relative = f"shards/shard-{batch_id:06d}.axcp"
                files["/axcp/" + relative] = blob
                axcp_entries.append({
                    "file": relative,
                    "sha256": hashlib.sha256(blob).hexdigest(),
                    "bytes": len(blob),
                    "positions": len(lines),
                    "frames": 1,
                    "shard_id": f"{batch_id:016x}",
                    "model": axcp_model_sha,
                })

            def make_axcp_page(count: int) -> bytes:
                selected = axcp_entries[:count]
                payload = {
                    "format": "axcp-shard-page",
                    "version": 1,
                    "schema_id": 2,
                    "shards": selected,
                    "positions": sum(item["positions"] for item in selected),
                }
                return (
                    json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
                ).encode()

            def make_axcp_manifest(count: int) -> dict[str, Any]:
                selected = axcp_entries[:count]
                positions = sum(item["positions"] for item in selected)
                pages: list[dict[str, Any]] = []
                if count:
                    blob = make_axcp_page(count)
                    pages.append({
                        "file": "index/shard-page-000001.json",
                        "sha256": hashlib.sha256(blob).hexdigest(),
                        "bytes": len(blob),
                        "shards": count,
                        "positions": positions,
                    })
                return {
                    "format": "axcp",
                    "version": 2,
                    "schema_id": 2,
                    "models": [
                        {
                            "file": axcp_model_rel,
                            "sha256": axcp_model_sha,
                            "bytes": len(axcp_model),
                        }
                    ],
                    "shard_pages": pages,
                    "positions": positions,
                }

            base_url = ""

            def make_manifest(count: int) -> dict[str, Any]:
                selected = axcp_entries[:count]
                positions = sum(item["positions"] for item in selected)
                axcp_bytes = sum(item["bytes"] for item in selected)
                return {
                    "format": "ARSELFPLAY",
                    "format_version": 3,
                    "version": count,
                    "positions": positions,
                    "bytes": axcp_bytes,
                    "shards_count": count,
                    "batches": count,
                    "games": count,
                    "duplicates": 0,
                    "created_at": 1.0,
                    "updated_at": 2.0,
                    "axcp_format": "axcp",
                    "axcp_format_version": 2,
                    "axcp_schema_id": 2,
                    "axcp_positions": positions,
                    "axcp_bytes": axcp_bytes,
                    "axcp_shards_count": count,
                    "axcp_manifest_url": base_url + "/axcp/manifest.json",
                    "axcp_models": [
                        {
                            "file": axcp_model_rel,
                            "sha256": axcp_model_sha,
                            "bytes": len(axcp_model),
                            "url": base_url + "/axcp/" + axcp_model_rel,
                        }
                    ],
                }

            current_manifest: dict[str, Any] = {}
            requests: list[str] = []

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    requests.append(self.path)
                    count = int(current_manifest.get("version", 0))
                    if self.path == "/selfplay/manifest.json":
                        blob = json.dumps(current_manifest).encode()
                    elif self.path == "/axcp/manifest.json":
                        blob = json.dumps(make_axcp_manifest(count)).encode()
                    elif self.path == "/axcp/index/shard-page-000001.json":
                        blob = make_axcp_page(count)
                    else:
                        blob = files.get(self.path)
                        if blob is None:
                            self.send_error(404)
                            return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

                def log_message(self, *args: Any) -> None:
                    pass

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            base_url = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            helper = str(ROOT / "tools" / "nnue" / "arsenic_nnue.py")

            def run_helper(*args: str) -> subprocess.CompletedProcess[str]:
                result = subprocess.run(
                    [sys.executable, helper, "dataset", "--server", base_url, *args],
                    capture_output=True, text=True, timeout=60,
                )
                if result.returncode != 0:
                    self.fail(f"helper failed: {result.stdout}\n{result.stderr}")
                return result

            try:
                out_axcp = work / "public.axcp"
                state_axcp = work / "public-axcp.state.json"
                saved_axcp_manifest = work / "axcp-top-manifest.json"
                current_manifest = make_manifest(2)
                requests.clear()
                result = run_helper(
                    "--format", "axcp", "--incremental",
                    "--out", str(out_axcp), "--state", str(state_axcp),
                    "--manifest", str(saved_axcp_manifest),
                )
                self.assertEqual(
                    (out_axcp / axcp_model_rel).read_bytes(), axcp_model
                )
                self.assertEqual(
                    (out_axcp / "shards" / "shard-000001.axcp").read_bytes(),
                    b"axcp-shard-1",
                )
                self.assertEqual(
                    (out_axcp / "shards" / "shard-000002.axcp").read_bytes(),
                    b"axcp-shard-2",
                )
                self.assertFalse((out_axcp / "shards" / "shard-000003.axcp").exists())
                out_manifest = json.loads((out_axcp / "manifest.json").read_text())
                self.assertEqual(out_manifest["format"], "axcp")
                self.assertEqual(out_manifest["positions"], 3)
                self.assertEqual(len(out_manifest["shards"]), 2)
                self.assertEqual(out_manifest["shards"][0]["frames"], 1)
                self.assertEqual(len(out_manifest["models"]), 1)
                self.assertIn("/axcp/shards/shard-000001.axcp", requests)
                self.assertIn("/axcp/shards/shard-000002.axcp", requests)
                self.assertNotIn("/axcp/shards/shard-000003.axcp", requests)
                axcp_state = json.loads(state_axcp.read_text())
                self.assertEqual(axcp_state["format"], "axcp")
                self.assertEqual(len(axcp_state["shards"]), 2)
                self.assertEqual(
                    json.loads(saved_axcp_manifest.read_text())["version"], 2
                )

                current_manifest = make_manifest(3)
                requests.clear()
                result = run_helper(
                    "--format", "axcp", "--incremental",
                    "--out", str(out_axcp), "--state", str(state_axcp),
                )
                self.assertIn("appended 1 new AXCP shards", result.stdout)
                self.assertTrue(
                    (out_axcp / "shards" / "shard-000003.axcp").is_file()
                )
                self.assertIn("/axcp/shards/shard-000003.axcp", requests)
                self.assertNotIn("/axcp/shards/shard-000001.axcp", requests)
                self.assertNotIn("/axcp/models/" + axcp_model_sha + ".axcpm", requests)
                self.assertEqual(
                    json.loads((out_axcp / "manifest.json").read_text())["positions"],
                    4,
                )

                requests.clear()
                result = run_helper(
                    "--format", "axcp", "--incremental",
                    "--out", str(out_axcp), "--state", str(state_axcp),
                )
                self.assertIn("already up to date", result.stdout)
                self.assertFalse(
                    any(path.startswith("/axcp/shards/") for path in requests)
                )
                default_axcp = work / "default.axcp"
                requests.clear()
                result = run_helper("--out", str(default_axcp))
                self.assertTrue((default_axcp / "manifest.json").is_file())
                self.assertIn("/axcp/manifest.json", requests)
                self.assertIn("/axcp/shards/shard-000001.axcp", requests)
            finally:
                server.shutdown()
                server.server_close()

    def test_selfplay_axcp_only_migration_removes_legacy_files(self) -> None:
        import time

        from ttest.auth import token_hash

        user = self.make_user("legacy_migrate")
        self.db.create_worker_token(user["id"], "legacy", token_hash("legacy-key"), 1.0)
        now = time.time()
        batch = self.db.claim_selfplay_batch(int(user["id"]), "legacy_migrate", 1, now)
        batch_id = int(batch["id"])
        self.db.accept_selfplay_batch(
            batch_id=batch_id,
            keys=["legacy-key-1"],
            positions=1,
            added=1,
            duplicates=0,
            raw_bytes=10,
            shard_path="shards/shard-000001.txt.gz",
            shard_sha256="legacy-sha",
            games=1,
            duration_ms=0,
            worker_name="w",
            worker_threads=1,
            cpu_model="",
            now=now,
        )
        unrecoverable = self.db.claim_selfplay_batch(
            int(user["id"]), "legacy_migrate", 1, now + 1
        )
        unrecoverable_id = int(unrecoverable["id"])
        self.db.accept_selfplay_batch(
            batch_id=unrecoverable_id,
            keys=["legacy-key-2"],
            positions=2,
            added=2,
            duplicates=0,
            raw_bytes=20,
            shard_path=f"shards/shard-{unrecoverable_id:06d}.txt.gz",
            shard_sha256="legacy-sha-2",
            games=1,
            duration_ms=0,
            worker_name="w",
            worker_threads=1,
            cpu_model="",
            now=now + 1,
        )
        root = self.config.selfplay_publish_dir
        legacy_shard = root / "shards" / "shard-000001.txt.gz"
        legacy_shard.parent.mkdir(parents=True, exist_ok=True)
        legacy_shard.write_bytes(b"legacy")
        (root / "shards" / f"shard-{unrecoverable_id:06d}.txt.gz").write_bytes(b"")
        combined = root / "arsenic-selfplay.txt.gz"
        combined.write_bytes(b"combined")
        legacy_index = root / "index" / "legacy"
        legacy_index.mkdir(parents=True, exist_ok=True)
        (legacy_index / "shard-page-000001.json").write_text("{}", encoding="utf-8")

        # Without an AXCP manifest the migration keeps the legacy files.
        self.service._migrate_selfplay_to_axcp_only()
        self.assertTrue(legacy_shard.is_file())

        model_sha = "a" * 64
        axcp_root = root / "axcp"
        axcp_shard = axcp_root / "shards" / f"shard-{batch_id:06d}.axcp"
        axcp_shard.parent.mkdir(parents=True, exist_ok=True)
        axcp_shard.write_bytes(b"axcp")
        entry = {
            "file": f"shards/shard-{batch_id:06d}.axcp",
            "sha256": "b" * 64,
            "bytes": 4,
            "positions": 1,
            "frames": 1,
            "shard_id": f"{batch_id:016x}",
            "model": model_sha,
        }
        pages = self.service._write_axcp_shard_pages([entry], 2)
        (axcp_root / "manifest.json").write_text(
            json.dumps({
                "format": "axcp",
                "version": 2,
                "schema_id": 2,
                "models": [],
                "shard_pages": pages,
                "positions": 1,
                "shard_bytes": 4,
            }),
            encoding="utf-8",
        )
        self.service._migrate_selfplay_to_axcp_only()
        self.assertFalse(legacy_shard.exists())
        self.assertFalse(combined.exists())
        self.assertFalse(legacy_index.exists())
        row = self.db.selfplay_batch_by_id(batch_id)
        assert row is not None
        self.assertEqual(row["shard_path"], f"axcp/shards/shard-{batch_id:06d}.axcp")
        self.assertEqual(row["shard_sha256"], "b" * 64)
        self.assertEqual(row["binary_path"], "")
        self.assertEqual(int(row["binary_bytes"]), 0)
        self.assertTrue(axcp_shard.is_file())
        unrecoverable_row = self.db.selfplay_batch_by_id(unrecoverable_id)
        assert unrecoverable_row is not None
        self.assertEqual(unrecoverable_row["shard_path"], "")
        self.assertEqual(unrecoverable_row["binary_path"], "")

    def test_selfplay_worker_recipe_args_include_optional_labeling(self) -> None:
        from ttest import selfplay_worker

        default_args = selfplay_worker.datagen_recipe_args({})
        self.assertIn("--label-depth", default_args)
        self.assertNotIn("--label-nodes", default_args)
        self.assertNotIn("--label-endgame-depth", default_args)
        self.assertNotIn("--label-endgame-pieces", default_args)
        configured = selfplay_worker.datagen_recipe_args({
            "depth": 4,
            "label_depth": 6,
            "label_nodes": 200000,
            "label_endgame_depth": 8,
            "label_endgame_pieces": 16,
            "label_interval": 1,
            "positions_per_game": 32,
            "skip_plies": 8,
            "random_plies": 8,
            "random_move_permille": 20,
            "eval": "handcrafted",
        })
        self.assertIn("--label-nodes", configured)
        self.assertEqual(
            configured[configured.index("--label-nodes") + 1], "200000"
        )
        self.assertEqual(
            configured[configured.index("--label-endgame-depth") + 1], "8"
        )
        self.assertEqual(
            configured[configured.index("--label-endgame-pieces") + 1], "16"
        )

    def test_selfplay_worker_opening_book_detection(self) -> None:
        from ttest import selfplay_worker

        work = self.data_dir / "worker-books"
        work.mkdir()
        book = work / "komodo.bin"
        book.write_bytes(b"\x00" * 32)
        self.assertTrue(selfplay_worker.is_polyglot_book(book))
        self.assertEqual(selfplay_worker.validate_openings(book), "book")
        self.assertEqual(
            selfplay_worker.find_openings(str(book), "", "http://test", work),
            book.resolve(),
        )
        binary_name = work / "bookdata"
        binary_name.write_bytes(b"\x00" * 32)
        self.assertEqual(selfplay_worker.validate_openings(binary_name), "book")
        text = work / "openings.txt"
        text.write_text("e2e4 e7e5\n", encoding="utf-8")
        self.assertFalse(selfplay_worker.is_polyglot_book(text))
        self.assertEqual(selfplay_worker.validate_openings(text), "text")
        bad = work / "bad.bin"
        bad.write_bytes(b"\x00" * 15)
        with self.assertRaises(SystemExit):
            selfplay_worker.validate_openings(bad)

    def test_selfplay_worker_detects_unoptimized_datagen_build(self) -> None:
        import os
        from ttest import selfplay_worker

        work = self.data_dir / "worker-build"
        tree = work / "build"
        binary = work / "build" / "datagen" / "datagen"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"")
        ninja = tree / "build.ninja"
        ninja.write_text(
            "cxx = g++\n"
            "cxxflags = -std=c++23 -O0 -g3 -DDEBUG -fsanitize=address\n",
            encoding="utf-8",
        )
        self.assertFalse(selfplay_worker.datagen_build_optimized(binary))
        ninja.write_text(
            "cxx = g++\n"
            "cxxflags = -std=c++23 -O3 -DNDEBUG -march=native\n",
            encoding="utf-8",
        )
        self.assertTrue(selfplay_worker.datagen_build_optimized(binary))
        if os.name != "nt":
            binary.write_text(
                "#!/bin/sh\n"
                'echo "build_mode=debug sanitizers=0 native=0"\n',
                encoding="utf-8",
            )
            binary.chmod(0o755)
            self.assertFalse(selfplay_worker.datagen_build_optimized(binary))
            binary.write_text(
                "#!/bin/sh\n"
                'echo "build_mode=release sanitizers=1 native=1"\n',
                encoding="utf-8",
            )
            self.assertFalse(selfplay_worker.datagen_build_optimized(binary))
            binary.write_text(
                "#!/bin/sh\n"
                'echo "build_mode=release sanitizers=0 native=1"\n',
                encoding="utf-8",
            )
            self.assertTrue(selfplay_worker.datagen_build_optimized(binary))
        ninja.unlink()
        binary.write_bytes(b"")
        if os.name != "nt":
            binary.chmod(0o644)
        self.assertIsNone(selfplay_worker.datagen_build_optimized(binary))

    def test_selfplay_worker_uses_private_datagen_copy(self) -> None:
        import os
        from ttest import selfplay_worker

        work = self.data_dir / "worker-copy"
        work.mkdir(parents=True)
        source = work / "build" / "datagen" / "datagen"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"optimized-binary")
        if os.name != "nt":
            source.chmod(0o755)
        worker_dir = work / "work"
        worker_dir.mkdir()
        copy = selfplay_worker.worker_datagen_copy(source, worker_dir)
        self.assertEqual(copy, (worker_dir / source.name).resolve())
        self.assertEqual(copy.read_bytes(), b"optimized-binary")
        if os.name != "nt":
            self.assertTrue(os.access(copy, os.X_OK))
        source.write_bytes(b"debug-binary")
        if os.name != "nt":
            source.chmod(0o755)
        self.assertEqual(copy.read_bytes(), b"optimized-binary")

    def test_index_workers_guide_and_profile_pages(self) -> None:
        self.make_user("viewer")
        for path in ("/", "/?filter=active", "/?filter=finished", "/workers", "/worker", "/users/viewer"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
        response = self.client.get("/worker")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/worker.py", response.data)
        self.assertIn(b"https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/tools/match.py", response.data)
        worker, headers, admin = self.make_worker_ready("builder")
        response = self.client.get("/workers")
        self.assertIn(b"builder", response.data)
        response = self.client.get("/worker/worker.py")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Trioxide Test worker", response.data)
        response = self.client.get("/worker/match.py")
        self.assertEqual(response.status_code, 200)
        response = self.client.get("/tests/1")
        self.assertEqual(response.status_code, 404)
        response = self.client.get("/does-not-exist")
        self.assertEqual(response.status_code, 404)
        response = self.client.get("/api/tests/1")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()