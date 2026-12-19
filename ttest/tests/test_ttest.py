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
from ttest.stats import sprt_state  # noqa: E402
from ttest.validation import (  # noqa: E402
    ValidationError, normalize_control, parse_option_lines, validate_target,
)

BASE_SHA = "1" * 40
CANDIDATE_SHA = "2" * 40
BASE2_SHA = "3" * 40
CANDIDATE2_SHA = "4" * 40


class FakeRepo:
    def __init__(self) -> None:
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
        raise GitError(f"ref {ref} was not found")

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
            nnue_result_limit=1024 * 1024,
            nnue_publish_dir=self.data_dir / "published-nnue",
            nnue_public_url="https://files.example/arsenic-nnue",
            nnue_distributed_enabled=True,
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

    def register_worker(self, key: str, name: str = "test-worker", target: str | None = None) -> dict[str, Any]:
        response = self.client.post(
            "/api/worker/register",
            json={
                "name": name,
                "target": target or host_target(),
                "cpu_count": 4,
                "concurrency": 2,
                "version": "2.0",
                "key": key,
            },
        )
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
        from ttest.worker import Worker, parse_summary

        self.assertEqual(parse_summary("Games: 4\nfoo wins: 1, draws: 2, bar wins: 1\n"), (1, 2, 1))
        with self.assertRaises(Exception):
            parse_summary("nothing useful")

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

    def test_nnue_trainer_registration_and_approval(self) -> None:
        response = self.client.post("/api/nnue/heartbeat")
        self.assertEqual(response.status_code, 401)
        user = self.make_user("trainer1")
        from ttest.auth import token_hash

        raw_key = "ttw_nnue_trainer1_key"
        self.db.create_worker_token(user["id"], "nnue", token_hash(raw_key), 1.0)
        response = self.client.post(
            "/api/nnue/register",
            json={
                "name": "gpu-box",
                "device": "cpu",
                "gpu_name": "Test GPU",
                "version": "2.0",
                "key": raw_key,
            },
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        registered = response.get_json()
        self.assertEqual(registered["status"], "pending")
        trainer_id = registered["trainer_id"]
        headers = {"Authorization": f"Bearer {registered['secret']}"}
        response = self.client.post("/api/nnue/heartbeat", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["trainer_status"], "pending")
        response = self.client.post("/api/nnue/claim", headers=headers)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.get_json()["status"], "pending")
        admin = self.make_admin_client()
        response = admin.get("/admin/nnue")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"gpu-box", response.data)
        response = self.post_form(admin, f"/admin/nnue/trainers/{trainer_id}/approve", {})
        self.assertEqual(response.status_code, 302)
        response = self.client.post("/api/nnue/heartbeat", headers=headers)
        self.assertEqual(response.get_json()["trainer_status"], "approved")
        response = self.client.post("/api/nnue/claim", headers=headers)
        self.assertEqual(response.status_code, 200)
        claim = response.get_json()
        self.assertIsNone(claim["task"])
        self.assertEqual(claim["state_status"], "disabled")
        response = self.post_form(admin, f"/admin/nnue/trainers/{trainer_id}/disable", {})
        self.assertEqual(response.status_code, 302)
        response = self.client.post("/api/nnue/heartbeat", headers=headers)
        self.assertEqual(response.status_code, 403)

    def test_nnue_round_aggregation_publish_and_controls(self) -> None:
        admin = self.make_admin_client()
        dataset = "\n".join(
            [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0.5",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2 | 1-0",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2 | 0-1",
            ]
        ) + "\n"
        response = self.post_form(
            admin,
            "/admin/nnue/configure",
            {
                "hidden": "8",
                "target_submissions": "2",
                "learning_rate": "0.01",
                "weight_decay": "0",
                "batch_size": "2",
                "epochs": "1",
                "seed": "7",
                "dataset": (BytesIO(dataset.encode("utf-8")), "positions.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        state = self.db.get_nnue_state()
        self.assertEqual(state["status"], "running")
        self.assertEqual(state["version"], 0)
        self.assertEqual(state["hidden"], 8)
        self.assertEqual(state["dataset_positions"], 4)
        self.assertEqual(state["target_submissions"], 2)
        round_id = state["round_id"]
        self.assertIsNotNone(round_id)
        round_row = self.db.get_nnue_round(int(round_id))
        self.assertEqual(round_row["version"], 1)
        self.assertEqual(round_row["base_version"], 0)
        self.assertEqual(round_row["target_submissions"], 2)
        tasks = self.db.list_nnue_tasks(round_id=int(round_id))
        self.assertEqual(len(tasks), 2)
        self.assertEqual([task["positions"] for task in tasks], [2, 2])

        trainer1 = self._make_nnue_trainer(admin, "nn1", "trainer-one")
        trainer2 = self._make_nnue_trainer(admin, "nn2", "trainer-two")
        response = self.client.post("/api/nnue/claim", headers=trainer1["headers"])
        self.assertEqual(response.status_code, 200)
        claim1 = response.get_json()
        self.assertEqual(claim1["task"]["positions"], 2)
        self.assertEqual(claim1["config"]["hidden"], 8)
        self.assertEqual(claim1["weights"]["path"], "/api/nnue/weights/0")
        self.assertEqual(claim1["dataset"]["path"], f"/api/nnue/tasks/{claim1['task']['id']}/data")
        weights_response = self.client.get(
            claim1["weights"]["path"], headers=trainer1["headers"]
        )
        self.assertEqual(weights_response.status_code, 200)
        self.assertEqual(
            hashlib.sha256(weights_response.data).hexdigest(),
            claim1["weights"]["sha256"],
        )
        base_weights = nnue.load_weights_bytes(weights_response.data)
        data_response = self.client.get(
            claim1["dataset"]["path"], headers=trainer1["headers"]
        )
        self.assertEqual(data_response.status_code, 200)
        self.assertEqual(data_response.headers["X-Positions"], "2")
        self.assertEqual(len(data_response.data.decode().strip().splitlines()), 2)

        changed1 = {key: value.copy() for key, value in base_weights.items()}
        changed1["feature_bias"][0] += 1.0
        result1 = self.client.post(
            f"/api/nnue/tasks/{claim1['task']['id']}/result",
            headers=trainer1["headers"],
            json={
                "positions": 2,
                "train_loss": 0.25,
                "seconds": 1.0,
                "device": "cpu",
                "gpu_name": "",
                "weights_npz_b64": self._weights_b64(changed1),
            },
        )
        self.assertEqual(result1.status_code, 200, result1.get_data(as_text=True))
        body1 = result1.get_json()
        self.assertTrue(body1["accepted"])
        self.assertFalse(body1["round_completed"])
        self.assertEqual(body1["version"], 0)

        response = self.client.post("/api/nnue/claim", headers=trainer2["headers"])
        self.assertEqual(response.status_code, 200)
        claim2 = response.get_json()
        self.assertIsNotNone(claim2["task"])
        weights2 = self.client.get(
            claim2["weights"]["path"], headers=trainer2["headers"]
        )
        self.assertEqual(weights2.status_code, 200)
        changed2 = {
            key: value.copy()
            for key, value in nnue.load_weights_bytes(weights2.data).items()
        }
        changed2["feature_bias"][0] += 2.0
        result2 = self.client.post(
            f"/api/nnue/tasks/{claim2['task']['id']}/result",
            headers=trainer2["headers"],
            json={
                "positions": 2,
                "train_loss": 0.5,
                "seconds": 2.0,
                "device": "cpu",
                "gpu_name": "",
                "weights_npz_b64": self._weights_b64(changed2),
            },
        )
        self.assertEqual(result2.status_code, 200, result2.get_data(as_text=True))
        body2 = result2.get_json()
        self.assertTrue(body2["accepted"])
        self.assertTrue(body2["round_completed"])
        self.assertEqual(body2["version"], 1)

        state = self.db.get_nnue_state()
        self.assertEqual(state["version"], 1)
        self.assertEqual(state["status"], "running")
        completed = self.db.get_nnue_round(int(round_id))
        self.assertEqual(completed["status"], "completed")
        self.assertAlmostEqual(completed["train_loss"], 0.375)
        self.assertAlmostEqual(completed["avg_seconds"], 1.5)
        self.assertEqual(completed["submissions"], 2)
        published = self.config.nnue_publish_dir
        for name in ("arsenic.nnue", "arsenic-v1.nnue", "weights-v1.npz", "manifest.json"):
            self.assertTrue((published / name).is_file(), name)
        manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["hidden"], 8)
        self.assertEqual(manifest["submissions"], 2)
        self.assertAlmostEqual(manifest["train_loss"], 0.375)
        self.assertEqual(len(manifest["contributors"]), 2)
        published_weights = nnue.load_weights(published / "weights-v1.npz")
        self.assertAlmostEqual(float(published_weights["feature_bias"][0]), float(base_weights["feature_bias"][0] + 1.5), places=5)
        blob = (published / "arsenic.nnue").read_bytes()
        self.assertEqual(blob[:8], b"TROXNNUE")
        version, inputs, hidden = struct.unpack("<III", blob[8:20])
        self.assertEqual((version, inputs, hidden), (1, 768, 8))
        self.assertEqual(struct.unpack("<I", blob[-4:])[0], nnue.fnv1a32(blob[:-4]))
        self.assertEqual(manifest["sha256"]["nnue"], hashlib.sha256(blob).hexdigest())

        response = self.client.post(
            f"/api/nnue/tasks/{claim1['task']['id']}/result",
            headers=trainer1["headers"],
            json={"positions": 2, "train_loss": 0.1, "seconds": 1.0, "weights_npz_b64": "x"},
        )
        self.assertEqual(response.status_code, 409)

        response = self.client.get("/nnue")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"https://files.example/arsenic-nnue/arsenic.nnue", response.data)
        response = self.client.get("/nnue/manifest.json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["version"], 1)
        response = self.client.get("/nnue/weights/arsenic.nnue")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, blob)
        response = self.client.get("/worker/nnue_worker.py")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Trioxide Test NNUE trainer worker", response.data)
        response = self.client.get("/worker/nnue_train.py")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"train_distributed", response.data)

        # A completed round starts the next round automatically.
        state = self.db.get_nnue_state()
        next_round = self.db.get_nnue_round(int(state["round_id"]))
        self.assertEqual(next_round["version"], 2)
        self.assertEqual(next_round["base_version"], 1)
        self.assertEqual(next_round["status"], "collecting")
        response = self.client.post("/api/nnue/claim", headers=trainer1["headers"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["task"]["base_version"], 1)

        response = self.post_form(admin, "/admin/nnue/pause", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.get_nnue_state()["status"], "paused")
        response = self.post_form(admin, "/admin/nnue/resume", {})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.get_nnue_state()["status"], "running")
        self.assertEqual(self.db.get_nnue_state()["round_id"], state["round_id"])

        bad_dataset = "not a FEN | 1-0\n"
        response = self.post_form(
            admin,
            "/admin/nnue/configure",
            {
                "hidden": "8",
                "target_submissions": "2",
                "dataset": (BytesIO(bad_dataset.encode()), "bad.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.get_nnue_state()["version"], 1)

        # Wrong hidden size is rejected.
        claim = self.client.post("/api/nnue/claim", headers=trainer2["headers"]).get_json()
        bad_weights = nnue.init_weights(4, 1)
        response = self.client.post(
            f"/api/nnue/tasks/{claim['task']['id']}/result",
            headers=trainer2["headers"],
            json={
                "positions": 2,
                "train_loss": 0.2,
                "seconds": 1.0,
                "weights_npz_b64": self._weights_b64(bad_weights),
            },
        )
        self.assertEqual(response.status_code, 400)

        account_client = self.app.test_client()
        self.login(account_client, "nn1", "password123")
        account_page = account_client.get("/account")
        self.assertIn(b"trainer-one", account_page.data)

    def _make_nnue_trainer(
        self, admin: Any, username: str, name: str
    ) -> dict[str, Any]:
        user = self.make_user(username)
        from ttest.auth import token_hash

        raw_key = f"ttw_{username}_key"
        self.db.create_worker_token(user["id"], "nnue", token_hash(raw_key), 1.0)
        response = self.client.post(
            "/api/nnue/register",
            json={
                "name": name,
                "device": "cpu",
                "gpu_name": "",
                "version": "2.0",
                "key": raw_key,
            },
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        data = response.get_json()
        response = self.post_form(
            admin, f"/admin/nnue/trainers/{data['trainer_id']}/approve", {}
        )
        self.assertEqual(response.status_code, 302)
        return {
            "trainer_id": data["trainer_id"],
            "secret": data["secret"],
            "headers": {"Authorization": f"Bearer {data['secret']}"},
        }

    def _weights_b64(self, weights: dict[str, Any]) -> str:
        import base64

        path = self.data_dir / "helper-weights.npz"
        nnue.save_weights(path, weights)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        path.unlink(missing_ok=True)
        return encoded

    def test_nnue_quantize_helpers_and_dataset_validation(self) -> None:
        weights = nnue.init_weights(6, 42)
        self.assertEqual(weights["feature_weights"].shape, (768, 6))
        blob, saturation = nnue.serialize_nnue(weights)
        self.assertEqual(blob[:8], b"TROXNNUE")
        self.assertEqual(struct.unpack("<III", blob[8:20]), (1, 768, 6))
        self.assertEqual(struct.unpack("<I", blob[-4:])[0], nnue.fnv1a32(blob[:-4]))
        self.assertEqual(set(saturation), set(nnue.WEIGHT_KEYS))
        averaged = nnue.average_weights([(weights, 1.0), (weights, 3.0)])
        for key in nnue.WEIGHT_KEYS:
            self.assertTrue((averaged[key] == weights[key]).all())
        with self.assertRaises(nnue.NnueError):
            nnue.validate_dataset_line("bad line")
        self.assertEqual(
            len(nnue.clean_dataset("4k3/8/8/8/8/8/8/4K3 w - - 0 1 1-0\n")), 1
        )
        with self.assertRaises(nnue.NnueError):
            nnue.clean_dataset("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 9-9")
        self.assertEqual(
            len(nnue.clean_dataset("# comment\n\n" + "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0.5\n")),
            1,
        )
        bad = nnue.init_weights(4, 1)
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
        self.assertIn(b"Offline NNUE trainer", tool.data)
        self.assertIn(b"def submit_network", tool.data)
        train = self.client.get("/worker/nnue_train.py")
        self.assertEqual(train.status_code, 200)
        self.assertIn(b"train_distributed", train.data)
        self.assertIn(b"def selfplay_command", train.data)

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
        self.assertEqual(meta["format_version"], 1)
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
            {"note": "too early", "verified": "1"},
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
            {"note": "forgot the checkbox", "verified": ""},
        )
        self.assertEqual(response.status_code, 302)
        unverified = self.db.nnue_candidate_by_id(candidate_id)
        assert unverified is not None
        self.assertEqual(unverified["status"], "accepted")
        self.assertFalse((self.config.nnue_publish_dir / "arsenic.nnue").exists())
        response = self.post_form(
            admin,
            f"/admin/nnue/candidates/{candidate_id}/promote",
            {"note": "stronger at depth 10", "verified": "1"},
        )
        self.assertEqual(response.status_code, 302)
        promoted = self.db.nnue_candidate_by_id(candidate_id)
        assert promoted is not None
        self.assertEqual(promoted["status"], "promoted")
        self.assertEqual(promoted["review_note"], "stronger at depth 10")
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
        self.assertIn(b"0.111000", page.data)
        manifest_response = self.client.get("/nnue/manifest.json")
        self.assertEqual(manifest_response.status_code, 200)
        self.assertEqual(manifest_response.get_json()["version"], 1)
        download = self.client.get("/nnue/weights/arsenic.nnue")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, blob)

    def test_nnue_distributed_disabled_hides_legacy_routes(self) -> None:
        admin = self.make_admin_client()
        self.make_user("plainuser")
        self.config.nnue_distributed_enabled = False
        try:
            self.assertEqual(self.client.get("/worker/arsenic_nnue.py").status_code, 200)
            requirements = self.client.get("/worker/nnue_requirements.txt")
            self.assertEqual(requirements.status_code, 200)
            self.assertIn(b"torch", requirements.data)
            self.assertEqual(self.client.get("/worker/nnue_worker.py").status_code, 404)
            self.assertEqual(self.client.get("/worker/nnue_train.py").status_code, 404)
            self.assertEqual(self.client.post("/api/nnue/heartbeat").status_code, 404)
            self.assertEqual(self.client.post("/api/nnue/register", json={}).status_code, 404)
            self.assertEqual(self.client.post("/api/nnue/claim").status_code, 404)
            self.assertEqual(self.client.get("/api/nnue/weights/0").status_code, 404)
            self.assertEqual(self.client.post("/api/nnue/submit").status_code, 401)
            page = self.client.get("/nnue")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"selfplay", page.data)
            self.assertNotIn(b"--input positions.txt", page.data)
            self.assertNotIn(b"gradient shards", page.data)
            admin_page = admin.get("/admin/nnue")
            self.assertEqual(admin_page.status_code, 200)
            self.assertIn(b"Offline submissions", admin_page.data)
            self.assertNotIn(b"Start a fresh distributed run", admin_page.data)
            self.assertNotIn(b"Distributed run controls", admin_page.data)
            response = self.post_form(admin, "/admin/nnue/pause", {})
            self.assertEqual(response.status_code, 404)
            response = self.post_form(
                admin, "/admin/nnue/trainers/1/approve", {}
            )
            self.assertEqual(response.status_code, 404)
            account = self.app.test_client()
            self.login(account, "plainuser")
            account_page = account.get("/account")
            self.assertEqual(account_page.status_code, 200)
            self.assertNotIn(b"NNUE trainers", account_page.data)
        finally:
            self.config.nnue_distributed_enabled = True

    def test_nnue_initial_file_upload_becomes_baseline(self) -> None:
        admin = self.make_admin_client()
        dataset = (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0.5\n"
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5\n"
        )
        starter = nnue.init_weights(12, 11)
        blob, _ = nnue.serialize_nnue(starter)
        response = self.post_form(
            admin,
            "/admin/nnue/configure",
            {
                "hidden": "256",
                "target_submissions": "2",
                "learning_rate": "0.01",
                "weight_decay": "0",
                "batch_size": "2",
                "epochs": "1",
                "seed": "7",
                "dataset": (BytesIO(dataset.encode("utf-8")), "positions.txt"),
                "initial_nnue": (BytesIO(blob), "starter.nnue"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        state = self.db.get_nnue_state()
        self.assertEqual(state["status"], "running")
        self.assertEqual(state["version"], 0)
        self.assertEqual(state["hidden"], 12)
        self.assertEqual(state["dataset_positions"], 2)
        self.assertIsNotNone(state["round_id"])
        self.assertEqual(len(self.db.list_nnue_tasks(round_id=int(state["round_id"]))), 2)
        published = self.config.nnue_publish_dir
        self.assertEqual((published / "arsenic.nnue").read_bytes(), blob)
        self.assertEqual((published / "arsenic-v0.nnue").read_bytes(), blob)
        manifest = json.loads((published / "manifest.json").read_text())
        self.assertEqual(manifest["version"], 0)
        self.assertEqual(manifest["status"], "uploaded")
        self.assertEqual(manifest["hidden"], 12)
        self.assertEqual(manifest["contributors"], ["uploaded initial network"])
        baseline = nnue.load_weights(published / "weights-v0.npz")
        self.assertEqual(nnue.weights_hidden(baseline), 12)
        response = self.client.get("/nnue")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"https://files.example/arsenic-nnue/arsenic.nnue", response.data)

        broken = bytearray(blob)
        broken[64] ^= 0xFF
        response = self.post_form(
            admin,
            "/admin/nnue/configure",
            {
                "hidden": "8",
                "target_submissions": "2",
                "dataset": (BytesIO(dataset.encode("utf-8")), "positions.txt"),
                "initial_nnue": (BytesIO(bytes(broken)), "broken.nnue"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        unchanged = self.db.get_nnue_state()
        self.assertEqual(unchanged["version"], 0)
        self.assertEqual(unchanged["hidden"], 12)

    def test_index_workers_guide_and_profile_pages(self) -> None:
        self.make_user("viewer")
        for path in ("/", "/?filter=active", "/?filter=finished", "/workers", "/worker", "/users/viewer"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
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
