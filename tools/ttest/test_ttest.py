#!/usr/bin/env python3
"""Smoke tests for Trioxide Test server, worker helpers, and SPRT math."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import match  # noqa: E402
import server  # noqa: E402
import worker  # noqa: E402

SHA_BASE = "1" * 40
SHA_CANDIDATE = "2" * 40
SHA_PR = "3" * 40
SHA_PR2 = "4" * 40


class FakeRepo:
    def __init__(self) -> None:
        self.refs: list[str] = []
        self.mapping = {
            "main": SHA_BASE,
            "cand": SHA_CANDIDATE,
            "pull/7/head": SHA_PR,
            "pull/9/head": SHA_PR2,
        }

    def resolve_ref(self, ref: str) -> str:
        self.refs.append(ref)
        if ref not in self.mapping:
            raise server.GitError(f"unknown ref {ref}")
        return self.mapping[ref]

    def worktree_add(self, directory: Path, sha: str) -> None:
        raise server.GitError("builds are disabled in tests")

    def worktree_remove(self, directory: Path) -> None:
        return None


class FakeGitHub:
    def __init__(self) -> None:
        self.enabled = True
        self.statuses: list[tuple] = []
        self.comments: list[tuple] = []
        self.merges: list[tuple] = []
        self.fail_merge = False

    def update_status(
        self, sha: str, state: str, description: str, target_url: str,
        context: str = "ttest",
    ) -> None:
        self.statuses.append((sha, state, description, target_url, context))

    def comment(self, number: int, body: str) -> None:
        self.comments.append((number, body))

    def merge(self, number: int, method: str = "merge") -> None:
        if self.fail_merge:
            raise server.GitHubError("merge conflict")
        self.merges.append((number, method))


def test_config(data_dir: Path, **overrides) -> server.Config:
    values = dict(
        host="127.0.0.1",
        port=0,
        data_dir=data_dir,
        repo=data_dir / "repo",
        public_url="https://ttest.example",
        admin_token="admin-token",
        github_secret="hook-secret",
        github_repo="HuntedByTheIRS/arsenic",
        github_label="ttest",
        auto_promote=True,
        trust_proxy=False,
        start_background=False,
        rate_limit_per_minute=10000,
        registration_limit_per_hour=1000,
        log_level=0,
    )
    values.update(overrides)
    return server.Config(**values)


class ValidationTests(unittest.TestCase):
    def test_sprt_state_matches_match_harness(self) -> None:
        config = {"elo0": 0.0, "elo1": 5.0, "alpha": 0.05, "beta": 0.05}
        cases = [(0, 0, 0), (10, 5, 7), (40, 20, 10), (5, 50, 15), (80, 0, 20)]
        for wins, draws, losses in cases:
            state = server.sprt_state(config, wins, draws, losses)
            sprt = match.Sprt(0.0, 5.0, 0.05, 0.05)
            for _ in range(wins):
                sprt.add_winner("A")
            for _ in range(draws):
                sprt.add_winner(None)
            for _ in range(losses):
                sprt.add_winner("B")
            self.assertAlmostEqual(state["llr"], sprt.llr, places=10)
            self.assertAlmostEqual(state["lower"], sprt.lower, places=12)
            self.assertAlmostEqual(state["upper"], sprt.upper, places=12)
            expected = sprt.decision() or "continue"
            self.assertEqual(state["decision"], expected)

    def test_config_validation(self) -> None:
        config = test_config(Path("/tmp/ttest-unused"))
        normalized = server.normalize_test_config(
            {
                "time_control": "depth:4",
                "options": {"Hash": "32"},
                "a_options": {"Threads": "2"},
                "elo0": -2,
                "elo1": 4,
                "max_games": 100,
                "chunk_games": 10,
            },
            config,
        )
        self.assertEqual(normalized["control"], {"depth": 4})
        self.assertEqual(normalized["options"], {"Hash": "32"})
        self.assertEqual(normalized["sprt"]["elo0"], -2.0)
        self.assertEqual(normalized["max_games"], 100)
        with self.assertRaises(ValueError):
            server.normalize_control("depth:0")
        with self.assertRaises(ValueError):
            server.normalize_control("movetime:abc")
        with self.assertRaises(ValueError):
            server.normalize_control("tc:-1+0")
        with self.assertRaises(ValueError):
            server.normalize_test_config({"options": {"Bad\nName": "1"}}, config)
        with self.assertRaises(ValueError):
            server.normalize_test_config({"elo0": 5, "elo1": 5}, config)
        with self.assertRaises(ValueError):
            server.validate_ref("-main")
        with self.assertRaises(ValueError):
            server.validate_ref("a..b")
        with self.assertRaises(ValueError):
            server.validate_filename("../arsenic")
        self.assertEqual(server.validate_target(" LINUX-X64 "), "linux-x64")

    def test_rate_limiter(self) -> None:
        limiter = server.RateLimiter()
        self.assertTrue(limiter.allow("a", 2, 60))
        self.assertTrue(limiter.allow("a", 2, 60))
        self.assertFalse(limiter.allow("a", 2, 60))
        self.assertTrue(limiter.allow("b", 2, 60))

    def test_worker_summary_and_command(self) -> None:
        output = (
            "Match: arsenic (depth 1) vs arsenic (depth 1)\n"
            "Games: 4 (A white on odd games)\n"
            "arsenic wins: 2, draws: 1, arsenic wins: 1\n"
            "Score (arsenic): 2.5/4 (62.5%)\n"
        )
        self.assertEqual(worker.parse_summary(output), (2, 1, 1))
        with self.assertRaises(worker.WorkerError):
            worker.parse_summary("no summary here")
        args = argparse.Namespace(
            name="w", work_dir="/tmp/unused", once=False, max_chunks=None,
            heartbeat=30, poll_interval=5, chunk_timeout=60, concurrency=1,
        )
        instance = worker.Worker(
            "http://localhost",
            {"worker_id": 1, "secret": "x", "name": "w", "target": "linux-x64"},
            args,
            Path("match.py"),
        )
        config = {
            "control": {"depth": 3},
            "options": {"Hash": "16"},
            "a_options": {"Threads": "2"},
            "b_options": {},
        }
        command = instance.build_match_command(
            config,
            {"games": 4, "seed": 99},
            Path("/tmp/cand"),
            Path("/tmp/base"),
            Path("/tmp/out.pgn"),
        )
        self.assertIn("--a-depth", command)
        self.assertEqual(command[command.index("--a-depth") + 1], "3")
        self.assertIn("Hash=16", command)
        self.assertIn("Threads=2", command)
        self.assertIn("--quiet", command)


class HttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.temp = Path(self.tempdir.name)
        self.config = test_config(self.temp / "data")
        self.repo = FakeRepo()
        self.github = FakeGitHub()
        self.app = server.App(
            self.config, repo=self.repo, github=self.github
        )
        self.httpd = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), server.TTestHandler
        )
        self.httpd.daemon_threads = True
        self.httpd.app = self.app
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True
        )
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.app.close()
        self.tempdir.cleanup()

    def request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        token: str | None = None,
        raw: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, object]:
        data = raw if raw is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )
        request = urllib.request.Request(
            self.base_url + path, data=data, method=method
        )
        if raw is None and data is not None:
            request.add_header("Content-Type", "application/json")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        for name, value in (headers or {}).items():
            request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = response.read()
                content_type = response.headers.get("Content-Type", "")
                if "json" in content_type:
                    return response.status, json.loads(body.decode("utf-8"))
                return response.status, body
        except urllib.error.HTTPError as error:
            body = error.read()
            error.close()
            try:
                parsed = json.loads(body.decode("utf-8"))
            except ValueError:
                parsed = body
            return error.code, parsed

    def create_invite(self) -> str:
        status, payload = self.request(
            "POST", "/api/admin/invites",
            {"max_uses": 2, "expires_hours": 1, "note": "test"},
            token="admin-token",
        )
        self.assertEqual(status, 201, payload)
        return payload["invite"]

    def register_worker(self, name: str = "test-worker") -> dict:
        code = self.create_invite()
        status, payload = self.request(
            "POST", "/api/worker/register",
            {
                "invite": code,
                "name": name,
                "target": server.host_target(),
                "cpu_count": 4,
                "concurrency": 1,
                "version": "test",
            },
        )
        self.assertEqual(status, 201, payload)
        return payload

    def upload_build(self, sha: str, content: bytes = b"fake-binary") -> dict:
        status, payload = self.request(
            "PUT",
            f"/api/admin/builds/{sha}/{server.host_target()}",
            raw=content,
            token="admin-token",
            headers={"X-Filename": "arsenic"},
        )
        self.assertEqual(status, 200, payload)
        return payload

    def create_test(self, **extra) -> dict:
        payload = {
            "base_ref": "main",
            "candidate_ref": "cand",
            "name": "smoke",
            "time_control": "depth:1",
            "max_games": 4,
            "chunk_games": 1,
            "elo0": 0,
            "elo1": 400,
            "alpha": 0.4,
            "beta": 0.4,
            "options": {"Hash": "16"},
        }
        payload.update(extra)
        status, result = self.request(
            "POST", "/api/admin/tests", payload, token="admin-token"
        )
        self.assertEqual(status, 201, result)
        return result["test"]

    def test_dashboard_and_auth(self) -> None:
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Trioxide Test", body)
        status, body = self.request("GET", "/worker")
        self.assertEqual(status, 200)
        self.assertIn(b"worker.py", body)
        status, payload = self.request("POST", "/api/admin/tests", {})
        self.assertEqual(status, 401)
        status, payload = self.request(
            "POST", "/api/admin/tests", {}, token="wrong"
        )
        self.assertEqual(status, 401)
        status, payload = self.request(
            "POST", "/api/worker/register",
            {"name": "x", "target": server.host_target()},
        )
        self.assertEqual(status, 403, payload)

    def test_register_claim_download_result_promotes_pr(self) -> None:
        self.upload_build(SHA_BASE, b"base-binary")
        self.upload_build(SHA_PR, b"candidate-binary")
        test = self.create_test(
            candidate_ref="pull/7/head", pull_request=7,
            pr_url="https://github.com/HuntedByTheIRS/arsenic/pull/7",
            pr_title="Improve something",
        )
        self.assertEqual(test["candidate_sha"], SHA_PR)
        worker_creds = self.register_worker()
        token = worker_creds["secret"]
        status, claim = self.request(
            "POST", "/api/worker/claim", {}, token=token
        )
        self.assertEqual(status, 200, claim)
        chunk = claim["chunk"]
        self.assertEqual(chunk["games"], 1)
        builds = claim["builds"]
        status, data = self.request(
            "GET", builds["candidate"]["download_path"], token=token
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, b"candidate-binary")
        status, data = self.request(
            "GET", builds["baseline"]["download_path"], token=token
        )
        self.assertEqual(data, b"base-binary")
        status, result = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {
                "games": 1, "wins": 1, "draws": 0, "losses": 0,
                "pgn": "[Event \"test\"]\n1. e4 e5 1-0\n",
            },
            token=token,
        )
        self.assertEqual(status, 200, result)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["finished"])
        test_state = result["test"]
        self.assertEqual(test_state["status"], "passed")
        self.assertEqual(test_state["games"], 1)
        self.assertEqual(test_state["wins"], 1)
        self.assertEqual(self.github.merges, [(7, "merge")])
        self.assertTrue(any("passed" in body for _, body in self.github.comments))
        status, detail = self.request("GET", f"/api/tests/{test['id']}")
        chunk_detail = detail["test"]["chunks"][0]
        self.assertEqual(chunk_detail["status"], "done")
        self.assertTrue(chunk_detail["pgn_path"])
        status, pgn = self.request(
            "GET", f"/test/{test['id']}/pgn/{chunk['id']}"
        )
        self.assertEqual(status, 200)
        self.assertIn(b"1. e4 e5", pgn)

    def test_failed_and_inconclusive_tests(self) -> None:
        self.upload_build(SHA_BASE)
        self.upload_build(SHA_CANDIDATE)
        test = self.create_test(max_games=2, chunk_games=1)
        creds = self.register_worker()
        status, claim = self.request(
            "POST", "/api/worker/claim", {}, token=creds["secret"]
        )
        chunk = claim["chunk"]
        status, result = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {"games": 1, "wins": 0, "draws": 0, "losses": 1},
            token=creds["secret"],
        )
        self.assertTrue(result["finished"])
        self.assertEqual(result["test"]["status"], "failed")
        # A second test with only draws reaches max_games as inconclusive.
        test = self.create_test(max_games=2, chunk_games=1)
        creds = self.register_worker("second-worker")
        for _ in range(2):
            status, claim = self.request(
                "POST", "/api/worker/claim", {}, token=creds["secret"]
            )
            if not claim.get("chunk"):
                break
            chunk = claim["chunk"]
            status, result = self.request(
                "POST", f"/api/worker/chunk/{chunk['id']}/result",
                {"games": 1, "wins": 0, "draws": 1, "losses": 0},
                token=creds["secret"],
            )
        detail = self.request("GET", f"/api/tests/{test['id']}")[1]["test"]
        self.assertIn(detail["status"], ("inconclusive", "failed"))

    def test_result_validation_and_lease_recovery(self) -> None:
        self.upload_build(SHA_BASE)
        self.upload_build(SHA_CANDIDATE)
        test = self.create_test(max_games=3, chunk_games=1)
        worker_one = self.register_worker("one")
        worker_two = self.register_worker("two")
        status, claim = self.request(
            "POST", "/api/worker/claim", {}, token=worker_one["secret"]
        )
        chunk = claim["chunk"]
        status, bad = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {"games": 2, "wins": 0, "draws": 0, "losses": 2},
            token=worker_one["secret"],
        )
        self.assertEqual(status, 400, bad)
        status, bad = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {"games": 1, "wins": 1, "draws": 0, "losses": 0},
            token=worker_two["secret"],
        )
        self.assertEqual(status, 409, bad)
        with self.app.db.lock, self.app.db.conn:
            self.app.db.conn.execute(
                "UPDATE chunks SET lease_expires = ? WHERE id = ?",
                (server.now_ts() - 10, chunk["id"]),
            )
        status, claim2 = self.request(
            "POST", "/api/worker/claim", {}, token=worker_two["secret"]
        )
        self.assertEqual(claim2["chunk"]["id"], chunk["id"])
        status, stale = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {"games": 1, "wins": 1, "draws": 0, "losses": 0},
            token=worker_one["secret"],
        )
        self.assertEqual(status, 409, stale)
        status, good = self.request(
            "POST", f"/api/worker/chunk/{chunk['id']}/result",
            {"games": 1, "wins": 1, "draws": 0, "losses": 0},
            token=worker_two["secret"],
        )
        self.assertEqual(status, 200, good)
        self.assertTrue(good["accepted"])

    def test_webhook_creates_cancels_and_deduplicates(self) -> None:
        self.upload_build(SHA_BASE)
        self.upload_build(SHA_PR2)
        payload = {
            "action": "opened",
            "number": 9,
            "repository": {"full_name": "HuntedByTheIRS/arsenic"},
            "pull_request": {
                "number": 9,
                "title": "NNUE test",
                "draft": False,
                "html_url": "https://github.com/HuntedByTheIRS/arsenic/pull/9",
                "user": {"login": "contributor"},
                "head": {"sha": SHA_PR2, "ref": "feature"},
                "base": {"sha": SHA_BASE, "ref": "main"},
                "labels": [{"name": "ttest"}],
            },
        }
        body = json.dumps(payload).encode("utf-8")
        signature = "sha256=" + hmac.new(
            b"hook-secret", body, hashlib.sha256
        ).hexdigest()
        status, result = self.app.handle_webhook("pull_request", signature, body)
        self.assertEqual(status, 202, result)
        test_id = result["test_id"]
        status, duplicate = self.app.handle_webhook(
            "pull_request", signature, body
        )
        self.assertEqual(status, 200)
        self.assertEqual(duplicate["ignored"], "duplicate")
        status, ignored = self.app.handle_webhook(
            "pull_request", "sha256=bad", body
        )
        self.assertEqual(status, 401)
        closed = dict(payload)
        closed["action"] = "closed"
        closed_body = json.dumps(closed).encode("utf-8")
        closed_signature = "sha256=" + hmac.new(
            b"hook-secret", closed_body, hashlib.sha256
        ).hexdigest()
        status, cancelled = self.app.handle_webhook(
            "pull_request", closed_signature, closed_body
        )
        self.assertEqual(status, 200)
        detail = self.app.db.get_test(test_id)
        self.assertEqual(detail["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
