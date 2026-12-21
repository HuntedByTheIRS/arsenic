#!/usr/bin/env python3
"""Admin and status CLI for Trioxide Test."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "TrioxideTestCLI/2.0"


class CliError(RuntimeError):
    pass


class Client:
    def __init__(self, server: str, admin_token: str, timeout: float = 60.0) -> None:
        self.server = server.rstrip("/")
        self.admin_token = admin_token
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        admin: bool = False,
        raw: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = self.server + path
        data = raw if raw is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("User-Agent", USER_AGENT)
        if raw is None and data is not None:
            request.add_header("Content-Type", "application/json")
        if admin:
            if not self.admin_token:
                raise CliError(
                    "admin token is required; set TTEST_ADMIN_TOKEN or pass --admin-token"
                )
            request.add_header("Authorization", f"Bearer {self.admin_token}")
        if headers:
            for name, value in headers.items():
                request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                return json.loads(body.decode("utf-8")) if body else {}
        except urllib.error.HTTPError as error:
            detail = error.read(4000).decode("utf-8", "replace") if error.fp else ""
            message = detail or str(error)
            try:
                parsed = json.loads(detail)
                if isinstance(parsed, dict) and parsed.get("error"):
                    message = str(parsed["error"])
            except ValueError:
                pass
            raise CliError(f"HTTP {error.code}: {message}") from error
        except urllib.error.URLError as error:
            raise CliError(f"cannot reach server: {error.reason}") from error


def print_test_line(test: dict[str, Any], show_builds: bool = False) -> None:
    config = test.get("config", {})
    state = test.get("sprt_state", {})
    games = test.get("games", 0)
    max_games = config.get("max_games", "?")
    wdl = f"{test.get('wins', 0)}/{test.get('draws', 0)}/{test.get('losses', 0)}"
    print(
        f"#{test.get('id')} [{test.get('status')}] {test.get('name')} "
        f"games {games}/{max_games} W/D/L {wdl} LLR {state.get('llr', 0):+.2f}"
    )
    print(
        f"   base {str(test.get('base_sha', ''))[:12]} "
        f"candidate {str(test.get('candidate_sha', ''))[:12]} "
        f"control {json.dumps(config.get('control', {}))}"
    )
    if test.get("url"):
        print(f"   {test['url']}")
    if show_builds and test.get("builds"):
        for build in test["builds"]:
            print(
                f"   build {build.get('target')} {build.get('commit_sha', '')[:12]} "
                f"{build.get('status')} {build.get('sha256', '')[:16]} "
                f"{build.get('error', '')}"
            )


def print_test_table(tests: list[dict[str, Any]]) -> None:
    if not tests:
        print("No tests.")
        return
    for test in tests:
        print_test_line(test)


def cmd_create_user(client: Client, args: argparse.Namespace) -> int:
    payload = {
        "username": args.username,
        "password": args.password,
        "email": args.email,
        "role": args.role,
        "status": args.status,
    }
    result = client.request("POST", "/api/admin/users", payload, admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        user = result["user"]
        print(
            f"created user #{user['id']} {user['username']} "
            f"role={user['role']} status={user['status']}"
        )
    return 0


def cmd_users(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/admin/users", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    for user in result.get("users", []):
        print(
            f"#{user['id']} {user['username']} {user['role']} [{user['status']}] "
            f"workers {user.get('worker_count', 0)} email {user.get('email') or '-'}"
        )
    return 0


def cmd_create(client: Client, args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "base_ref": args.base,
        "candidate_ref": args.candidate,
    }
    if args.name:
        payload["name"] = args.name
    if args.time_control:
        payload["time_control"] = args.time_control
    if args.max_games is not None:
        payload["max_games"] = args.max_games
    if args.chunk_games is not None:
        payload["chunk_games"] = args.chunk_games
    if args.elo0 is not None:
        payload["elo0"] = args.elo0
    if args.elo1 is not None:
        payload["elo1"] = args.elo1
    if args.alpha is not None:
        payload["alpha"] = args.alpha
    if args.beta is not None:
        payload["beta"] = args.beta
    if args.pull_request is not None:
        payload["pull_request"] = args.pull_request
    if args.pr_url:
        payload["pr_url"] = args.pr_url
    if args.stages_file:
        path = Path(args.stages_file).expanduser()
        if not path.is_file():
            raise CliError(f"file not found: {path}")
        try:
            stages = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise CliError("stages file is not valid JSON") from error
        payload["stages"] = stages
    if args.stage:
        stages = []
        for item in args.stage:
            if "=" not in item:
                raise CliError("--stage must be NAME=CONTROL")
            name, control = item.split("=", 1)
            if not name.strip() or not control.strip():
                raise CliError("--stage must be NAME=CONTROL")
            stages.append({"name": name.strip(), "control": control.strip()})
        payload["stages"] = stages
    options: dict[str, str] = {}
    a_options: dict[str, str] = {}
    b_options: dict[str, str] = {}
    for item in args.option:
        options.update(parse_option(item, "--option"))
    for item in args.a_option:
        a_options.update(parse_option(item, "--a-option"))
    for item in args.b_option:
        b_options.update(parse_option(item, "--b-option"))
    if options:
        payload["options"] = options
    if a_options:
        payload["a_options"] = a_options
    if b_options:
        payload["b_options"] = b_options
    result = client.request("POST", "/api/admin/tests", payload, admin=True)
    test = result["test"]
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"created test #{test['id']}")
        print_test_line(test, show_builds=True)
    return 0


def parse_option(text: str, label: str) -> dict[str, str]:
    if "=" not in text:
        raise CliError(f"{label} must be NAME=VALUE")
    name, value = text.split("=", 1)
    name = name.strip()
    if not name:
        raise CliError(f"{label} has an empty option name")
    return {name: value.strip()}


def cmd_status(client: Client, args: argparse.Namespace) -> int:
    if args.id is not None:
        result = client.request("GET", f"/api/tests/{args.id}")
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print_test_line(result["test"], show_builds=True)
            chunks = result["test"].get("chunks", [])
            for chunk in chunks:
                print(
                    f"   chunk {int(chunk['idx']) + 1}: {chunk['status']} "
                    f"games={chunk['games']} "
                    f"W/D/L={chunk['candidate_wins']}/{chunk['draws']}/{chunk['baseline_wins']} "
                    f"worker={chunk.get('worker_name') or ''} "
                    f"error={chunk.get('error') or ''}"
                )
        return 0
    result = client.request("GET", "/api/status")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    counts = result["counts"]
    server = result["server"]
    print(
        f"Trioxide Test at {server['public_url']} "
        f"({server['host_target']}, builds {', '.join(server['auto_targets'])})"
    )
    print(
        f"tests {counts['tests']} active {counts['active_tests']} "
        f"users {counts['users']} workers {counts['workers']} games {counts['games']}"
    )
    print("\nActive tests:")
    print_test_table(result.get("active_tests", []))
    print("\nRecent tests:")
    print_test_table(result.get("recent_tests", [])[:10])
    print("\nWorkers:")
    workers = result.get("workers", [])
    if not workers:
        print("  none")
    for worker in workers:
        state = "online" if worker.get("online") else "offline"
        print(
            f"  #{worker['id']} {worker['name']} [{worker['status']}/{state}] "
            f"{worker['owner']} {worker['target']} "
            f"cpu/conc {worker['cpu_count']}/{worker['concurrency']} "
            f"chunks {worker['chunks_done']} games {worker['games_done']}"
        )
    return 0


def cmd_wait(client: Client, args: argparse.Namespace) -> int:
    deadline = time.monotonic() + args.timeout if args.timeout > 0 else None
    last_line = ""
    terminal = {"passed", "failed", "inconclusive", "cancelled", "error"}
    while True:
        result = client.request("GET", f"/api/tests/{args.id}")
        test = result["test"]
        state = test["sprt_state"]
        line = (
            f"#{test['id']} {test['status']} games {test['games']}/"
            f"{test['config']['max_games']} W/D/L "
            f"{test['wins']}/{test['draws']}/{test['losses']} "
            f"LLR {state['llr']:+.2f}"
        )
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if test["status"] in terminal:
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print_test_line(test, show_builds=True)
            if test["status"] == "passed":
                return 0
            if test["status"] in ("failed", "inconclusive"):
                return 1
            return 2
        if deadline is not None and time.monotonic() > deadline:
            raise CliError("timed out waiting for test")
        time.sleep(max(0.5, args.interval))


def cmd_cancel(client: Client, args: argparse.Namespace) -> int:
    result = client.request(
        "POST", f"/api/admin/tests/{args.id}/cancel",
        {"reason": args.reason}, admin=True,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        test = result["test"]
        print(f"#{test['id']} is now {test['status']}")
    return 0


def cmd_upload_build(client: Client, args: argparse.Namespace) -> int:
    path = Path(args.file).expanduser()
    if not path.is_file():
        raise CliError(f"file not found: {path}")
    data = path.read_bytes()
    if len(data) > 64 * 1024 * 1024:
        raise CliError("artifact is larger than the 64 MB upload limit")
    commit = args.commit.strip().lower()
    target = args.target.strip().lower()
    headers = {}
    if args.filename:
        headers["X-Filename"] = args.filename
    encoded_commit = urllib.parse.quote(commit, safe="")
    encoded_target = urllib.parse.quote(target, safe="")
    result = client.request(
        "PUT",
        f"/api/admin/builds/{encoded_commit}/{encoded_target}",
        admin=True,
        raw=data,
        headers=headers,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"uploaded build #{result['id']} {result['commit_sha'][:12]} "
            f"{result['target']} {result['filename']} "
            f"sha256 {result['sha256']} size {result['size']}"
        )
    return 0


def cmd_builds(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/builds")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    builds = result.get("builds", [])
    if not builds:
        print("No builds.")
        return 0
    for build in builds:
        print(
            f"#{build['id']} {build['status']} {build['commit_sha'][:12]} "
            f"{build['target']} {build['filename']} {build['size']} "
            f"{build['sha256'][:16]} {build['error']}"
        )
    return 0


def cmd_tournament_create(client: Client, args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "name": args.name,
        "base_ref": args.base or "main",
        "network_ids": args.networks,
    }
    for key in ("time_control", "max_games", "chunk_games", "elo0", "elo1",
                "alpha", "beta"):
        value = getattr(args, key, None)
        if value not in (None, ""):
            payload[key] = value
    result = client.request(
        "POST", "/api/admin/nnue/tournaments", payload, admin=True
    )
    tournament = result["tournament"]
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"tournament #{tournament['id']} {tournament['status']} "
            f"{tournament['match_count']} matches"
        )
    return 0


def cmd_tournaments(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/admin/nnue/tournaments", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    for item in result.get("tournaments", []):
        print(
            f"#{item['id']} {item['status']} {item['name']} "
            f"networks {item['network_ids']} "
            f"matches {item['completed_matches']}/{item['match_count']}"
        )
    return 0


def cmd_tournament_show(client: Client, args: argparse.Namespace) -> int:
    result = client.request(
        "GET", f"/api/admin/nnue/tournaments/{args.id}", admin=True
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    tournament = result["tournament"]
    print(
        f"tournament #{tournament['id']} {tournament['status']} "
        f"{tournament['name']} ({tournament['completed_matches']}/"
        f"{tournament['match_count']} matches)"
    )
    for row in tournament.get("standings", []):
        print(
            f"  net {row['network_id']}: games {row['games']} "
            f"W/D/L {row['wins']}/{row['draws']}/{row['losses']} "
            f"score {row['score_pct']:.1f}%"
        )
    return 0


def cmd_tournament_cancel(client: Client, args: argparse.Namespace) -> int:
    result = client.request(
        "POST", f"/api/admin/nnue/tournaments/{args.id}/cancel",
        {"reason": args.reason}, admin=True,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        tournament = result["tournament"]
        print(f"tournament #{tournament['id']} is now {tournament['status']}")
    return 0


def cmd_bisect_create(client: Client, args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "good_ref": args.good,
        "bad_ref": args.bad,
    }
    for key in ("name", "time_control", "max_games", "chunk_games",
                "elo0", "elo1", "alpha", "beta", "target"):
        value = getattr(args, key, None)
        if value not in (None, ""):
            payload[key] = value
    result = client.request("POST", "/api/admin/bisects", payload, admin=True)
    bisect = result["bisect"]
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"bisect #{bisect['id']} {bisect['status']} "
            f"{bisect['low_sha'][:12]}..{bisect['high_sha'][:12]} "
            f"probe test #{bisect.get('current_test_id') or '-'}"
        )
    return 0


def cmd_bisects(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/admin/bisects", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    for bisect in result.get("bisects", []):
        print(
            f"#{bisect['id']} {bisect['status']} {bisect['name']} "
            f"{bisect['low_sha'][:12]}..{bisect['high_sha'][:12]} "
            f"first_bad {bisect.get('first_bad_sha', '')[:12] or '-'} "
            f"steps {len(bisect.get('steps', []))}"
        )
    return 0


def cmd_bisect_show(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", f"/api/admin/bisects/{args.id}", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    bisect = result["bisect"]
    print(
        f"bisect #{bisect['id']} {bisect['status']} {bisect['name']}: "
        f"low {bisect['low_sha'][:12]} high {bisect['high_sha'][:12]} "
        f"first_bad {bisect.get('first_bad_sha', '')[:12] or '-'}"
    )
    for step in bisect.get("steps", []):
        print(
            f"  test #{step['test_id']} {step['status']} "
            f"{step['candidate_sha'][:12]} vs {step['base_sha'][:12]} "
            f"LLR {step['llr']:+.2f}"
        )
    return 0


def cmd_bisect_cancel(client: Client, args: argparse.Namespace) -> int:
    result = client.request(
        "POST", f"/api/admin/bisects/{args.id}/cancel",
        {"reason": args.reason}, admin=True,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        bisect = result["bisect"]
        print(f"bisect #{bisect['id']} is now {bisect['status']}")
    return 0


def cmd_telemetry_import(client: Client, args: argparse.Namespace) -> int:
    if args.file:
        path = Path(args.file).expanduser()
        if not path.is_file():
            raise CliError(f"file not found: {path}")
        output = path.read_text(encoding="utf-8", errors="replace")
    else:
        output = sys.stdin.read()
    payload: dict[str, Any] = {
        "label": args.label,
        "commit_sha": args.commit or "",
        "target": args.target or "",
        "depth": args.depth,
        "output": output,
    }
    result = client.request("POST", "/api/admin/telemetry", payload, admin=True)
    run = result["run"]
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"telemetry run #{run['id']} {run['label'] or run['commit_sha'][:12]} "
            f"depth {run['depth']} positions {run['positions']} "
            f"nodes {run['summary'].get('nodes', 0)}"
        )
    return 0


def cmd_telemetry_runs(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/admin/telemetry", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    runs = result.get("runs", [])
    if not runs:
        print("No telemetry runs.")
        return 0
    for run in runs:
        summary = run.get("summary", {})
        print(
            f"#{run['id']} {run['label'] or run['commit_sha'][:12]} "
            f"depth {run['depth']} positions {run['positions']} "
            f"nodes {summary.get('nodes', 0)} "
            f"tt_hit_rate {run['rates'].get('tt_hit_rate')}"
        )
    return 0


def cmd_telemetry_compare(client: Client, args: argparse.Namespace) -> int:
    query = urllib.parse.urlencode(
        {"baseline": str(args.baseline), "candidate": str(args.candidate)}
    )
    result = client.request("GET", f"/api/admin/telemetry/compare?{query}", admin=True)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(
        f"baseline #{args.baseline} vs candidate #{args.candidate}"
    )
    for key, item in result.get("counters", {}).items():
        delta = item.get("delta")
        pct = item.get("pct")
        delta_text = "-" if delta is None else f"{delta:+d}"
        pct_text = "-" if pct is None else f"{pct:+.1f}%"
        print(
            f"{key}: {item.get('baseline')} -> {item.get('candidate')} "
            f"({delta_text}, {pct_text})"
        )
    return 0


def cmd_workers(client: Client, args: argparse.Namespace) -> int:
    result = client.request("GET", "/api/workers")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    for worker in result.get("workers", []):
        state = "online" if worker.get("online") else "offline"
        print(
            f"#{worker['id']} {worker['name']} [{worker['status']}/{state}] "
            f"{worker['owner']} {worker['target']} "
            f"cpu/conc {worker['cpu_count']}/{worker['concurrency']} "
            f"chunks {worker['chunks_done']} games {worker['games_done']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--server",
        default=os.environ.get("TTEST_SERVER_URL", "http://127.0.0.1:8180"),
        help="server base URL",
    )
    common.add_argument(
        "--admin-token",
        default=os.environ.get("TTEST_ADMIN_TOKEN", ""),
        help="admin token (prefer TTEST_ADMIN_TOKEN)",
    )
    common.add_argument("--json", action="store_true", help="print raw JSON")
    parser = argparse.ArgumentParser(description="Trioxide Test admin CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("create-user", parents=[common], help="create a user account")
    p.add_argument("--username", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--email", default="")
    p.add_argument("--role", choices=("user", "admin"), default="user")
    p.add_argument("--status", choices=("active", "pending", "disabled"), default="active")
    p.set_defaults(func=cmd_create_user)

    p = sub.add_parser("users", parents=[common], help="list users")
    p.set_defaults(func=cmd_users)

    p = sub.add_parser("create", parents=[common], help="create a test")
    p.add_argument("--base", default="main")
    p.add_argument("--candidate", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--time-control", default="")
    p.add_argument("--max-games", type=int, default=None)
    p.add_argument("--chunk-games", type=int, default=None)
    p.add_argument("--elo0", type=float, default=None)
    p.add_argument("--elo1", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--option", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--a-option", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--b-option", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--pull-request", type=int, default=None)
    p.add_argument("--pr-url", default="")
    p.add_argument("--stage", action="append", default=[], metavar="NAME=CONTROL", help="ordered test stage, repeatable")
    p.add_argument("--stages-file", default="", help="JSON list of stage objects")
    p.set_defaults(func=cmd_create)

    p = sub.add_parser("status", parents=[common], help="show server or test status")
    p.add_argument("id", nargs="?", type=int, default=None)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("wait", parents=[common], help="wait for a test to finish")
    p.add_argument("id", type=int)
    p.add_argument("--interval", type=float, default=5.0)
    p.add_argument("--timeout", type=float, default=0.0)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("cancel", parents=[common], help="cancel a test")
    p.add_argument("id", type=int)
    p.add_argument("--reason", default="cancelled by admin")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("upload-build", parents=[common], help="upload a platform artifact")
    p.add_argument("--commit", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--file", required=True)
    p.add_argument("--filename", default="")
    p.set_defaults(func=cmd_upload_build)

    p = sub.add_parser("builds", parents=[common], help="list builds")
    p.set_defaults(func=cmd_builds)

    p = sub.add_parser("workers", parents=[common], help="list workers")
    p.set_defaults(func=cmd_workers)

    p = sub.add_parser("nnue-tournament", parents=[common], help="start an automatic NNUE tournament")
    p.add_argument("--name", default="")
    p.add_argument("--base", default="main")
    p.add_argument("--networks", required=True, help="comma-separated network ids or official")
    p.add_argument("--time-control", default="")
    p.add_argument("--max-games", type=int, default=None)
    p.add_argument("--chunk-games", type=int, default=None)
    p.add_argument("--elo0", type=float, default=None)
    p.add_argument("--elo1", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.set_defaults(func=cmd_tournament_create)

    p = sub.add_parser("nnue-tournaments", parents=[common], help="list NNUE tournaments")
    p.set_defaults(func=cmd_tournaments)

    p = sub.add_parser("nnue-tournament-show", parents=[common], help="show a tournament")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_tournament_show)

    p = sub.add_parser("nnue-tournament-cancel", parents=[common], help="cancel a tournament")
    p.add_argument("id", type=int)
    p.add_argument("--reason", default="cancelled by admin")
    p.set_defaults(func=cmd_tournament_cancel)

    p = sub.add_parser("bisect", parents=[common], help="start automatic regression bisection")
    p.add_argument("--good", required=True, help="known good ref or commit")
    p.add_argument("--bad", required=True, help="known bad ref or commit")
    p.add_argument("--name", default="")
    p.add_argument("--time-control", default="")
    p.add_argument("--max-games", type=int, default=None)
    p.add_argument("--chunk-games", type=int, default=None)
    p.add_argument("--elo0", type=float, default=None)
    p.add_argument("--elo1", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--target", default="")
    p.set_defaults(func=cmd_bisect_create)

    p = sub.add_parser("bisects", parents=[common], help="list bisections")
    p.set_defaults(func=cmd_bisects)

    p = sub.add_parser("bisect-show", parents=[common], help="show a bisection")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_bisect_show)

    p = sub.add_parser("bisect-cancel", parents=[common], help="cancel a bisection")
    p.add_argument("id", type=int)
    p.add_argument("--reason", default="cancelled by admin")
    p.set_defaults(func=cmd_bisect_cancel)

    p = sub.add_parser("telemetry-import", parents=[common], help="import benchstats output")
    p.add_argument("--file", default="", help="benchstats output file (default stdin)")
    p.add_argument("--label", default="")
    p.add_argument("--commit", default="")
    p.add_argument("--target", default="")
    p.add_argument("--depth", type=int, default=0)
    p.set_defaults(func=cmd_telemetry_import)

    p = sub.add_parser("telemetry-runs", parents=[common], help="list telemetry runs")
    p.set_defaults(func=cmd_telemetry_runs)

    p = sub.add_parser(
        "telemetry-compare", parents=[common], help="compare two telemetry runs"
    )
    p.add_argument("baseline", type=int)
    p.add_argument("candidate", type=int)
    p.set_defaults(func=cmd_telemetry_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = Client(args.server, args.admin_token)
    try:
        return int(args.func(client, args))
    except CliError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
