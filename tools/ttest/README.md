# Trioxide Test

Trioxide Test is a self-hosted distributed test runner for Arsenic and Ratsbane. A server queues tests between git refs, builds commits, leases game chunks to workers, aggregates W/D/L, runs SPRT, and reports to GitHub pull requests. It can merge a passing PR automatically when a GitHub token is configured.

The implementation is `tools/ttest/server.py`, `tools/ttest/worker.py`, and `tools/ttest/cli.py`. Only the Python standard library is required, plus `tools/match.py`, which supplies the game harness and SPRT math.

## Data model and request flow

SQLite stores invites, workers, builds, tests, and chunks. Worker credentials are 32-byte random tokens shown once at registration and stored as SHA-256 hashes. Invite codes are hashed the same way. Admin and worker requests use bearer tokens, the server validates every game count, and chunk leases expire so a dead worker cannot hold work forever.

A test names a base ref and a candidate ref, a time control (`depth:5`, `movetime:100`, or `tc:10+0.1`), shared and per-side UCI options, SPRT bounds, `max_games`, and `chunk_games`. Creating a test resolves and fetches both refs, queues builds for the automatic build targets, and lets workers claim chunks as soon as ready builds exist for their target. Candidate is engine A and baseline is engine B, so candidate wins are the ones SPRT scores.

Chunks carry their own seed so workers shuffle the opening set independently. Results include candidate wins, draws, baseline wins, and an optional PGN. The server recomputes LLR from totals with the same logistic SPRT class used by `tools/match.py`. A test ends as `passed` on accept H1, `failed` on accept H0, or `inconclusive` when it reaches `max_games`.

Builds are keyed by commit SHA and target. The server builds its own target with `./build.sh --release arsenic` from a temporary git worktree and stores the artifact with a SHA-256 checksum. Other platform builds are uploaded with `cli.py upload-build`, and workers verify the checksum after download.

## GitHub integration

Create a webhook for `https://ttest.spectoria.dev/github/webhook` with content type `application/json` and the same secret as `TTEST_GITHUB_WEBHOOK_SECRET`. Subscribe to pull request events. Tests start when a PR is opened, reopened, synchronized, or labeled with `ttest` and carries that label. A new push cancels older active tests for the PR, and closing the PR cancels its tests.

Set `TTEST_GITHUB_TOKEN` to a token with repository contents read, commit status write, pull request write, and issues write permissions. The server posts a pending commit status and a comment when a test starts, then posts success or failure and a result comment when it ends. With `TTEST_AUTO_PROMOTE=1` it calls the GitHub merge API on a passing PR; set `TTEST_AUTO_PROMOTE=0` to leave merging to a maintainer. Without a token, GitHub notifications are skipped and everything else still works.

## Server deployment

A reverse proxy should terminate HTTPS and pass the real client IP to the server. Caddy block for a server on `127.0.0.1:8180` behind Cloudflare Tunnel:

```caddyfile
http://ttest.spectoria.dev {
    reverse_proxy 100.96.107.18:8180 {
        header_up X-Forwarded-Proto https
        header_up X-Forwarded-For {http.request.header.CF-Connecting-IP}
        header_up X-Real-IP {http.request.header.CF-Connecting-IP}
    }
}
```

Run the server as a systemd service with secrets in an environment file readable only by the service user:

```ini
[Unit]
Description=Trioxide Test server
After=network-online.target tailscaled.service
Wants=network-online.target tailscaled.service

[Service]
User=specter
Group=specter
WorkingDirectory=/opt/ttest
EnvironmentFile=/opt/ttest/ttest.env
ExecStart=/usr/bin/python3 /opt/ttest/tools/ttest/server.py \
  --host 100.96.107.18 --port 8180 \
  --data-dir /opt/ttest/data --repo /opt/ttest/arsenic \
  --public-url https://ttest.spectoria.dev
Restart=always
RestartSec=3
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
```

Environment variables:

```text
TTEST_ADMIN_TOKEN              admin bearer token for the CLI and admin API
TTEST_GITHUB_WEBHOOK_SECRET    GitHub webhook HMAC secret
TTEST_GITHUB_TOKEN             optional GitHub API token
TTEST_GITHUB_REPO              owner/repo, for example HuntedByTheIRS/arsenic
TTEST_GITHUB_LABEL             PR label that starts a test, default ttest
TTEST_AUTO_PROMOTE             1 to merge passing PRs, 0 to disable
TTEST_PUBLIC_URL               public base URL used in links and worker setup
TTEST_AUTO_TARGETS             comma-separated automatic build targets, default host target
TTEST_DEFAULT_CONTROL          default time control, default depth:5
TTEST_DEFAULT_MAX_GAMES        default max_games, default 2000
TTEST_DEFAULT_CHUNK_GAMES      default chunk_games, default 20
TTEST_LEASE_SECONDS            chunk lease length, default 3600
TTEST_HEARTBEAT_SECONDS        worker heartbeat interval guidance, default 30
TTEST_BUILD_IMAGE              optional docker image for isolated commit builds
```

Start the server locally for development with:

```bash
TTEST_ADMIN_TOKEN=dev-token python3 tools/ttest/server.py \
  --host 127.0.0.1 --port 8180 --data-dir /tmp/ttest-data \
  --repo /tmp/ttest-arsenic --public-url http://127.0.0.1:8180
```

The server clones missing repositories at startup. It never runs untrusted shell text from requests: git operations use validated refs and fixed build commands. Set `TTEST_BUILD_IMAGE` to a builder image to run commit builds through `docker run --network none` with only the worktree mounted and a sanitized environment, so commit build scripts cannot read server secrets or reach the network.

## Admin CLI

The CLI talks to a running server. Set `TTEST_SERVER_URL` and `TTEST_ADMIN_TOKEN` or pass `--server` and `--admin-token`.

```bash
python3 tools/ttest/cli.py invite --uses 5 --hours 48 --note "laptop fleet"
python3 tools/ttest/cli.py create --base main --candidate feature/nnue \
  --name "NNUE candidate" --time-control depth:5 \
  --max-games 2000 --chunk-games 20 --option Hash=16
python3 tools/ttest/cli.py status
python3 tools/ttest/cli.py status 1
python3 tools/ttest/cli.py wait 1 --timeout 3600
python3 tools/ttest/cli.py cancel 1 --reason "superseded"
python3 tools/ttest/cli.py upload-build --commit 0123456789abcdef0123456789abcdef01234567 \
  --target windows-x64 --file build/arsenic/arsenic.exe --filename arsenic.exe
python3 tools/ttest/cli.py builds
```

`wait` exits 0 when the test passes, 1 when it fails or is inconclusive, and 2 when it is cancelled or errors.

## Workers

Workers detect targets like `linux-x64`, `linux-arm64`, `windows-x64`, `macos-x64`, and `macos-arm64`. A new worker needs an invite code once; it saves its secret in `--work-dir/worker.json` and reuses it later. It downloads both builds into `--work-dir/builds/<id>`, verifies each SHA-256, runs `match.py` for the chunk, and submits W/D/L plus PGN. `--concurrency N` runs N chunks at once and `--once` exits after one chunk.

The web page at `/worker` shows the commands for Linux, macOS, and Windows PowerShell. Workers can also run from a repository checkout:

```bash
python3 tools/ttest/worker.py --server https://ttest.spectoria.dev \
  --invite INVITE_CODE --name office-laptop --work-dir ~/.ttest-worker
```

A downloaded worker needs `worker.py` and `match.py` in the same directory (or pass `--match-script`). Termination signals stop active match processes and release work.

## Security notes

The server is intended to sit behind a TLS reverse proxy. Keep it bound to localhost or a tailnet address, set a strong admin token and webhook secret, and use invite codes rather than open registration (`--open-registration` exists for a deliberately open instance). Rate limits cover general requests, registration, claims, heartbeats, results, and artifact downloads. Result validation rejects wrong game counts, unexpected workers, duplicate chunks, and stale leases.

Workers execute binaries built from tested repository commits. An invite code is therefore a trust decision. Workers can still submit false results, so keep the invite list private and inspect PGNs or worker histories for suspicious activity.

## Tests

```bash
python3 tools/ttest/test_ttest.py
```
