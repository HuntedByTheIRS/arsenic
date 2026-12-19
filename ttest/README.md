# Trioxide Test

Trioxide Test is the distributed test runner for Arsenic. It lives in its own top-level `ttest/` package and runs as a Flask application behind Waitress, with Jinja templates, static assets, SQLite storage, a worker API, and an admin CLI.

The server resolves git refs, builds commits on the server or accepts uploaded platform builds, leases game chunks to workers, aggregates W/D/L, runs SPRT, reports status to GitHub pull requests, and merges passing PRs when configured.

## Layout

```
ttest/
  app.py, __main__.py     Flask app factory and Waitress entry point
  config.py               environment and CLI configuration
  db.py, schema.sql       SQLite models for users, keys, workers, builds, tests, chunks, audit
  auth.py                 scrypt passwords, sessions, CSRF, access decorators
  service.py              test creation, worker scheduling, webhook handling, promotion
  routes/                 public, auth, account, admin, admin API, worker API, webhook blueprints
  templates/, static/     Jinja templates and CSS/JS assets
  worker.py               cross-platform standard-library worker
  cli.py                  admin and status CLI
  tests/test_ttest.py     Flask test client suite
  requirements.txt        Flask and Waitress
```

## Accounts and registration

Registration is open by default and creates a pending account. An administrator approves, disables, or promotes accounts from `/admin/users`. Disabling an account revokes its worker keys and disables its workers. Passwords are hashed with scrypt, sessions use signed HttpOnly cookies with SameSite=Lax and Secure when the public URL is HTTPS, and every form POST requires a session CSRF token. Signed-in users can change their password from `/account`.

Signed-in users create worker keys in `/account`. A worker key is shown once; the server stores only its SHA-256 hash. Users can revoke keys at any time. Newly registered workers start in `pending` state and keep sending heartbeats while they wait for an administrator to approve them in `/admin/workers`.

## Admin panel

Administrators sign in through `/login` and use `/admin` for:

- Dashboard counts, pending accounts, pending workers, recent tests, system settings, and audit activity.
- Users: approve, disable, enable, promote, and demote accounts. The server blocks disabling or demoting the last active administrator.
- Workers: approve, disable, and re-enable machines.
- Tests: view every test and cancel active ones.
- Builds: inspect server and uploaded builds, retry failed builds, and upload platform artifacts through the browser.
- Audit log: account, worker, test, and build actions with IP addresses.

Active users can start tests at `/tests/new` and cancel their own tests from the test page.

## Running locally

```bash
python3 -m venv /tmp/ttest-venv
/tmp/ttest-venv/bin/pip install -r ttest/requirements.txt

TTEST_SECRET_KEY=dev-secret \
TTEST_ADMIN_TOKEN=dev-token \
/tmp/ttest-venv/bin/python -m ttest \
  --data-dir /tmp/ttest-data \
  --repo /path/to/arsenic \
  --public-url http://127.0.0.1:8180 \
  --no-secure-cookies
```

Create an administrator through the CLI:

```bash
TTEST_ADMIN_TOKEN=dev-token /tmp/ttest-venv/bin/python ttest/cli.py create-user \
  --server http://127.0.0.1:8180 --username admin --password 'change-me-now' \
  --role admin --status active
```

## Configuration

Configuration comes from environment variables and CLI flags. The important variables are:

- `TTEST_SECRET_KEY`: required Flask session signing key.
- `TTEST_ADMIN_TOKEN`: bearer token for the admin HTTP API and CLI.
- `TTEST_DATA_DIR`: SQLite database, PGNs, build artifacts, and worktrees (default `/opt/ttest/data`).
- `TTEST_REPO`, `TTEST_REPO_URL`: local clone and remote for ref resolution and builds.
- `TTEST_PUBLIC_URL`: public base URL used in links and worker downloads.
- `TTEST_GITHUB_REPO`, `TTEST_GITHUB_LABEL`, `TTEST_GITHUB_TOKEN`, `TTEST_GITHUB_WEBHOOK_SECRET`: GitHub integration.
- `TTEST_AUTO_PROMOTE`: merge passing PR tests automatically when set to 1.
- `TTEST_AUTO_APPROVE_USERS`, `TTEST_AUTO_APPROVE_WORKERS`: skip approval queues when set to 1.
- `TTEST_BUILD_IMAGE`: Docker image used for isolated commit builds. The image runs with no network and only the worktree mounted.
- `TTEST_AUTO_TARGETS`: comma-separated default build targets. The default is the server host target.
- `TTEST_SECURE_COOKIES`: force Secure cookies on or off. Defaults to on for HTTPS public URLs.

## Worker setup

Workers need Python 3 only. Download both scripts from the server or use the repository copies:

```bash
curl -O https://ttest.spectoria.dev/worker/worker.py
curl -O https://ttest.spectoria.dev/worker/match.py
python3 worker.py --server https://ttest.spectoria.dev --key YOUR_WORKER_KEY --name my-machine
```

The user-facing guide is at `/worker`. Workers register once, save credentials in `~/.ttest-worker/worker.json`, download builds with SHA-256 verification, run `tools/match.py`, and submit results and PGNs. A pending worker logs that it is waiting and retries until an administrator approves it.

## Remote NNUE training

TTest also coordinates distributed NNUE training. The server keeps the dataset and a global float checkpoint, splits the dataset into one task per round submission, assigns tasks to approved trainers, averages the weights they return weighted by positions, exports a TROXNNUE v1 network, and publishes it to the files server directory configured by `TTEST_NNUE_PUBLISH_DIR` (default `/mnt/storage/files/arsenic-nnue`, public URL `https://files.spectoria.dev/arsenic-nnue`). Each completed round publishes `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json`, then starts the next round while training is running.

The public page `/nnue` shows training state, the current round, published weights, round history, and approved trainers. Administrators configure the dataset, hidden size, submissions per round, learning rate, weight decay, batch size, epochs, and seed at `/admin/nnue`; they can pause, resume, start a fresh run, and approve or disable trainers. The form also accepts an optional TROXNNUE v1 file as the starting network: it becomes version 0, is published immediately, and its hidden size overrides the hidden field. Trainers reuse the worker keys created in `/account` and register through `/api/nnue/register`; new trainers start pending and are approved at `/admin/nnue`. Completed rounds keep the newest `TTEST_NNUE_KEEP_VERSIONS` (default 10) versioned files and remove older versioned networks, weight snapshots, and submission files.

Volunteers download `nnue_train.py` (from `tools/nnue/train.py`) and `nnue_worker.py` from `/worker/`:

```bash
mkdir -p ~/ttest-nnue && cd ~/ttest-nnue
curl -O https://ttest.spectoria.dev/worker/nnue_train.py
curl -O https://ttest.spectoria.dev/worker/nnue_worker.py
python3 nnue_worker.py --server https://ttest.spectoria.dev --key YOUR_WORKER_KEY --name my-machine
```

The trainer requires NumPy and PyTorch. On CUDA machines it trains on the GPU while a CPU thread prepares the next sparse feature batch; `--cpu-fraction 0.05` trains concurrent GPU and CPU gradient shards, and `--device cpu` trains CPU-only. A trainer claims a shard, downloads the base weights and shard lines with checksums, trains locally, and uploads updated weights plus loss and timing metrics. `--once` runs one task and exits. The TTest server itself needs NumPy only to average weights and export the quantized network; it does not need PyTorch or a GPU.

To keep training running on a CPU-only host, run one or more trainer workers as services with the same approved worker key:

```ini
[Service]
ExecStart=/opt/ttest/nnue-venv/bin/python /opt/ttest/app/ttest/nnue_worker.py \
  --server http://100.96.107.18:8180 --name thinkpad-1 \
  --work-dir /opt/ttest/nnue-trainer/1 --device cpu --threads 4 --poll-interval 5
Restart=always
```

Each worker loops, claims the next available shard, trains it, and waits for the next round. Use separate work directories and names for multiple workers with the same key.

Relevant configuration:

- `TTEST_NNUE_PUBLISH_DIR`: filesystem directory where completed weights are published.
- `TTEST_NNUE_PUBLIC_URL`: public base URL written into `manifest.json` links.
- `TTEST_NNUE_KEEP_VERSIONS`: number of versioned networks and weight snapshots to keep (default 10).
- `TTEST_AUTO_APPROVE_TRAINERS`: set to 1 to skip trainer approval.
- `nnue_upload_limit` (64 MB) and `nnue_result_limit` (16 MB) bound dataset uploads and base64 weight uploads.

## CLI

```bash
ttest-cli create-user --username alice --password 'long-password' --role user --status active
ttest-cli users
ttest-cli create --base main --candidate feature/nnue --time-control depth:5
ttest-cli status
ttest-cli wait 1 --timeout 3600
ttest-cli cancel 1 --reason "superseded"
ttest-cli upload-build --commit SHA --target windows-x64 --file build/arsenic.exe
ttest-cli builds
ttest-cli workers
```

The CLI talks to `/api/admin/*` with `TTEST_ADMIN_TOKEN` and uses public `/api/status`, `/api/tests/<id>`, `/api/builds`, and `/api/workers` for status output.

## Tests

```bash
/path/to/venv/bin/python -m unittest discover -s ttest/tests -v
```

The suite covers registration and admin approval, login and logout, CSRF checks, admin access control and user management, worker registration and approval, chunk lease and result lifecycle, PGN storage, test creation validation, owner cancellation, webhook deduplication and cancellation, auto-promotion and merge failure handling, build upload and retry, page rendering, SPRT parity with `tools/match.py`, and worker summary and parsing helpers.

## Deployment

The thinkpad server runs the package from `/opt/ttest/app` with a virtualenv at `/opt/ttest/venv` and data in `/opt/ttest/data`. The systemd unit is `ttest.service`. The public hostname is `https://ttest.spectoria.dev`, routed through Cloudflare Tunnel and Caddy to `100.96.107.18:8180`.

The GitHub webhook points at `/github/webhook`, verifies `X-Hub-Signature-256`, ignores other repositories, starts tests for PRs carrying the configured label, cancels stale tests when a PR updates or closes, and reports commit statuses and comments when a GitHub token is configured.
