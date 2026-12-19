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

## NNUE training and submissions

Distributed shard training is disabled by default. The current workflow is offline training with one tool and submission of finished networks for review. The public page `/nnue` shows the published network and the self-play workflow; `/admin/nnue` shows offline submissions for review and promotion to official releases.

Contributors work from an Arsenic checkout, build the engine, install the trainer requirements, and generate self-play positions:

```bash
./build.sh --release --native arsenic
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
~/.venvs/nnue/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py selfplay \
  --engine build/arsenic/arsenic --out build/nnue/selfplay.txt \
  --games 500 --depth 6 --positions-per-game 64
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py train \
  --input build/nnue/selfplay.txt --out build/nnue/my-net.nnue \
  --hidden 256 --epochs 20 --batch-size 1024
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect --net build/nnue/my-net.nnue
```

The standalone copies served at `/worker/arsenic_nnue.py` and `/worker/nnue_requirements.txt` can be used outside a checkout:

```bash
mkdir -p ~/arsenic-nnue && cd ~/arsenic-nnue
curl -O https://ttest.spectoria.dev/worker/arsenic_nnue.py
curl -O https://ttest.spectoria.dev/worker/nnue_requirements.txt
python3 -m venv .venv
.venv/bin/pip install -r nnue_requirements.txt
.venv/bin/python arsenic_nnue.py selfplay \
  --engine /path/to/arsenic/build/arsenic/arsenic \
  --out build/nnue/selfplay.txt --games 500 --depth 6 --positions-per-game 64
.venv/bin/python arsenic_nnue.py train \
  --input build/nnue/selfplay.txt --out build/nnue/my-net.nnue
```

The 20-game example in the public page is a smoke test, not a useful training set. Training writes `my-net.nnue` and `my-net.nnue.json`. The tool supports `--init-net` to start from the current published network and `--device cpu` for machines without CUDA. Test the candidate against the embedded network with `tools/match.py` before submitting; see `tools/nnue/README.md` for the self-play options, dataset format, manifest fields, and match command. Validation loss is not comparable across different datasets.

Contributors create a worker key in `/account` and submit the network. The account must be active; pending accounts get a 403 error until an administrator approves them. The server validates the TROXNNUE header and checksum, stores the file privately under the data directory, and records a pending submission. Pending and rejected networks are not published. Accepted networks appear for review at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`; the `arsenic-nnue` root is reserved for official releases. Submission status and reviewer notes are listed under "My NNUE submissions" on `/account`.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/my-net.nnue --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY \
  --match-result "200 games vs embedded, YOUR SCORE AND ELO"
```

The upload endpoint is `POST /api/nnue/submit` with a Bearer worker key. It accepts JSON with `filename`, `nnue_b64`, `metadata`, and optional `notes`; metadata is normalized server-side to a single schema including run configuration and match evidence. Administrators review submissions at `/admin/nnue`, filter by status, download the file for testing, open the accepted potential copy, mark submissions accepted or rejected with a note, reopen a decision, and promote an accepted network after confirming it was tested in a match. Promotion uses the shared manifest builder, writes `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json` to both the local data directory and the publish directory, removes the potential copy, and prunes retained versions with `TTEST_NNUE_KEEP_VERSIONS`. Each decision is written to the audit log.

The server serves the official network from the `arsenic-nnue` root (`arsenic.nnue` and `manifest.json`). The publish directory and public URL stay configurable with `TTEST_NNUE_PUBLISH_DIR` (default `/mnt/storage/files/arsenic-nnue`) and `TTEST_NNUE_PUBLIC_URL` (default `https://files.spectoria.dev/arsenic-nnue`). The root holds only official releases and accepted networks wait under `potential/`. Builds read the expected network SHA-256 from `manifest.json`, so promotion does not require editing `buildstd/nnue.sh`. Distributed rounds, trainer approval, and the legacy `/worker/nnue_train.py` and `/worker/nnue_worker.py` downloads stay hidden behind `TTEST_NNUE_DISTRIBUTED=1` until that workflow resumes.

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

Copy both `ttest/` and `tools/nnue/` to `/opt/ttest/app`. The public trainer downloads resolve `tools/nnue/arsenic_nnue.py` and `tools/nnue/requirements.txt` relative to the `ttest` package parent, so missing `tools/nnue` makes `/worker/arsenic_nnue.py` and `/worker/nnue_requirements.txt` return 404. Startup logs a warning when those assets are missing, and the `/nnue` page hides the download button.

The GitHub webhook points at `/github/webhook`, verifies `X-Hub-Signature-256`, ignores other repositories, starts tests for PRs carrying the configured label, cancels stale tests when a PR updates or closes, and reports commit statuses and comments when a GitHub token is configured.
