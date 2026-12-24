# Trioxide Test

Trioxide Test is the distributed test runner for Arsenic. It lives in its own top-level `ttest/` package and runs as a Flask application behind Waitress, with Jinja templates, static assets, SQLite storage, a worker API, and an admin CLI.

The server resolves git refs, builds commits on the server or accepts uploaded platform builds, leases game chunks to workers, aggregates W/D/L, runs SPRT, reports status to GitHub pull requests, and merges passing PRs when configured.

## Layout

```
ttest/
  app.py, __main__.py     Flask app factory and Waitress entry point
  config.py               environment and CLI configuration
  db.py, schema.sql       SQLite models for users, keys, workers, builds, tests, chunks, audit
  stats.py                SPRT, pentanomial pair statistics, Elo progression charts
  telemetry.py            benchstats parsing, rate derivation, and run comparison
  auth.py                 scrypt passwords, sessions, CSRF, access decorators
  service.py              test creation, worker scheduling, webhook handling, promotion, bisection, tournaments
  routes/                 public, auth, account, admin, admin API, worker API, webhook blueprints
  templates/, static/     Jinja templates and CSS/JS assets
  worker.py               cross-platform standard-library worker
  selfplay_worker.py      standard-library distributed self-play contributor script
  selfplay.py             self-play position validation and gzip shard helpers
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

On Windows, run `python` in place of `python3` and use the virtualenv's `Scripts` directory.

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
- `TTEST_GITHUB_REPO`, `TTEST_GITHUB_REF`, `TTEST_GITHUB_LABEL`, `TTEST_GITHUB_TOKEN`, `TTEST_GITHUB_WEBHOOK_SECRET`: GitHub integration. Worker script links use raw GitHub URLs from `TTEST_GITHUB_REPO` and `TTEST_GITHUB_REF` (default `main`).
- `TTEST_AUTO_PROMOTE`: merge passing PR tests automatically when set to 1.
- `TTEST_AUTO_APPROVE_USERS`, `TTEST_AUTO_APPROVE_WORKERS`: skip approval queues when set to 1.
- `TTEST_BUILD_IMAGE`: Docker image used for isolated commit builds. The image runs with no network and only the worktree mounted.
- `TTEST_AUTO_TARGETS`: comma-separated default build targets. The default is the server host target.
- `TTEST_SECURE_COOKIES`: force Secure cookies on or off. Defaults to on for HTTPS public URLs.
- `TTEST_SELFPLAY_PUBLISH_DIR`, `TTEST_SELFPLAY_PUBLIC_URL`: fileserver directory and public URL for the distributed self-play dataset (default `/mnt/storage/files/arsenic-dataset` and `https://files.spectoria.dev/arsenic-dataset`).
- `TTEST_SELFPLAY_UPLOAD_LIMIT`, `TTEST_SELFPLAY_TEXT_LIMIT`, `TTEST_SELFPLAY_BATCH_GAMES`, `TTEST_SELFPLAY_MAX_BATCH_GAMES`: distributed self-play upload limits and batch sizing.

## Worker setup

Workers need Python 3 only. Download both scripts from their raw GitHub URLs:

```bash
curl -O https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/worker.py
curl -O https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/tools/match.py
python3 worker.py --server https://ttest.spectoria.dev --key YOUR_WORKER_KEY --name my-machine
```

The user-facing guide is at `/worker`. Workers register once, save credentials in `~/.ttest-worker/worker.json`, download builds with SHA-256 verification, run `tools/match.py`, and submit results and PGNs. A pending worker logs that it is waiting and retries until an administrator approves it. Workers may pass `--bench-nps` to report measured engine throughput for hardware-normalized metrics, and they download tournament networks with SHA-256 verification before passing `EvalFile` to the engines.

## NNUE training and submissions

Training is offline. The Bullet crate in `tools/nnue/bullet` trains a TROXNNUE v4 network (`(768 -> hidden) x2 -> 1`, SCReLU, eight material output buckets) or a v5 mirrored king-bucket network (`--format v5 --king-buckets 8` or `16`) from self-play data, and `tools/nnue/bullet_export.py` converts its quantised checkpoint into a `.nnue` file. The server validates TROXNNUE v1, v2, v4, and v5 submissions, stores pending files privately, and lets administrators review and promote accepted networks. Version 5 submissions are validated with their king bucket count and 32-entry layout table, and both are recorded in submission and promotion metadata. Distributed NNUE training is not part of Trioxide Test.

Contributors work from an Arsenic checkout. The primary training dataset is the compressed AXCP public self-play dataset served by Trioxide Test:

```bash
python3 build.py --release --native arsenic
python3 -m venv ~/.venvs/nnue
~/.venvs/nnue/bin/pip install -r tools/nnue/requirements.txt
(cd tools/nnue/bullet && cargo build --release)
python3 build.py net
tools/nnue/bullet/target/release/arsenic-bullet \
  --axcp build/nnue/public-selfplay.axcp \
  --out-dir build/nnue/bullet --net-id my-net \
  --hidden 512 --target-positions 330000000 \
  --batch-size 16384 \
  --lr 0.001 --final-lr 0.00001 \
  --wdl 0.0 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/bullet_export.py \
  build/nnue/bullet/my-net-10/quantised.bin \
  build/nnue/my-net.nnue --hidden 512 --buckets 8 --eval-scale 400
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py inspect \
  --net build/nnue/my-net.nnue
```

On Windows, use `python` in place of `python3` and `~/.venvs/nnue/Scripts/python.exe` in place of `~/.venvs/nnue/bin/python`.

`python3 build.py net` runs `arsenic_nnue.py dataset --incremental --format axcp` and downloads the public dataset into compressed AXCP shards at `build/nnue/public-selfplay.axcp`, with `build/nnue/public-selfplay.manifest.json` and `build/nnue/public-selfplay.axcp.state.json` beside it. Rerunning it fetches only new shards and models, and the download needs only Python 3 with the standard library. Shards download in parallel with 32 threads by default; `--jobs N` or `NET_JOBS=N` changes the count. `NET_SERVER` and `NET_OUT` override the server or output path. AXCP is the only stored and served dataset format; use `axcp bullet` or `axcp decode` on the downloaded directory when a tool needs BulletFormat or text lines. The trainer's native AXCP loader decodes frames asynchronously in worker threads, prefetches through bounded queues, and shuffles through a bounded buffer; `--axcp-threads`, `--axcp-prefetch`, `--axcp-shuffle`, `--axcp-chunk`, and `--axcp-seed` tune it. No text intermediate, `bullet_data.py`, `convert`, or separate `shuffle` pass is needed.

The Python helper handles export, inspection, and submission and additionally has a `selfplay` and local `datagen` path for extra positions; training uses the Rust `arsenic-bullet` binary and needs Cargo with the CUDA toolkit. The public dataset recipe uses handcrafted evaluation, depth 4 play, depth 6 labels, 32 positions per game, the 4096-line openings suite, and 20/1000 random legal moves after the opening. The tuned recipe keeps `--wdl 0.0` and `--eval-scale 400` for scored self-play data and trains for about 330M positions with `--target-positions 330000000` (10 superbatches on the 32.4M snapshot, 24 on the 13.9M v488 dataset). The v488 24-epoch network scored +68.6 Elo over the previous embedded network in 200 depth-6 games; its old 20,000-position validation set shared 82% of board keys with v488, so filter fresh validation rows by normalized board key. The promoted snapshot 811 network is the 10-superbatch run; it scored 74.86 cp MAE on 16,864 fresh disjoint positions against 78.87 for the v488 network and won 61.5% (+81.4 Elo) over 200 depth-6 games. Two-column static labels without search scores keep the trainer defaults (`--wdl 0.0`, `--eval-scale 271.5856`) and export on that scale.

Self-play submissions keep the existing four-field FEN dedup key and also deduplicate lines that share the normalized NNUE board key, ignoring castling, en passant, and move counters. Each batch records `board_duplicate_groups`, `board_duplicate_lines`, and `board_conflict_groups` for lines dropped within that submission, reports them in the submit response and admin pages, and resets them on requeue. Older batches and cross-batch duplicates are not rescanned, so the metrics describe each new batch rather than the full historical dataset. AXCP shard entries in the manifest and index pages carry the producing batch's `recipe_sha256`, `openings_sha256`, `worker_version`, `contributor`, and `created_at` metadata. Startup migration rebuilds older version 2 pages that lack these optional fields and updates their descriptors while leaving shard files untouched.

Test the candidate against the embedded network with `tools/match.py` before submitting. Run `tools/tactics.py --engine build/arsenic/arsenic --eval-file build/nnue/my-net.nnue --depth 12` as well and require exit code 0 with `Gate: PASS`; promotion from `/admin/nnue` asks the administrator to confirm both the match test and the tactics gate. See `tools/nnue/README.md` for the tuning tables, self-play options, dataset format, manifest fields, and match command. `validate.py` gives a comparable loss on a fixed held-out dataset; raw validation loss is not comparable across different datasets.

Contributors create a worker key in `/account` and submit the network with `arsenic_nnue.py submit`. The account must be active; pending accounts get a 403 error until an administrator approves them. The server validates the TROXNNUE header and checksum, stores the file privately under the data directory, and records a pending submission. Pending and rejected networks are not published. Accepted networks appear for review at `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`; the `arsenic-nnue` root is reserved for official releases. Submission status and reviewer notes are listed under "My NNUE submissions" on `/account`.

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py submit \
  --net build/nnue/my-net.nnue --server https://ttest.spectoria.dev \
  --key YOUR_WORKER_KEY \
  --match-result "200 games vs embedded, YOUR SCORE AND ELO"
```

The upload endpoint is `POST /api/nnue/submit` with a Bearer worker key. It accepts JSON with `filename`, `nnue_b64`, `metadata`, and optional `notes`; metadata is normalized server-side to a single schema including format version, hidden size, output buckets and eval scale for v4 and v5, king buckets and bucket layout for v5, run configuration, and match evidence. Administrators review submissions at `/admin/nnue`, filter by status, download the file for testing, open the accepted potential copy, mark submissions accepted or rejected with a note, reopen a decision, and promote an accepted network after confirming both that it was tested in a match and that the `tools/tactics.py` gate passed with the candidate network. Promotion uses the shared manifest builder, writes `arsenic.nnue`, `arsenic-v<N>.nnue`, `weights-v<N>.npz`, and `manifest.json` to both the local data directory and the publish directory, removes the potential copy, and prunes retained versions with `TTEST_NNUE_KEEP_VERSIONS`. The manifest records `promotion_evidence` with the match and tactics confirmations, and each decision is written to the audit log.

The server serves the official network from the `arsenic-nnue` root (`arsenic.nnue` and `manifest.json`). The publish directory and public URL stay configurable with `TTEST_NNUE_PUBLISH_DIR` (default `/mnt/storage/files/arsenic-nnue`) and `TTEST_NNUE_PUBLIC_URL` (default `https://files.spectoria.dev/arsenic-nnue`). The root holds only official releases and accepted networks wait under `potential/`. Builds read the expected network SHA-256 from `manifest.json`, so promotion does not require editing `buildstd/nnue.py`.

## Distributed self-play dataset

Trioxide Test hosts a continuously growing public position dataset at `/selfplay` and `/selfplay/manifest.json`. Contributors download `selfplay_worker.py` from its raw GitHub URL (`https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/selfplay_worker.py`), run it on their own hardware, and upload the resulting `FEN | score | result` lines. The worker claims a unique deterministic seed through `POST /api/selfplay/claim` using an account worker key, downloads `openings_random.txt` from `/worker/openings_random.txt` (or uses a local text file or Polyglot `.bin` book from `--openings` or `ARSENIC_OPENINGS`), runs `datagen` with the server recipe (handcrafted evaluation, depth 4 play, depth 6 labels, 32 positions per game, the 4096-line openings suite, and 20/1000 random legal moves after the opening), compresses the output, and submits it to `POST /api/selfplay/submit`.

The worker is built for unattended background operation: `--background` validates the server and key before detaching, keeps the key in the environment instead of child argv, logs to `WORKDIR/selfplay.log` (rotated at 5 MiB with one backup), and daemonizes with a per-work-dir lock file. `--status` shows the pid, pending batch age, generated or temporary output size, log modification age, and the last log lines; `--stop` terminates the worker process tree, including a running datagen child. It builds `build/datagen/datagen` from the checkout when it is missing or reports debug or sanitizer flags, with bounded build jobs, then runs a private copy in the work directory so later test builds cannot replace the running binary. It retries server network errors and datagen crashes with backoff, keeps a `pending.json` record and generated output so an interrupted generation or upload resumes on the next start, downloads the canonical server `openings_random.txt` on every start (falling back to the cached copy only if the download fails), uses half the CPU cores at POSIX nice 10 by default, and keeps running indefinitely until stopped. Override `--workers` and `--nice` for other machines. Version 1.4 validates flag ranges, treats non-429 4xx claim responses as fatal, stops after three consecutive rejected submissions, logs datagen progress lines into the worker log, reports the last datagen output in the 30-second heartbeat, restarts generation after 10 minutes without datagen output, and passes the server recipe's skip, random-opening, and controlled move-randomness settings to datagen. Version 1.5 accepts a local Polyglot `.bin` book through `--openings` or `ARSENIC_OPENINGS`, checks that its size is a non-zero multiple of 16 bytes, and forwards `--book-plies N` to datagen when set. Version 1.6 checks `build/build.ninja` and rebuilds `build/datagen/datagen` with `--release --native` when it was produced by a debug (`-O0`) or sanitizer build, and warns when an explicitly passed `--datagen` binary is unoptimized. Version 1.7 asks the binary itself with `datagen --build-info` before falling back to `build/build.ninja`, so a debug binary left by tests is rebuilt even when another release build has since rewritten `build.ninja`, and it runs a private work-directory copy to keep a long-lived worker on the optimized binary. Version 1.8 forwards optional `label_nodes`, `label_endgame_depth`, and `label_endgame_pieces` recipe fields to datagen when they are set; the defaults keep the existing flags and adaptive endgame labeling off.

The server computes quality metrics while it validates each submitted batch. The per-batch summary covers score distribution, result rates, Brier calibration at eval scale 400, clip rate at plus or minus 10000, piece count and material histograms, within-batch board duplicate and conflict counts, and recipe and worker provenance. The database stores one JSON summary per accepted batch and an incremental aggregate in `selfplay_state`; older databases gain the columns through the startup migration. `manifest.json` carries a compact `quality` object with covered batch and position counts and a `quality_url`, and `GET /api/selfplay/quality` or `GET /selfplay/quality.json` returns the full aggregate plus paginated per-batch summaries with `limit` and `before_id`. The admin and public self-play pages render the aggregate, and admin batch rows show each batch summary.

Contributor prerequisites and reboot persistence:

```bash
# First run: Python 3, git, Ninja, a C++23 compiler, and network access.
git clone https://github.com/HuntedByTheIRS/arsenic.git
cd arsenic
curl -fsSL https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main/ttest/selfplay_worker.py -o selfplay_worker.py
export TTEST_WORKER_KEY='YOUR_WORKER_KEY'
python3 selfplay_worker.py --server https://ttest.spectoria.dev --background
```

On Windows, use `python` in place of `python3`.

`--background` survives closing the terminal but not reboot. On Linux, run it under a systemd user service so it restarts on login:

```ini
# ~/.config/systemd/user/ttest-selfplay.service
[Unit]
Description=Trioxide Test self-play contributor
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/arsenic
EnvironmentFile=%h/.config/ttest-selfplay.env
ExecStart=/usr/bin/python3 %h/arsenic/selfplay_worker.py --server https://ttest.spectoria.dev
Restart=always
RestartSec=15
Nice=10

[Install]
WantedBy=default.target
```

Put `TTEST_WORKER_KEY=...` in `~/.config/ttest-selfplay.env` with mode 600, then run `systemctl --user daemon-reload && systemctl --user enable --now ttest-selfplay.service`. On macOS use a launchd plist with `KeepAlive` pointing at the same command; on Windows use Task Scheduler at logon. The worker and `build.py` run natively on Windows with `python` in place of `python3` when Ninja and a C++23 compiler are installed; pass `--datagen PATH` to a prebuilt `datagen.exe` to skip the build, and `--stop` uses `taskkill /T` to terminate the datagen child.

The server validates every line, deduplicates positions by their first four FEN fields against all earlier contributions, stores newly added positions in immutable AXCP shards under `<publish dir>/axcp/shards`, and increments the live dataset version. AXCP shards use the shared model under `axcp/models/` and the manifest at `axcp/manifest.json`; this is the only published and stored representation, with AXCP storing sequential games near 1.5 bytes per position and independent positions up to about 11 bytes per position. The server writes only the current `manifest.json`, the `axcp/manifest.json` top manifest, and the open shard index page after an accepted batch. Trioxide Test serves `/selfplay/manifest.json`, `/selfplay/axcp/manifest.json`, paged AXCP shard indexes, AXCP shard and model files, `/selfplay/contributors.json`, and worker files. On startup it repacks any accepted batch that lacks an AXCP shard and then removes the old text shards, binary shards, legacy index pages, and combined archives once every accepted batch has AXCP coverage.

The manifest has `format_version` 3, is AXCP-only, and lists position and compressed byte totals, shard and batch counts, the recipe, contributor totals, and a 20-entry contributor summary with `contributors_url`. AXCP pages live under `axcp/index/` and follow the version 2 AXCP manifest layout in `axcp/SPEC.md`. Each page covers 128 shards; sealed pages are immutable and only the open page changes as shards are appended. The top manifest includes `axcp_format`, `axcp_schema_id`, `axcp_positions`, `axcp_shards_count`, and `axcp_manifest_url`. `arsenic_nnue.py dataset --incremental` reads the AXCP pages and a local state file to download only new shards and models, verifying each page and shard SHA-256. Accepted and failed batches, contributor leaders, and dataset stats are visible on `/selfplay` and `/admin/selfplay`, and a contributor's recent batches appear under "My self-play contributions" on `/account`.

Offline NNUE training uses the compressed AXCP public dataset downloaded from an Arsenic checkout with `python3 build.py net`:

```bash
python3 build.py net
```

The helper verifies each immutable AXCP shard and model SHA-256 and downloads only shards missing from `build/nnue/public-selfplay.axcp.state.json`, fetching shards in parallel and removing any unfinished download before retrying. Train directly with `arsenic-bullet --axcp build/nnue/public-selfplay.axcp`; the native loader decodes frames asynchronously, prefetches through bounded queues, and shuffles through a bounded buffer. Convert the downloaded directory locally with `axcp bullet` or `axcp decode` when another tool needs BulletFormat or text lines. The server keeps the AXCP dataset under `<publish dir>/axcp` and publishes its manifest URL, position count, and shard count in the main dataset manifest. The direct helper form is:

```bash
~/.venvs/nnue/bin/python tools/nnue/arsenic_nnue.py dataset \
  --server https://ttest.spectoria.dev \
  --incremental --format axcp --jobs 32 \
  --out build/nnue/public-selfplay.axcp
```

Configuration variables are `TTEST_SELFPLAY_PUBLISH_DIR` (default `/mnt/storage/files/arsenic-dataset`), `TTEST_SELFPLAY_PUBLIC_URL` (default `https://files.spectoria.dev/arsenic-dataset`), `TTEST_SELFPLAY_UPLOAD_LIMIT` (compressed upload bytes, default 32 MiB), `TTEST_SELFPLAY_TEXT_LIMIT` (decompressed bytes, default 256 MiB), `TTEST_SELFPLAY_BATCH_GAMES` (default 2000), and `TTEST_SELFPLAY_MAX_BATCH_GAMES` (default 10000).

## Test statistics and testing tools

Chunk results may include `pair_results`, a five-entry list counting completed game pairs by candidate score in the order 0, 0.5, 1, 1.5, 2. A pair covers two games, so the pair count times two must equal the chunk game count. `tools/match.py` now schedules two games per opening with reversed colors and prints a `Pair results:` summary line, and the worker forwards those counts automatically. Tests display pentanomial score and Elo with the logistic error bar, and store the aggregate counts in `tests.pentanomial_json`. The test API exposes `pentanomial` and `sprt_state.pentanomial` when complete pair data exists.

Each chunk result may also report `nodes` and `elapsed_ms`. Stored chunk and test views compute NPS, NPS per core, and the ratio to the worker's `bench_nps` benchmark. Workers register with `cpu_model` and an optional `--bench-nps` value, and `/api/workers` reports `nps_per_core`. This normalizes throughput across machines without changing match rules.

Search telemetry uses the existing UCI `benchstats` output. Import a run with `POST /api/admin/telemetry` and an `output` string, or pass a `summary` object of counters. List runs at `GET /api/admin/telemetry` and compare two runs at `GET /api/admin/telemetry/compare?baseline=ID&candidate=ID`. The comparison reports raw counter deltas and derived rates such as TT hit rate, cutoff rate, pruning success rates, and LMR research rate.

Tests can define ordered `stages` such as STC then LTC. Each stage provides `name`, `control`, and optional `sprt`, `max_games`, and `chunk_games`; missing values inherit the top-level configuration. When SPRT accepts H1 in a non-final stage, the test resets its counters for the next stage, cancels outstanding chunks from the finished stage, records the stage summary in `stage_results`, and serves the next stage control to workers. The test detail page shows the active stage and completed stage history.

NNUE submissions record lineage metadata. Submissions may pass `parent_sha256` or `init_net.sha256`, and `match_results` entries with opponent hashes, games, W/D/L, Elo, control, and notes. The server resolves ancestor chains across candidates and the official network, stores them in candidate columns and metadata, returns them from `GET /api/nnue/lineage/<sha256>`, and writes `parent_sha256` and `lineage` into promoted `manifest.json` files. Pending and rejected candidates stay private on the public lineage endpoint.

Automatic regression bisection is available at `/api/admin/bisects`. Create one with `good_ref`, `bad_ref`, and test configuration. The scheduler creates midpoint tests against each commit's parent, advances the bounds from test outcomes, and finishes with `first_bad_sha`, or stops on an inconclusive, cancelled, or errored probe. Bisections can be listed, inspected, and cancelled.

Automatic NNUE tournaments are available at `/api/admin/nnue/tournaments`. A tournament names a base ref, a list of accepted or promoted candidate ids (use `0` or `official` for the published network), and test configuration. The server builds a round robin, schedules one pairing at a time as a same-build test, and gives claiming workers signed network downloads through `/api/worker/nnue/<id>`. The worker passes each network to the engine with `EvalFile`. Completed pairings update standings with games, W/D/L, score percentage, and Elo.

## CLI

```bash
ttest-cli create-user --username alice --password long-password --role user --status active
ttest-cli users
ttest-cli create --base main --candidate feature/nnue --time-control depth:5
ttest-cli create --base main --candidate feature/nnue --stage stc=tc:10+0.1 --stage ltc=tc:60+0.6
ttest-cli status
ttest-cli wait 1 --timeout 3600
ttest-cli cancel 1 --reason "superseded"
ttest-cli upload-build --commit SHA --target windows-x64 --file build/arsenic.exe
ttest-cli builds
ttest-cli workers
ttest-cli telemetry-import --file benchstats.txt --label base --commit SHA --depth 8
ttest-cli telemetry-runs
ttest-cli telemetry-compare 1 2
ttest-cli bisect --good main --bad feature/regression --time-control depth:5
ttest-cli bisects
ttest-cli bisect-show 1
ttest-cli nnue-tournament --networks 0,3,4 --base main --time-control tc:10+0.1
ttest-cli nnue-tournaments
ttest-cli nnue-tournament-show 1
```

The CLI talks to `/api/admin/*` with `TTEST_ADMIN_TOKEN` and uses public `/api/status`, `/api/tests/<id>`, `/api/builds`, and `/api/workers` for status output.

## Tests

```bash
/path/to/venv/bin/python -m unittest discover -s ttest/tests -v
```

The suite covers registration and admin approval, login and logout, CSRF checks, admin access control and user management, worker registration and approval, chunk lease and result lifecycle, PGN storage, test creation validation, owner cancellation, webhook deduplication and cancellation, auto-promotion and merge failure handling, build upload and retry, page rendering, SPRT parity with `tools/match.py`, worker summary and parsing helpers, pentanomial pair statistics and Elo progression, NNUE v4 and v5 validation and promotion metadata, NNUE lineage metadata, distributed self-play claims, deduplicated shard merging, dataset downloads and contributor pages, telemetry import and comparison, STC and LTC stage transitions, bisection scheduling, hardware normalization, and automatic NNUE tournaments.

## Deployment

The thinkpad server runs the package from `/opt/ttest/app` with a virtualenv at `/opt/ttest/venv` and data in `/opt/ttest/data`. The systemd unit is `ttest.service`. The public hostname is `https://ttest.spectoria.dev`, routed through Cloudflare Tunnel and Caddy to `100.96.107.18:8180`. The self-play dataset lives on the fileserver at `/mnt/storage/files/arsenic-dataset` (AXCP shards and model under `axcp/`, `manifest.json`, `contributors.json`, and paged AXCP indexes under `axcp/index/`), served at `https://files.spectoria.dev/arsenic-dataset`; set `TTEST_SELFPLAY_PUBLISH_DIR` and `TTEST_SELFPLAY_PUBLIC_URL` if the mount or URL changes. Startup migration removes older `shards/`, `index/legacy/`, `arsenic-selfplay.txt.gz`, and `arsenic-selfplay.data.gz` files once every accepted batch has an AXCP shard.

TTest pages, README commands, and `manifest.json` point worker scripts at raw GitHub URLs for `TTEST_GITHUB_REPO` and `TTEST_GITHUB_REF` (default `https://raw.githubusercontent.com/HuntedByTheIRS/arsenic/main`), so script updates take effect with a push instead of a redeploy. Copy both `ttest/` and `tools/nnue/` to `/opt/ttest/app`, and copy `tools/openings_random.txt` to `/opt/ttest/app/tools/openings_random.txt` so `/worker/openings_random.txt` serves the self-play openings. Legacy `/worker/...` script routes still serve local copies from the app tree; missing `tools/nnue` makes `/worker/arsenic_nnue.py` and `/worker/nnue_requirements.txt` return 404. The NNUE page shows the Bullet training workflow; contributors build the Rust trainer from the checkout.

The GitHub webhook points at `/github/webhook`, verifies `X-Hub-Signature-256`, ignores other repositories, starts tests for PRs carrying the configured label, cancels stale tests when a PR updates or closes, and reports commit statuses and comments when a GitHub token is configured.
