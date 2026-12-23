PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  email TEXT NOT NULL DEFAULT '',
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user',
  status TEXT NOT NULL DEFAULT 'pending',
  created_at REAL NOT NULL,
  approved_at REAL,
  approved_by TEXT NOT NULL DEFAULT '',
  last_login_at REAL
);

CREATE TABLE IF NOT EXISTS worker_tokens (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  label TEXT NOT NULL DEFAULT '',
  token_hash TEXT NOT NULL UNIQUE,
  created_at REAL NOT NULL,
  last_used_at REAL,
  revoked_at REAL
);

CREATE TABLE IF NOT EXISTS workers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  secret_hash TEXT NOT NULL UNIQUE,
  target TEXT NOT NULL,
  cpu_count INTEGER NOT NULL,
  concurrency INTEGER NOT NULL,
  version TEXT NOT NULL DEFAULT '',
  cpu_model TEXT NOT NULL DEFAULT '',
  bench_nps INTEGER NOT NULL DEFAULT 0,
  ip TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  last_seen REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  chunks_done INTEGER NOT NULL DEFAULT 0,
  games_done INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS builds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  commit_sha TEXT NOT NULL,
  target TEXT NOT NULL,
  ref TEXT NOT NULL DEFAULT '',
  filename TEXT NOT NULL DEFAULT '',
  rel_path TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL DEFAULT '',
  size INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'queued',
  error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  built_by TEXT NOT NULL DEFAULT 'server',
  UNIQUE(commit_sha, target)
);

CREATE TABLE IF NOT EXISTS tests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  base_sha TEXT NOT NULL,
  candidate_sha TEXT NOT NULL,
  base_ref TEXT NOT NULL DEFAULT '',
  candidate_ref TEXT NOT NULL DEFAULT '',
  pull_request INTEGER,
  pr_url TEXT NOT NULL DEFAULT '',
  pr_title TEXT NOT NULL DEFAULT '',
  pr_author TEXT NOT NULL DEFAULT '',
  config_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  finish_reason TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  games INTEGER NOT NULL DEFAULT 0,
  wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  losses INTEGER NOT NULL DEFAULT 0,
  llr REAL NOT NULL DEFAULT 0.0,
  last_activity REAL NOT NULL,
  promotion_attempted INTEGER NOT NULL DEFAULT 0,
  promoted_at REAL,
  promotion_note TEXT NOT NULL DEFAULT '',
  pentanomial_json TEXT NOT NULL DEFAULT '',
  stage_index INTEGER NOT NULL DEFAULT 0,
  stage_results_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  test_id INTEGER NOT NULL REFERENCES tests(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  games INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'available',
  worker_id INTEGER,
  lease_expires REAL,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  candidate_wins INTEGER NOT NULL DEFAULT 0,
  draws INTEGER NOT NULL DEFAULT 0,
  baseline_wins INTEGER NOT NULL DEFAULT 0,
  pgn_path TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  pair_counts_json TEXT NOT NULL DEFAULT '',
  stage INTEGER NOT NULL DEFAULT 0,
  nodes INTEGER NOT NULL DEFAULT 0,
  elapsed_ms INTEGER NOT NULL DEFAULT 0,
  UNIQUE(test_id, idx)
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at REAL NOT NULL,
  user_id INTEGER,
  username TEXT NOT NULL DEFAULT 'system',
  action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '',
  ip TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_chunks_test_status ON chunks(test_id, status);
CREATE INDEX IF NOT EXISTS idx_tests_status ON tests(status);
CREATE INDEX IF NOT EXISTS idx_tests_user ON tests(user_id);
CREATE INDEX IF NOT EXISTS idx_builds_commit_target ON builds(commit_sha, target);
CREATE INDEX IF NOT EXISTS idx_workers_user ON workers(user_id);
CREATE INDEX IF NOT EXISTS idx_worker_tokens_user ON worker_tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at);

CREATE TABLE IF NOT EXISTS nnue_state (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  hidden INTEGER NOT NULL DEFAULT 0,
  version INTEGER NOT NULL DEFAULT 0,
  dataset_positions INTEGER NOT NULL DEFAULT 0,
  weights_path TEXT NOT NULL DEFAULT '',
  weights_sha256 TEXT NOT NULL DEFAULT '',
  nnue_path TEXT NOT NULL DEFAULT '',
  manifest_path TEXT NOT NULL DEFAULT '',
  published_url TEXT NOT NULL DEFAULT '',
  last_error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nnue_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  username TEXT NOT NULL,
  filename TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  size INTEGER NOT NULL,
  hidden INTEGER NOT NULL,
  path TEXT NOT NULL,
  public_path TEXT NOT NULL DEFAULT '',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  notes TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending',
  parent_sha256 TEXT NOT NULL DEFAULT '',
  lineage_json TEXT NOT NULL DEFAULT '[]',
  reviewer TEXT NOT NULL DEFAULT '',
  review_note TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  reviewed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_nnue_candidates_status ON nnue_candidates(status, id);

CREATE TABLE IF NOT EXISTS telemetry_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  label TEXT NOT NULL DEFAULT '',
  commit_sha TEXT NOT NULL DEFAULT '',
  target TEXT NOT NULL DEFAULT '',
  depth INTEGER NOT NULL DEFAULT 0,
  positions INTEGER NOT NULL DEFAULT 0,
  summary_json TEXT NOT NULL DEFAULT '{}',
  positions_json TEXT NOT NULL DEFAULT '[]',
  created_by TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_created ON telemetry_runs(created_at);

CREATE TABLE IF NOT EXISTS bisects (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL DEFAULT '',
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  good_sha TEXT NOT NULL,
  bad_sha TEXT NOT NULL,
  low_sha TEXT NOT NULL,
  high_sha TEXT NOT NULL,
  target TEXT NOT NULL DEFAULT '',
  config_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'running',
  current_test_id INTEGER,
  steps_json TEXT NOT NULL DEFAULT '[]',
  first_bad_sha TEXT NOT NULL DEFAULT '',
  finish_reason TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  last_activity REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bisects_status ON bisects(status);
CREATE INDEX IF NOT EXISTS idx_bisects_test ON bisects(current_test_id);

CREATE TABLE IF NOT EXISTS nnue_tournaments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL DEFAULT '',
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
  base_ref TEXT NOT NULL DEFAULT 'main',
  base_sha TEXT NOT NULL,
  config_json TEXT NOT NULL,
  network_ids_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'running',
  current_match_id INTEGER,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  last_activity REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nnue_tournament_matches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tournament_id INTEGER NOT NULL REFERENCES nnue_tournaments(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  network_a INTEGER NOT NULL,
  network_b INTEGER NOT NULL,
  test_id INTEGER,
  status TEXT NOT NULL DEFAULT 'pending',
  result_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL,
  finished_at REAL,
  UNIQUE(tournament_id, idx)
);

CREATE INDEX IF NOT EXISTS idx_nnue_tournament_matches_tournament
  ON nnue_tournament_matches(tournament_id, status);
CREATE INDEX IF NOT EXISTS idx_nnue_tournament_matches_test
  ON nnue_tournament_matches(test_id);

CREATE TABLE IF NOT EXISTS selfplay_state (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  version INTEGER NOT NULL DEFAULT 0,
  positions INTEGER NOT NULL DEFAULT 0,
  bytes INTEGER NOT NULL DEFAULT 0,
  shards INTEGER NOT NULL DEFAULT 0,
  batches INTEGER NOT NULL DEFAULT 0,
  games INTEGER NOT NULL DEFAULT 0,
  duplicates INTEGER NOT NULL DEFAULT 0,
  next_seed INTEGER NOT NULL DEFAULT 1,
  quality_json TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS selfplay_batches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  username TEXT NOT NULL,
  seed INTEGER NOT NULL,
  games INTEGER NOT NULL DEFAULT 0,
  positions INTEGER NOT NULL DEFAULT 0,
  added INTEGER NOT NULL DEFAULT 0,
  duplicates INTEGER NOT NULL DEFAULT 0,
  board_duplicate_groups INTEGER NOT NULL DEFAULT 0,
  board_duplicate_lines INTEGER NOT NULL DEFAULT 0,
  board_conflict_groups INTEGER NOT NULL DEFAULT 0,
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
  quality_json TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  completed_at REAL
);

CREATE TABLE IF NOT EXISTS selfplay_keys (
  key TEXT PRIMARY KEY,
  batch_id INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_selfplay_batches_status
  ON selfplay_batches(status, id);
CREATE INDEX IF NOT EXISTS idx_selfplay_batches_user
  ON selfplay_batches(user_id, id);
