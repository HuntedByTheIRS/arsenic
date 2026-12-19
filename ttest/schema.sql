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
  promotion_note TEXT NOT NULL DEFAULT ''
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

CREATE TABLE IF NOT EXISTS nnue_trainers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  secret_hash TEXT NOT NULL UNIQUE,
  device TEXT NOT NULL DEFAULT 'auto',
  gpu_name TEXT NOT NULL DEFAULT '',
  version TEXT NOT NULL DEFAULT '',
  ip TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  last_seen REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  tasks_done INTEGER NOT NULL DEFAULT 0,
  positions_done INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS nnue_state (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  status TEXT NOT NULL DEFAULT 'disabled',
  hidden INTEGER NOT NULL DEFAULT 256,
  version INTEGER NOT NULL DEFAULT 0,
  round_id INTEGER,
  dataset_path TEXT NOT NULL DEFAULT '',
  dataset_positions INTEGER NOT NULL DEFAULT 0,
  target_submissions INTEGER NOT NULL DEFAULT 2,
  learning_rate REAL NOT NULL DEFAULT 0.001,
  weight_decay REAL NOT NULL DEFAULT 0.0001,
  batch_size INTEGER NOT NULL DEFAULT 1024,
  epochs INTEGER NOT NULL DEFAULT 1,
  seed INTEGER NOT NULL DEFAULT 20261219,
  weights_path TEXT NOT NULL DEFAULT '',
  weights_sha256 TEXT NOT NULL DEFAULT '',
  nnue_path TEXT NOT NULL DEFAULT '',
  manifest_path TEXT NOT NULL DEFAULT '',
  published_url TEXT NOT NULL DEFAULT '',
  last_error TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nnue_rounds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  version INTEGER NOT NULL,
  base_version INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'collecting',
  target_submissions INTEGER NOT NULL,
  submissions INTEGER NOT NULL DEFAULT 0,
  positions INTEGER NOT NULL DEFAULT 0,
  dataset_positions INTEGER NOT NULL DEFAULT 0,
  train_loss REAL,
  avg_seconds REAL,
  weights_path TEXT NOT NULL DEFAULT '',
  nnue_sha256 TEXT NOT NULL DEFAULT '',
  weights_sha256 TEXT NOT NULL DEFAULT '',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL,
  completed_at REAL
);

CREATE TABLE IF NOT EXISTS nnue_tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  round_id INTEGER NOT NULL REFERENCES nnue_rounds(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  positions INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'available',
  trainer_id INTEGER,
  lease_expires REAL,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL,
  attempts INTEGER NOT NULL DEFAULT 0,
  error TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS nnue_submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL REFERENCES nnue_tasks(id) ON DELETE CASCADE,
  round_id INTEGER NOT NULL REFERENCES nnue_rounds(id) ON DELETE CASCADE,
  trainer_id INTEGER NOT NULL REFERENCES nnue_trainers(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,
  positions INTEGER NOT NULL,
  train_loss REAL NOT NULL,
  seconds REAL NOT NULL,
  device TEXT NOT NULL,
  gpu_name TEXT NOT NULL DEFAULT '',
  weights_path TEXT NOT NULL,
  created_at REAL NOT NULL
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
  reviewer TEXT NOT NULL DEFAULT '',
  review_note TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  reviewed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_nnue_trainers_user ON nnue_trainers(user_id);
CREATE INDEX IF NOT EXISTS idx_nnue_tasks_round ON nnue_tasks(round_id, status);
CREATE INDEX IF NOT EXISTS idx_nnue_submissions_round ON nnue_submissions(round_id, id);
CREATE INDEX IF NOT EXISTS idx_nnue_candidates_status ON nnue_candidates(status, id);
