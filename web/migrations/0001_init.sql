CREATE TABLE IF NOT EXISTS matches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  model_version TEXT NOT NULL,
  delay_ms INTEGER NOT NULL DEFAULT 160,
  player_name TEXT NOT NULL,
  human_side TEXT NOT NULL,
  human_wins INTEGER NOT NULL,
  ai_wins INTEGER NOT NULL,
  human_avg_shot_ms INTEGER,
  ai_avg_shot_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_matches_model ON matches(model_version);
CREATE INDEX IF NOT EXISTS idx_matches_created ON matches(created_at DESC);
