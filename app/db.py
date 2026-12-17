"""SQLite storage for the web app: every classified article, the human review decisions
(the feedback dataset) and the history of retrained model versions."""
import json
import sqlite3
import threading
from datetime import datetime

from newssense.config import DB_PATH

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    source      TEXT NOT NULL,            -- manual | stream | batch
    text        TEXT NOT NULL,
    gold        INTEGER,                  -- true label, only known for articles replayed from the AG News test set
    model       TEXT NOT NULL,            -- model family that made the routing decision
    predicted   INTEGER NOT NULL,
    confidence  REAL NOT NULL,
    threshold   REAL NOT NULL,
    probs       TEXT NOT NULL,            -- JSON: probabilities from every model
    status      TEXT NOT NULL,            -- auto (accepted automatically) | pending (waiting for review) | reviewed
    verified    INTEGER,                  -- label confirmed or corrected by a human reviewer
    reviewed_at TEXT
);
CREATE TABLE IF NOT EXISTS model_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    family      TEXT NOT NULL,
    path        TEXT NOT NULL,
    n_feedback  INTEGER NOT NULL,
    val_accuracy REAL,
    val_macro_f1 REAL,
    temperature REAL,
    active      INTEGER NOT NULL DEFAULT 0,
    note        TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init():
    with _lock, connect() as con:
        con.executescript(SCHEMA)


def execute(sql, params=()):
    with _lock, connect() as con:
        cur = con.execute(sql, params)
        return cur.lastrowid


def query(sql, params=()):
    with _lock, connect() as con:
        return [dict(r) for r in con.execute(sql, params).fetchall()]


def get_setting(key, default=None):
    rows = query("SELECT value FROM settings WHERE key = ?", (key,))
    return json.loads(rows[0]["value"]) if rows else default


def set_setting(key, value):
    execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)))


def add_article(source, text, gold, model, predicted, confidence, threshold, probs, status):
    return execute("INSERT INTO articles(created_at, source, text, gold, model, predicted, confidence, threshold, probs, status) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (now(), source, text, gold, model, predicted, confidence, threshold, json.dumps(probs), status))


def row_to_article(r):
    r = dict(r)
    r["probs"] = json.loads(r["probs"])
    return r
