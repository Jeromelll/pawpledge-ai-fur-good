"""SQLite storage for PawPledge demo (zero external dependencies)."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "pawpledge.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    species TEXT NOT NULL,
    breed TEXT,
    age_months INTEGER,
    gender_id INTEGER,
    health_id INTEGER,
    vaccinated INTEGER,
    sterilized INTEGER,
    fee_rm INTEGER,
    description TEXT,
    story TEXT,
    goal_rm REAL NOT NULL,
    shelter_name TEXT,
    photo_url TEXT,
    photo_flags TEXT,
    appeal_score REAL,
    appeal_percentile REAL,
    appeal_band TEXT,
    appeal_quality TEXT,
    photo_tips TEXT,
    wait_speed INTEGER,
    wait_label TEXT,
    long_stay_prob REAL,
    wait_tier TEXT,
    expected_wait_days REAL,
    wait_probs TEXT,
    suggested_ask INTEGER,
    expected_rev_per_1000 REAL,
    expected_conversion REAL,
    raised_rm REAL DEFAULT 0,
    donor_gifts_rm REAL DEFAULT 0,
    match_rm REAL DEFAULT 0,
    is_demo INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS donations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL,
    amount_rm REAL NOT NULL,
    match_applied_rm REAL DEFAULT 0,
    fee_rm REAL DEFAULT 0,
    net_rm REAL DEFAULT 0,
    donor_name TEXT,
    message TEXT,
    channel TEXT,
    is_returning INTEGER DEFAULT 0,
    risk_score REAL,
    risk_decision TEXT,
    simulated INTEGER DEFAULT 1,
    is_demo INTEGER DEFAULT 0,
    idempotency_key TEXT UNIQUE,
    ip_hash TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sponsor_pools (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sponsor_name TEXT NOT NULL,
    blurb TEXT,
    pool_total_rm REAL NOT NULL,
    pool_remaining_rm REAL NOT NULL,
    matched_rm REAL DEFAULT 0,
    is_mock INTEGER DEFAULT 1,
    color TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    type TEXT NOT NULL,
    campaign_id TEXT,
    meta TEXT,
    is_demo INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS guesses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT,
    guess_label TEXT,
    guess_correct INTEGER,
    created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=8000;")
    return conn


def init_db(path: str = DB_PATH) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def rows_to_dicts(rows: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def log_audit(conn: sqlite3.Connection, kind: str, detail: Dict[str, Any]) -> None:
    conn.execute(
        "INSERT INTO audit_log(kind, detail, created_at) VALUES (?, ?, ?)",
        (kind, json.dumps(detail, ensure_ascii=False), now_iso()),
    )
