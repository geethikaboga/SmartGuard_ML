"""
database.py
===========
MODULE 7 - MONITORING HISTORY (SQLite)

Stores one row per monitoring run in data/monitoring_history.db.
SQLite is built into Python, so nothing extra has to be installed.
"""

import json
import os
import sqlite3
from datetime import datetime

import pandas as pd

from train_model import DATA_DIR, ensure_dirs

DB_PATH = os.path.join(DATA_DIR, "monitoring_history.db")


def _connect():
    ensure_dirs()
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the history table if it does not exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id          TEXT NOT NULL,
                timestamp         TEXT NOT NULL,
                batch_source      TEXT,
                model_version     TEXT,
                n_rows            INTEGER,
                n_features        INTEGER,
                n_drifted         INTEGER,
                drift_share       REAL,
                avg_psi           REAL,
                max_psi           REAL,
                overall_severity  TEXT,
                drifted_features  TEXT,
                labels_available  INTEGER,
                accuracy          REAL,
                f1_score          REAL,
                recommendation    TEXT
            )
        """)


def save_run(batch_id, batch_source, model_version, drift_summary, perf_result, recommendation):
    """Insert one monitoring run. Performance columns stay NULL when there were no labels."""
    init_db()
    metrics = (perf_result or {}).get("metrics") or {}
    with _connect() as conn:
        conn.execute("""
            INSERT INTO monitoring_runs (batch_id, timestamp, batch_source, model_version, n_rows,
                n_features, n_drifted, drift_share, avg_psi, max_psi, overall_severity,
                drifted_features, labels_available, accuracy, f1_score, recommendation)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            batch_id,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            batch_source,
            model_version,
            drift_summary["n_rows"],
            drift_summary["n_checked"],
            drift_summary["n_drifted"],
            drift_summary["drift_share"],
            drift_summary["avg_psi"],
            drift_summary["max_psi"],
            drift_summary["overall_severity"],
            json.dumps(drift_summary["drifted_features"]),
            int(bool((perf_result or {}).get("labels_available"))),
            metrics.get("accuracy"),
            metrics.get("f1"),
            recommendation["action"],
        ))


def get_history():
    """Return all runs (newest first) as a DataFrame."""
    init_db()
    with _connect() as conn:
        df = pd.read_sql_query("SELECT * FROM monitoring_runs ORDER BY id DESC", conn)
    if not df.empty:
        df["drifted_features"] = df["drifted_features"].map(
            lambda s: ", ".join(json.loads(s)) if s else "")
        df["labels_available"] = df["labels_available"].astype(bool)
    return df


def clear_history():
    """Delete every stored run."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM monitoring_runs")