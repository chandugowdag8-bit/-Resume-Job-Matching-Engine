import json
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "screenings.db")

def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS screening_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                job_title TEXT NOT NULL,
                filename TEXT NOT NULL,
                score REAL NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_batch ON screening_results(batch_id)")

def save_screening(job_title, count, results):
    with connect() as conn:
        cursor = conn.execute(
            "INSERT INTO screening_results (batch_id, created_at, job_title, filename, score, matched_skills, missing_skills) VALUES (0, ?, ?, '', 0, '', '')",
            (datetime.now().isoformat(timespec="seconds"), job_title)
        )
        batch_id = cursor.lastrowid
        for result in results:
            conn.execute(
                "INSERT INTO screening_results (batch_id, created_at, job_title, filename, score, matched_skills, missing_skills) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_id, datetime.now().isoformat(timespec="seconds"), job_title,
                 result["filename"], result["score"],
                 json.dumps(result["matched_skills"]), json.dumps(result["missing_skills"]))
            )
        conn.execute("DELETE FROM screening_results WHERE id = ?", (batch_id,))
    return batch_id

def get_screenings(limit=20, batch_id=None):
    with connect() as conn:
        if batch_id is not None:
            rows = conn.execute(
                "SELECT * FROM screening_results WHERE batch_id = ? ORDER BY score DESC", (batch_id,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM screening_results WHERE batch_id != 0 ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        try:
            item["matched_skills"] = ", ".join(json.loads(item["matched_skills"]))
            item["missing_skills"] = ", ".join(json.loads(item["missing_skills"]))
        except (ValueError, TypeError):
            pass
        output.append(item)
    return output
