import sqlite3
from datetime import datetime, timezone

DB_PATH = "threat_logs.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT,
                source TEXT,
                verdict TEXT,
                risk_score REAL,
                reasons TEXT,
                created_at TEXT
            )
        """)

def log_scan(url, source, verdict, risk_score, reasons):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO scans (url, source, verdict, risk_score, reasons, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (url, source, verdict, risk_score, " | ".join(reasons) or "Clean", now),
        )

def get_stats_and_logs(limit=150):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
        phishing = conn.execute("SELECT COUNT(*) FROM scans WHERE verdict='PHISHING'").fetchone()[0]
        qr_count = conn.execute("SELECT COUNT(*) FROM scans WHERE source='qr'").fetchone()[0]
        rows = conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"total": total, "phishing": phishing, "safe": total - phishing, "qr_count": qr_count}, rows
