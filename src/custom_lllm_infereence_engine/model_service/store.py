"""SQLite-backed job and state store for the model service.

Jobs (downloads and loads) and the active model survive a process restart, so a
page reload or a restarted container still reports what happened. Standard
library only. Every access goes through one lock on one connection.
"""

import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL,
    error TEXT,
    created REAL NOT NULL,
    finished REAL
);
CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


class JobStore:

    def __init__(self, path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def _one(self, sql: str, params: tuple = ()):
        with self._lock:
            row = self._db.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def _exec(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._db.execute(sql, params)

    def create_job(self, kind: str, model_id: str) -> dict:
        job = {
            "id": uuid.uuid4().hex,
            "kind": kind,
            "model_id": model_id,
            "status": "running",
            "progress": 0.0 if kind == "download" else None,
            "error": None,
            "created": time.time(),
            "finished": None,
        }
        self._exec(
            "INSERT INTO jobs (id, kind, model_id, status, progress, error, created, finished) "
            "VALUES (:id, :kind, :model_id, :status, :progress, :error, :created, :finished)",
            job,
        )
        return job

    def update_job(self, job_id: str, **fields) -> None:
        allowed = {"status", "progress", "error", "finished"}
        assignments = ", ".join(f"{name} = ?" for name in fields if name in allowed)
        values = [value for name, value in fields.items() if name in allowed]
        if assignments:
            self._exec(f"UPDATE jobs SET {assignments} WHERE id = ?", (*values, job_id))

    def get_job(self, job_id: str) -> dict | None:
        return self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def mark_interrupted(self) -> int:
        """Jobs still marked running belong to a process that has died. Mark them failed."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE jobs SET status = 'failed', error = 'interrupted by a restart', finished = ? WHERE status = 'running'",
                (time.time(),),
            )
            return cursor.rowcount

    def set_state(self, key: str, value: str) -> None:
        self._exec(
            "INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def get_state(self, key: str) -> str | None:
        row = self._one("SELECT value FROM state WHERE key = ?", (key,))
        return row["value"] if row else None
