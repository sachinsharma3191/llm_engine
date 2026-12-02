"""Job and state store for the model service.

Two implementations share one interface:

* ``PostgresJobStore`` for a separate database container (``postgresql://...``).
  This is the deployed default. The database runs in its own service with its
  own volume, so model state survives restarts of either container.
* ``SqliteJobStore`` for a local file or ``:memory:``. Used by tests and by
  single-process development.

``open_store`` picks the implementation from the location string.
"""

import sqlite3
import threading
import time
import uuid

SQLITE_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, model_id TEXT NOT NULL,
        status TEXT NOT NULL, progress REAL, error TEXT,
        created REAL NOT NULL, finished REAL)""",
    "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)",
]
POSTGRES_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, model_id TEXT NOT NULL,
        status TEXT NOT NULL, progress DOUBLE PRECISION, error TEXT,
        created DOUBLE PRECISION NOT NULL, finished DOUBLE PRECISION)""",
    "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)",
]
UPDATABLE = frozenset({"status", "progress", "error", "finished"})


class _BaseStore:
    placeholder = "?"
    backend_name = "unknown"

    def ping(self) -> bool:
        try:
            self._query("SELECT 1 AS ok" if self.placeholder == "%s" else "SELECT 1 AS ok")
            return True
        except Exception:  # noqa: BLE001 - reported as unreachable, never raised to status
            return False

    def _query(self, sql: str, params: tuple = ()):
        raise NotImplementedError

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self._query(sql, params)
        return rows[0] if rows else None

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
        self._query(
            "INSERT INTO jobs (id, kind, model_id, status, progress, error, created, finished) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(job[k] for k in ("id", "kind", "model_id", "status", "progress", "error", "created", "finished")),
        )
        return job

    def update_job(self, job_id: str, **fields) -> None:
        names = [name for name in fields if name in UPDATABLE]
        if names:
            assignments = ", ".join(f"{name} = ?" for name in names)
            self._query(f"UPDATE jobs SET {assignments} WHERE id = ?", (*(fields[n] for n in names), job_id))

    def get_job(self, job_id: str) -> dict | None:
        return self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[dict]:
        if status is None:
            return self._query("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))
        return self._query(
            "SELECT * FROM jobs WHERE status = ? ORDER BY created DESC LIMIT ?", (status, limit)
        )

    def set_state(self, key: str, value: str) -> None:
        self._query(
            "INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def get_state(self, key: str) -> str | None:
        row = self._one("SELECT value FROM state WHERE key = ?", (key,))
        return row["value"] if row else None

    def mark_interrupted(self) -> int:
        """Jobs still marked running belong to a process that has died. Mark them failed."""
        return self._query(
            "UPDATE jobs SET status = 'failed', error = 'interrupted by a restart', finished = ? WHERE status = 'running'",
            (time.time(),),
        )


class SqliteJobStore(_BaseStore):
    placeholder = "?"
    backend_name = "sqlite"

    def __init__(self, path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        for statement in SQLITE_SCHEMA:
            self._db.execute(statement)

    def _query(self, sql: str, params: tuple = ()):
        with self._lock:
            cursor = self._db.execute(sql, params)
            if cursor.description is None:
                return cursor.rowcount
            return [dict(row) for row in cursor.fetchall()]


class PostgresJobStore(_BaseStore):
    """Postgres over one autocommit connection, guarded by a lock. Reconnects once on failure."""

    placeholder = "%s"
    backend_name = "postgres"

    def __init__(self, url: str) -> None:
        import psycopg

        self._psycopg = psycopg
        self._url = url
        self._lock = threading.Lock()
        self._conn = self._connect()
        for statement in POSTGRES_SCHEMA:
            self._exec_raw(statement, ())

    def _connect(self):
        return self._psycopg.connect(self._url, autocommit=True, connect_timeout=10)

    def _exec_raw(self, sql: str, params: tuple):
        with self._conn.cursor() as cursor:
            cursor.execute(sql, params)
            if cursor.description is None:
                return cursor.rowcount
            names = [column.name for column in cursor.description]
            return [dict(zip(names, row)) for row in cursor.fetchall()]

    def _query(self, sql: str, params: tuple = ()):
        sql = sql.replace("?", "%s")
        with self._lock:
            try:
                return self._exec_raw(sql, params)
            except self._psycopg.OperationalError:
                self._conn = self._connect()
                return self._exec_raw(sql, params)

    def close(self) -> None:
        self._conn.close()


def open_store(location: str):
    """A ``postgresql://`` URL selects Postgres. Anything else is a SQLite path."""
    if location.startswith(("postgresql://", "postgres://")):
        return PostgresJobStore(location)
    return SqliteJobStore(location)


# Back-compatible name used by existing code and tests.
JobStore = SqliteJobStore
