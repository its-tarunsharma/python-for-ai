"""Database connection. PostgreSQL in production (DATABASE_URL), SQLite for local tests.

    DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require     (Neon, Supabase, any hosted Postgres)
    DATABASE_URL=sqlite:///local.db                                         (only for development and tests)

The SQL in store.py is written once with `?` placeholders; this module adapts it for Postgres.
"""
import os
import sqlite3
from contextlib import contextmanager

POSTGRES_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        id BIGSERIAL PRIMARY KEY, username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('Admin', 'Staff')), active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    """CREATE TABLE IF NOT EXISTS login_events (
        id BIGSERIAL PRIMARY KEY, user_id BIGINT REFERENCES users(id), username TEXT NOT NULL, role TEXT,
        success BOOLEAN NOT NULL, source TEXT NOT NULL DEFAULT 'app', created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    """CREATE TABLE IF NOT EXISTS predictions (
        id BIGSERIAL PRIMARY KEY, user_id BIGINT REFERENCES users(id), username TEXT, source TEXT NOT NULL DEFAULT 'app',
        start_lat DOUBLE PRECISION, start_lon DOUBLE PRECISION, end_lat DOUBLE PRECISION, end_lon DOUBLE PRECISION,
        features TEXT NOT NULL, conditions TEXT, probability DOUBLE PRECISION NOT NULL, threshold DOUBLE PRECISION NOT NULL,
        status TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS idx_login_events_created ON login_events (created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_predictions_user_created ON predictions (user_id, created_at DESC)",
]
SQLITE_SCHEMA = [s.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                  .replace("TIMESTAMPTZ NOT NULL DEFAULT now()", "TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP")
                  .replace("BOOLEAN NOT NULL DEFAULT TRUE", "INTEGER NOT NULL DEFAULT 1")
                  .replace("BOOLEAN", "INTEGER").replace("BIGINT", "INTEGER").replace("DOUBLE PRECISION", "REAL")
                 for s in POSTGRES_SCHEMA]


class Database:
    def __init__(self, url: str):
        self.url = url
        if url.startswith(("postgresql://", "postgres://")):
            self.kind = "postgres"
        elif url.startswith("sqlite:///"):
            self.kind, self.path = "sqlite", url[len("sqlite:///"):]
        else:
            raise ValueError("DATABASE_URL must start with postgresql:// (or sqlite:/// for local tests)")
        self._ready = False

    @contextmanager
    def connect(self):
        """Yields run(sql, params) -> list of dict rows. Commits on success, rolls back on error."""
        if self.kind == "postgres":
            import psycopg
            from psycopg.rows import dict_row
            con = psycopg.connect(self.url, row_factory=dict_row, connect_timeout=5)
            ph = "%s"
        else:
            con = sqlite3.connect(self.path, timeout=5)
            con.row_factory = sqlite3.Row
            ph = "?"

        def run(sql: str, params: tuple = ()):
            cur = con.execute(sql.replace("?", ph), params)
            return [dict(r) for r in cur.fetchall()] if cur.description else []

        try:
            yield run
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def init_schema(self) -> None:
        if self._ready:
            return
        with self.connect() as run:
            for stmt in (POSTGRES_SCHEMA if self.kind == "postgres" else SQLITE_SCHEMA):
                run(stmt)
        self._ready = True


def database_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None
