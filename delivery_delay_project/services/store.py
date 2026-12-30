"""Users, login events and predictions. Every function is safe to call from the API and from the Streamlit app."""
import json
from datetime import datetime, timedelta, timezone

from . import security
from .db import Database, database_url

IST = timezone(timedelta(hours=5, minutes=30))
ROLES = ("Admin", "Staff")


def to_ist(value) -> str:
    """Timestamp from the database (datetime for Postgres, UTC text for SQLite) -> 'YYYY-MM-DD HH:MM:SS' in IST."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace(" ", "T")).replace(tzinfo=timezone.utc)
    return value.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, db: Database):
        self.db = db
        db.init_schema()

    # ------------------------------------------------------------ users
    def create_user(self, username: str, password: str, role: str) -> int:
        username = username.strip().lower()
        if not username or not username.replace("_", "").replace("-", "").replace(".", "").isalnum():
            raise ValueError("Username may contain only letters, numbers, dots, dashes and underscores.")
        if role not in ROLES:
            raise ValueError(f"Role must be one of {ROLES}.")
        if len(password) < security.MIN_PASSWORD_LENGTH:
            raise ValueError(f"Password must be at least {security.MIN_PASSWORD_LENGTH} characters.")
        with self.db.connect() as run:
            if run("SELECT id FROM users WHERE username = ?", (username,)):
                raise ValueError(f"User '{username}' already exists.")
            return run("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?) RETURNING id",
                       (username, security.hash_password(password), role))[0]["id"]

    def set_password(self, username: str, password: str) -> None:
        if len(password) < security.MIN_PASSWORD_LENGTH:
            raise ValueError(f"Password must be at least {security.MIN_PASSWORD_LENGTH} characters.")
        with self.db.connect() as run:
            if not run("UPDATE users SET password_hash = ? WHERE username = ? RETURNING id",
                       (security.hash_password(password), username.strip().lower())):
                raise ValueError("No such user.")

    def get_user(self, username: str) -> dict | None:
        with self.db.connect() as run:
            rows = run("SELECT id, username, password_hash, role, active FROM users WHERE username = ?", (username.strip().lower(),))
        return rows[0] if rows else None

    def count_users(self) -> int:
        with self.db.connect() as run:
            return int(run("SELECT COUNT(*) AS n FROM users")[0]["n"])

    def authenticate(self, username: str, password: str, role: str | None = None, source: str = "app") -> dict | None:
        """Returns {'id','username','role'} when the password (and role, if given) match, else None.
        The attempt is always written to login_events."""
        user = self.get_user(username)
        stored = user["password_hash"] if user else security.DUMMY_HASH
        password_ok = security.verify_password(password, stored)
        ok = bool(user and password_ok and user["active"] and (role is None or user["role"].lower() == role.lower()))
        self.record_login(username, user["role"] if user else role, user["id"] if user else None, ok, source)
        return {"id": user["id"], "username": user["username"], "role": user["role"]} if ok else None

    # ------------------------------------------------------------ login events
    def record_login(self, username: str, role: str | None, user_id: int | None, success: bool, source: str = "app") -> None:
        with self.db.connect() as run:
            run("INSERT INTO login_events (user_id, username, role, success, source) VALUES (?, ?, ?, ?, ?)",
                (user_id, username.strip().lower(), role, bool(success), source))

    def recent_logins(self, limit: int = 200, success_only: bool = True) -> list[dict]:
        sql = "SELECT username, role, success, source, created_at FROM login_events {} ORDER BY id DESC LIMIT ?"
        with self.db.connect() as run:
            if success_only:
                rows = run(sql.format("WHERE success = ?"), (True, int(limit)))
            else:
                rows = run(sql.format(""), (int(limit),))
        return [{**r, "success": bool(r["success"]), "logged_in_at": to_ist(r["created_at"])} for r in rows]

    # ------------------------------------------------------------ predictions
    def save_prediction(self, features: dict, probability: float, threshold: float, status: str, *, user_id: int | None = None,
                        username: str | None = None, source: str = "app", start: tuple | None = None, end: tuple | None = None,
                        conditions: dict | None = None) -> int:
        s, e = (start or (None, None))[:2], (end or (None, None))[:2]
        with self.db.connect() as run:
            return run(
                "INSERT INTO predictions (user_id, username, source, start_lat, start_lon, end_lat, end_lon, features, conditions, "
                "probability, threshold, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
                (user_id, username, source, s[0], s[1], e[0], e[1], json.dumps(features), json.dumps(conditions) if conditions else None,
                 float(probability), float(threshold), status))[0]["id"]

    def recent_predictions(self, user_id: int | None = None, limit: int = 50) -> list[dict]:
        with self.db.connect() as run:
            if user_id is None:
                rows = run("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),))
            else:
                rows = run("SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, int(limit)))
        out = []
        for r in rows:
            r["features"] = json.loads(r["features"])
            r["conditions"] = json.loads(r["conditions"]) if r["conditions"] else None
            r["created_at"] = to_ist(r["created_at"])
            out.append(r)
        return out


_store: Store | None = None


def get_store() -> Store | None:
    """The shared Store, or None when DATABASE_URL is not set."""
    global _store
    url = database_url()
    if not url:
        return None
    if _store is None or _store.db.url != url:
        _store = Store(Database(url))
    return _store
