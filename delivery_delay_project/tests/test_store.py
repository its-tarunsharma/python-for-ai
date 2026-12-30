"""Database tests. They run on a throw-away SQLite file; the SQL is the same one used for PostgreSQL."""
import pytest

from services import security
from services.db import Database
from services.store import Store


@pytest.fixture()
def store(tmp_path):
    return Store(Database(f"sqlite:///{tmp_path / 'test.db'}"))


def test_password_is_hashed_and_verified():
    h = security.hash_password("correct horse")
    assert "correct horse" not in h and h.startswith("scrypt$")
    assert security.verify_password("correct horse", h)
    assert not security.verify_password("wrong", h)
    assert security.hash_password("correct horse") != h          # new random salt every time
    assert not security.verify_password("x", "garbage")


def test_create_user_stores_only_a_hash(store):
    store.create_user("Priya", "s3cret-pass", "Staff")
    u = store.get_user("priya")
    assert u["role"] == "Staff" and "s3cret-pass" not in u["password_hash"]


def test_create_user_validation(store):
    with pytest.raises(ValueError):
        store.create_user("a", "short", "Staff")                  # password too short
    with pytest.raises(ValueError):
        store.create_user("a", "long-enough-pw", "Boss")          # unknown role
    with pytest.raises(ValueError):
        store.create_user("bad name!", "long-enough-pw", "Staff")
    store.create_user("a", "long-enough-pw", "Staff")
    with pytest.raises(ValueError):
        store.create_user("A", "long-enough-pw", "Staff")         # duplicate, case-insensitive


def test_authenticate_and_login_log(store):
    store.create_user("admin", "admin-pass-1", "Admin")
    assert store.authenticate("ADMIN", "admin-pass-1", "Admin")["role"] == "Admin"
    assert store.authenticate("admin", "wrong-pass", "Admin") is None
    assert store.authenticate("admin", "admin-pass-1", "Staff") is None     # wrong role
    assert store.authenticate("nobody", "whatever-1", "Staff") is None
    ok = store.recent_logins()
    assert len(ok) == 1 and ok[0]["username"] == "admin" and ok[0]["logged_in_at"][:2] == "20"
    assert len(store.recent_logins(success_only=False)) == 4                  # failed attempts are recorded too


def test_inactive_user_cannot_login(store):
    store.create_user("old", "old-pass-123", "Staff")
    with store.db.connect() as run:
        run("UPDATE users SET active = ? WHERE username = ?", (False, "old"))
    assert store.authenticate("old", "old-pass-123") is None


def test_set_password(store):
    store.create_user("sam", "first-pass-1", "Staff")
    store.set_password("sam", "second-pass-2")
    assert store.authenticate("sam", "first-pass-1") is None
    assert store.authenticate("sam", "second-pass-2")
    with pytest.raises(ValueError):
        store.set_password("ghost", "second-pass-2")


def test_save_and_read_predictions(store):
    uid = store.create_user("sam", "first-pass-1", "Staff")
    feats = {"distance_km": 8.2, "traffic": "High"}
    pid = store.save_prediction(feats, 0.71, 0.58, "DELAYED", user_id=uid, username="sam", source="api",
                                start=(28.6, 77.2), end=(28.7, 77.3), conditions={"traffic_estimated": True})
    store.save_prediction({"distance_km": 2.0}, 0.1, 0.58, "ON_TIME")           # anonymous (e.g. before login exists)
    mine = store.recent_predictions(user_id=uid)
    assert len(mine) == 1 and mine[0]["id"] == pid
    assert mine[0]["features"] == feats and mine[0]["conditions"]["traffic_estimated"] is True
    assert mine[0]["status"] == "DELAYED" and mine[0]["end_lat"] == 28.7
    assert len(store.recent_predictions()) == 2


def test_rejects_unknown_database_url():
    with pytest.raises(ValueError):
        Database("mysql://x")
