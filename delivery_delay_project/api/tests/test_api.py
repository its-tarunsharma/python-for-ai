import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app

OPTIONS = json.loads((Path(__file__).resolve().parents[2] / "reports" / "feature_options.json").read_text())
SAMPLE = {
    "distance_km": 8, "agent_age": 30, "agent_rating": 4.5, "order_hour": 18, "order_weekday": 4,
    "weather": OPTIONS["weather"][0], "traffic": OPTIONS["traffic"][0], "vehicle": OPTIONS["vehicle"][0],
    "area": OPTIONS["area"][0], "category": OPTIONS["category"][0],
}


def test_health():
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is True


def test_predict_ok():
    with TestClient(app) as c:
        r = c.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        assert 0 <= r.json()["delay_probability"] <= 1


def test_predict_rejects_unknown_category():
    with TestClient(app) as c:
        assert c.post("/predict", json={**SAMPLE, "traffic": "Insane"}).status_code == 422


def test_predict_rejects_out_of_range():
    with TestClient(app) as c:
        assert c.post("/predict", json={**SAMPLE, "agent_rating": 9}).status_code == 422


def test_status_uses_tuned_threshold():
    thr = json.loads((Path(__file__).resolve().parents[2] / "reports" / "threshold.json").read_text())["threshold"]
    with TestClient(app) as c:
        assert c.get("/health").json()["threshold"] == thr
        r = c.post("/predict", json=SAMPLE).json()
        assert r["threshold"] == thr
        assert (r["status"] == "DELAYED") == (r["delay_probability"] >= thr)


# ---- Phase 2: routes that use the shared services (outside services are faked, no internet needed) ----
FAKE_COND = {"route": {"km": 12.0, "min": 30.0, "source": "road route", "estimated": False, "coords": [[77.2, 28.6], [77.3, 28.7]]},
             "straight_km": 9.5, "weather": OPTIONS["weather"][0], "weather_estimated": False, "weather_points": [],
             "traffic": OPTIONS["traffic"][0], "traffic_source": "estimated from time of day", "traffic_estimated": True,
             "area": OPTIONS["area"][0], "area_estimated": False}
ROUTE_BODY = {"start": {"lat": 28.6, "lon": 77.2}, "end": {"lat": 28.7, "lon": 77.3}, "hour": 18, "weekday": 4,
              "agent_age": 30, "agent_rating": 4.5, "vehicle": OPTIONS["vehicle"][0], "category": OPTIONS["category"][0]}


def test_predict_route_uses_straight_line_distance(monkeypatch):
    import api.main as m
    monkeypatch.setattr(m, "live_conditions", lambda *a, **k: FAKE_COND)
    with TestClient(app) as c:
        r = c.post("/predict-route", json=ROUTE_BODY)
        assert r.status_code == 200
        body = r.json()
        assert body["features"]["distance_km"] == 9.5          # straight-line, not the 12 km road distance
        assert body["conditions"]["traffic_estimated"] is True
        assert body["prediction"]["status"] in ("DELAYED", "ON_TIME")


def test_predict_route_override_is_validated(monkeypatch):
    import api.main as m
    monkeypatch.setattr(m, "live_conditions", lambda *a, **k: FAKE_COND)
    with TestClient(app) as c:
        assert c.post("/predict-route", json={**ROUTE_BODY, "traffic": "Insane"}).status_code == 422


def test_geocode_returns_results(monkeypatch):
    import api.main as m
    monkeypatch.setattr(m.geo, "geocode", lambda q: [{"name": "X", "lat": 1.0, "lon": 2.0, "addr": {}}])
    with TestClient(app) as c:
        assert c.get("/geocode", params={"q": "connaught place"}).json()["results"][0]["name"] == "X"
        assert c.get("/geocode", params={"q": "ab"}).status_code == 422      # too short


def test_service_down_is_a_clear_503(monkeypatch):
    import api.main as m
    from services.errors import ServiceUnavailable

    def down(q):
        raise ServiceUnavailable("Place search is not available right now. Please try again in a moment.")
    monkeypatch.setattr(m.geo, "geocode", down)
    with TestClient(app) as c:
        r = c.get("/geocode", params={"q": "connaught place"})
        assert r.status_code == 503 and "not available" in r.json()["detail"]


def test_bad_coordinates_rejected():
    with TestClient(app) as c:
        assert c.post("/conditions", json={"start": {"lat": 99, "lon": 0}, "end": {"lat": 1, "lon": 1}}).status_code == 422


# ---- Phase 3: predictions are saved when a database is configured ----
def test_predictions_are_saved(tmp_path, monkeypatch):
    from services.db import Database
    from services.store import Store
    import services.store as store_module
    store = Store(Database(f"sqlite:///{tmp_path / 'api.db'}"))
    monkeypatch.setattr(store_module, "_store", store)
    monkeypatch.setenv("DATABASE_URL", store.db.url)
    with TestClient(app) as c:
        assert c.post("/predict", json=SAMPLE).status_code == 200
    saved = store.recent_predictions()
    assert len(saved) == 1 and saved[0]["source"] == "api" and saved[0]["features"]["distance_km"] == SAMPLE["distance_km"]


def test_database_failure_does_not_break_predict(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:nothing@127.0.0.1:1/none")
    with TestClient(app) as c:
        assert c.post("/predict", json=SAMPLE).status_code == 200
