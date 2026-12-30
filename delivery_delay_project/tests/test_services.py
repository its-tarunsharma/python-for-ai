"""Unit tests for the shared services. Outside services are replaced by fakes, so no internet is needed."""
import pytest

from services import conditions, geo, http, route, traffic, weather
from services.errors import ServiceUnavailable
from services.predictor import FEATURES, Predictor

OPTIONS = {"weather": ["Cloudy", "Fog", "Sandstorms", "Stormy", "Sunny", "Windy"], "traffic": ["High", "Jam", "Low", "Medium"],
           "area": ["Metropolitian", "Other", "Semi-Urban", "Urban"], "vehicle": ["Motorcycle"], "category": ["Books"]}


@pytest.fixture(autouse=True)
def fresh_caches():
    for mod in (geo, route, weather, traffic):
        for name in dir(mod):
            fn = getattr(mod, name)
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()


def test_haversine_known_distance():
    # Delhi (28.6139, 77.2090) to Mumbai (19.0760, 72.8777) is about 1148 km in a straight line
    assert geo.haversine_km(28.6139, 77.2090, 19.0760, 72.8777) == pytest.approx(1148, abs=5)
    assert geo.haversine_km(10, 10, 10, 10) == 0


def test_weather_label_mapping():
    assert weather.weather_label(0, 5) == "Sunny"
    assert weather.weather_label(3, 5) == "Cloudy"
    assert weather.weather_label(45, 5) == "Fog"
    assert weather.weather_label(95, 5) == "Stormy"
    assert weather.weather_label(1, 40) == "Windy"


def test_traffic_levels_and_heuristic():
    assert [traffic.traffic_from_ratio(r) for r in (0.9, 0.7, 0.5, 0.2)] == ["Low", "Medium", "High", "Jam"]
    assert traffic.traffic_heuristic(9, 1) == "High"      # Tuesday morning rush
    assert traffic.traffic_heuristic(2, 1) == "Low"


def test_classify_area():
    assert geo.classify_area({"city": "Pune"}, OPTIONS["area"]) == "Metropolitian"
    assert geo.classify_area({"town": "Anand"}, OPTIONS["area"]) == "Urban"
    assert geo.classify_area({"village": "X"}, OPTIONS["area"]) == "Semi-Urban"
    assert geo.classify_area({}, OPTIONS["area"]) == "Other"


def test_geocode_service_down_raises(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("down")
    monkeypatch.setattr(geo, "get_json", boom)
    with pytest.raises(ServiceUnavailable):
        geo.geocode("Connaught Place")


def test_geocode_parses_and_caches(monkeypatch):
    calls = []

    def fake(url, **k):
        calls.append(url)
        return [{"display_name": "Connaught Place, Delhi", "lat": "28.63", "lon": "77.21", "address": {"city": "Delhi"}}]
    monkeypatch.setattr(geo, "get_json", fake)
    out = geo.geocode("connaught place")
    assert out[0]["lat"] == 28.63 and out[0]["addr"]["city"] == "Delhi"
    geo.geocode("connaught place")
    assert len(calls) == 1                                  # second call came from the cache


def test_failures_are_not_cached(monkeypatch):
    state = {"n": 0}

    def flaky(url, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError()
        return [{"display_name": "A", "lat": "1", "lon": "2"}]
    monkeypatch.setattr(geo, "get_json", flaky)
    with pytest.raises(ServiceUnavailable):
        geo.geocode("somewhere")
    assert geo.geocode("somewhere")[0]["name"] == "A"       # the retry works


def test_route_falls_back_and_says_so(monkeypatch):
    monkeypatch.setattr(route, "get_json", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    r = route.get_route(28.6, 77.2, 28.7, 77.3)
    assert r["estimated"] is True and r["source"] == "straight-line estimate" and r["km"] > 0


def test_ttl_cache_expires(monkeypatch):
    t = {"now": 1000.0}
    monkeypatch.setattr(http.time, "monotonic", lambda: t["now"])
    n = {"c": 0}

    @http.ttl_cache(10)
    def f(x):
        n["c"] += 1
        return x
    f(1); f(1)
    assert n["c"] == 1
    t["now"] += 11
    f(1)
    assert n["c"] == 2


def _patch_conditions(monkeypatch, wx, ratio=None):
    monkeypatch.setattr(conditions, "get_route", lambda *a: {"km": 12.0, "min": 30.0, "source": "road route", "estimated": False,
                                                           "coords": [[77.2, 28.6], [77.25, 28.65], [77.3, 28.7]]})
    monkeypatch.setattr(conditions, "get_weather", lambda la, lo: wx)
    monkeypatch.setattr(conditions, "reverse_geocode", lambda la, lo: {"city": "Delhi"})
    monkeypatch.setattr(conditions, "tomtom_key", lambda: "k" if ratio is not None else None)
    monkeypatch.setattr(conditions, "tomtom_ratio", lambda la, lo, key: ratio)


def test_conditions_live(monkeypatch):
    _patch_conditions(monkeypatch, {"temp": 20, "code": 95, "wind": 10}, ratio=0.3)
    c = conditions.live_conditions((28.6, 77.2), (28.7, 77.3), 9, 1, OPTIONS)
    assert c["weather"] == "Stormy" and c["weather_estimated"] is False
    assert c["traffic"] == "Jam" and c["traffic_estimated"] is False
    assert c["area"] == "Metropolitian"
    assert c["straight_km"] == pytest.approx(geo.haversine_km(28.6, 77.2, 28.7, 77.3), abs=0.01)


def test_conditions_estimated_when_services_fail(monkeypatch):
    _patch_conditions(monkeypatch, None, ratio=None)
    c = conditions.live_conditions((28.6, 77.2), (28.7, 77.3), 9, 1, OPTIONS)
    assert c["weather_estimated"] is True and c["traffic_estimated"] is True
    assert c["traffic"] == "High" and c["traffic_source"] == "estimated from time of day"


def test_predictor_uses_tuned_threshold():
    p = Predictor()
    assert p.ready
    row = {"distance_km": 8, "agent_age": 30, "agent_rating": 4.5, "order_hour": 18, "order_weekday": 4,
           "weather": OPTIONS["weather"][0], "traffic": "High", "vehicle": p.options["vehicle"][0],
           "area": p.options["area"][0], "category": p.options["category"][0]}
    out = p.predict(row)
    assert set(row) == set(FEATURES)
    assert out["threshold"] == p.threshold
    assert (out["status"] == "DELAYED") == (out["delay_probability"] >= p.threshold)


def test_predictor_rejects_unknown_category():
    p = Predictor()
    with pytest.raises(ValueError):
        p.predict({"distance_km": 8, "agent_age": 30, "agent_rating": 4.5, "order_hour": 18, "order_weekday": 4,
                   "weather": "Meteor shower", "traffic": "High", "vehicle": p.options["vehicle"][0],
                   "area": p.options["area"][0], "category": p.options["category"][0]})
