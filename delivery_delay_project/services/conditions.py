"""Live conditions for a route: distance, weather, traffic and area type, each flagged live or estimated."""
from .geo import classify_area, haversine_km, reverse_geocode, to_option
from .route import get_route
from .traffic import tomtom_key, tomtom_ratio, traffic_from_ratio, traffic_heuristic
from .weather import WEATHER_SEVERITY, get_weather, weather_label


def live_conditions(start: tuple, end: tuple, hour: int, weekday: int, options: dict, defaults: dict | None = None) -> dict:
    """start / end are (lat, lon). `options` are the category values the model knows.
    `defaults` are used (and flagged as estimated) when weather is unavailable."""
    defaults = defaults or {}
    route = get_route(start[0], start[1], end[0], end[1])
    coords = route["coords"]
    pts = [(c[1], c[0]) for c in (coords[0], coords[len(coords) // 2], coords[-1])]   # (lat, lon)

    wx = [get_weather(la, lo) for la, lo in pts]
    labels = [weather_label(w["code"], w["wind"]) if w else None for w in wx]
    known = [lab for lab in labels if lab]
    if known:
        worst = max(known, key=WEATHER_SEVERITY.index)
        weather, weather_estimated = to_option(worst, options["weather"], options["weather"][0]), False
    else:
        weather, weather_estimated = defaults.get("weather", options["weather"][0]), True

    key = tomtom_key()
    ratios = [r for r in ([tomtom_ratio(la, lo, key) for la, lo in pts] if key else []) if r is not None]
    if ratios:
        traffic, traffic_source, traffic_estimated = traffic_from_ratio(sum(ratios) / len(ratios)), "live traffic (TomTom)", False
    else:
        traffic, traffic_source, traffic_estimated = traffic_heuristic(hour, weekday), "estimated from time of day", True

    addr = reverse_geocode(end[0], end[1])
    return {
        "route": route,
        "straight_km": round(haversine_km(start[0], start[1], end[0], end[1]), 2),   # this is the model's distance
        "weather": weather, "weather_estimated": weather_estimated,
        "weather_points": [{"where": n, "label": lab, "temp": w["temp"] if w else None}
                           for n, lab, w in zip(["Start", "Middle", "End"], labels, wx)],
        "traffic": to_option(traffic, options["traffic"], options["traffic"][0]),
        "traffic_source": traffic_source, "traffic_estimated": traffic_estimated,
        "area": classify_area(addr, options["area"]), "area_estimated": not addr,
    }
