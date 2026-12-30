"""Road route (OSRM). Used for the map and the "by road" figures, never as the model's distance."""
from .geo import haversine_km
from .http import get_json, ttl_cache

OSRM = "https://router.project-osrm.org/route/v1/driving"


@ttl_cache(600)
def _osrm(lat1, lon1, lat2, lon2):
    try:
        r = get_json(f"{OSRM}/{lon1},{lat1};{lon2},{lat2}", params={"overview": "full", "geometries": "geojson"})["routes"][0]
        return {"km": r["distance"] / 1000, "min": r["duration"] / 60, "coords": r["geometry"]["coordinates"],
                "source": "road route", "estimated": False}
    except Exception:
        return None


def get_route(lat1, lon1, lat2, lon2) -> dict:
    route = _osrm(round(lat1, 5), round(lon1, 5), round(lat2, 5), round(lon2, 5))
    if route:
        return route
    km = haversine_km(lat1, lon1, lat2, lon2) * 1.3    # rough road factor, clearly flagged as an estimate
    return {"km": km, "min": km / 25 * 60, "coords": [[lon1, lat1], [lon2, lat2]],
            "source": "straight-line estimate", "estimated": True}
