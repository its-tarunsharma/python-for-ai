"""Distance, address search, reverse search and area type."""
import math
import re

from .errors import ServiceUnavailable
from .http import get_json, ttl_cache

METRO_RE = re.compile(r"\b(delhi|mumbai|bengaluru|bangalore|chennai|kolkata|hyderabad|pune|ahmedabad)\b")
NOMINATIM = "https://nominatim.openstreetmap.org"


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Straight-line distance. The model was trained on THIS distance, so predictions must use it too."""
    la1, lo1, la2, lo2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def to_option(label: str, options: list, fallback: str) -> str:
    """Match a label to the dataset's own spelling (case-insensitive, first 5 letters)."""
    for o in options:
        if str(o).lower()[:5] == str(label).lower()[:5]:
            return o
    return fallback


def classify_area(addr: dict, options: list) -> str:
    text = " ".join(str(v) for v in addr.values()).lower()
    if METRO_RE.search(text):
        label = "Metropolitian"
    elif addr.get("city") or addr.get("town") or addr.get("municipality"):
        label = "Urban"
    elif addr.get("village") or addr.get("hamlet") or addr.get("suburb") or addr.get("neighbourhood"):
        label = "Semi-Urban"
    else:
        label = "Other"
    return to_option(label, options, options[0])


@ttl_cache(3600)
def _search(query: str):
    try:
        data = get_json(f"{NOMINATIM}/search", params={"q": query, "format": "jsonv2", "limit": 5,
                                                       "countrycodes": "in", "addressdetails": 1})
        return [{"name": h["display_name"], "lat": float(h["lat"]), "lon": float(h["lon"]), "addr": h.get("address", {})}
                for h in data]
    except Exception:
        return None


def geocode(query: str) -> list:
    """Address search. [] = nothing found. Raises ServiceUnavailable if the search service is down."""
    hits = _search(query.strip())
    if hits is None:
        raise ServiceUnavailable("Place search is not available right now. Please try again in a moment.")
    return hits


@ttl_cache(3600)
def _reverse(lat: float, lon: float):
    try:
        return get_json(f"{NOMINATIM}/reverse", params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1}).get("address", {})
    except Exception:
        return None


def reverse_geocode(lat: float, lon: float) -> dict:
    """Address parts for a point, or {} if the service is unavailable (the area type then falls back to 'Other')."""
    return _reverse(round(lat, 5), round(lon, 5)) or {}
