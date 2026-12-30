"""Traffic level: live from TomTom when a key is set (env TOMTOM_API_KEY), otherwise estimated from the time of day."""
import os

from .http import get_json, ttl_cache


def traffic_from_ratio(ratio: float) -> str:
    """current speed / free-flow speed -> Low / Medium / High / Jam."""
    return "Low" if ratio >= 0.8 else "Medium" if ratio >= 0.6 else "High" if ratio >= 0.4 else "Jam"


def traffic_heuristic(hour: int, weekday: int) -> str:
    """Fallback when there is no live traffic: typical Indian city rush hours."""
    if weekday < 5 and (8 <= hour < 11 or 17 <= hour < 21):
        return "High"
    if weekday < 5 and 11 <= hour < 17:
        return "Medium"
    if weekday >= 5 and 17 <= hour < 21:
        return "Medium"
    return "Low"


def tomtom_key():
    return os.environ.get("TOMTOM_API_KEY") or None


@ttl_cache(300)
def _flow_ratio(lat: float, lon: float, key: str):
    try:
        d = get_json("https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json",
                     params={"point": f"{lat},{lon}", "key": key})["flowSegmentData"]
        return d["currentSpeed"] / max(d["freeFlowSpeed"], 1)
    except Exception:
        return None


def tomtom_ratio(lat: float, lon: float, key: str):
    return _flow_ratio(round(lat, 4), round(lon, 4), key)
