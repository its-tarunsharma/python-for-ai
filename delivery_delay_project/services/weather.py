"""Current weather (Open-Meteo, no key needed), mapped to the categories used in training."""
from .http import get_json, ttl_cache

WEATHER_SEVERITY = ["Sunny", "Cloudy", "Windy", "Fog", "Stormy"]


def weather_label(code, wind) -> str:
    """Open-Meteo weather code -> the categories used in the training data."""
    code, wind = int(code or 0), float(wind or 0)
    if code in (95, 96, 99) or code in (65, 67, 75, 82, 86):
        return "Stormy"
    if code in (45, 48):
        return "Fog"
    if wind >= 35:
        return "Windy"
    if code in (0, 1):
        return "Sunny"
    return "Cloudy"


@ttl_cache(600)
def _current(lat: float, lon: float):
    try:
        c = get_json("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "current": "temperature_2m,weather_code,wind_speed_10m"})["current"]
        return {"temp": c["temperature_2m"], "code": c["weather_code"], "wind": c["wind_speed_10m"]}
    except Exception:
        return None


def get_weather(lat: float, lon: float):
    """{"temp", "code", "wind"} or None when the weather service is unavailable."""
    return _current(round(lat, 2), round(lon, 2))
