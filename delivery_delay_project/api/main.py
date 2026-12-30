"""FastAPI backend for the Delivery Delay Predictor.

Run from the project folder:
    uvicorn api.main:app --reload
Docs open at http://127.0.0.1:8000/docs

The logic lives in the `services/` package; this file only describes the web endpoints.
"""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from services import geo
from services.conditions import live_conditions
from services.errors import ServiceUnavailable
from services.predictor import Predictor
from services.store import get_store

IST = timezone(timedelta(hours=5, minutes=30))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()
    yield
    state.clear()


app = FastAPI(title="Delivery Delay API", version="2.3.0", lifespan=lifespan)


@app.exception_handler(ServiceUnavailable)
async def service_unavailable(_request, exc: ServiceUnavailable):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503, content={"detail": exc.message})


def save_prediction_safe(features: dict, result: dict, **kw) -> None:
    """Every prediction is stored when a database is configured. A database problem never blocks the answer."""
    try:
        store = get_store()
        if store:
            store.save_prediction(features, result["delay_probability"], result["threshold"], result["status"], source="api", **kw)
    except Exception:
        pass


def predictor() -> Predictor:
    p = state.get("predictor")
    if p is None or not p.ready:
        raise HTTPException(status_code=503, detail="The prediction model is not loaded.")
    return p


# ---------------------------------------------------------------- models
class DeliveryInput(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=100)
    agent_age: int = Field(..., ge=18, le=70)
    agent_rating: float = Field(..., ge=1, le=5)
    order_hour: int = Field(..., ge=0, le=23)
    order_weekday: int = Field(..., ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    weather: str
    traffic: str
    vehicle: str
    area: str
    category: str


class Prediction(BaseModel):
    delay_probability: float
    threshold: float
    status: Literal["DELAYED", "ON_TIME"]


class Point(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class ConditionsRequest(BaseModel):
    start: Point
    end: Point
    hour: int | None = Field(None, ge=0, le=23, description="Defaults to the current hour in India")
    weekday: int | None = Field(None, ge=0, le=6, description="0 = Monday. Defaults to today in India")


class RoutePredictRequest(ConditionsRequest):
    agent_age: int = Field(..., ge=18, le=70)
    agent_rating: float = Field(..., ge=1, le=5)
    vehicle: str
    category: str
    # optional what-if overrides of the detected values
    weather: str | None = None
    traffic: str | None = None
    area: str | None = None


def _when(req: ConditionsRequest) -> tuple[int, int]:
    now = datetime.now(IST)
    return (now.hour if req.hour is None else req.hour), (now.weekday() if req.weekday is None else req.weekday)


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    p = state.get("predictor")
    return {"status": "ok", "model_loaded": bool(p and p.ready), "threshold": p.threshold if p else None}


@app.get("/options")
def options():
    """The category values the model was trained on."""
    p = state.get("predictor")
    return p.options if p else {}


@app.post("/predict", response_model=Prediction)
def predict(item: DeliveryInput):
    p = predictor()
    features = item.model_dump()
    try:
        result = p.predict(features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_prediction_safe(features, result)
    return result


@app.get("/geocode")
def geocode(q: str = Query(..., min_length=3, max_length=200)):
    """Search a place by name (India). Returns up to 5 matches."""
    return {"results": geo.geocode(q)}


@app.get("/reverse-geocode")
def reverse_geocode(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    return {"address": geo.reverse_geocode(lat, lon)}


@app.post("/conditions")
def conditions(req: ConditionsRequest):
    """Route, weather, traffic and area type for a start and end point. Each value says if it is live or estimated."""
    p = predictor()
    hour, weekday = _when(req)
    return live_conditions((req.start.lat, req.start.lon), (req.end.lat, req.end.lon), hour, weekday, p.options)


@app.post("/predict-route")
def predict_route(req: RoutePredictRequest):
    """Everything in one call: detect the conditions for the route, then predict.
    The model's distance is the STRAIGHT-LINE distance, exactly as in training."""
    p = predictor()
    hour, weekday = _when(req)
    cond = live_conditions((req.start.lat, req.start.lon), (req.end.lat, req.end.lon), hour, weekday, p.options)
    features = {
        "distance_km": max(cond["straight_km"], 0.1),
        "agent_age": req.agent_age, "agent_rating": req.agent_rating,
        "order_hour": hour, "order_weekday": weekday,
        "weather": req.weather or cond["weather"], "traffic": req.traffic or cond["traffic"],
        "vehicle": req.vehicle, "area": req.area or cond["area"], "category": req.category,
    }
    try:
        result = p.predict(features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_prediction_safe(features, result, start=(req.start.lat, req.start.lon), end=(req.end.lat, req.end.lon),
                         conditions={k: cond[k] for k in ("straight_km", "weather", "weather_estimated", "traffic", "traffic_estimated",
                                                          "traffic_source", "area", "area_estimated")} | {"road_km": cond["route"]["km"]})
    return {"prediction": result, "features": features, "conditions": cond}
