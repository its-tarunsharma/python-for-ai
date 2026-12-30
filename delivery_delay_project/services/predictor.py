"""Loads the trained model once and turns inputs into a prediction. Used by the API."""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday",
            "weather", "traffic", "vehicle", "area", "category"]
CATEGORICAL = ["weather", "traffic", "vehicle", "area", "category"]


class Predictor:
    def __init__(self, root: Path = ROOT):
        model_path = root / "models" / "best_model.joblib"
        self.model = joblib.load(model_path) if model_path.exists() else None
        self.options = self._json(root / "reports" / "feature_options.json", {})
        self.threshold = float(self._json(root / "reports" / "threshold.json", {}).get("threshold", 0.5))
        self.metrics = self._json(root / "reports" / "final_metrics.json", {})

    @staticmethod
    def _json(path: Path, default):
        return json.loads(path.read_text()) if path.exists() else default

    @property
    def ready(self) -> bool:
        return self.model is not None

    def check_categories(self, features: dict) -> None:
        """Raises ValueError with a readable message for a category the model has never seen."""
        for field in CATEGORICAL:
            allowed = self.options.get(field)
            if isinstance(allowed, list) and field in features and features[field] not in allowed:
                raise ValueError(f"{field} must be one of {allowed}")

    def predict(self, features: dict) -> dict:
        if not self.ready:
            raise RuntimeError("Model not loaded")
        self.check_categories(features)
        prob = float(self.model.predict_proba(pd.DataFrame([features])[FEATURES])[0, 1])
        return {"delay_probability": round(prob, 4), "threshold": self.threshold,
                "status": "DELAYED" if prob >= self.threshold else "ON_TIME"}
