"""Load trained models and convert telemetry into user-facing predictions."""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_CONFIG = {
    "traffic": {
        "filename": "traffic_model.sav",
        "features": [
            "VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM",
            "FuelConsumptionAverage", "LongitudinalAcceleration", "VehicleSpeedVariance",
        ],
        "legacy_labels": {0: "High congestion", 1: "Low congestion", 2: "Normal congestion"},
        "labels": {
            "HighCongestionCondition": "High congestion", "LowCongestionCondition": "Low congestion",
            "NormalCongestionCondition": "Normal congestion",
        },
    },
    "driving_style": {
        "filename": "driving_model.sav",
        "features": [
            "VehicleSpeedAverage", "VehicleSpeedVariance", "FuelConsumptionAverage",
            "VerticalAcceleration", "LongitudinalAcceleration", "EngineRPM",
        ],
        "legacy_labels": {0: "Aggressive", 1: "Even pace"},
        "labels": {"AggressiveStyle": "Aggressive", "EvenPaceStyle": "Even pace"},
    },
    "road_surface": {
        "filename": "road_model.sav",
        "features": [
            "VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM",
            "IntakeAirTemperature", "FuelConsumptionAverage", "ManifoldAbsolutePressure",
        ],
        "legacy_labels": {0: "Full of holes", 1: "Smooth", 2: "Uneven"},
        "labels": {
            "FullOfHolesCondition": "Full of holes", "SmoothCondition": "Smooth",
            "UnevenCondition": "Uneven",
        },
    },
}


class ModelNotFoundError(FileNotFoundError):
    """Raised when a model has not yet been trained."""


@lru_cache(maxsize=None)
def load_model(model_key: str) -> Any:
    path = MODELS_DIR / MODEL_CONFIG[model_key]["filename"]
    if not path.exists():
        raise ModelNotFoundError(f"Model file not found: {path.name}. Run python scripts/train_models.py first.")
    with path.open("rb") as model_file:
        return pickle.load(model_file)


def predict(model_key: str, values: dict[str, float]) -> str:
    config = MODEL_CONFIG[model_key]
    features = config["features"]
    sample = pd.DataFrame([[values[name] for name in features]], columns=features)
    raw_label = load_model(model_key).predict(sample)[0]

    if hasattr(raw_label, "item"):
        raw_label = raw_label.item()
    if isinstance(raw_label, int):
        return config["legacy_labels"].get(raw_label, "Unknown")
    return config["labels"].get(str(raw_label), str(raw_label))
