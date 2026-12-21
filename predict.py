"""Inference module for Smart Battery Second Life Assessment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "discharge_duration",
    "voltage_mean",
    "voltage_min",
    "voltage_max",
    "voltage_drop",
    "current_mean",
    "temp_mean",
    "temp_max",
    "temp_rise",
    "estimated_ah",
]

RAW_FEATURE_COLUMNS: list[str] = [col for col in FEATURE_COLUMNS if col != "estimated_ah"]

RATED_CAPACITY_AHR: float = 2.0
MODEL_PATH: Path = Path(__file__).resolve().parent / "models" / "second_life_pipeline.pkl"


def compute_estimated_ah(current_mean: float, discharge_duration: float) -> float:
    """Compute physics-based Coulomb-counted discharge capacity (Ahr)."""
    return abs(float(current_mean)) * float(discharge_duration) / 3600.0


def classify_second_life_grade(soh_percent: float) -> str:
    """Map State of Health percentage to a battery second-life grade."""
    if soh_percent >= 80.0:
        return "First-Life"
    if soh_percent >= 60.0:
        return "Second-Life ESS"
    return "Recycle"


def assess_battery(
    features_dict: dict[str, Any],
    model_path: Path | str = MODEL_PATH,
) -> dict[str, float | str]:
    """Load the saved SOH pipeline and return Predicted Capacity, SOH %, and Grade."""
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in features_dict]
    if missing:
        raise ValueError(f"Missing required live discharge features: {missing}")

    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{resolved_path}'. Run train.py first."
        )

    pipeline = joblib.load(resolved_path)
    row = {col: float(features_dict[col]) for col in RAW_FEATURE_COLUMNS}
    row["estimated_ah"] = compute_estimated_ah(
        row["current_mean"], row["discharge_duration"]
    )
    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    predicted_capacity = float(pipeline.predict(input_df)[0])
    soh_percent = (predicted_capacity / RATED_CAPACITY_AHR) * 100.0
    grade = classify_second_life_grade(soh_percent)

    return {
        "predicted_capacity_ahr": round(predicted_capacity, 4),
        "soh_percent": round(soh_percent, 2),
        "second_life_grade": grade,
    }


if __name__ == "__main__":
    test_cases: dict[str, dict[str, float]] = {
        "Healthy (First-Life)": {
            "discharge_duration": 3650.0,
            "voltage_mean": 3.55,
            "voltage_min": 2.65,
            "voltage_max": 4.19,
            "voltage_drop": 1.54,
            "current_mean": -1.82,
            "temp_mean": 32.0,
            "temp_max": 39.0,
            "temp_rise": 14.7,
        },
        "Second-Life ESS": {
            "discharge_duration": 2800.0,
            "voltage_mean": 3.48,
            "voltage_min": 2.68,
            "voltage_max": 4.19,
            "voltage_drop": 1.51,
            "current_mean": -1.82,
            "temp_mean": 32.8,
            "temp_max": 39.4,
            "temp_rise": 14.9,
        },
        "Degraded (Recycle)": {
            "discharge_duration": 1800.0,
            "voltage_mean": 3.35,
            "voltage_min": 2.60,
            "voltage_max": 4.18,
            "voltage_drop": 1.58,
            "current_mean": -1.82,
            "temp_mean": 33.8,
            "temp_max": 40.5,
            "temp_rise": 15.8,
        },
    }

    for label, sample in test_cases.items():
        assessment = assess_battery(sample)
        print(f"[{label}] {assessment}")
