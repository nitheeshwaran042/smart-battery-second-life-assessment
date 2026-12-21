"""Training pipeline for Smart Battery Second Life Assessment."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.io
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from predict import FEATURE_COLUMNS, MODEL_PATH, RATED_CAPACITY_AHR, compute_estimated_ah

DATA_DIR = Path(__file__).resolve().parent / "battery_data"
TARGET_COL = "capacity"
MIN_VALID_CAPACITY_AHR = 0.1
N_SPLITS = 5


def _resolve_battery_key(mat: dict, fallback_stem: str) -> str:
    """Return the MATLAB struct key for the battery dataset."""
    if fallback_stem in mat:
        return fallback_stem
    keys = [k for k in mat.keys() if not k.startswith("__")]
    if not keys:
        raise KeyError(f"No data keys found in MATLAB file for '{fallback_stem}'.")
    return keys[0]


def extract_discharge_features(
    mat_path: Path,
) -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    """Extract cleaned live-measurable discharge cycle features from one .mat file."""
    battery_id = mat_path.stem
    total_discharge = 0
    skipped_cycles = 0
    records: list[dict[str, float | str]] = []

    try:
        mat = scipy.io.loadmat(mat_path)
        battery_key = _resolve_battery_key(mat, battery_id)
        cycles = mat[battery_key][0, 0]["cycle"][0]
    except Exception as exc:
        print(f"Warning: skipping unreadable file '{mat_path}': {exc}")
        return pd.DataFrame(), {
            "Battery": battery_id,
            "Total_Discharge": 0,
            "Valid_Cycles": 0,
            "Skipped_Cycles": 0,
            "Min_Cap_Ahr": float("nan"),
            "Max_Cap_Ahr": float("nan"),
        }

    for cycle in cycles:
        try:
            cycle_type = cycle["type"]
            if cycle_type.size == 0 or str(cycle_type[0]) != "discharge":
                continue
        except (KeyError, IndexError, TypeError, ValueError):
            continue

        total_discharge += 1
        try:
            data = cycle["data"][0, 0]
            time_vec = np.asarray(data["Time"], dtype=float).ravel()
            voltage = np.asarray(data["Voltage_measured"], dtype=float).ravel()
            current = np.asarray(data["Current_measured"], dtype=float).ravel()
            temperature = np.asarray(data["Temperature_measured"], dtype=float).ravel()
            cap_arr = np.asarray(data["Capacity"], dtype=float).ravel()

            if (
                time_vec.size < 2
                or voltage.size == 0
                or current.size == 0
                or temperature.size == 0
                or cap_arr.size == 0
            ):
                skipped_cycles += 1
                continue

            if any(
                not np.isfinite(arr).all()
                for arr in (time_vec, voltage, current, temperature, cap_arr)
            ):
                skipped_cycles += 1
                continue

            capacity = float(cap_arr[0])
            discharge_duration = float(time_vec[-1] - time_vec[0])
            if capacity <= MIN_VALID_CAPACITY_AHR or discharge_duration <= 0.0:
                skipped_cycles += 1
                continue

            current_mean = float(np.mean(current))
            records.append(
                {
                    "battery_id": battery_id,
                    "discharge_duration": discharge_duration,
                    "voltage_mean": float(np.mean(voltage)),
                    "voltage_min": float(np.min(voltage)),
                    "voltage_max": float(np.max(voltage)),
                    "voltage_drop": float(np.max(voltage) - np.min(voltage)),
                    "current_mean": current_mean,
                    "temp_mean": float(np.mean(temperature)),
                    "temp_max": float(np.max(temperature)),
                    "temp_rise": float(np.max(temperature) - np.min(temperature)),
                    "estimated_ah": compute_estimated_ah(current_mean, discharge_duration),
                    TARGET_COL: capacity,
                }
            )
        except Exception:
            skipped_cycles += 1
            continue

    df = pd.DataFrame(records)
    summary = {
        "Battery": battery_id,
        "Total_Discharge": total_discharge,
        "Valid_Cycles": len(df),
        "Skipped_Cycles": skipped_cycles,
        "Min_Cap_Ahr": round(float(df[TARGET_COL].min()), 4) if not df.empty else float("nan"),
        "Max_Cap_Ahr": round(float(df[TARGET_COL].max()), 4) if not df.empty else float("nan"),
    }
    return df, summary


def load_all_batteries(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recursively scan data_dir for .mat files and return combined data + per-file summary."""
    mat_files = sorted(data_dir.rglob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under '{data_dir}'.")

    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, int | float | str]] = []
    for mat_path in mat_files:
        df, summary = extract_discharge_features(mat_path)
        summaries.append(summary)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise ValueError("No valid discharge cycles extracted from any .mat file.")

    combined_df = pd.concat(frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    return combined_df, summary_df


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create scikit-learn Pipelines for Ridge, RandomForest, GradientBoosting, and XGBoost."""
    return {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    XGBRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        verbosity=0,
                    ),
                ),
            ]
        ),
    }


def evaluate_group_kfold(
    df: pd.DataFrame,
    candidates: dict[str, Pipeline],
    n_splits: int = N_SPLITS,
) -> pd.DataFrame:
    """Evaluate all candidate pipelines using GroupKFold grouped by battery_id."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COL]
    groups = df["battery_id"]
    actual_splits = min(n_splits, int(groups.nunique()))
    gkf = GroupKFold(n_splits=actual_splits)

    rows: list[dict[str, float | str]] = []
    for model_name, pipeline in candidates.items():
        fold_rmses: list[float] = []
        fold_r2s: list[float] = []
        for train_idx, test_idx in gkf.split(X, y, groups):
            estimator = clone(pipeline)
            estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred = estimator.predict(X.iloc[test_idx])
            fold_rmses.append(float(root_mean_squared_error(y.iloc[test_idx], y_pred)))
            fold_r2s.append(float(r2_score(y.iloc[test_idx], y_pred)))

        rows.append(
            {
                "Model": model_name,
                "Mean_RMSE_Ahr": round(float(np.mean(fold_rmses)), 6),
                "Std_RMSE_Ahr": round(float(np.std(fold_rmses)), 6),
                "Mean_R2": round(float(np.mean(fold_r2s)), 6),
                "Std_R2": round(float(np.std(fold_r2s)), 6),
            }
        )

    return pd.DataFrame(rows).sort_values(by="Mean_RMSE_Ahr", ascending=True).reset_index(drop=True)


def check_low_duration_extrapolation(
    df: pd.DataFrame,
    candidates: dict[str, Pipeline],
) -> dict[str, float]:
    """Probe each full-data model on a degraded 1800s cycle (< 60% SOH)."""
    probe = pd.DataFrame(
        [
            {
                "discharge_duration": 1800.0,
                "voltage_mean": 3.35,
                "voltage_min": 2.60,
                "voltage_max": 4.18,
                "voltage_drop": 1.58,
                "current_mean": -1.82,
                "temp_mean": 33.8,
                "temp_max": 40.5,
                "temp_rise": 15.8,
                "estimated_ah": compute_estimated_ah(-1.82, 1800.0),
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    results: dict[str, float] = {}
    for name, pipe in candidates.items():
        fitted = clone(pipe).fit(df[FEATURE_COLUMNS], df[TARGET_COL])
        results[name] = float(fitted.predict(probe)[0])
    return results


def train_and_save() -> None:
    """Load all .mat batteries, evaluate via 5-fold GroupKFold, train best, and save."""
    df, summary_df = load_all_batteries()
    print("--- Battery File Extraction Summary ---")
    print(summary_df.to_string(index=False))
    print(
        f"\nTotal valid discharge cycles: {len(df)} across {df['battery_id'].nunique()} batteries "
        f"(skipped: {int(summary_df['Skipped_Cycles'].sum())}, features: {len(FEATURE_COLUMNS)})."
    )

    candidates = build_candidate_pipelines()
    cv_df = evaluate_group_kfold(df, candidates, n_splits=N_SPLITS)
    probe_preds = check_low_duration_extrapolation(df, candidates)
    cv_df["Probe_1800s_SOH_%"] = [
        round(probe_preds[m] / RATED_CAPACITY_AHR * 100.0, 2) for m in cv_df["Model"]
    ]
    cv_df["Extrapolates_<60%"] = cv_df["Probe_1800s_SOH_%"] < 60.0

    print(f"\n--- {N_SPLITS}-Fold GroupKFold Model Comparison ---")
    print(cv_df.to_string(index=False))

    extrapolating = cv_df[cv_df["Extrapolates_<60%"]]
    if not extrapolating.empty:
        selected_name = str(extrapolating.iloc[0]["Model"])
    else:
        selected_name = str(cv_df.iloc[0]["Model"])

    best_pipeline = clone(candidates[selected_name])
    best_pipeline.fit(df[FEATURE_COLUMNS], df[TARGET_COL])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(
        f"\nRetrained best extrapolating pipeline ({selected_name}) on all {len(df)} cycles "
        f"and saved to '{MODEL_PATH}'."
    )


if __name__ == "__main__":
    train_and_save()
