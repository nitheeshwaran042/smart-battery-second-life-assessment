# Smart Battery Second Life Assessment

A machine learning pipeline that estimates Lithium-ion battery **State of Health (SOH)** and assigns a **Second-Life Grade** from live-measurable discharge cycle sensor data across the NASA Prognostics Center of Excellence battery dataset.

## Project Overview

- **Target**: Battery discharge capacity (`capacity`, in Ahr) and SOH percentage relative to the `2.0 Ahr` rated capacity:
  - `>= 80%` SOH → **First-Life**
  - `60% – 80%` SOH → **Second-Life ESS**
  - `< 60%` SOH → **Recycle**
- **Live-Measurable Features (Cycle-Index Free)**:
  - `discharge_duration` (s)
  - `voltage_mean`, `voltage_min`, `voltage_max`, `voltage_drop` (V)
  - `current_mean` (A)
  - `temp_mean`, `temp_max`, `temp_rise` (°C)
  - `estimated_ah = abs(current_mean) * discharge_duration / 3600` (physics-based Coulomb-counted charge)
- **Dataset & Cleaning (`train.py`)**:
  - Recursively scans `battery_data/` for all `.mat` files (`22` batteries: `B0005`–`B0044`).
  - Filters out corrupted cycles, missing/empty arrays, non-finite values, and outliers (`Capacity <= 0.1 Ahr` or `discharge_duration <= 0`), yielding `1,861` valid discharge cycles.
- **Model Evaluation (`5`-Fold `GroupKFold` by `battery_id`)**:
  - Compares `GradientBoosting`, `Ridge`, `RandomForest`, and `XGBoost` inside `StandardScaler` `Pipeline`s with zero battery leakage across folds and verifies low-duration extrapolation (`< 60%` SOH).
  - Retrains the winning `GradientBoosting` pipeline (`Mean RMSE = 0.037913 Ahr`, `Mean R² = 0.973254`) on all `1,861` valid cycles and saves it to `models/second_life_pipeline.pkl`.

## Repository Structure

```text
.
├── train.py                         # Recursive .mat loader, cleaning, 5-fold GroupKFold eval & model export
├── predict.py                       # Inference API (assess_battery) + 3-grade verification script
├── requirements.txt                 # Python dependencies
├── models/
│   ├── second_life_pipeline.pkl     # Saved production SOH pipeline
│   ├── battery_soh_model.pkl        # Multi-battery notebook model
│   └── iris_model.pkl               # Starter Iris classifier model
├── b0005_ml.ipynb                   # Single-battery (B0005) Random Forest exploration notebook
├── all_batteries_ml.ipynb           # Cross-battery (B0005/06/07/18) experiment notebook
└── train.ipynb                      # Starter Iris classification notebook
```

## Setup

1. **Create and activate the virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Add dataset**: Place the NASA Li-ion battery `.mat` files inside `battery_data/` (ignored by `.gitignore`).

## Usage

### 1. Train & Evaluate the Pipeline
Run `train.py` to parse all `.mat` files under `battery_data/`, print the per-battery extraction summary and 5-fold `GroupKFold` comparison table, and save the trained model to `models/second_life_pipeline.pkl`:

```powershell
.\.venv\Scripts\python.exe train.py
```

### 2. Run Second-Life Assessment Predictions
Run `predict.py` to test all three SOH tiers (**First-Life**, **Second-Life ESS**, and **Recycle**):

```powershell
.\.venv\Scripts\python.exe predict.py
```

You can also import `assess_battery` directly in Python:

```python
from predict import assess_battery

sample = {
    "discharge_duration": 2800.0,
    "voltage_mean": 3.48,
    "voltage_min": 2.68,
    "voltage_max": 4.19,
    "voltage_drop": 1.51,
    "current_mean": -1.82,
    "temp_mean": 32.8,
    "temp_max": 39.4,
    "temp_rise": 14.9,
}

result = assess_battery(sample)
print(result)
# {'predicted_capacity_ahr': 1.3991, 'soh_percent': 69.96, 'second_life_grade': 'Second-Life ESS'}
```
