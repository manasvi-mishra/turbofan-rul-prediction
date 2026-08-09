"""
Train a lightweight GradientBoostingRegressor for FD001 RUL prediction.
Fast mode: no grid search, no heavy CV. Single train/validation split by engine.
"""

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import (
    add_rul_train,
    engineer_features,
    get_feature_columns,
    last_cycle_per_engine,
    load_raw,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    print("Loading raw data...")
    train_raw = load_raw(os.path.join(DATA_DIR, "train_FD001.txt"))
    test_raw = load_raw(os.path.join(DATA_DIR, "test_FD001.txt"))
    rul_true = pd.read_csv(
        os.path.join(DATA_DIR, "RUL_FD001.txt"), sep=r"\s+", header=None, names=["RUL"]
    )

    print("Labeling RUL (train)...")
    train_labeled = add_rul_train(train_raw)

    print("Engineering features (train)...")
    train_feat = engineer_features(train_raw)
    train_feat["RUL"] = train_labeled["RUL"].values

    feature_cols = get_feature_columns(train_feat.drop(columns=["RUL"]))

    # Engine-aware split: hold out ~20% of ENGINES (not rows) for validation,
    # so no engine's cycles leak across train/val.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    groups = train_feat["unit_id"].values
    train_idx, val_idx = next(gss.split(train_feat, groups=groups))

    X_train = train_feat.iloc[train_idx][feature_cols]
    y_train = train_feat.iloc[train_idx]["RUL"]
    X_val = train_feat.iloc[val_idx][feature_cols]
    y_val = train_feat.iloc[val_idx]["RUL"]

    print(f"Train rows: {len(X_train)}, Val rows: {len(X_val)}, Features: {len(feature_cols)}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    print("Training GradientBoostingRegressor (fast mode, fixed hyperparameters)...")
    model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    val_pred = model.predict(X_val_s)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = mean_squared_error(y_val, val_pred) ** 0.5
    val_r2 = r2_score(y_val, val_pred)
    print(f"[Validation - held-out engines] MAE={val_mae:.3f} RMSE={val_rmse:.3f} R2={val_r2:.3f}")

    # ---- Refit on full training data for final model ----
    print("Refitting on full training set for final model...")
    X_full = train_feat[feature_cols]
    y_full = train_feat["RUL"]
    scaler_final = StandardScaler()
    X_full_s = scaler_final.fit_transform(X_full)
    final_model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.8,
        random_state=42,
    )
    final_model.fit(X_full_s, y_full)

    # ---- True held-out test set evaluation (official FD001 test/RUL files) ----
    print("Engineering features (test)...")
    test_feat = engineer_features(test_raw)
    test_last = last_cycle_per_engine(test_feat)  # one row per engine = last observed cycle
    X_test = test_last[feature_cols]
    X_test_s = scaler_final.transform(X_test)

    test_pred = final_model.predict(X_test_s)
    test_pred = np.clip(test_pred, 0, None)
    y_test_true = rul_true["RUL"].values

    test_mae = mean_absolute_error(y_test_true, test_pred)
    test_rmse = mean_squared_error(y_test_true, test_pred) ** 0.5
    test_r2 = r2_score(y_test_true, test_pred)
    print(f"[Official Test Set FD001] MAE={test_mae:.3f} RMSE={test_rmse:.3f} R2={test_r2:.3f}")

    # ---- Save artifacts ----
    joblib.dump(final_model, os.path.join(ARTIFACT_DIR, "model.joblib"))
    joblib.dump(scaler_final, os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    metrics = {
        "validation_holdout_engines": {
            "MAE": round(val_mae, 4),
            "RMSE": round(val_rmse, 4),
            "R2": round(val_r2, 4),
            "n_rows": int(len(X_val)),
        },
        "official_test_set_FD001": {
            "MAE": round(test_mae, 4),
            "RMSE": round(test_rmse, 4),
            "R2": round(test_r2, 4),
            "n_engines": int(len(X_test)),
        },
        "model": "GradientBoostingRegressor",
        "hyperparameters": {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.08,
            "subsample": 0.8,
            "random_state": 42,
        },
        "rul_cap": 125,
        "rolling_window": 5,
        "n_features": len(feature_cols),
        "train_time_seconds": round(time.time() - t0, 2),
    }
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Done in {time.time()-t0:.1f}s. Artifacts saved to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
