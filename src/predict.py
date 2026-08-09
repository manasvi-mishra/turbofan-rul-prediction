"""
Inference script for FD001 RUL prediction.
Loads saved model/scaler/feature artifacts (NO retraining) and predicts
Remaining Useful Life for one or more engines from a CMAPSS-formatted
sensor log (same 26-column whitespace-separated format as train/test files).

Usage:
    python predict.py --input path/to/sensor_log.txt
    python predict.py --input path/to/sensor_log.txt --output preds.csv

The input file may contain multiple engines (unit_id in column 1) and
multiple cycles per engine; the script predicts RUL at the LAST observed
cycle of each engine, matching official CMAPSS test-set evaluation.
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import engineer_features, last_cycle_per_engine, load_raw

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")


def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACT_DIR, "model.joblib"))
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "feature_columns.json")) as f:
        feature_cols = json.load(f)
    return model, scaler, feature_cols


def predict_from_dataframe(raw_df, model, scaler, feature_cols):
    """raw_df must have the 26 raw CMAPSS columns (unit_id, cycle, op1-3, s1-21)."""
    feat = engineer_features(raw_df)
    last = last_cycle_per_engine(feat)
    X = last[feature_cols]
    X_s = scaler.transform(X)
    preds = np.clip(model.predict(X_s), 0, None)
    result = last[["unit_id", "cycle"]].copy()
    result["predicted_RUL"] = np.round(preds, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description="Predict RUL for CMAPSS FD001 engines.")
    parser.add_argument("--input", required=True, help="Path to CMAPSS-format sensor log (.txt)")
    parser.add_argument("--output", default=None, help="Optional path to save predictions as CSV")
    args = parser.parse_args()

    model, scaler, feature_cols = load_artifacts()
    raw_df = load_raw(args.input)
    result = predict_from_dataframe(raw_df, model, scaler, feature_cols)

    print(result.to_string(index=False))
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()
