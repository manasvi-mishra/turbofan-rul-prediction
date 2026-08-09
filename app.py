"""
Streamlit app for NASA C-MAPSS FD001 Turbofan Engine RUL prediction.
Loads the pre-trained model artifacts (no retraining) and predicts
Remaining Useful Life (RUL) from an uploaded sensor log file.
"""

import io
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from features import COLS, engineer_features, last_cycle_per_engine

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

st.set_page_config(page_title="Turbofan RUL Predictor", page_icon="✈️", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACT_DIR, "model.joblib"))
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "feature_columns.json")) as f:
        feature_cols = json.load(f)
    with open(os.path.join(ARTIFACT_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, scaler, feature_cols, metrics


def run_prediction(raw_df, model, scaler, feature_cols):
    feat = engineer_features(raw_df)
    last = last_cycle_per_engine(feat)
    X = last[feature_cols]
    X_s = scaler.transform(X)
    preds = np.clip(model.predict(X_s), 0, None)
    result = last[["unit_id", "cycle"]].copy()
    result.columns = ["Engine ID", "Last Cycle"]
    result["Predicted RUL (cycles)"] = np.round(preds, 1)
    return result.sort_values("Engine ID").reset_index(drop=True)


def risk_label(rul):
    if rul < 20:
        return "🔴 Critical"
    elif rul < 50:
        return "🟠 Warning"
    else:
        return "🟢 Healthy"


def main():
    model, scaler, feature_cols, metrics = load_artifacts()

    st.title("✈️ Turbofan Engine — Remaining Useful Life (RUL) Predictor")
    st.caption("NASA C-MAPSS FD001 dataset · GradientBoostingRegressor")

    with st.sidebar:
        st.header("Model Info")
        st.metric("Test MAE", metrics["official_test_set_FD001"]["MAE"])
        st.metric("Test RMSE", metrics["official_test_set_FD001"]["RMSE"])
        st.metric("Test R²", metrics["official_test_set_FD001"]["R2"])
        st.caption(f"Trained on {metrics['n_features']} engineered features.")
        st.divider()
        st.write("**RUL cap used:**", metrics["rul_cap"], "cycles")
        st.write("**Rolling window:**", metrics["rolling_window"], "cycles")

    st.subheader("1. Provide sensor data")
    tab1, tab2 = st.tabs(["Upload a file", "Use bundled FD001 test set"])

    raw_df = None
    with tab1:
        st.write(
            "Upload a whitespace-separated CMAPSS-format file "
            "(26 columns: unit_id, cycle, 3 operational settings, 21 sensors)."
        )
        uploaded = st.file_uploader("Sensor log (.txt)", type=["txt"])
        if uploaded is not None:
            raw_df = pd.read_csv(io.BytesIO(uploaded.read()), sep=r"\s+", header=None, names=COLS)

    with tab2:
        st.write("Uses the official FD001 test set shipped with this app.")
        if st.button("Load bundled test_FD001.txt"):
            raw_df = pd.read_csv(
                os.path.join(DATA_DIR, "test_FD001.txt"), sep=r"\s+", header=None, names=COLS
            )
            st.session_state["raw_df"] = raw_df

    if raw_df is None and "raw_df" in st.session_state:
        raw_df = st.session_state["raw_df"]
    elif raw_df is not None:
        st.session_state["raw_df"] = raw_df

    if raw_df is not None:
        st.success(f"Loaded {raw_df['unit_id'].nunique()} engines, {len(raw_df)} rows.")

        st.subheader("2. Predictions (at last observed cycle per engine)")
        result = run_prediction(raw_df, model, scaler, feature_cols)
        result["Status"] = result["Predicted RUL (cycles)"].apply(risk_label)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(result, use_container_width=True, hide_index=True)
        with col2:
            st.write("**Fleet summary**")
            st.metric("Engines analyzed", len(result))
            st.metric("Avg predicted RUL", round(result["Predicted RUL (cycles)"].mean(), 1))
            st.metric("Critical (<20 cycles)", int((result["Predicted RUL (cycles)"] < 20).sum()))

        st.subheader("3. Predicted RUL by engine")
        st.bar_chart(result.set_index("Engine ID")["Predicted RUL (cycles)"])

        csv_bytes = result.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions as CSV", csv_bytes, "rul_predictions.csv", "text/csv")
    else:
        st.info("Upload a file or load the bundled test set to see predictions.")


if __name__ == "__main__":
    main()
