"""
Feature engineering for NASA C-MAPSS FD001 RUL prediction.

Leakage-free, engine-aware design:
- Rolling statistics are computed strictly using past-and-current cycles
  within each engine (unit_id), using an expanding/rolling window that
  never looks into the future.
- Test-set features use the same per-engine rolling logic on the test
  sequences only (each test engine's own history), never mixing engines.
- Scaler is fit ONLY on training data and reused for test/inference.
"""

import numpy as np
import pandas as pd

COLS = ["unit_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

# Sensors that are informative for FD001 (drop flat/constant sensors)
DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
SENSOR_COLS = [c for c in [f"s{i}" for i in range(1, 22)] if c not in DROP_SENSORS]

ROLL_WINDOW = 5
RUL_CAP = 125  # standard piecewise-linear RUL cap used in CMAPSS literature


def load_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    return df


def add_rul_train(df):
    """Compute RUL for training data: max_cycle_per_engine - current_cycle,
    then apply the standard piecewise cap so early-life RUL isn't unrealistically
    large (common practice for FD001)."""
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    rul = max_cycle - df["cycle"]
    df = df.copy()
    df["RUL"] = np.minimum(rul, RUL_CAP)
    return df


def engineer_features(df):
    """Add rolling mean/std features per engine, computed causally
    (expanding at start, then rolling window), no future leakage."""
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    feat_frames = [df[["unit_id", "cycle", "op1", "op2", "op3"] + SENSOR_COLS]]

    grouped = df.groupby("unit_id")[SENSOR_COLS]
    roll_mean = grouped.transform(
        lambda s: s.rolling(window=ROLL_WINDOW, min_periods=1).mean()
    )
    roll_mean.columns = [f"{c}_rmean{ROLL_WINDOW}" for c in SENSOR_COLS]

    roll_std = grouped.transform(
        lambda s: s.rolling(window=ROLL_WINDOW, min_periods=1).std()
    ).fillna(0.0)
    roll_std.columns = [f"{c}_rstd{ROLL_WINDOW}" for c in SENSOR_COLS]

    out = pd.concat([df[["unit_id", "cycle"]], df[["op1", "op2", "op3"] + SENSOR_COLS],
                      roll_mean, roll_std], axis=1)
    return out


def get_feature_columns(feat_df):
    return [c for c in feat_df.columns if c not in ("unit_id", "cycle")]


def last_cycle_per_engine(feat_df):
    """For test-time inference: take the last available cycle per engine."""
    idx = feat_df.groupby("unit_id")["cycle"].idxmax()
    return feat_df.loc[idx].reset_index(drop=True)
