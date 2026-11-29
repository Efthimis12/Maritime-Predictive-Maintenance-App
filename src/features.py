"""
features.py
------------
Feature engineering for the maritime predictive-maintenance pipeline.
Adds rolling-window statistics (mean, std, slope) per engine unit, which
are commonly the most predictive features in condition-based maintenance
because they capture *trends* rather than single noisy readings.

New in this version: missing sensor readings are repaired first
(clean_sensors), so real-world gaps do not turn into fake values or errors.
"""

import numpy as np
import pandas as pd

SENSOR_COLS = [
    "exhaust_temp_C",
    "coolant_temp_C",
    "lube_oil_pressure_bar",
    "vibration_rms_mm_s",
    "rpm",
    "fuel_rate_kg_h",
    "oil_particle_count",
    "hull_speed_knots",
]

# Typical healthy values (like a manufacturer's spec sheet). Used only when an
# engine has no earlier reading at all to carry forward (very first cycles).
HEALTHY_DEFAULTS = {
    "exhaust_temp_C": 380.0,
    "coolant_temp_C": 75.0,
    "lube_oil_pressure_bar": 4.2,
    "vibration_rms_mm_s": 2.0,
    "rpm": 720.0,
    "fuel_rate_kg_h": 180.0,
    "oil_particle_count": 8.0,
    "hull_speed_knots": 14.0,
}

WINDOW = 10

NON_FEATURE_COLS = ("unit_id", "cycle", "RUL", "failure_within_30cy")


def validate_columns(df: pd.DataFrame) -> None:
    """Raise a clear error if the file does not have the expected columns."""
    missing = [c for c in ["unit_id", "cycle"] + SENSOR_COLS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))


def clean_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing sensor readings, per engine, using only PAST values:
      1. forward fill  -> repeat the last known reading of that engine
      2. healthy default -> only for readings missing at the very start
    Expects df already sorted by unit_id and cycle.
    """
    df = df.copy()
    df[SENSOR_COLS] = df.groupby("unit_id")[SENSOR_COLS].ffill()
    df[SENSOR_COLS] = df[SENSOR_COLS].fillna(pd.Series(HEALTHY_DEFAULTS))
    return df


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Simple linear-trend slope over a rolling window."""
    x = np.arange(window)

    def slope(y):
        if len(y) < window:
            return np.nan
        return np.polyfit(x, y, 1)[0]

    return series.rolling(window).apply(slope, raw=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)
    df = df.sort_values(["unit_id", "cycle"]).copy()
    df = clean_sensors(df)
    grouped = df.groupby("unit_id")

    for col in SENSOR_COLS:
        df[f"{col}_roll_mean"] = grouped[col].transform(
            lambda s: s.rolling(WINDOW, min_periods=1).mean()
        )
        df[f"{col}_roll_std"] = grouped[col].transform(
            lambda s: s.rolling(WINDOW, min_periods=1).std()
        )
        df[f"{col}_slope"] = grouped[col].transform(
            lambda s: _rolling_slope(s, WINDOW)
        )

    # Remaining NaN are only the first cycles of each engine (not enough
    # history for std / slope yet) - there "no trend" (0) is a fair value.
    df = df.fillna(0)
    return df


def build_feature_matrix(df):
    df_feat = add_features(df)
    feature_cols = [c for c in df_feat.columns if c not in NON_FEATURE_COLS]
    X = df_feat[feature_cols]
    y = df_feat["failure_within_30cy"] if "failure_within_30cy" in df_feat.columns else None
    groups = df_feat["unit_id"]
    return X, y, groups, feature_cols