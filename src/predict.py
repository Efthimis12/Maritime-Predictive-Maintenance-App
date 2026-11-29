"""
predict.py
----------
Command-line inference tool.

Usage:
    python src/predict.py --input path/to/sensor_readings.csv --output risk_scores.csv

Expects a CSV with the same columns produced by generate_data.py
(minus RUL / failure_within_30cy, which are not required for inference).
Missing sensor values are allowed (they are repaired in features.py).
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from alerts import ALERT_PERSISTENCE, ALERT_THRESHOLD, sustained_alert
from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Predict maintenance risk from sensor data.")
    parser.add_argument("--input", required=True, help="CSV file with sensor readings")
    parser.add_argument("--output", default="risk_scores.csv", help="Where to write predictions")
    parser.add_argument("--model", default="best_model.joblib",
                        help="model file inside the models folder")
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD, help="Risk threshold")
    parser.add_argument("--persistence", type=int, default=ALERT_PERSISTENCE,
                        help="Consecutive cycles above the threshold needed to confirm an alert")
    args = parser.parse_args()

    bundle = joblib.load(ROOT / "models" / args.model)
    model, feature_cols = bundle["model"], bundle["feature_cols"]

    df = pd.read_csv(args.input)
    X, _, _, _ = build_feature_matrix(df)
    X = X[feature_cols]

    # X is sorted by engine and cycle, so we assign by index label (not by position)
    risk = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
    df["risk_score"] = risk
    df = df.sort_values(["unit_id", "cycle"])
    df["above_threshold"] = df["risk_score"] >= args.threshold
    df["alert"] = df.groupby("unit_id")["above_threshold"].transform(
        lambda s: pd.Series(sustained_alert(s.to_numpy(), args.persistence), index=s.index)
    )

    df.to_csv(args.output, index=False)
    n_raw = int(df["above_threshold"].sum())
    n_alerts = int(df["alert"].sum())
    print(f"Wrote {len(df)} predictions to {args.output}: {n_raw} rows above threshold "
          f"{args.threshold}, {n_alerts} confirmed alerts ({args.persistence} cycles in a row).")


if __name__ == "__main__":
    main()