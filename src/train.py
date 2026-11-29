"""
train.py
--------
Trains and evaluates predictive-maintenance classifiers on the synthetic
maritime engine dataset. Splits by engine unit (GroupShuffleSplit) so
that no cycles from the same physical engine leak between train and
test sets -- this mirrors how a model would really be deployed (trained
on a fleet, tested on unseen vessels).

Models compared:
  - Baseline: a simple vibration threshold (no machine learning)
  - Logistic Regression (baseline ML, interpretable)
  - Random Forest
  - Gradient Boosting

The best ML model is chosen with the cross-validation ROC-AUC (not with the
test split), and every model is also judged by how many cycles BEFORE the
failure it raises a confirmed alert (warning lead time).

Usage:
    python src/train.py
    python src/train.py --data maritime_sensor_data_hard.csv --tag _hard
    python src/train.py --eval-data maritime_sensor_data_hard.csv

Outputs (tag is empty by default):
  - models/best_model{tag}.joblib
  - figures/confusion_matrix{tag}.png, roc_curve{tag}.png, feature_importance{tag}.png
  - outputs/metrics{tag}.json
  - outputs/lead_time{tag}.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from alerts import ALERT_PERSISTENCE, ALERT_THRESHOLD, FAILURE_WINDOW, sustained_alert
from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent

BASELINE_NAME = "baseline_vibration"
BASELINE_FEATURE = "vibration_rms_mm_s_roll_mean"
EARLY_ALARM_RUL = 2 * FAILURE_WINDOW   # an alert earlier than this is counted as an early alarm


# ---------------------------------------------------------------------------
# Baseline without machine learning
# ---------------------------------------------------------------------------
class VibrationBaseline(BaseEstimator, ClassifierMixin):
    """
    Rule-based baseline: alert when the smoothed vibration is above one fixed
    level. The level is chosen on the training data (best F1). It behaves like
    a scikit-learn model, so it can go through exactly the same code.
    """

    def __init__(self, feature=BASELINE_FEATURE):
        self.feature = feature

    def fit(self, X, y):
        score = X[self.feature].to_numpy()
        prec, rec, thr = precision_recall_curve(y, score)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        self.threshold_ = float(thr[np.argmax(f1)])
        self.scale_ = float(np.std(score)) or 1.0
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        score = X[self.feature].to_numpy()
        # squash into (0, 1) so that "score >= threshold" <=> "probability >= 0.5"
        p = expit((score - self.threshold_) / self.scale_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_data(filename):
    return pd.read_csv(ROOT / "data" / filename)


def prepare(df):
    """Feature matrix plus a small table (unit, cycle, RUL) in the SAME row order."""
    X, y, groups, feature_cols = build_feature_matrix(df)
    meta = df.loc[X.index, ["unit_id", "cycle", "RUL"]].reset_index(drop=True)
    return X, y, groups, feature_cols, meta


def fit_model(name, model, X, y):
    """Gradient boosting has no class_weight option, so it gets sample weights."""
    if name == "gradient_boosting":
        sw = compute_sample_weight(class_weight="balanced", y=y)
        model.fit(X, y, sample_weight=sw)
    else:
        model.fit(X, y)
    return model


def score_model(y_true, proba, threshold=ALERT_THRESHOLD):
    preds = (proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def cross_validate_model(model_name, model_template, X, y, groups, n_splits=5):
    """Returns (mean/std of the metrics, out-of-fold probabilities for every row)."""
    gkf = GroupKFold(n_splits=n_splits)
    fold_metrics = {"precision": [], "recall": [], "f1": [], "roc_auc": []}
    oof = np.zeros(len(X))          # each row is predicted by a model that never saw its engine
    for train_idx, test_idx in gkf.split(X, y, groups):
        model = fit_model(model_name, clone(model_template), X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        oof[test_idx] = proba
        for k, v in score_model(y.iloc[test_idx], proba).items():
            fold_metrics[k].append(v)
    summary = {k: (float(np.mean(v)), float(np.std(v))) for k, v in fold_metrics.items()}
    return summary, oof


# ---------------------------------------------------------------------------
# Warning lead time
# ---------------------------------------------------------------------------
def lead_time_table(meta, proba, threshold=ALERT_THRESHOLD, k=ALERT_PERSISTENCE):
    """
    One row per engine: at which RUL did the first CONFIRMED alert appear
    (risk >= threshold for k consecutive cycles)? RUL = cycles left until failure.
    """
    df = meta.copy()
    df["above"] = proba >= threshold
    rows = []
    for unit, g in df.groupby("unit_id"):
        g = g.sort_values("cycle")
        alert = sustained_alert(g["above"].to_numpy(), k)
        hits = np.flatnonzero(alert)
        rows.append({
            "unit_id": int(unit),
            "cycles_observed": int(len(g)),
            "reached_window": bool((g["RUL"] <= FAILURE_WINDOW).any()),
            "first_alert_rul": float(g["RUL"].iloc[hits[0]]) if len(hits) else np.nan,
        })
    return pd.DataFrame(rows)


def summarise_lead_time(table):
    alerted = table["first_alert_rul"].notna()
    early = alerted & (table["first_alert_rul"] > EARLY_ALARM_RUL)
    timely = alerted & ~early
    missed = table["reached_window"] & ~alerted
    leads = table.loc[timely, "first_alert_rul"]
    return {
        "n_units": int(len(table)),
        "timely_warnings": int(timely.sum()),
        "missed": int(missed.sum()),
        "early_alarms": int(early.sum()),
        "median_lead_cycles": float(leads.median()) if len(leads) else None,
        "min_lead_cycles": float(leads.min()) if len(leads) else None,
    }


def format_lead_time(name, s):
    med = "-" if s["median_lead_cycles"] is None else f"{s['median_lead_cycles']:.0f}"
    low = "-" if s["min_lead_cycles"] is None else f"{s['min_lead_cycles']:.0f}"
    return (f"{name:20s} timely={s['timely_warnings']:3d} missed={s['missed']:3d} "
            f"early_alarms={s['early_alarms']:3d} median_lead={med:>4s} min_lead={low:>4s}")


def get_importances(model, feature_cols):
    """Tree models: impurity importance. Logistic regression: |standardized coefficient|."""
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_cols), "Importance"
    clf = getattr(model, "named_steps", {}).get("clf")
    if clf is not None and hasattr(clf, "coef_"):
        return pd.Series(np.abs(clf.coef_[0]), index=feature_cols), "|Standardized coefficient|"
    return None, None


def parse_args():
    parser = argparse.ArgumentParser(description="Train the maintenance models.")
    parser.add_argument("--data", default="maritime_sensor_data.csv",
                        help="CSV file inside the data folder used for training")
    parser.add_argument("--tag", default="",
                        help="suffix for the output files, e.g. _hard")
    parser.add_argument("--eval-data", default=None,
                        help="optional second CSV: the trained models are tested on it")
    return parser.parse_args()


def main():
    args = parse_args()
    tag = args.tag

    df = load_data(args.data)
    X, y, groups, feature_cols, meta = prepare(df)
    print(f"Training data: {args.data} ({len(df)} rows, {groups.nunique()} engines)\n")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    candidates = {
        BASELINE_NAME: VibrationBaseline(),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.08, random_state=42,
        ),
    }

    # --- 5-fold cross-validation over ALL engines ---
    print("=== 5-fold GroupKFold cross-validation (robustness check) ===")
    cv_results, lead_cv, oof_store = {}, {}, {}
    for name, template in candidates.items():
        cv_results[name], oof_store[name] = cross_validate_model(name, template, X, y, groups, n_splits=5)
        lead_cv[name] = summarise_lead_time(lead_time_table(meta, oof_store[name]))
        p, r, f, a = (cv_results[name][k] for k in ("precision", "recall", "f1", "roc_auc"))
        print(f"{name:20s} precision={p[0]:.3f}+/-{p[1]:.3f}  recall={r[0]:.3f}+/-{r[1]:.3f} "
              f"f1={f[0]:.3f}+/-{f[1]:.3f}  roc_auc={a[0]:.3f}+/-{a[1]:.3f}")
    print()

    # The best ML model is picked with the cross-validation, not with the test split
    ml_names = [n for n in candidates if n != BASELINE_NAME]
    best_name = max(ml_names, key=lambda n: cv_results[n]["roc_auc"][0])

    print(f"=== Warning lead time, out-of-fold, alert = risk >= {ALERT_THRESHOLD} "
          f"for {ALERT_PERSISTENCE} cycles in a row ===")
    print(f"(timely = first alert at RUL <= {EARLY_ALARM_RUL}; missed = reached the "
          f"{FAILURE_WINDOW}-cycle window without any alert; early_alarms = first alert at RUL > {EARLY_ALARM_RUL})")
    for name in candidates:
        print(format_lead_time(name, lead_cv[name]))
    print()

    # --- Final fit on the train split, evaluation on the unseen test engines ---
    results, fitted = {}, {}
    for name, model in candidates.items():
        fitted[name] = fit_model(name, model, X_train, y_train)
        proba = fitted[name].predict_proba(X_test)[:, 1]
        results[name] = score_model(y_test, proba)

    best_model = fitted[best_name]
    best_proba = best_model.predict_proba(X_test)[:, 1]
    best_preds = (best_proba >= ALERT_THRESHOLD).astype(int)

    print("=== Model comparison on the held-out test engines ===")
    for name, r in results.items():
        print(f"{name:20s} precision={r['precision']:.3f}  recall={r['recall']:.3f} "
              f"f1={r['f1']:.3f}  roc_auc={r['roc_auc']:.3f}")
    print(f"\nBest model (by cross-validation ROC-AUC): {best_name}")
    print(classification_report(y_test, best_preds, target_names=["Healthy", "At-risk"]))

    # --- Optional: test on a different dataset (e.g. train easy, test hard) ---
    external = None
    if args.eval_data:
        X_ext, y_ext, _, _, meta_ext = prepare(load_data(args.eval_data))
        X_ext = X_ext[feature_cols]
        external = {}
        print(f"=== External evaluation on {args.eval_data} (models trained on {args.data}) ===")
        for name, model in fitted.items():
            proba = model.predict_proba(X_ext)[:, 1]
            lead = summarise_lead_time(lead_time_table(meta_ext, proba))
            external[name] = {**score_model(y_ext, proba), "lead_time": lead}
            m = external[name]
            print(f"{name:20s} precision={m['precision']:.3f}  recall={m['recall']:.3f} "
                  f"f1={m['f1']:.3f}  roc_auc={m['roc_auc']:.3f}")
            print("   " + format_lead_time("lead time", lead))
        print()

    # --- Save model ---
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "feature_cols": feature_cols, "name": best_name},
                ROOT / "models" / f"best_model{tag}.joblib")

    # --- Save metrics and the per-engine lead-time table ---
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / f"metrics{tag}.json", "w") as f:
        json.dump({
            "data_file": args.data,
            "selection_rule": "highest mean cross-validation ROC-AUC among the ML models",
            "results": results,
            "cv_results": cv_results,
            "lead_time_cv": lead_cv,
            "external_eval": external,
            "best_model": best_name,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_units": int(groups.nunique()),
        }, f, indent=2)
    lead_time_table(meta, oof_store[best_name]).to_csv(
        ROOT / "outputs" / f"lead_time{tag}.csv", index=False)

    # --- Figures ---
    figs_dir = ROOT / "figures"
    figs_dir.mkdir(exist_ok=True)

    cm = confusion_matrix(y_test, best_preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Healthy", "At-risk"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({best_name})")
    fig.tight_layout()
    fig.savefig(figs_dir / f"confusion_matrix{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_test, best_proba, ax=ax)
    ax.set_title(f"ROC Curve ({best_name})")
    fig.tight_layout()
    fig.savefig(figs_dir / f"roc_curve{tag}.png", dpi=150)
    plt.close(fig)

    importances, xlabel = get_importances(best_model, feature_cols)
    if importances is not None:
        top = importances.sort_values(ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(6, 5))
        top.iloc[::-1].plot.barh(ax=ax, color="#1f6f8b")
        ax.set_title(f"Top 12 Feature Importances ({best_name})")
        ax.set_xlabel(xlabel)
        fig.tight_layout()
        fig.savefig(figs_dir / f"feature_importance{tag}.png", dpi=150)
        plt.close(fig)

    print("\nSaved model, metrics, lead-time table and figures.")


if __name__ == "__main__":
    main()