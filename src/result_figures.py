"""
result_figures.py
-----------------------
Figures of chapter 6 (results) of the thesis report. They are built from the
files written by train.py, so the numbers are exactly those of your own runs:

    python src/train.py --eval-data maritime_sensor_data_hard.csv        -> outputs/metrics.json
    python src/train.py --data maritime_sensor_data_hard.csv --tag _hard -> outputs/metrics_hard.json

Usage:
    python src/result_figures.py

Output: figures/report/fig_6_3_scenarios.png and fig_6_5_lead_time.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

MODELS = ["baseline_vibration", "logistic_regression", "random_forest", "gradient_boosting"]
LABELS = ["baseline\nvibration", "logistic\nregression", "random\nforest", "gradient\nboosting"]
METRICS = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
COLOURS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
SCENARIO_NAMES = {
    "A": "A: train easy, test easy (5-fold CV)",
    "B": "B: train hard, test hard (5-fold CV)",
    "C": "C: train easy, test hard (all 40 engines)",
}


def load(directory, easy_file, hard_file):
    with open(directory / easy_file) as f:
        easy = json.load(f)
    with open(directory / hard_file) as f:
        hard = json.load(f)
    if not easy.get("external_eval"):
        raise SystemExit(f"{easy_file} has no external evaluation. Run: "
                         "python src/train.py --eval-data maritime_sensor_data_hard.csv")
    return easy, hard


def fig_scenarios(easy, hard, path):
    """Precision, recall, F1 and ROC-AUC of the four models in the three scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    x = np.arange(len(MODELS))
    w = 0.26
    for ax, (key, title) in zip(axes.ravel(), METRICS):
        a = [easy["cv_results"][m][key] for m in MODELS]
        b = [hard["cv_results"][m][key] for m in MODELS]
        c = [easy["external_eval"][m][key] for m in MODELS]
        ax.bar(x - w, [v[0] for v in a], w, yerr=[v[1] for v in a], capsize=2, color=COLOURS["A"], label=SCENARIO_NAMES["A"])
        ax.bar(x, [v[0] for v in b], w, yerr=[v[1] for v in b], capsize=2, color=COLOURS["B"], label=SCENARIO_NAMES["B"])
        ax.bar(x + w, c, w, color=COLOURS["C"], label=SCENARIO_NAMES["C"])
        fmt = "{:.3f}" if key == "roc_auc" else "{:.2f}"
        for offset, vals, errs in ((-w, [v[0] for v in a], [v[1] for v in a]),
                                   (0, [v[0] for v in b], [v[1] for v in b]),
                                   (w, c, [0] * len(c))):
            for xi, v, e in zip(x, vals, errs):
                ax.text(xi + offset, v + e + (0.003 if key == "roc_auc" else 0.015), fmt.format(v),
                        ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=8)
        ax.set_title(title + (" (axis starts at 0.80)" if key == "roc_auc" else ""))
        ax.set_ylim((0.80, 1.045) if key == "roc_auc" else (0, 1.25))
        ax.grid(alpha=0.25, axis="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Results of the three scenarios (bars A and B: mean and standard deviation of the 5 folds)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_lead_time(easy, hard, path):
    """For every scenario: how many engines were warned in time, too early, or not at all."""
    panels = [
        ("A", {m: easy["lead_time_cv"][m] for m in MODELS}),
        ("B", {m: hard["lead_time_cv"][m] for m in MODELS}),
        ("C", {m: easy["external_eval"][m]["lead_time"] for m in MODELS}),
    ]
    parts = [("timely_warnings", "timely warning", "#2ca02c"),
             ("early_alarms", "early alarm (false)", "#ff7f0e"),
             ("missed", "missed failure", "#d62728")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    x = np.arange(len(MODELS))
    for ax, (name, data) in zip(axes, panels):
        bottom = np.zeros(len(MODELS))
        for key, label, colour in parts:
            vals = np.array([data[m][key] for m in MODELS], dtype=float)
            ax.bar(x, vals, 0.62, bottom=bottom, color=colour, label=label)
            for xi, v, b in zip(x, vals, bottom):
                if v >= 2:
                    ax.text(xi, b + v / 2, f"{int(v)}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            bottom += vals
        n_units = data[MODELS[0]]["n_units"]
        ax.bar(x, n_units - bottom, 0.62, bottom=bottom, color="#d9d9d9", label="other (no alert, never reached the window)")
        for xi, m in zip(x, MODELS):
            med = data[m]["median_lead_cycles"]
            ax.text(xi, n_units + 0.8, "median lead\n" + ("-" if med is None else f"{med:.0f}"),
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=8)
        ax.set_title(SCENARIO_NAMES[name], fontsize=9)
        ax.set_ylim(0, n_units + 7)
    axes[0].set_ylabel("engines")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Outcome per engine (first confirmed alert: risk >= 0.5 for 3 cycles); median lead in cycles before failure")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Figures of chapter 6 from the metrics files of train.py.")
    parser.add_argument("--dir", default=str(ROOT / "outputs"), help="folder with the metrics files")
    parser.add_argument("--easy", default="metrics.json")
    parser.add_argument("--hard", default="metrics_hard.json")
    args = parser.parse_args()

    easy, hard = load(Path(args.dir), args.easy, args.hard)
    out = ROOT / "figures" / "report"
    out.mkdir(parents=True, exist_ok=True)
    fig_scenarios(easy, hard, out / "fig_6_3_scenarios.png")
    fig_lead_time(easy, hard, out / "fig_6_5_lead_time.png")
    print(f"Saved 2 figures in {out}")


if __name__ == "__main__":
    main()