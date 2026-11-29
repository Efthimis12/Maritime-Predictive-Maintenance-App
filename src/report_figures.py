"""
report_figures.py
----------------------
Creates the figures of chapters 4 (data) and 5 (methodology) of the thesis
report, from the datasets produced by generate_data.py. Nothing is trained here.

Usage:
    python src/report_figures.py
    python src/report_figures.py --easy-unit 40 --hard-unit 12

Output: figures/report/fig_4_1 ... fig_4_4 and fig_5_1 ... fig_5_3 (png)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from alerts import FAILURE_WINDOW
from features import WINDOW, add_features
from generate_data import DEGRADATION_AMPLITUDE, NOISE_STD

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "report"

SHOWN = [
    ("vibration_rms_mm_s", "Vibration RMS (mm/s)"),
    ("exhaust_temp_C", "Exhaust temperature (deg C)"),
    ("lube_oil_pressure_bar", "Lube oil pressure (bar)"),
    ("rpm", "Engine speed (rpm)"),
]
BLUE, RED, GREY = "#1f77b4", "#d62728", "#7f7f7f"


def fig_degradation(path):
    """(a) shape of the degradation curve, (b) size of the drift compared with the noise."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    frac = np.linspace(0, 1, 200)
    for power, style, label in [(1.8, "--", "exponent 1.8 (hard mode, slowest)"),
                                (2.5, "-", "exponent 2.5 (easy mode)"),
                                (3.2, ":", "exponent 3.2 (hard mode, fastest)")]:
        ax1.plot(frac, frac ** power, style, lw=2, label=label)
    ax1.axvline(1 - FAILURE_WINDOW / 245, color=GREY, lw=1, ls="-.")
    ax1.text(1 - FAILURE_WINDOW / 245 - 0.015, 0.06, "last 30 cycles of a\n245-cycle life start here",
             ha="right", fontsize=8, color=GREY)
    ax1.set_xlabel("fraction of life, cycle / life")
    ax1.set_ylabel("degradation, (cycle / life) ^ exponent")
    ax1.set_title("(a) Shape of the degradation curve")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.25)

    names = list(DEGRADATION_AMPLITUDE)
    ratio = [abs(DEGRADATION_AMPLITUDE[n]) / NOISE_STD[n] for n in names]
    order = np.argsort(ratio)
    ax2.barh([names[i] for i in order], [ratio[i] for i in order], color=BLUE)
    for y, i in enumerate(order):
        ax2.text(ratio[i] + 0.3, y, f"{ratio[i]:.1f}", va="center", fontsize=9)
    ax2.set_xlabel("drift at failure / noise standard deviation")
    ax2.set_title("(b) How visible is the degradation of each sensor")
    ax2.set_xlim(0, max(ratio) * 1.15)
    ax2.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_engine(df, unit, title, path):
    eng = df[df["unit_id"] == unit].sort_values("cycle")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    window_start = int(eng.loc[eng["RUL"] <= FAILURE_WINDOW, "cycle"].min()) \
        if (eng["RUL"] <= FAILURE_WINDOW).any() else None
    for ax, (col, label) in zip(axes.ravel(), SHOWN):
        ax.plot(eng["cycle"], eng[col], color=BLUE, lw=1.2)
        if window_start is not None:
            ax.axvspan(window_start, eng["cycle"].max(), color="#f4c7c3", alpha=0.5, lw=0)
        n_missing = int(eng[col].isna().sum())
        ax.set_ylabel(label, fontsize=9)
        if n_missing:
            ax.set_title(f"{n_missing} missing readings", fontsize=8, loc="right", color=GREY)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("cycle")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pick_hard_unit(df):
    """An engine that runs to failure and has many missing readings in the plotted sensors."""
    cols = [c for c, _ in SHOWN]
    best, best_n = None, -1
    for unit, g in df.groupby("unit_id"):
        if g["RUL"].min() != 0:
            continue                      # record ends before the failure
        n = int(g[cols].isna().sum().sum())
        if n > best_n:
            best, best_n = unit, n
    return best


def fig_record_lengths(df, path):
    last = df.groupby("unit_id").agg(observed=("cycle", "max"), rul_end=("RUL", "last"))
    last["true_life"] = last["observed"] + last["rul_end"]
    censored = last["rul_end"] > 0
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(last.index[~censored], last["observed"][~censored], color=BLUE, label="record ends at failure")
    ax.bar(last.index[censored], last["observed"][censored], color="#ff7f0e", label="record ends before failure (censored)")
    ax.scatter(last.index[censored], last["true_life"][censored], marker="_", s=180,
               color="black", label="true time of failure", zorder=3)
    ax.set_xlabel("engine")
    ax.set_ylabel("cycles in the record")
    ax.set_title(f"Hard dataset: {int(censored.sum())} of {len(last)} engines are still running when the record ends")
    ax.set_ylim(0, last["true_life"].max() * 1.22)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_pipeline(path):
    """Figure 5.1: overview of the methodology as two rows of boxes."""
    boxes = [
        ("Sensor data (CSV)", "40 engines, 8 sensors"),
        ("Preprocessing", "fill missing values\n(past values only)"),
        ("Features", "10-cycle window: mean, std, slope\n8 + 24 = 32 features"),
        ("Split by engine", "hold-out 75 / 25\n5-fold GroupKFold"),
        ("Models", "vibration baseline,\nlogistic regression,\nrandom forest, gradient boosting"),
        ("Evaluation", "precision, recall, F1, ROC-AUC\nmodel chosen by CV ROC-AUC"),
        ("Alert rule", "risk >= threshold\nfor k consecutive cycles"),
        ("Warning lead time", "timely / early alarm / missed"),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, h = 0.84, 0.74
    centres = [(0.5 + i, 1.5) for i in range(4)] + [(0.5 + i, 0.5) for i in range(4)]
    for n, ((cx, cy), (title, text)) in enumerate(zip(centres, boxes), start=1):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#e8f1fa", ec="#1f77b4", lw=1.6))
        ax.text(cx, cy + 0.20, f"{n}. {title}", ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(cx, cy - 0.10, text, ha="center", va="center", fontsize=8.6)
    arrow = dict(arrowstyle="-|>", color="#333", lw=1.6)
    for i in range(3):                                   # row 1 and row 2, left to right
        ax.annotate("", xy=(centres[i + 1][0] - w / 2 - 0.02, 1.5), xytext=(centres[i][0] + w / 2 + 0.02, 1.5), arrowprops=arrow)
        ax.annotate("", xy=(centres[5 + i][0] - w / 2 - 0.02, 0.5), xytext=(centres[4 + i][0] + w / 2 + 0.02, 0.5), arrowprops=arrow)
    mid = 1.0                                                                            # from box 4 down, left, and down to box 5
    ax.plot([3.5, 3.5, 0.5], [1.5 - h / 2 - 0.02, mid, mid], color="#333", lw=1.6, solid_capstyle="butt")
    ax.annotate("", xy=(0.5, 0.5 + h / 2 + 0.02), xytext=(0.5, mid), arrowprops=arrow)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_features(df, unit, path):
    """Figure 5.2: raw vibration, rolling mean, rolling std and slope of one engine (values from features.py)."""
    feat = add_features(df[df["unit_id"] == unit].copy())
    col = "vibration_rms_mm_s"
    cyc = feat["cycle"]
    w_end = int(cyc.max() * 0.62)
    w_start = w_end - WINDOW + 1
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)

    ax = axes[0]
    ax.plot(cyc, feat[col], color="#9ecae1", lw=1.1, label="raw reading")
    ax.plot(cyc, feat[col + "_roll_mean"], color=BLUE, lw=2, label="rolling mean (10 cycles)")
    ax.set_ylabel("vibration RMS (mm/s)")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    ax.plot(cyc, feat[col + "_roll_std"], color="#2ca02c", lw=1.5)
    ax.set_ylabel("rolling std (mm/s)")
    ax = axes[2]
    ax.plot(cyc, feat[col + "_slope"], color=RED, lw=1.3)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("slope (mm/s per cycle)")
    ax.set_xlabel("cycle")
    for ax in axes:
        ax.axvspan(w_start, w_end, color="#fff2b3", alpha=0.8, lw=0)
        ax.axvspan(cyc.max() - FAILURE_WINDOW, cyc.max(), color="#f4c7c3", alpha=0.45, lw=0)
        ax.grid(alpha=0.25)
    axes[0].text((w_start + w_end) / 2, axes[0].get_ylim()[1] * 0.93, "one 10-cycle window", ha="center", va="top", fontsize=8)
    fig.suptitle(f"Features of the vibration sensor, easy dataset, engine {unit}  (red band: last 30 cycles)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cv_split(df, path):
    """Figure 5.3: which engines are used for testing in the hold-out split and in each fold."""
    units = np.sort(df["unit_id"].unique())
    rows_idx = df["unit_id"].to_numpy()
    dummy = np.zeros(len(df))
    grid = np.zeros((6, len(units)))                       # 0 = training, 1 = testing
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, test_idx = next(split.split(dummy, groups=rows_idx))
    grid[0, np.isin(units, np.unique(rows_idx[test_idx]))] = 1
    for k, (_, test_idx) in enumerate(GroupKFold(n_splits=5).split(dummy, groups=rows_idx), start=1):
        grid[k, np.isin(units, np.unique(rows_idx[test_idx]))] = 1

    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.imshow(grid, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#c6dbef", "#ff7f0e"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(units)))
    ax.set_xticklabels(units, fontsize=7)
    ax.set_yticks(range(6))
    ax.set_yticklabels(["hold-out (75 / 25)"] + [f"fold {k}" for k in range(1, 6)])
    ax.set_xticks(np.arange(-0.5, len(units), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    ax.axhline(0.5, color="black", lw=1.5)
    ax.set_xlabel("engine (unit_id)")
    ax.set_title("Engines used for training (blue) and for testing (orange): every engine is tested exactly once in the 5 folds")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Figures for chapter 4 of the report.")
    parser.add_argument("--easy", default="maritime_sensor_data.csv")
    parser.add_argument("--hard", default="maritime_sensor_data_hard.csv")
    parser.add_argument("--easy-unit", type=int, default=40)
    parser.add_argument("--hard-unit", type=int, default=None, help="default: chosen automatically")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    easy = pd.read_csv(ROOT / "data" / args.easy)
    hard = pd.read_csv(ROOT / "data" / args.hard)
    hard_unit = args.hard_unit or pick_hard_unit(hard)

    fig_degradation(OUT / "fig_4_1_degradation.png")
    fig_engine(easy, args.easy_unit, f"Easy dataset, engine {args.easy_unit}", OUT / "fig_4_2_easy_engine.png")
    fig_engine(hard, hard_unit, f"Hard dataset, engine {hard_unit}", OUT / "fig_4_3_hard_engine.png")
    fig_record_lengths(hard, OUT / "fig_4_4_record_lengths.png")
    fig_pipeline(OUT / "fig_5_1_pipeline.png")
    fig_features(easy, args.easy_unit, OUT / "fig_5_2_features.png")
    fig_cv_split(easy, OUT / "fig_5_3_cv_split.png")
    print(f"Saved 7 figures in {OUT} (hard-mode engine shown: {hard_unit})")


if __name__ == "__main__":
    main()