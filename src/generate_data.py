"""
generate_data.py
-----------------
Generates a synthetic time-series dataset that simulates sensor readings
from marine diesel engines / propulsion systems, for use in a predictive
maintenance (PdM) machine learning pipeline.

Each row represents one operating "cycle" (e.g. one hour of operation) for
a given engine unit. As an engine approaches failure, several sensor
channels drift away from their healthy baseline (a common pattern in
real turbofan/engine degradation datasets such as NASA C-MAPSS, which
this generator is loosely inspired by).

Two modes:
  default : the original "easy" dataset (identical to the previous version
            when the seed is 42)
  --hard  : a more realistic dataset with per-engine differences, operating
            load effects, missing values, outliers, stuck sensors and
            engines whose record ends before they fail (censoring)

Usage:
    python src/generate_data.py
    python src/generate_data.py --hard --seed 7

Output: data/maritime_sensor_data.csv  (or ..._hard.csv with --hard)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alerts import FAILURE_WINDOW

MIN_LIFE = 120         # minimum cycles before failure
MAX_LIFE = 380         # maximum cycles before failure

# Size of the drift (at the failure point) for the sensors that degrade
DEGRADATION_AMPLITUDE = {
    "exhaust_temp_C": 90,
    "coolant_temp_C": 18,
    "lube_oil_pressure_bar": -1.6,
    "vibration_rms_mm_s": 5.5,
    "oil_particle_count": 14,
    "fuel_rate_kg_h": 25,
}

# Standard deviation of the healthy noise of each sensor
NOISE_STD = {
    "exhaust_temp_C": 5,
    "coolant_temp_C": 2,
    "lube_oil_pressure_bar": 0.15,
    "vibration_rms_mm_s": 0.2,
    "rpm": 10,
    "fuel_rate_kg_h": 6,
    "oil_particle_count": 1.5,
    "hull_speed_knots": 0.5,
}

# --- Settings used only in --hard mode ---
UNIT_OFFSET_STD = {          # every engine has its own "normal" level
    "exhaust_temp_C": 10,
    "coolant_temp_C": 2.5,
    "lube_oil_pressure_bar": 0.2,
    "vibration_rms_mm_s": 0.25,
    "rpm": 8,
    "fuel_rate_kg_h": 8,
    "oil_particle_count": 1.0,
    "hull_speed_knots": 0.4,
}
EXTRA_NOISE = 0.8            # extra noise, as a fraction of NOISE_STD
P_SPIKE = 0.005              # probability that a reading is an outlier
P_MISSING = 0.02             # probability that a reading is randomly missing
P_STUCK_SENSOR = 0.15        # probability that an engine has a "stuck" sensor
P_CENSORED = 0.25            # probability that an engine's record ends early


def simulate_unit(unit_id: int, rng, hard: bool) -> pd.DataFrame:
    life = rng.integers(MIN_LIFE, MAX_LIFE)
    cycles = np.arange(1, life + 1)
    frac = cycles / life  # 0 -> healthy, 1 -> failure point

    # Baseline healthy operating values (typical marine diesel engine ranges)
    # (dict order = draw order, so the random numbers are the same as before)
    signals = {
        "exhaust_temp_C": 380 + 5 * rng.standard_normal(life),           # deg C
        "coolant_temp_C": 75 + 2 * rng.standard_normal(life),            # deg C
        "lube_oil_pressure_bar": 4.2 + 0.15 * rng.standard_normal(life), # bar
        "vibration_rms_mm_s": 2.0 + 0.2 * rng.standard_normal(life),     # mm/s
        "rpm": 720 + 10 * rng.standard_normal(life),                     # rpm
        "fuel_rate_kg_h": 180 + 6 * rng.standard_normal(life),           # kg/h
        "oil_particle_count": 8 + 1.5 * rng.standard_normal(life),       # ISO code proxy
        "hull_speed_knots": 14 + 0.5 * rng.standard_normal(life),        # knots
    }

    exponent = 2.5                                   # shape of the degradation curve
    gain = {name: 1.0 for name in DEGRADATION_AMPLITUDE}

    if hard:
        # (1) every engine has its own healthy baseline
        for name, sd in UNIT_OFFSET_STD.items():
            signals[name] = signals[name] + rng.normal(0, sd)

        # (2) extra measurement noise
        for name, sd in NOISE_STD.items():
            signals[name] = signals[name] + EXTRA_NOISE * sd * rng.standard_normal(life)

        # (3) operating load changes slowly (waves, cargo, sea state) and
        #     moves several sensors at the same time
        period = rng.uniform(40, 90)
        phase = rng.uniform(0, 2 * np.pi)
        load = 1 + 0.10 * np.sin(2 * np.pi * cycles / period + phase) \
                 + 0.02 * rng.standard_normal(life)
        signals["rpm"] = signals["rpm"] + 720 * (load - 1)
        signals["hull_speed_knots"] = signals["hull_speed_knots"] + 14 * (load - 1)
        signals["exhaust_temp_C"] = signals["exhaust_temp_C"] + 150 * (load - 1)
        signals["fuel_rate_kg_h"] = signals["fuel_rate_kg_h"] + 150 * (load - 1)
        signals["coolant_temp_C"] = signals["coolant_temp_C"] + 20 * (load - 1)
        signals["vibration_rms_mm_s"] = signals["vibration_rms_mm_s"] + 2 * (load - 1)

        # (4) every engine degrades differently: other speed, other strength per sensor
        exponent = rng.uniform(1.8, 3.2)
        gain = {name: rng.uniform(0.4, 1.3) for name in DEGRADATION_AMPLITUDE}

    # Degradation trends: nonlinear drift that accelerates near end-of-life
    degradation = frac ** exponent
    for name, amplitude in DEGRADATION_AMPLITUDE.items():
        signals[name] = signals[name] + degradation * amplitude * gain[name]

    if hard:
        signals = inject_data_problems(signals, life, rng)

    # remaining useful life (RUL), capped is not necessary here
    rul = life - cycles

    # binary label: 1 if within FAILURE_WINDOW cycles of failure
    label = (rul <= FAILURE_WINDOW).astype(int)

    df = pd.DataFrame({
        "unit_id": unit_id,
        "cycle": cycles,
        **signals,
        "RUL": rul,
        "failure_within_30cy": label,
    })

    # (5) censoring: some engines are still running when the record ends.
    #     RUL and the label stay "true" because we are the simulator.
    if hard and rng.random() < P_CENSORED:
        keep = max(30, int(rng.uniform(0.4, 0.95) * life))
        df = df.iloc[:keep]

    return df


def inject_data_problems(signals, life, rng):
    """Outliers, a stuck sensor and missing values (hard mode only)."""
    names = list(signals)

    # outliers: rare, large one-cycle jumps
    for name in names:
        mask = rng.random(life) < P_SPIKE
        n = int(mask.sum())
        if n:
            sign = rng.choice([-1.0, 1.0], n)
            signals[name] = signals[name].copy()
            signals[name][mask] += sign * rng.uniform(5, 10, n) * NOISE_STD[name]

    # one sensor "freezes" on its last value for a while
    if rng.random() < P_STUCK_SENSOR:
        name = names[rng.integers(0, len(names))]
        start = int(rng.integers(20, max(21, life - 40)))
        length = int(rng.integers(10, 31))
        signals[name][start:start + length] = signals[name][start]

    # random single missing readings
    for name in names:
        mask = rng.random(life) < P_MISSING
        signals[name][mask] = np.nan

    # a few longer gaps (sensor offline for several cycles)
    for _ in range(int(rng.integers(1, 4))):
        name = names[rng.integers(0, len(names))]
        start = int(rng.integers(0, max(1, life - 20)))
        length = int(rng.integers(3, 16))
        signals[name][start:start + length] = np.nan

    return signals


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic maritime sensor data.")
    parser.add_argument("--hard", action="store_true",
                        help="harder, more realistic dataset (missing values, outliers, ...)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--units", type=int, default=40, help="number of engines (default 40)")
    parser.add_argument("--out", default=None, help="output file name inside the data folder")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    frames = [simulate_unit(u, rng, args.hard) for u in range(1, args.units + 1)]
    data = pd.concat(frames, ignore_index=True)

    default_name = "maritime_sensor_data_hard.csv" if args.hard else "maritime_sensor_data.csv"
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / (args.out or default_name)
    data.to_csv(out_path, index=False)

    print(f"Generated {len(data)} rows across {args.units} engine units -> {out_path}")

    print()
    print("First 5 rows:")
    print(data.head())

    print()
    print("Dataset shape:")
    print(data.shape)

    print()
    print("Columns:")
    print(data.columns)

    print()
    print("Maximum cycle for each engine:")
    print(data.groupby("unit_id")["cycle"].max())

    print()
    print("Missing values per column:")
    print(data.isna().sum())

    print()
    print("Label distribution:")
    print(data["failure_within_30cy"].value_counts(normalize=True))


if __name__ == "__main__":
    main() 