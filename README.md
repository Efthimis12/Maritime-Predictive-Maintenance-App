# Maritime Predictive Maintenance (PdM) - ML Application

A thesis-support project: an end-to-end machine learning pipeline that predicts
when a ship's engine/propulsion system is likely to need maintenance, based on
simulated sensor telemetry (exhaust temperature, coolant temperature, lube-oil
pressure, vibration, RPM, fuel rate, oil particle count, hull speed).

The project can generate two kinds of synthetic data: an **easy** dataset
(clean, idealised) and a **hard** dataset (per-engine differences, operating
load, missing values, outliers, stuck sensors, engines that are still running
when the record ends). Models are compared against a simple non-ML baseline and
are judged both with classic metrics and with the **warning lead time**: how
many cycles before a failure a confirmed alert is raised.

## Project structure

```
maritime_pdm/
├── data/
│   ├── maritime_sensor_data.csv         # easy synthetic dataset (generated)
│   └── maritime_sensor_data_hard.csv    # hard synthetic dataset (generated with --hard)
├── src/
│   ├── alerts.py                        # shared alert rule (threshold + consecutive cycles)
│   ├── generate_data.py                 # synthetic data generator (easy / --hard)
│   ├── features.py                      # missing-value repair + rolling-window features
│   ├── train.py                         # trains & compares models, lead-time analysis
│   ├── predict.py                       # CLI batch inference
│   └── app.py                           # Streamlit dashboard
├── models/
│   ├── best_model.joblib                # best model trained on the easy dataset
│   └── best_model_hard.joblib           # best model trained on the hard dataset
├── figures/                             # confusion matrix, ROC curve, feature importance
├── outputs/
│   ├── metrics.json / metrics_hard.json # evaluation metrics
│   └── lead_time.csv / lead_time_hard.csv  # per-engine warning lead time
├── requirements.txt
└── README.md
```

Files created with `--tag _hard` get the suffix `_hard` so that nothing is
overwritten.

## Quick start

```
pip install -r requirements.txt

# 1. Generate the datasets
python src/generate_data.py                # easy dataset, seed 42
python src/generate_data.py --hard         # hard dataset, seed 42

# 2. Train and evaluate
python src/train.py --eval-data maritime_sensor_data_hard.csv
python src/train.py --data maritime_sensor_data_hard.csv --tag _hard

# 3a. Batch predictions from the command line
python src/predict.py --input data/maritime_sensor_data.csv --output outputs/risk_scores.csv

# 3b. Or launch the interactive dashboard
streamlit run src/app.py
```

What the training commands do:

| Command | Meaning |
|---|---|
| `python src/train.py` | Train and test on the easy dataset |
| `python src/train.py --eval-data <csv>` | Same, and additionally test every trained model on a second dataset (e.g. train easy, test hard) |
| `python src/train.py --data <csv> --tag _hard` | Train on another dataset and save the results with the suffix `_hard` |

Command-line options:

- `generate_data.py`: `--hard`, `--seed`, `--units`, `--out`
- `train.py`: `--data`, `--tag`, `--eval-data`
- `predict.py`: `--input`, `--output`, `--model`, `--threshold`, `--persistence`

## How it works

**Data**: Each simulated engine "unit" runs for a random lifetime between
120-380 operating cycles. Early cycles look like healthy baseline readings; as
a unit approaches failure, sensor values drift following a nonlinear
degradation curve - mirroring how real machinery degrades (slowly at first,
then rapidly). The generator uses a seed, so the same seed always gives the same
data.

**Hard mode (`--hard`)**: makes the problem closer to reality:

- every engine has its own healthy baseline level
- extra measurement noise
- a slowly changing operating load that moves several sensors at the same time
  (RPM and hull speed are no longer pure noise)
- every engine degrades at a different speed and strength per sensor
- outliers (rare large one-cycle jumps) and a "stuck" sensor in some engines
- random missing values and longer sensor gaps
- censoring: about a quarter of the engines have a record that ends before the
  failure (the engine is "still running")

**Labeling**: A cycle is labeled 1 (at-risk) if it falls within 30 cycles of
that unit's failure point (RUL <= 30), and 0 otherwise. This turns the problem
into binary classification, which is easier to act on operationally than a raw
remaining-useful-life regression, though RUL is also included in the data for
anyone who wants to extend the project to regression. In the hard dataset the
RUL and the label are the *true* values known to the simulator, also for
engines whose record is cut early.

**Missing values**: `features.py` repairs missing sensor readings per engine
using only past data: the last known reading is carried forward, and a typical
healthy value is used only if an engine has no earlier reading at all. Outliers
are deliberately left in the data.

**Features**: In addition to raw sensor values, rolling mean, rolling standard
deviation, and rolling trend (slope) are computed over a 10-cycle window per
sensor (8 raw + 24 derived = 32 features). These trend features are what let
the model detect *drift*, not just anomalous single readings. All windows use
only the current and earlier cycles, so there is no leakage from the future and
the same code can run on live data. The columns `unit_id`, `cycle`, `RUL` and
the label are never used as features.

**Train/test split**: Split by unit_id (GroupShuffleSplit), so the model is
evaluated on engines it has never seen - this avoids the common mistake of
leaking cycles from the same unit into both train and test sets. In addition,
a 5-fold GroupKFold cross-validation over all engines is reported.

**Models**: A rule-based **baseline** (alert when the smoothed vibration is
above one fixed level chosen on the training data), **Logistic Regression**,
**Random Forest** and **Gradient Boosting** are trained and compared on
precision, recall, F1 and ROC-AUC. Class imbalance is handled with class
weights (sample weights for Gradient Boosting). The best ML model is chosen by
its **cross-validation ROC-AUC**, not by the test split, and saved. The
baseline is reported but never selected.

**Alert rule (`alerts.py`)**: a single cycle above the risk threshold is not
enough. An alert is *confirmed* when the risk stays at or above the threshold
for several cycles in a row (default: threshold 0.5, 3 cycles). This removes
the flickering that appears when the risk hovers around the threshold.

**Warning lead time**: for every engine, `train.py` finds the RUL at the first
confirmed alert, using out-of-fold predictions for all engines. Each engine is
counted as:

- *timely*: first alert at RUL <= 60 (the larger the RUL, the earlier the warning)
- *early alarm*: first alert at RUL > 60 (practically a false alarm)
- *missed*: the engine reached the 30-cycle risk window without any alert

The median and minimum lead time are reported for each model, and the per-engine
table is saved to `outputs/lead_time*.csv`.

**External evaluation**: with `--eval-data`, models trained on one dataset are
tested on another one (for example trained on the easy dataset and tested on the
hard one), showing how well they generalise to messier data.

**Deployment**:

- `predict.py` gives batch CSV-in/CSV-out inference. It writes the risk score,
  the raw `above_threshold` flag and the confirmed `alert` flag for every
  cycle. Missing sensor values are allowed.
- `app.py` is a Streamlit dashboard for engineers. You can select the trained
  model and the dataset, change the risk threshold and the number of consecutive
  cycles, and pick an engine. A **"Simulate state at cycle"** slider replays the
  history of the engine, so the risk is shown as it would have looked at that
  moment. The engine view shows the risk curve, the first confirmed alert, the
  current status, the true RUL (simulated data only), the number of missing
  readings, the sensors that moved most compared with the engine's own first 30
  cycles, and the latest readings. The **Fleet overview** tab lists all engines
  at the selected cycle, sorted by risk. CSV files uploaded to the dashboard
  are checked for the required columns.

## Outputs

| File | Content |
|---|---|
| `models/best_model{tag}.joblib` | Best model, its feature list and its name |
| `outputs/metrics{tag}.json` | Cross-validation and test metrics, lead-time summaries, external evaluation, number of engines |
| `outputs/lead_time{tag}.csv` | Per-engine first-alert RUL (out-of-fold, best model) |
| `figures/confusion_matrix{tag}.png` | Confusion matrix of the best model on the test engines |
| `figures/roc_curve{tag}.png` | ROC curve of the best model on the test engines |
| `figures/feature_importance{tag}.png` | Top 12 features (tree importance, or standardized coefficients for Logistic Regression) |

## Limitations

- All data is synthetic. Results show how the pipeline behaves, not how well it
  would work on real engines. In the easy dataset the degradation is a smooth,
  deterministic function of time, so scores are very high.
- The model output is a risk *score*. Because of the class weights it is not a
  calibrated probability.
- Cross-validation lead-time figures are based on only 40 engines, so one engine
  changes the percentages noticeably. Report the counts as well.
- Impurity-based feature importance is shared between correlated features
  (a sensor value and its rolling mean) and says nothing about a single
  prediction.
- In real data the labels of engines that have not failed yet would be unknown;
  the simulator gives true labels also for censored engines.

## Notes for extending this into a full thesis project

- Replace `generate_data.py` with a real telemetry feed (e.g. NMEA 2000 engine
  gateway data, or a public dataset such as NASA C-MAPSS turbofan degradation,
  which this generator is structurally inspired by) once real fleet data is
  available.
- Add a regression head to predict Remaining Useful Life (RUL column is already
  present) alongside the classification alert.
- Add permutation importance and SHAP values for regulator- and crew-facing
  transparency, and probability calibration for the risk score.
- Add "was missing" indicators to the features: in real data a missing reading
  can itself be a sign of a failing sensor.
- Add a precision-recall curve and a cost-based choice of the alert threshold
  (a missed failure is much more expensive than an unnecessary inspection).
- Containerize `app.py` with Docker and expose `predict.py` as a REST endpoint
  (FastAPI) for integration with a ship's onboard monitoring system.