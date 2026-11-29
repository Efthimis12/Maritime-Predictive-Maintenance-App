"""
app.py
------
Streamlit application: "Maritime Predictive Maintenance Assistant"

Run with:
    streamlit run src/app.py

Lets a maintenance engineer either:
  1. Pick a demo dataset and a simulated engine, or
  2. Upload a CSV of sensor cycles for one or more engines,
and get a failure-risk prediction over time, a confirmed alert (risk above
the threshold for several cycles in a row), the sensors that deviate most
from the engine's own healthy behaviour, and an overview of the whole fleet.

The "Simulate state at cycle" slider replays the history of the engine, so
you see the risk at that moment instead of always the end of its life.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from alerts import ALERT_PERSISTENCE, ALERT_THRESHOLD, sustained_alert  
from features import SENSOR_COLS, WINDOW, build_feature_matrix 

ROOT = Path(__file__).resolve().parent.parent
BASELINE_CYCLES = 30   # first cycles of an engine = its own "healthy" reference

st.set_page_config(page_title="Maritime PdM Assistant", layout="wide")


@st.cache_resource
def load_model(path):
    bundle = joblib.load(path)
    return bundle["model"], bundle["feature_cols"], bundle["name"]


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner="Scoring all engines...")
def score_dataset(df, model_path):
    """
    Risk score for EVERY row of the file. Done once (cached): the features only
    use past cycles, so the risk of cycle c is the same whether or not later
    cycles exist. This is what makes the cycle slider instant.
    """
    model, feature_cols, _ = load_model(model_path)
    X, _, _, _ = build_feature_matrix(df)
    X = X[feature_cols]
    return pd.Series(model.predict_proba(X)[:, 1], index=X.index, name="risk_score")


def add_alert_columns(data, threshold, persistence):
    """'above' = raw rule, 'alert' = confirmed after `persistence` cycles in a row."""
    data = data.sort_values(["unit_id", "cycle"]).copy()
    data["above"] = data["risk_score"] >= threshold
    data["alert"] = data.groupby("unit_id")["above"].transform(
        lambda s: pd.Series(sustained_alert(s.to_numpy(), persistence), index=s.index)
    )
    return data


def sensor_deviation(eng):
    """
    How far (in standard deviations) the last WINDOW cycles are from the
    engine's own first BASELINE_CYCLES cycles. Not the model's internal
    reasoning - a simple, readable hint of which sensors moved most.
    """
    base = eng[SENSOR_COLS].iloc[:BASELINE_CYCLES]
    recent = eng[SENSOR_COLS].iloc[-WINDOW:]
    std = base.std().replace(0, np.nan)
    z = ((recent.mean() - base.mean()) / std).dropna()
    return z.reindex(z.abs().sort_values(ascending=False).index)


def main():
    st.title("Maritime Predictive Maintenance Assistant")
    st.caption(
        "Machine-learning decision support for engine/propulsion condition "
        "monitoring. Predicts the probability that an engine will require "
        "maintenance within the next 30 operating cycles."
    )

    model_files = sorted((ROOT / "models").glob("best_model*.joblib"))
    if not model_files:
        st.error("No trained model found in the models folder. Run train.py first.")
        return

    # ---------------- sidebar: model, alert rule, data ----------------
    with st.sidebar:
        st.header("Model")
        model_path = st.selectbox("Trained model file", model_files, format_func=lambda p: p.name)
        _, _, model_name = load_model(model_path)
        st.markdown(f"**Active model:** `{model_name}`")

        st.header("Alert rule")
        threshold = st.slider("Risk threshold", 0.1, 0.9, ALERT_THRESHOLD, 0.05)
        persistence = st.slider("Consecutive cycles to confirm", 1, 10, ALERT_PERSISTENCE)

        st.header("Data source")
        source = st.radio("Choose input", ["Demo dataset", "Upload CSV"])
        data = None
        if source == "Upload CSV":
            uploaded = st.file_uploader("Sensor CSV (same schema as demo)", type="csv")
            if uploaded:
                data = pd.read_csv(uploaded)
        else:
            csv_files = sorted((ROOT / "data").glob("*.csv"))
            if csv_files:
                csv_path = st.selectbox("Demo dataset", csv_files, format_func=lambda p: p.name)
                data = load_csv(csv_path)
            else:
                st.error("No CSV found in the data folder. Run generate_data.py first.")

    if data is None:
        st.info("Upload a CSV or select a demo dataset from the sidebar to begin.")
        return

    data = data.copy()                      # never modify the cached original
    if "unit_id" not in data.columns:
        data["unit_id"] = 1                 # a file for a single engine

    try:
        data["risk_score"] = score_dataset(data, model_path)   # aligned by index label
    except (ValueError, KeyError) as exc:
        st.error(f"This file cannot be scored: {exc}")
        return
    data = add_alert_columns(data, threshold, persistence)

    # ---------------- sidebar: engine and replay slider ----------------
    units = sorted(data["unit_id"].unique())
    with st.sidebar:
        st.header("Engine")
        unit = st.selectbox("Engine unit", units)
        eng_all = data[data["unit_id"] == unit]
        first_c, last_c = int(eng_all["cycle"].min()), int(eng_all["cycle"].max())
        if last_c > first_c:
            cur = st.slider("Simulate state at cycle", first_c, last_c, last_c)
        else:
            cur = last_c

    view = data[data["cycle"] <= cur]       # what is known "at cycle cur"
    eng = view[view["unit_id"] == unit]
    has_rul = "RUL" in eng.columns

    tab_engine, tab_fleet = st.tabs(["Engine view", "Fleet overview"])

    # ---------------- engine view ----------------
    with tab_engine:
        col1, col2 = st.columns([2, 1])
        confirmed = eng[eng["alert"]]

        with col1:
            fig = px.line(
                eng, x="cycle", y="risk_score",
                title="Predicted failure risk over time",
                labels={"risk_score": "P(maintenance needed within 30 cycles)"},
            )
            fig.add_hline(y=threshold, line_dash="dash", line_color="red",
                          annotation_text="Risk threshold")
            if not confirmed.empty:
                fig.add_vline(x=int(confirmed["cycle"].iloc[0]), line_dash="dot",
                              line_color="orange", annotation_text="First confirmed alert")
            fig.update_yaxes(range=[0, 1.02])
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            latest = eng.iloc[-1]
            st.metric("Current risk score", f"{latest['risk_score']:.2%}",
                      help="Model score between 0 and 1. The model is trained with class "
                           "weights, so it is not a calibrated probability.")

            streak = 0                       # cycles in a row above the threshold, up to now
            for above in eng["above"].to_numpy()[::-1]:
                if not above:
                    break
                streak += 1

            if latest["alert"]:
                st.error("Maintenance recommended soon.")
            elif streak > 0:
                st.warning(f"Risk above threshold for {streak} of {persistence} "
                           "cycles needed to confirm an alert.")
            else:
                st.success("Engine within normal operating envelope.")

            if has_rul:
                st.metric("True RUL (known only in simulated data)", int(latest["RUL"]))
                if not confirmed.empty:
                    st.caption(f"First confirmed alert came {int(confirmed['RUL'].iloc[0])} "
                               "cycles before failure.")

            n_missing = int(eng[SENSOR_COLS].tail(20).isna().sum().sum())
            st.metric("Missing readings (last 20 cycles)", n_missing,
                      help="Gaps are filled with the last known value before scoring.")

        st.subheader("Which sensors moved most?")
        if len(eng) >= BASELINE_CYCLES + WINDOW:
            dev = sensor_deviation(eng).rename("z_score").rename_axis("sensor").reset_index()
            fig_dev = px.bar(
                dev, x="z_score", y="sensor", orientation="h",
                labels={"z_score": f"Last {WINDOW} cycles vs first {BASELINE_CYCLES} cycles "
                                   "(standard deviations)"},
            )
            fig_dev.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_dev, use_container_width=True)
        else:
            st.info(f"Needs at least {BASELINE_CYCLES + WINDOW} cycles of history.")

        st.subheader("Recent sensor readings")
        show_cols = ["cycle", "exhaust_temp_C", "coolant_temp_C", "lube_oil_pressure_bar",
                     "vibration_rms_mm_s", "oil_particle_count", "risk_score", "alert"]
        if has_rul:
            show_cols.append("RUL")
        st.dataframe(eng[show_cols].tail(20), use_container_width=True)

    # ---------------- fleet overview ----------------
    with tab_fleet:
        st.subheader(f"Fleet status at cycle {cur}")
        cols = ["unit_id", "cycle", "risk_score", "alert"] + (["RUL"] if has_rul else [])
        fleet = view.groupby("unit_id").tail(1)[cols].sort_values("risk_score", ascending=False)
        st.dataframe(
            fleet, use_container_width=True, hide_index=True,
            column_config={"risk_score": st.column_config.ProgressColumn(
                "risk_score", min_value=0.0, max_value=1.0, format="%.2f")},
        )
        st.caption("Each engine is shown at its latest cycle up to the chosen cycle. "
                   "Engines whose record ended earlier appear at their last cycle.")


if __name__ == "__main__":
    main()