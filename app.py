"""Streamlit dashboard for Smart Battery Second Life Assessment."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predict import RATED_CAPACITY_AHR, assess_battery, compute_estimated_ah

st.set_page_config(
    page_title="Smart Battery Second Life Assessment",
    page_icon="🔋",
    layout="wide",
)

PRESETS: dict[str, dict[str, float]] = {
    "Healthy Battery": {
        "discharge_duration": 3650.0,
        "voltage_mean": 3.55,
        "voltage_min": 2.65,
        "voltage_max": 4.19,
        "current_mean": -1.82,
        "temp_mean": 32.0,
        "temp_max": 39.0,
        "temp_rise": 14.7,
    },
    "Second-Life Battery": {
        "discharge_duration": 2800.0,
        "voltage_mean": 3.48,
        "voltage_min": 2.68,
        "voltage_max": 4.19,
        "current_mean": -1.82,
        "temp_mean": 32.8,
        "temp_max": 39.4,
        "temp_rise": 14.9,
    },
    "Degraded Battery": {
        "discharge_duration": 1800.0,
        "voltage_mean": 3.35,
        "voltage_min": 2.60,
        "voltage_max": 4.18,
        "current_mean": -1.82,
        "temp_mean": 33.8,
        "temp_max": 40.5,
        "temp_rise": 15.8,
    },
}

GRADE_INFO: dict[str, dict[str, str]] = {
    "First-Life": {
        "color": "#16a34a",
        "bg": "#dcfce7",
        "border": "#22c55e",
        "text": "#14532d",
        "use_case": (
            "Primary EV / Mobility & High-Power Applications — Battery retains >=80% "
            "rated capacity and is suitable for continued primary traction duty."
        ),
    },
    "Second-Life ESS": {
        "color": "#ea580c",
        "bg": "#ffedd5",
        "border": "#f97316",
        "text": "#7c2d12",
        "use_case": (
            "Stationary Energy Storage System (ESS) — Battery retains 60–80% SOH "
            "and is ideal for solar microgrids, peak shaving, and telecom backup."
        ),
    },
    "Recycle": {
        "color": "#dc2626",
        "bg": "#fee2e2",
        "border": "#ef4444",
        "text": "#7f1d1d",
        "use_case": (
            "End-of-Life Recycling & Material Recovery — Battery is below 60% SOH; "
            "route to certified recycling for lithium, cobalt, nickel, and copper recovery."
        ),
    },
}

BATCH_BASE_COLUMNS = [
    "discharge_duration",
    "voltage_mean",
    "voltage_min",
    "voltage_max",
    "current_mean",
    "temp_mean",
    "temp_max",
    "temp_rise",
]


def _init_session_state() -> None:
    defaults = PRESETS["Healthy Battery"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset_name: str) -> None:
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val


def _build_soh_gauge(soh_percent: float, bar_color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=soh_percent,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": "State of Health (SOH %)", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#374151"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#d1d5db",
                "steps": [
                    {"range": [0, 60], "color": "#fee2e2"},
                    {"range": [60, 80], "color": "#ffedd5"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": 80,
                },
            },
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=24, r=24, t=56, b=16),
    )
    return fig


def _build_sample_csv() -> bytes:
    rows = []
    for label, values in PRESETS.items():
        row = {"battery_sample": label, **values}
        row["voltage_drop"] = round(values["voltage_max"] - values["voltage_min"], 4)
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


_init_session_state()

st.title("🔋 Smart Battery Second Life Assessment")
st.caption(
    "Estimate Li-ion battery Capacity, State of Health (SOH %), and Second-Life Grade "
    "from live-measurable discharge telemetry (trained on 22 NASA PCoE batteries)."
)

with st.sidebar:
    st.header("Live Discharge Telemetry")
    st.subheader("Quick-Load Presets")
    st.button(
        "Healthy Battery",
        width="stretch",
        on_click=_apply_preset,
        args=("Healthy Battery",),
    )
    st.button(
        "Second-Life Battery",
        width="stretch",
        on_click=_apply_preset,
        args=("Second-Life Battery",),
    )
    st.button(
        "Degraded Battery",
        width="stretch",
        on_click=_apply_preset,
        args=("Degraded Battery",),
    )

    st.divider()
    st.subheader("Sensor Inputs")

    discharge_duration = st.slider(
        "Discharge Duration (s)",
        min_value=300.0,
        max_value=7000.0,
        step=10.0,
        key="discharge_duration",
    )
    current_mean = st.number_input(
        "Mean Current (A)",
        min_value=-10.0,
        max_value=10.0,
        step=0.05,
        format="%.2f",
        key="current_mean",
    )
    voltage_max = st.slider(
        "Max Voltage (V)",
        min_value=3.0,
        max_value=4.3,
        step=0.01,
        key="voltage_max",
    )
    voltage_min = st.slider(
        "Min Voltage (V)",
        min_value=1.8,
        max_value=4.0,
        step=0.01,
        key="voltage_min",
    )
    voltage_mean = st.slider(
        "Mean Voltage (V)",
        min_value=2.2,
        max_value=4.2,
        step=0.01,
        key="voltage_mean",
    )
    temp_mean = st.slider(
        "Mean Temperature (°C)",
        min_value=15.0,
        max_value=60.0,
        step=0.1,
        key="temp_mean",
    )
    temp_max = st.slider(
        "Max Temperature (°C)",
        min_value=15.0,
        max_value=70.0,
        step=0.1,
        key="temp_max",
    )
    temp_rise = st.slider(
        "Temperature Rise (°C)",
        min_value=0.0,
        max_value=35.0,
        step=0.1,
        key="temp_rise",
    )

    voltage_drop = round(voltage_max - voltage_min, 4)
    st.metric("Auto-Calculated Voltage Drop (V)", f"{voltage_drop:.2f} V")
    if voltage_min > voltage_max:
        st.warning("Min Voltage exceeds Max Voltage; adjust sliders for realistic telemetry.")


tab_single, tab_batch = st.tabs(["Single Battery Assessment", "Batch CSV Assessment"])

with tab_single:
    live_features = {
        "discharge_duration": discharge_duration,
        "voltage_mean": voltage_mean,
        "voltage_min": voltage_min,
        "voltage_max": voltage_max,
        "voltage_drop": voltage_drop,
        "current_mean": current_mean,
        "temp_mean": temp_mean,
        "temp_max": temp_max,
        "temp_rise": temp_rise,
    }

    result = assess_battery(live_features)
    predicted_cap = float(result["predicted_capacity_ahr"])
    soh_percent = float(result["soh_percent"])
    grade = str(result["second_life_grade"])
    grade_style = GRADE_INFO[grade]
    estimated_ah = compute_estimated_ah(current_mean, discharge_duration)

    st.markdown(
        f"""
        <div style="
            background-color: {grade_style['bg']};
            border-left: 6px solid {grade_style['border']};
            color: {grade_style['text']};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 18px;
        ">
            <div style="font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;">
                Second-Life Grade
            </div>
            <div style="font-size: 28px; font-weight: 700; margin-top: 2px;">
                {grade}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Capacity", f"{predicted_cap:.4f} Ahr")
        m2.metric("SOH %", f"{soh_percent:.2f}%")
        m3.metric("Rated Capacity", f"{RATED_CAPACITY_AHR:.2f} Ahr")

        st.subheader("Recommended Use Case")
        st.info(grade_style["use_case"])

        with st.expander("Live Feature Vector Passed to Pipeline"):
            display_features = {
                **live_features,
                "estimated_ah": round(estimated_ah, 4),
            }
            st.dataframe(
                pd.DataFrame([display_features]),
                width="stretch",
                hide_index=True,
            )

    with col_right:
        gauge_fig = _build_soh_gauge(soh_percent, grade_style["color"])
        st.plotly_chart(gauge_fig, width="stretch")

with tab_batch:
    st.subheader("Batch CSV Assessment")
    st.write(
        "Upload a CSV containing live discharge sensor columns "
        f"(`{', '.join(BATCH_BASE_COLUMNS)}`). `voltage_drop` and `estimated_ah` "
        "are calculated automatically if not provided."
    )

    st.download_button(
        label="Download Sample Input CSV",
        data=_build_sample_csv(),
        file_name="sample_battery_readings.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Battery Readings CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in BATCH_BASE_COLUMNS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required CSV columns: {missing_cols}")
        else:
            work_df = batch_df.copy()
            if "voltage_drop" not in work_df.columns:
                work_df["voltage_drop"] = work_df["voltage_max"] - work_df["voltage_min"]

            predictions = [
                assess_battery(row.to_dict())
                for _, row in work_df[BATCH_BASE_COLUMNS + ["voltage_drop"]].iterrows()
            ]
            pred_df = pd.DataFrame(predictions)
            pred_df["recommended_use_case"] = pred_df["second_life_grade"].map(
                lambda g: GRADE_INFO[g]["use_case"]
            )
            output_df = pd.concat([work_df, pred_df], axis=1)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Batteries", len(output_df))
            c2.metric("First-Life", int((output_df["second_life_grade"] == "First-Life").sum()))
            c3.metric(
                "Second-Life ESS",
                int((output_df["second_life_grade"] == "Second-Life ESS").sum()),
            )
            c4.metric("Recycle", int((output_df["second_life_grade"] == "Recycle").sum()))

            st.dataframe(output_df, width="stretch", hide_index=True)

            st.download_button(
                label="Download Assessment Results CSV",
                data=output_df.to_csv(index=False).encode("utf-8"),
                file_name="battery_second_life_results.csv",
                mime="text/csv",
            )
