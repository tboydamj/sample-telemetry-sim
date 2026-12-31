from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st

# Ensure `src/` is importable when running `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from detect import detect_anomalies, group_events
from evaluate import evaluate_detections
from features import build_features
from simulate import simulate_hydroponics


st.set_page_config(
    page_title="Hydroponic Reservoir Telemetry & Fault Detector",
    layout="wide",
)


@st.cache_data
def load_or_run_pipeline(
    days: int,
    freq_minutes: int,
    seed: int,
    inject_faults: bool,
    score_threshold: float,
    train_on_clean_run: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fault_raw = simulate_hydroponics(
        days=days,
        freq_minutes=freq_minutes,
        seed=seed,
        inject_faults=inject_faults,
    )
    fault_feat = build_features(fault_raw, freq_minutes=freq_minutes)

    if train_on_clean_run:
        clean_raw = simulate_hydroponics(
            days=days,
            freq_minutes=freq_minutes,
            seed=seed + 59,
            inject_faults=False,
        )
        clean_feat = build_features(clean_raw, freq_minutes=freq_minutes)
        clean_feat["fault_label"] = "normal"

        combined_feat = pd.concat([clean_feat, fault_feat], ignore_index=True)
        combined_det, _ = detect_anomalies(
            combined_feat,
            score_threshold=score_threshold,
            fit_on_normal_only=True,
        )
        det_df = combined_det.iloc[len(clean_feat) :].reset_index(drop=True)
        events_df = group_events(det_df)
    else:
        det_df, events_df = detect_anomalies(
            fault_feat,
            score_threshold=score_threshold,
            fit_on_normal_only=False,
        )

    det_df["timestamp"] = pd.to_datetime(det_df["timestamp"])
    metrics = evaluate_detections(det_df, events_df, freq_minutes=freq_minutes)
    return det_df, events_df, metrics


def plot_sensor_with_faults(
    df: pd.DataFrame,
    col: str,
    title: str,
    show_fault_shading: bool = True,
    show_alerts: bool = True,
) -> None:
    """Plot a telemetry series using Matplotlib with optional ground-truth shading."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.plot(df["timestamp"], df[col], linewidth=1.3, label=col)

    if show_fault_shading and "fault_label" in df.columns:
        fault_colors = {
            "empty_acid_dosing": "#f59e0b",
            "sensor_stuck_flatline": "#8b5cf6",
            "slow_reservoir_leak": "#ef4444",
            "ec_drift_spike": "#ec4899",
        }
        is_fault = df["fault_label"].astype(str) != "normal"
        if is_fault.any():
            grp_id = (is_fault != is_fault.shift(1)).cumsum()
            seen_labels: set[str] = set()
            for _, grp in df[is_fault].groupby(grp_id[is_fault]):
                label = str(grp["fault_label"].iloc[0])
                color = fault_colors.get(label, "#f97316")
                ax.axvspan(
                    grp["timestamp"].iloc[0],
                    grp["timestamp"].iloc[-1],
                    color=color,
                    alpha=0.18,
                    label=f"GT: {label}" if label not in seen_labels else None,
                )
                seen_labels.add(label)

    if show_alerts and "alert_any" in df.columns:
        alerts = df[df["alert_any"].astype(bool)]
        if not alerts.empty:
            ax.scatter(
                alerts["timestamp"],
                alerts[col],
                color="#111827",
                s=14,
                zorder=5,
                label="Alert",
            )

    ax.set_title(title)
    ax.set_ylabel(col)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def main() -> None:
    st.title("Hydroponic Reservoir Telemetry & Fault Detector")
    st.caption(
        "Interactive inspection of simulated telemetry, rule + Isolation Forest alerts, "
        "grouped fault events, and benchmark metrics."
    )

    with st.sidebar:
        st.header("Simulation & Detector Controls")
        days = st.slider("Simulation days", min_value=7, max_value=28, value=14, step=1)
        freq_minutes = st.selectbox("Sampling interval (min)", options=[15, 30, 60], index=0)
        seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
        inject_faults = st.checkbox("Inject fault windows", value=True)
        train_on_clean_run = st.checkbox(
            "Fit Isolation Forest on separate clean run", value=True
        )
        score_threshold = st.slider(
            "ML anomaly score threshold", min_value=0.3, max_value=0.95, value=0.72, step=0.02
        )

        st.divider()
        st.subheader("Display Options")
        show_fault_shading = st.checkbox("Shade ground-truth faults", value=True)
        show_alerts = st.checkbox("Plot alert markers", value=True)

    det_df, events_df, metrics = load_or_run_pipeline(
        days=days,
        freq_minutes=freq_minutes,
        seed=int(seed),
        inject_faults=inject_faults,
        score_threshold=score_threshold,
        train_on_clean_run=train_on_clean_run,
    )

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Event F1", f"{metrics['event_f1']:.3f}")
    c2.metric("Event Precision", f"{metrics['event_precision']:.3f}")
    c3.metric("Event Recall", f"{metrics['event_recall']:.3f}")
    c4.metric("False Alerts / Wk", f"{metrics['false_alerts_per_week']:.2f}")
    ttd_val = (
        f"{metrics['mean_ttd_minutes']:.0f} min"
        if metrics["mean_ttd_minutes"] is not None
        else "N/A"
    )
    c5.metric("Mean TTD", ttd_val)

    # Optional date range filter
    min_ts = det_df["timestamp"].min().to_pydatetime()
    max_ts = det_df["timestamp"].max().to_pydatetime()
    start_ts, end_ts = st.slider(
        "Time window",
        min_value=min_ts,
        max_value=max_ts,
        value=(min_ts, max_ts),
    )
    view_df = det_df[(det_df["timestamp"] >= start_ts) & (det_df["timestamp"] <= end_ts)].copy()

    tab_charts, tab_events, tab_eval, tab_raw = st.tabs(
        ["Telemetry & Alerts", "Fault Events", "Evaluation", "Raw / Feature Log"]
    )

    with tab_charts:
        plot_sensor_with_faults(
            view_df, "ph", "pH & Acid Dosing Response", show_fault_shading, show_alerts
        )
        plot_sensor_with_faults(
            view_df, "ec_ms_cm", "EC (mS/cm)", show_fault_shading, show_alerts
        )
        plot_sensor_with_faults(
            view_df, "reservoir_pct", "Reservoir Level (%)", show_fault_shading, show_alerts
        )
        plot_sensor_with_faults(
            view_df, "anomaly_score", "Isolation Forest Anomaly Score (0–1)", False, show_alerts
        )

    with tab_events:
        if events_df.empty:
            st.info("No grouped fault events flagged under the current settings.")
        else:
            fault_filter = st.multiselect(
                "Filter by dominant true label",
                options=sorted(events_df["dominant_true_label"].unique().tolist()),
                default=sorted(events_df["dominant_true_label"].unique().tolist()),
            )
            filtered_events = events_df[events_df["dominant_true_label"].isin(fault_filter)]
            st.dataframe(filtered_events, use_container_width=True, hide_index=True)

    with tab_eval:
        st.subheader("Time-to-Detection by Fault Window")
        ttd_df = metrics["ttd_table"]
        if ttd_df.empty:
            st.info("No ground-truth fault windows present in this run.")
        else:
            st.dataframe(ttd_df, use_container_width=True, hide_index=True)

        st.subheader("Event-to-Ground-Truth Matching")
        matches_df = metrics["event_matches_table"]
        if matches_df.empty:
            st.info("No detected events to match.")
        else:
            st.dataframe(matches_df, use_container_width=True, hide_index=True)

    with tab_raw:
        only_alerts = st.checkbox("Show only alerted rows", value=False)
        table_df = view_df[view_df["alert_any"]] if only_alerts else view_df
        cols = [
            "timestamp",
            "ph",
            "ec_ms_cm",
            "water_temp_c",
            "reservoir_pct",
            "acid_dose_ml",
            "nutrient_dose_ml",
            "fault_label",
            "anomaly_score",
            "alert_any",
            "rule_reason",
        ]
        existing_cols = [c for c in cols if c in table_df.columns]
        st.dataframe(table_df[existing_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()