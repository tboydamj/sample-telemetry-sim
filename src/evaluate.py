from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from detect import detect_anomalies, group_events
from features import build_features
from simulate import simulate_hydroponics


@dataclass
class FaultWindow:
    fault_id: int
    fault_type: str
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    start_idx: int
    end_idx: int


def extract_ground_truth_windows(df: pd.DataFrame) -> list[FaultWindow]:
    """Extract contiguous non-normal fault intervals from fault_label."""
    ts = pd.to_datetime(df["timestamp"])
    labels = df["fault_label"].astype(str)
    is_fault = labels != "normal"

    windows: list[FaultWindow] = []
    if not is_fault.any():
        return windows

    group_id = (is_fault != is_fault.shift(1)).cumsum()
    fault_id = 0
    for _, grp in df[is_fault].groupby(group_id[is_fault]):
        fault_id += 1
        start_idx = int(grp.index[0])
        end_idx = int(grp.index[-1])
        windows.append(
            FaultWindow(
                fault_id=fault_id,
                fault_type=str(grp["fault_label"].iloc[0]),
                start_time=ts.loc[start_idx],
                end_time=ts.loc[end_idx],
                start_idx=start_idx,
                end_idx=end_idx,
            )
        )
    return windows


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def evaluate_detections(
    det_df: pd.DataFrame,
    events_df: pd.DataFrame,
    freq_minutes: int = 15,
) -> dict:
    """Compute row-level, event-level, false-alarm-rate, and TTD metrics."""
    ts = pd.to_datetime(det_df["timestamp"])
    y_true = (det_df["fault_label"].astype(str) != "normal").to_numpy()
    y_pred = det_df["alert_any"].astype(bool).to_numpy()

    tp_rows = int((y_true & y_pred).sum())
    fp_rows = int((~y_true & y_pred).sum())
    fn_rows = int((y_true & ~y_pred).sum())

    row_precision = _safe_div(tp_rows, tp_rows + fp_rows)
    row_recall = _safe_div(tp_rows, tp_rows + fn_rows)
    row_f1 = _safe_div(2 * row_precision * row_recall, row_precision + row_recall)

    gt_windows = extract_ground_truth_windows(det_df)

    # Map each detected event to overlapping ground-truth windows
    matched_gt_ids: set[int] = set()
    event_records: list[dict] = []

    for _, ev in events_df.iterrows():
        ev_start = pd.to_datetime(ev["start_time"])
        ev_end = pd.to_datetime(ev["end_time"])

        overlapping = [
            w for w in gt_windows if (ev_start <= w.end_time) and (ev_end >= w.start_time)
        ]
        is_tp = len(overlapping) > 0
        for w in overlapping:
            matched_gt_ids.add(w.fault_id)

        event_records.append(
            {
                "event_id": int(ev["event_id"]),
                "start_time": ev_start,
                "end_time": ev_end,
                "matched_gt": is_tp,
                "matched_fault_types": ", ".join(sorted({w.fault_type for w in overlapping})),
                "max_anomaly_score": float(ev["max_anomaly_score"]),
            }
        )

    tp_events = sum(1 for r in event_records if r["matched_gt"])
    fp_events = len(event_records) - tp_events
    fn_events = len(gt_windows) - len(matched_gt_ids)

    event_precision = _safe_div(tp_events, tp_events + fp_events)
    event_recall = _safe_div(len(matched_gt_ids), len(gt_windows))
    event_f1 = _safe_div(
        2 * event_precision * event_recall, event_precision + event_recall
    )

    total_days = max(
        (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400.0,
        (len(det_df) * freq_minutes) / 1440.0,
    )
    total_weeks = total_days / 7.0
    false_alerts_per_week = _safe_div(fp_events, total_weeks)

    # Time-to-detection (TTD) per ground-truth fault window
    ttd_rows: list[dict] = []
    for w in gt_windows:
        window_slice = det_df.iloc[w.start_idx : w.end_idx + 1]
        alerts_in_window = window_slice[window_slice["alert_any"].astype(bool)]

        if alerts_in_window.empty:
            ttd_rows.append(
                {
                    "fault_id": w.fault_id,
                    "fault_type": w.fault_type,
                    "detected": False,
                    "ttd_steps": np.nan,
                    "ttd_minutes": np.nan,
                }
            )
        else:
            first_alert_idx = int(alerts_in_window.index[0])
            ttd_steps = first_alert_idx - w.start_idx
            ttd_rows.append(
                {
                    "fault_id": w.fault_id,
                    "fault_type": w.fault_type,
                    "detected": True,
                    "ttd_steps": int(ttd_steps),
                    "ttd_minutes": float(ttd_steps * freq_minutes),
                }
            )

    ttd_df = pd.DataFrame(ttd_rows)
    mean_ttd_minutes = (
        float(ttd_df.loc[ttd_df["detected"], "ttd_minutes"].mean())
        if not ttd_df.empty and ttd_df["detected"].any()
        else np.nan
    )

    return {
        "duration_days": round(total_days, 2),
        "row_precision": round(row_precision, 3),
        "row_recall": round(row_recall, 3),
        "row_f1": round(row_f1, 3),
        "gt_fault_windows": len(gt_windows),
        "detected_events": len(events_df),
        "tp_events": tp_events,
        "fp_events": fp_events,
        "fn_events": fn_events,
        "event_precision": round(event_precision, 3),
        "event_recall": round(event_recall, 3),
        "event_f1": round(event_f1, 3),
        "false_alerts_per_week": round(false_alerts_per_week, 2),
        "mean_ttd_minutes": round(mean_ttd_minutes, 1) if pd.notna(mean_ttd_minutes) else None,
        "ttd_table": ttd_df,
        "event_matches_table": pd.DataFrame(event_records),
    }


def main() -> None:
    freq_minutes = 15
    raw_path = Path("data/simulated_telemetry.csv")

    if raw_path.exists():
        fault_raw = pd.read_csv(raw_path)
    else:
        fault_raw = simulate_hydroponics(
            days=14, freq_minutes=freq_minutes, seed=42, inject_faults=True
        )

    # Separate clean run for leakage-free Isolation Forest fitting
    clean_raw = simulate_hydroponics(
        days=14, freq_minutes=freq_minutes, seed=101, inject_faults=False
    )
    clean_feat = build_features(clean_raw, freq_minutes=freq_minutes)
    clean_feat["fault_label"] = "normal"

    fault_feat = build_features(fault_raw, freq_minutes=freq_minutes)

    # Combine with clean baseline first so fit_on_normal_only trains strictly on normal data
    combined_feat = pd.concat([clean_feat, fault_feat], ignore_index=True)
    combined_det, _ = detect_anomalies(combined_feat, fit_on_normal_only=True)

    det_df = combined_det.iloc[len(clean_feat) :].reset_index(drop=True)
    events_df = group_events(det_df)

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    det_df.to_csv(out_dir / "detections_telemetry.csv", index=False)
    events_df.to_csv(out_dir / "detected_events.csv", index=False)

    metrics = evaluate_detections(det_df, events_df, freq_minutes=freq_minutes)

    summary = {k: v for k, v in metrics.items() if not k.endswith("_table")}
    print("=== Evaluation Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== Time-to-Detection by Fault Window ===")
    print(metrics["ttd_table"].to_string(index=False))

    metrics["ttd_table"].to_csv(out_dir / "eval_ttd.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / "eval_summary.csv", index=False)


if __name__ == "__main__":
    main()