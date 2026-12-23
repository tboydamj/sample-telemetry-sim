from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import build_features, get_model_feature_columns


def run_rule_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent domain rules and return boolean flags + reasons."""
    out = pd.DataFrame(index=df.index)

    out["rule_flatline_ph"] = df["ph_is_flatline"].astype(bool)

    acid_recent = df["acid_dose_ml"].rolling(4, min_periods=1).sum() > 0
    out["rule_empty_acid"] = acid_recent & (df["ph_dosing_residual"] > 0.25)

    not_refilling = df["reservoir_refill_jump"] == 0
    out["rule_reservoir_leak"] = not_refilling & (df["reservoir_pct_slope_2h"] < -0.55)

    out["rule_ec_spike"] = (df["ec_ms_cm_slope_2h"] > 0.14) | (
        df["ec_dosing_residual"] > 0.22
    )

    out["rule_any"] = (
        out["rule_flatline_ph"]
        | out["rule_empty_acid"]
        | out["rule_reservoir_leak"]
        | out["rule_ec_spike"]
    )

    def _reason(row: pd.Series) -> str:
        reasons = []
        if row["rule_flatline_ph"]:
            reasons.append("pH sensor flatlined")
        if row["rule_empty_acid"]:
            reasons.append("pH failed to drop after acid dosing")
        if row["rule_reservoir_leak"]:
            reasons.append("reservoir dropping faster than normal uptake")
        if row["rule_ec_spike"]:
            reasons.append("EC climbing unusually fast")
        return "; ".join(reasons)

    out["rule_reason"] = out.apply(_reason, axis=1)
    return out


def run_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.08,
    seed: int = 42,
    fit_on_normal_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Isolation Forest and return (anomaly_score_0_to_1, is_anomaly_bool)."""
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if fit_on_normal_only and "fault_label" in df.columns:
        train_mask = df["fault_label"] == "normal"
        X_train = X.loc[train_mask]
    else:
        X_train = X

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_all_scaled = scaler.transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=seed,
    )
    model.fit(X_train_scaled)

    # decision_function: higher = more normal, lower = more anomalous
    raw_normality = model.decision_function(X_all_scaled)
    # Convert to a bounded 0..1 anomaly score (higher = more anomalous)
    shifted = -raw_normality
    min_v, max_v = float(shifted.min()), float(shifted.max())
    if max_v > min_v:
        anomaly_score = (shifted - min_v) / (max_v - min_v)
    else:
        anomaly_score = np.zeros(len(df), dtype=float)

    preds = model.predict(X_all_scaled)  # -1 = anomaly, 1 = normal
    is_anomaly = preds == -1
    return anomaly_score, is_anomaly


def group_events(df: pd.DataFrame, gap_steps: int = 2) -> pd.DataFrame:
    """Group consecutive (or near-consecutive) alert rows into fault events."""
    flagged = df[df["alert_any"]].copy()
    if flagged.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "start_time",
                "end_time",
                "n_steps",
                "max_anomaly_score",
                "dominant_true_label",
                "reasons",
            ]
        )

    flagged["timestamp"] = pd.to_datetime(flagged["timestamp"])
    idx_diff = flagged.index.to_series().diff().fillna(1)
    event_group = (idx_diff > (gap_steps + 1)).cumsum()

    events = []
    for event_id, grp in flagged.groupby(event_group):
        reasons = sorted(
            {
                r.strip()
                for entry in grp["rule_reason"].dropna()
                for r in str(entry).split(";")
                if r.strip()
            }
        )
        if not reasons:
            reasons = ["ML multivariate anomaly"]

        dominant_label = (
            grp["fault_label"].mode().iloc[0]
            if "fault_label" in grp.columns and not grp["fault_label"].empty
            else "unknown"
        )

        events.append(
            {
                "event_id": int(event_id),
                "start_time": grp["timestamp"].iloc[0],
                "end_time": grp["timestamp"].iloc[-1],
                "n_steps": int(len(grp)),
                "max_anomaly_score": round(float(grp["anomaly_score"].max()), 3),
                "dominant_true_label": dominant_label,
                "reasons": " | ".join(reasons),
            }
        )

    return pd.DataFrame(events)


def detect_anomalies(
    feat_df: pd.DataFrame,
    score_threshold: float = 0.72,
    fit_on_normal_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run rules + Isolation Forest, combine into alerts, and group events."""
    out = feat_df.copy()
    rules = run_rule_checks(out)
    out = pd.concat([out, rules], axis=1)

    feature_cols = get_model_feature_columns(out)
    scores, ml_flag = run_isolation_forest(
        out,
        feature_cols=feature_cols,
        fit_on_normal_only=fit_on_normal_only,
    )
    out["anomaly_score"] = np.round(scores, 4)
    out["ml_anomaly"] = ml_flag
    out["alert_any"] = out["rule_any"] | (out["anomaly_score"] >= score_threshold)

    events_df = group_events(out)
    return out, events_df


def main() -> None:
    feat_path = Path("data/features_telemetry.csv")
    if feat_path.exists():
        feat_df = pd.read_csv(feat_path)
    else:
        raw_df = pd.read_csv("data/simulated_telemetry.csv")
        feat_df = build_features(raw_df)

    det_df, events_df = detect_anomalies(feat_df)

    out_det = Path("data/detections_telemetry.csv")
    out_events = Path("data/detected_events.csv")
    det_df.to_csv(out_det, index=False)
    events_df.to_csv(out_events, index=False)

    print(f"Flagged {int(det_df['alert_any'].sum())} / {len(det_df)} rows.")
    print(f"Grouped into {len(events_df)} events -> {out_events}")
    if not events_df.empty:
        print("\nDetected events:")
        print(events_df.to_string(index=False))


if __name__ == "__main__":
    main()