from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    freq_minutes: int = 15,
    rolling_hours: int = 2,
    response_horizon_steps: int = 4,
) -> pd.DataFrame:
    """Engineer rolling stats, rates of change, flatline flags, and dosing residuals."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)

    steps_per_hour = max(1, int(60 / freq_minutes))
    win = max(2, rolling_hours * steps_per_hour)

    # Time-of-day context (useful for light-cycle effects)
    hour = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    out["lights_on"] = ((hour >= 6.0) & (hour < 22.0)).astype(int)

    sensors = ["ph", "ec_ms_cm", "water_temp_c", "reservoir_pct"]
    for col in sensors:
        out[f"{col}_diff_1"] = out[col].diff(1).fillna(0.0)
        out[f"{col}_roll_mean"] = out[col].rolling(win, min_periods=1).mean()
        out[f"{col}_roll_std"] = out[col].rolling(win, min_periods=1).std().fillna(0.0)

        # Rolling rate of change over `rolling_hours`
        out[f"{col}_slope_{rolling_hours}h"] = (
            (out[col] - out[col].shift(win)) / float(rolling_hours)
        ).fillna(0.0)

        # Flatline / stuck-sensor indicator: near-zero variance over window
        out[f"{col}_is_flatline"] = (
            (out[col].rolling(win, min_periods=win).std() < 1e-6)
            .fillna(False)
            .astype(int)
        )

    # Dosing-response features: compare actual future change against expected pump impact
    acid_dosed_recently = (
        out["acid_dose_ml"].rolling(response_horizon_steps, min_periods=1).sum() > 0
    )
    actual_ph_delta = out["ph"].shift(-response_horizon_steps) - out["ph"]
    expected_ph_delta = np.where(acid_dosed_recently, -0.18, 0.03)
    out["ph_dosing_residual"] = (actual_ph_delta - expected_ph_delta).fillna(0.0)

    nutrient_dosed_recently = (
        out["nutrient_dose_ml"].rolling(response_horizon_steps, min_periods=1).sum() > 0
    )
    actual_ec_delta = out["ec_ms_cm"].shift(-response_horizon_steps) - out["ec_ms_cm"]
    expected_ec_delta = np.where(nutrient_dosed_recently, 0.18, -0.01)
    out["ec_dosing_residual"] = (actual_ec_delta - expected_ec_delta).fillna(0.0)

    # Detect sudden refill jumps so reservoir_pct_diff_1 doesn't look like a leak
    out["reservoir_refill_jump"] = (out["reservoir_pct_diff_1"] > 10.0).astype(int)

    return out


def get_model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns suitable for unsupervised anomaly models."""
    exclude = {
        "timestamp",
        "fault_label",
        "acid_dose_ml",
        "nutrient_dose_ml",
        "reservoir_refill_jump",
    }
    return [
        c
        for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def main() -> None:
    in_path = Path("data/simulated_telemetry.csv")
    out_path = Path("data/features_telemetry.csv")

    df = pd.read_csv(in_path)
    feat_df = build_features(df)
    feat_df.to_csv(out_path, index=False)

    feature_cols = get_model_feature_columns(feat_df)
    print(f"Built {len(feature_cols)} model features across {len(feat_df)} rows.")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()