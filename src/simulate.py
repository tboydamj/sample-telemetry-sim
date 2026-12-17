from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

"""It simulates 14 days of 15-minute readings (1,344 rows) for a small hydroponic reservoir
including day/night light effects, realistic sensor noise, automatic acid dosing pulses, 
and four labeled fault scenarios so you can evaluate your detector later."""


def simulate_hydroponics(
    days: int = 14,
    freq_minutes: int = 15,
    seed: int = 42,
    inject_faults: bool = True,
) -> pd.DataFrame:
    """Simulate hydroponic reservoir telemetry with optional labeled faults."""
    rng = np.random.default_rng(seed)

    steps_per_day = int((24 * 60) / freq_minutes)
    n_steps = days * steps_per_day
    timestamps = pd.date_range("2026-10-01 00:00:00", periods=n_steps, freq=f"{freq_minutes}min")

    # Arrays to hold telemetry
    ph = np.zeros(n_steps)
    ec = np.zeros(n_steps)
    water_temp_c = np.zeros(n_steps)
    reservoir_pct = np.zeros(n_steps)
    acid_dose_ml = np.zeros(n_steps)
    nutrient_dose_ml = np.zeros(n_steps)
    fault_label = np.full(n_steps, "normal", dtype=object)

    # Initial healthy state
    ph[0] = 5.9
    ec[0] = 1.65  # mS/cm
    water_temp_c[0] = 20.5
    reservoir_pct[0] = 92.0

    # Fault windows (start_idx, end_idx, fault_name)
    fault_windows = []
    if inject_faults:
        fault_windows = [
            (int(3.0 * steps_per_day), int(3.5 * steps_per_day), "empty_acid_dosing"),
            (int(6.0 * steps_per_day), int(6.4 * steps_per_day), "sensor_stuck_flatline"),
            (int(9.0 * steps_per_day), int(9.8 * steps_per_day), "slow_reservoir_leak"),
            (int(12.0 * steps_per_day), int(12.3 * steps_per_day), "ec_drift_spike"),
        ]

    def get_fault(idx: int) -> str:
        for start, end, name in fault_windows:
            if start <= idx < end:
                return name
        return "normal"

    # Simulate step by step
    for i in range(1, n_steps):
        ts = timestamps[i]
        hour = ts.hour + ts.minute / 60.0
        lights_on = 6.0 <= hour < 22.0
        fault = get_fault(i)
        fault_label[i] = fault

        # Smooth day/night water temperature cycle (°C)
        temp_target = 21.8 if lights_on else 19.6
        water_temp_c[i] = (
            water_temp_c[i - 1]
            + 0.12 * (temp_target - water_temp_c[i - 1])
            + rng.normal(0, 0.08)
        )

        # Normal reservoir evaporation + plant uptake
        evap_drop = 0.035 if lights_on else 0.015
        reservoir_pct[i] = reservoir_pct[i - 1] - evap_drop + rng.normal(0, 0.01)

        if fault == "slow_reservoir_leak":
            reservoir_pct[i] -= 0.28  # ~8x faster water loss

        # Automatic top-off if reservoir gets low (normal refill behavior)
        if reservoir_pct[i] < 65.0 and fault != "slow_reservoir_leak":
            reservoir_pct[i] = 92.0

        reservoir_pct[i] = float(np.clip(reservoir_pct[i], 0.0, 100.0))

        # pH naturally drifts upward slightly as plants uptake ions
        ph_drift = 0.012 if lights_on else 0.005
        ph[i] = ph[i - 1] + ph_drift + rng.normal(0, 0.015)

        # Simple closed-loop acid dosing when pH exceeds 6.2
        if ph[i] > 6.2:
            acid_dose_ml[i] = 0.5
            if fault != "empty_acid_dosing":
                ph[i] -= 0.22  # normal pH drop after dosing
            # When acid line is empty, pump fires but pH does NOT drop

        # EC drifts gently downward from uptake (with slight concentration from evaporation)
        ec_drift = -0.004 if lights_on else -0.001
        ec[i] = ec[i - 1] + ec_drift + rng.normal(0, 0.01)

        if ec[i] < 1.45:
            nutrient_dose_ml[i] = 2.0
            ec[i] += 0.22

        if fault == "ec_drift_spike":
            ec[i] += 0.06  # abnormal rapid EC climb

        # Simulate a stuck / flatlined pH sensor reading
        if fault == "sensor_stuck_flatline":
            ph[i] = ph[i - 1]

    # Add light measurement noise to non-flatlined pH
    is_flatline = fault_label == "sensor_stuck_flatline"
    ph_obs = ph + np.where(is_flatline, 0.0, rng.normal(0, 0.01, size=n_steps))
    ec_obs = np.clip(ec + rng.normal(0, 0.008, size=n_steps), 0.1, 5.0)
    ph_obs = np.clip(ph_obs, 3.5, 9.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "ph": np.round(ph_obs, 3),
            "ec_ms_cm": np.round(ec_obs, 3),
            "water_temp_c": np.round(water_temp_c, 2),
            "reservoir_pct": np.round(reservoir_pct, 2),
            "acid_dose_ml": acid_dose_ml,
            "nutrient_dose_ml": nutrient_dose_ml,
            "fault_label": fault_label,
        }
    )
    return df


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = simulate_hydroponics(days=14, freq_minutes=15, seed=42, inject_faults=True)
    out_path = out_dir / "simulated_telemetry.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print("\nFault label counts:")
    print(df["fault_label"].value_counts().to_string())


if __name__ == "__main__":
    main()