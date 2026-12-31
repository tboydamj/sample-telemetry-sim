# Sample Telemetry Simulator & Fault Detector

An independent portfolio prototype for **hydroponic reservoir telemetry simulation, feature engineering, anomaly detection, and interactive inspection**—built around public closed-loop hydroponics concepts (pH/EC balancing, dosing response, reservoir top-offs, and sensor reliability).

## Dashboard Preview

![Telemetry and fault alerts](assets/dashboard_telemetry.png) ![Evaluation Tab](assets/dashboard_evaluation.png)

## Project Structure

```text
sample-telemetry-sim/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── simulate.py      # Generates 14-day 15-min telemetry + 4 labeled fault windows
│   ├── features.py      # Rolling stats, slopes, flatline flags, dosing residuals
│   ├── detect.py        # Domain rules + Isolation Forest + event grouping
│   └── evaluate.py      # Row/event F1, false alerts/week, time-to-detection (TTD)
└── app/
    └── dashboard.py     # Interactive Streamlit inspection UI

## Quickstart

Create and activate a virtual environment, then install dependencies

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

### Generate simulated telemetry and features

python src/simulate.py
python src/features.py

### Run the benchmark evaluation (fits Isolation Forest on a separate clean run to avoid leakage):

python src/evaluate.py

### Launch the interactive dashboard

streamlit run app/dashboard.py

### Simulated Fault Scenarios
empty_acid_dosing: Acid pump fires, but pH fails to drop.

sensor_stuck_flatline: pH readings freeze across consecutive intervals.

slow_reservoir_leak: Reservoir level drops faster than normal uptake/evaporation (with auto-refill suppressed).

ec_drift_spike: EC climbs abnormally fast.

### Key Caveats & Next Steps
Dosing-residual lookahead: src/features.py currently uses a short forward shift (shift(-response_horizon_steps)) to score dosing residuals offline. For live streaming, replace that with a lagged check (e.g., recent doses vs. historical drift).

Synthetic-to-real adaptation: Real reservoirs have calibration drift, buffer/media differences, and missing-data gaps; next steps would be validating on real logs, tuning event gap-bridging, and adding per-fault alert routing.