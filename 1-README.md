# SenseFusion (SNH-AI-04): self-healing multi-sensor network

Solo, original work built Dec 1-6 2026 for the SpectoV SNH26 AI track.
No code or data from any earlier project was used.

## Dataset disclosure
UCI "Beijing Multi-Site Air-Quality Data" (public, CC BY 4.0), https://archive.ics.uci.edu/dataset/501
Stations used: Aotizhongxin, Dongsi, Wanliu (hourly, 2013-03 to 2017-02). Only the 3 CSVs are bundled in `data/raw/`.
Faults are injected synthetically on a held-out test period so ground truth is known.

## The network: 13 sensors, 3 sensor types
- particulate: PM2.5, PM10 (Aotizhongxin), PM2.5 (Dongsi), PM2.5 (Wanliu)
- gas: NO2, CO, O3 (Aotizhongxin), NO2 (Dongsi), NO2 (Wanliu)
- meteorological: TEMP, PRES, DEWP, WSPM (Aotizhongxin)
SO2 was dropped: cross-sensor R2 about 0 (not inferable from the others), so reconstruction would be meaningless.

## Method (how it maps to the brief)
1. Cross-sensor model per sensor: XGBoost predicts each sensor from all the others plus time of day / season.
   Trained with random input masking so it still works when other sensors are missing or distrusted.
2. Signal-health detection: three causal statistics on the residual (reading minus cross-sensor prediction):
   level (12h), bias (24h), roughness/noise (12h), plus a stuck-value test and a dropout test.
   Thresholds come from a full year of calibration data. Flags use hysteresis. Flagged sensors are masked
   from other sensors' predictions and the pass is repeated 3 times (stops fault cascades).
3. Reliability score per sensor per hour in [0, 1].
4. Reconstruction with uncertainty: inferred value plus a 90% interval from normalized split-conformal
   prediction (a second model predicts local error scale; the quantile is calibrated on held-out weeks
   with random input masking).
5. Provenance: every fused value is labelled `observed` or `INFERRED`.
6. Recalibration on return: after an outage, the first 24 valid hours are compared with the cross-sensor
   prediction; a constant offset above the noise floor is estimated and removed, and the sensor is
   re-admitted when its corrected residuals look healthy again.

Splits: train 2013-03..2015-06, calibration 2015-07..2016-06, test 2016-07..2017-02 (never seen).

## Results (test, seeded fault schedule: 52 events, 5 fault types, overlapping across sensors)
See `results/metrics.json`, `results/fig1_reliability.png`, `fig2_reconstruction.png`, `fig3_error.png`.
Run `python run_experiment.py 4 0.995` to reproduce (about 25 s on one CPU).

## Demo
`pip install -r requirements.txt && streamlit run app.py`  (kill sensors, choose fault, see detection and reconstruction)

## Honest limitations
- Faults are synthetic. Real failures may look different.
- Slow drift is the weakest case: only some drifts are caught, and late.
- Sensors that are physically hard to infer (wind speed) get wide intervals.
- Coverage of the 90% interval drops to about 84% when other sensors are also failing at the same time.
