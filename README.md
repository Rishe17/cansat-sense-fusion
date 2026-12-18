# Cognitive CanSat — SenseFusion (`cansat-sense-fusion`)

**Missing-Sensor Intelligence for Autonomous Aerial Telemetry**
Built for **SenseFusion: AI for Missing-Sensor Intelligence** using the physical sensor architecture and empirical noise floors of my original **[Cognitive CanSat Mission Control](https://github.com/Maneet-Bhuyan/Cansat)** repository.

---

## Why This Repo Exists (Audit of My Original CanSat Repo)

Before building `cansat-sense-fusion`, I audited my original aerospace telemetry platform at **[https://github.com/Maneet-Bhuyan/Cansat](https://github.com/Maneet-Bhuyan/Cansat)** to see which missing-sensor intelligence capabilities already existed and what gaps needed to be solved:

### What I Observed in `Maneet-Bhuyan/Cansat`
- **3+ Real Sensor Modalities & Hardware Pipeline:** `MPU6050` (6-DOF IMU), `BMP280` (barometric pressure & temperature), and `NEO-6M` (GPS) over `LoRa SX1278` (plus `ESP32-CAM` ESP-NOW vision), with real bench-top hardware noise floors recorded in `data/cansat_missions.db` and 10 flight scenarios (`test_cases/`).
- **1D Kalman Filter & Point ML Calibration:** `AltitudeKalmanFilter` (`backend/core/kinematics.py`) fusing altitude and vertical velocity, plus a point-estimate `ExtraTreesRegressor` (`ml/train_sensor_calibration.py`) for aerodynamic Venturi correction.
- **Offline Quality & Precomputed Ablation:** `TelemetryQualityAnalyzer` (`backend/core/telemetry_analyzer.py`) for post-flight CSV packet-gap audits, and precomputed Time-to-Touchdown (TTD) ablation tables (`ml/ablation_benchmarks.json`) + Split-Conformal quantile bounds for TTD.

### What Was Missing (and Motivated `cansat-sense-fusion`)
1. **No Missing-Data State Propagation:** `AltitudeKalmanFilter.update()` assumed a barometric reading was always present—there was no native `predict_only()` mode where state covariance grows honestly during sensor outages.
2. **No Live Cross-Modal AI Imputation with Uncertainty:** No temporal neural imputer reconstructing missing altitude/dynamics from healthy modalities + historical context with learned $(\mu, \sigma^2)$, and no live 3-way comparison (`Pure Kalman` vs. `Pure AI` vs. `Hybrid`).
3. **No Streaming Sensor Health Monitoring or Fault Injection:** No live `0–1` per-sensor reliability score, no **NIS ($\chi^2$)** / **Mahalanobis gating**, no **adaptive $R$ inflation**, and no live fault kill-switches for **stuck/frozen**, **noise bursts**, **sneaky bias drift**, or **packet latency**.
4. **No `OBSERVED` vs. `AI-INFERRED` Provenance Separation:** All telemetry plots looked identical regardless of whether measurements were physically observed or model-reconstructed.
5. **No Live Calibrated State Bounds or Recovery Smoother:** No regime-conditional conformal calibration / NEES / CRPS tracking on live state estimation, no post-outage re-acquisition bias gate, and no **Rauch–Tung–Striebel (RTS) backward smoother** to retroactively correct outage windows.
6. **No Uncertainty-Driven Decision Mode:** Threshold alarms existed, but operational mode did not adapt to estimation uncertainty ($\sigma_z$).

**`cansat-sense-fusion`** builds all 7 of those missing layers into a dedicated, standalone mission intelligence engine.

---

## Architecture & 1-to-1 `SenseFusion` Alignment

| SenseFusion Requirement | Implementation in `cansat-sense-fusion` | Module |
| :--- | :--- | :--- |
| **3 Coupled Modalities + Ground Truth** | `MPU6050` (IMU), `BMP280` (Baro/Temp), `NEO-6M` (GPS) + CanSat physics simulator & CSV replay (`08_sensor_glitch_gps_recovery.csv`) | `data/simulator.py`, `data/serial_bridge.py` |
| **Intentional Sensor Failure** | Independent live kill-switches for **Dropout**, **Noise Burst**, **Bias Drift**, **Stuck/Frozen**, and **Latency** | `data/fault_injector.py` |
| **Detect Missing/Degraded & Score Remaining Modalities** | Live **0.0–1.0 Health Score**, **NIS ($\chi^2$)** & **Mahalanobis gating**, stuck-variance check, timestamp lag check, and **adaptive $R$** | `models/health.py` |
| **Temporary Representation + 3-Way Comparison** | **5-model Heteroscedastic Temporal Neural Ensemble** (trained with Gaussian NLL over 8-step historical context) fused as pseudo-measurements into a 4-state EKF `[z, v_z, b_imu, b_baro]` | `models/imputer.py`, `models/ekf.py`, `models/engine.py` |
| **Quantify & Calibrate Uncertainty** | Aleatoric + epistemic variance + EKF covariance, calibrated with **Mode-Conditional Split Conformal Prediction**, evaluated via **90% Coverage**, **NEES**, and **CRPS** | `models/calibration.py` |
| **Separate `OBSERVED` vs. `AI-INFERRED`** | Explicit per-tick provenance tags (`OBSERVED`, `AI-INFERRED`, `STALE`) rendered as solid cyan vs. dashed amber + shaded 90% band | `models/engine.py`, `web/index.html` |
| **Recalibrate on Sensor Return** | Post-outage re-acquisition gate, trust ramp, and **RTS backward smoother** retroactively refining the outage window | `models/health.py`, `models/ekf.py` |
| **Decision Under Uncertainty** | Live operational mode shifts (`NOMINAL_OBSERVED` &rarr; `CAUTIOUS_AI_BRIDGE` &rarr; `SAFE_RECOVERY_MODE`) | `models/engine.py` |

---

## Verified Benchmark Results (16 Disjoint Test Flights During Active Faults)

Trained on 36 flights (`seed=1001`, 14,360 samples), conformal-calibrated on 12 held-out flights (`seed=3003`), and evaluated on 16 disjoint test flights (`seed=9009`, 800 active-fault frames across GPS dropout, Baro noise burst + GPS dropout, sneaky Baro bias drift, and Baro stuck + GPS dropout):

| System | Fault RMSE (m) | 90% Coverage (Before &rarr; After) | NEES (target ~1.0) | CRPS (lower is better) |
| :--- | :---: | :---: | :---: | :---: |
| **Pure Kalman (Physics Only)** | 7.510 m | 40.6% | 9.56 | 4.052 |
| **Pure AI Imputer (Ensemble)** | 8.497 m | 93.1% | 1.78 | 3.923 |
| **Hybrid SenseFusion (Ours)** | **7.381 m** | 44.6% &rarr; **82.8%** | 13.36 &rarr; **1.25** | **3.237** |

### Per-Fault RMSE Highlights
- **GPS Dropout (40 ticks):** Pure Kalman `1.005 m` &rarr; Pure AI `0.712 m` &rarr; **Hybrid SenseFusion `0.460 m`**
- **Baro Noise Burst + GPS Dropout:** Pure Kalman `8.762 m` &rarr; Pure AI `11.873 m` &rarr; **Hybrid SenseFusion `6.739 m`**
- **Baro Bias Drift (Sneaky):** Pure Kalman `2.863 m` &rarr; Pure AI `3.451 m` &rarr; **Hybrid SenseFusion `2.863 m`**

---

## Quick Start

### 1. Run the Live Mission Control Dashboard
On Windows, double-click **`START_SENSEFUSION.bat`** or run:
```bash
.venv\Scripts\python.exe launch.py
```
Then open **http://127.0.0.1:8088** in your browser.
* Click **`Auto-Demo Script: OFF` &rarr; `ON`** for a choreographed fault-injection & RTS recovery sequence ideal for recording a 2.5-minute demo video, or manually trigger `Drop / Noise / Drift / Stuck / Delay` on `IMU`, `BARO`, or `GPS`.

### 2. Re-Train & Re-Run Benchmarks
```bash
.venv\Scripts\python.exe analysis/train_and_benchmark.py
```

### 3. Run Automated Tests
```bash
.venv\Scripts\pytest.exe -v
```

### 4. Connect Your Physical CanSat Hardware (Optional)
1. Flash `firmware/cansat_sensefusion_stream.ino` to your CanSat Arduino Nano / ESP32 (streams `temp,pressure,alt,gx,gy,gz,ax,ay,az,lat,lon,humidity,batteryVoltage` at `115200` baud).
2. Plug it (or your ground LoRa receiver) into a USB COM port.
3. Call `POST /api/session/reset` with `{"source": "serial", "serial_port": "COM4", "serial_baud": 115200}` to stream live hardware telemetry into the exact same SenseFusion engine.
