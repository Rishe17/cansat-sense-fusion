# Cognitive CanSat — SenseFusion (`cansat-sense-fusion`)

**Missing-sensor intelligence for autonomous aerial telemetry** — combining a 4-state Extended Kalman Filter, a 5-model heteroscedastic neural ensemble, Split Conformal uncertainty calibration, and an RTS backward smoother.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

- **Live Benchmark Explorer (GitHub Pages):** https://rishe17.github.io/cansat-sense-fusion/

Built for **SenseFusion: AI for Missing-Sensor Intelligence** using the sensor architecture (`MPU6050`, `BMP280`, `NEO-6M` over LoRa) of my original **[Cognitive CanSat Mission Control](https://github.com/Maneet-Bhuyan/Cansat)** repository.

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

## System Architecture

### 1. End-to-End Data & Intelligence Pipeline

```mermaid
flowchart TD
    subgraph Sources["1. Telemetry Sources (3 Modalities: IMU + Baro + GPS)"]
        SIM["CanSat Physics Simulator\n(Exact Ground Truth, 5 Hz)"]
        REP["CSV Scenario Replay\n(08_sensor_glitch_gps_recovery.csv)"]
        HW["Physical CanSat Rig\n(Arduino/ESP32 USB-Serial / LoRa)"]
    end

    INJ["2. Fault Injector\n(Dropout | Noise Burst | Bias Drift | Stuck | Latency)"]

    subgraph Core["3. SenseFusion Core Engine (models/engine.py)"]
        HM["Layer 3: Sensor Health Monitor\n(NIS / Chi-Square, Mahalanobis Gate, Stuck & Lag)"]
        AI["Layer 2: 5-Model Heteroscedastic AI Ensemble\n(8-Step History -> mu, var_alea + var_epist)"]
        EKF_H["Layer 1: Hybrid 4-State EKF\n(State: z, vz, b_imu, b_baro + Adaptive R)"]
        EKF_P["Baseline: Pure Kalman EKF\n(Physics Only)"]
        CAL["Layer 5: Mode-Conditional Split Conformal\n(q_90 Observed vs Inferred Calibration)"]
        RTS["Layer 6: Re-Acquisition Gate & RTS Smoother\n(Backward Outage Trajectory Recovery)"]
        DEC["Layer 7: Decision Under Uncertainty\n(NOMINAL -> CAUTIOUS -> SAFE_RECOVERY_MODE)"]
    end

    API["4. FastAPI + WebSocket Server\n(api/main.py @ /ws/stream)"]
    UI["5. Live Mission Control Dashboard\n(OBSERVED Solid vs AI-INFERRED Dashed + 90% CI)"]

    SIM --> INJ
    REP --> INJ
    HW --> INJ

    INJ --> HM
    INJ --> AI
    HM -->|"0-1 Health Scores & Adaptive R"| EKF_H
    HM --> EKF_P
    AI -->|"Pseudo-Obs (z_ai, var_ai)"| EKF_H
    EKF_H -->|"Raw std + Provenance"| CAL
    EKF_H -->|"Sensor Return Event"| RTS
    CAL -->|"Calibrated 90% CI"| DEC
    EKF_P --> API
    AI --> API
    CAL --> API
    RTS --> API
    DEC --> API
    API --> UI
```

### 2. Missing-Sensor Failure, Reconstruction & Recovery Lifecycle

```mermaid
sequenceDiagram
    participant S as Sensors (IMU / Baro / GPS)
    participant H as Health Monitor (Layer 3)
    participant AI as Temporal AI Ensemble (Layer 2)
    participant F as Hybrid EKF + Conformal (Layers 1 & 5)
    participant R as RTS Smoother (Layer 6)
    participant UI as GCS Dashboard (Layer 4)

    S->>H: Healthy IMU + Baro + GPS packets
    H->>F: Scores ~ 1.0, nominal R
    F->>UI: Solid Cyan OBSERVED trajectory + tight 90% CI

    Note over S,UI: Intentional Fault Injected (e.g., GPS Dropout + Baro Noise Burst)
    S->>H: GPS missing, Baro high NIS
    H->>F: GPS = 0.00 (DROPPED), Baro = 0.35 (NOISE_BURST -> Inflate R)
    AI->>F: Cross-modal prediction (mu_AI, var_alea + var_epist) from 8-step window
    F->>UI: Dashed Amber AI-INFERRED + widening 90% Conformal CI + CAUTIOUS/SAFE MODE

    Note over S,UI: Sensor Restored (with post-outage return bias)
    S->>H: Returning GPS packets
    H->>F: Gate initial jump, enter REACQUIRING trust ramp (8 ticks)
    F->>R: Trigger RTS backward pass across outage window
    R->>UI: Purple dotted RTS-RECOVERED retroactive trajectory
```

### 3. Operational Provenance & Decision State Machine (Layers 4 & 7)

```mermaid
stateDiagram-v2
    [*] --> NOMINAL_OBSERVED
    NOMINAL_OBSERVED --> CAUTIOUS_AI_BRIDGE: "Altimetry dropped/gated OR z_std_cal >= 3.2m"
    CAUTIOUS_AI_BRIDGE --> SAFE_RECOVERY_MODE: "z_std_cal >= 8.0m OR All Modalities STALE"
    CAUTIOUS_AI_BRIDGE --> NOMINAL_OBSERVED: "Sensors restored + Re-acquisition ramp complete"
    SAFE_RECOVERY_MODE --> CAUTIOUS_AI_BRIDGE: "At least one modality + AI bridge stabilized"
```

---

## Tech Stack

| Layer | Technologies Used | Purpose in `cansat-sense-fusion` |
| :--- | :--- | :--- |
| **Core Math & Filtering** | Python 3.11+, NumPy, SciPy | Custom 4-state EKF (Joseph-form covariance), NIS/$\chi^2$ gating, RTS backward smoother, Gaussian CRPS & NEES |
| **Cross-Modal ML & Calibration** | Custom Vectorized Neural Ensemble (Adam + Gaussian NLL), scikit-learn | 5-model Heteroscedastic Temporal MLP Ensemble (`mu, log_var`) + Mode-Conditional Split Conformal Prediction |
| **Backend & Streaming** | FastAPI, Uvicorn, WebSockets, Pydantic | Real-time 5–20 Hz bidirectional `/ws/stream` telemetry + REST endpoints for fault injection, reset, and benchmarks |
| **Frontend & Visualization** | HTML5, CSS3, Vanilla JS, Plotly.js 2.35 | Obsidian aerospace UI with solid vs. dashed provenance traces, 90% CI ribbons, reliability curves, and kill-switches |
| **Hardware & Replay** | PySerial, Arduino / ESP32 (`.ino`), CSV Adapter | 115200-baud live USB-Serial / LoRa bridge for `MPU6050 + BMP280 + NEO-6M` and real CanSat scenario replay |
| **Testing & Tooling** | Pytest, Git, Windows Batch Launcher | Unit & pipeline integration tests (`tests/test_sensefusion.py`) + 1-click `START_SENSEFUSION.bat` launcher |

---

## 1-to-1 Alignment with `SenseFusion` Requirements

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

### Per-Fault RMSE Breakdown (`analysis/benchmark_report.json`)
| Fault Scenario | Pure Kalman (m) | Pure AI Imputer (m) | Hybrid SenseFusion (m) |
| :--- | ---: | ---: | ---: |
| GPS Dropout (40 ticks) | 1.005 | 0.712 | **0.460** |
| Baro Noise Burst + GPS Dropout | 8.762 | 11.873 | **6.739** |
| Baro Bias Drift (Sneaky) | **2.863** | 3.451 | **2.863** |
| Baro Stuck + GPS Dropout | 10.671 | **9.931** | 11.904 |

---

## Repository Structure

```text
cansat-sense-fusion/
├── api/
│   └── main.py                         # FastAPI REST + /ws/stream WebSocket & Auto-Demo controller
├── data/
│   ├── simulator.py                    # 3-modality CanSat ascent/descent physics simulator + ground truth
│   ├── fault_injector.py               # 5-mode fault injector (dropout, noise, drift, stuck, latency)
│   ├── serial_bridge.py                # USB-Serial COM port reader & CSV scenario replay loader
│   └── scenarios/                      # Real CanSat scenarios (01_nominal, 08_sensor_glitch_gps_recovery)
├── models/
│   ├── ekf.py                          # 4-state EKF + adaptive R + RTS backward smoother
│   ├── health.py                       # Per-sensor 0-1 health scoring, NIS/chi2, Mahalanobis & recovery gate
│   ├── imputer.py                      # 5-model Heteroscedastic Temporal Neural Ensemble (Gaussian NLL)
│   ├── calibration.py                  # Split Conformal calibrator, NEES, CRPS & reliability diagrams
│   ├── engine.py                       # Unified SenseFusionEngine (3 estimators + provenance + Safe Mode)
│   └── saved/                          # Trained ensemble weights & conformal calibration config
├── analysis/
│   ├── train_and_benchmark.py          # End-to-end training, conformal fitting & 3-way evaluation
│   └── benchmark_report.json           # Verified benchmark metrics & reliability diagram points
├── firmware/
│   └── cansat_sensefusion_stream.ino   # Arduino/ESP32 5 Hz CSV telemetry streamer (MPU6050+BMP280+NEO-6M)
├── web/
│   └── index.html                      # Interactive Plotly Mission Control & Fault Injection UI
├── tests/
│   └── test_sensefusion.py             # Automated unit & pipeline integration tests (6/6 passing)
├── launch.py                           # Uvicorn launcher (http://127.0.0.1:8088)
├── START_SENSEFUSION.bat               # 1-click Windows startup script
├── pytest.ini                          # Test configuration
└── requirements.txt                    # Python dependencies
```

---

## API & WebSocket Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the SenseFusion Mission Control dashboard (`web/index.html`) |
| `/api/health` | `GET` | Backend status, loaded ensemble status, active fault map, conformal scale |
| `/api/scenarios` | `GET` | Lists simulator scenarios, replay CSVs, serial COM ports, and fault modes |
| `/api/benchmarks` | `GET` | Returns `analysis/benchmark_report.json` for 3-way & reliability charts |
| `/api/session/reset` | `POST` | Switches between `simulator`, `replay`, or `serial` and resets filter state |
| `/api/fault` | `POST` | Injects or clears faults (`imu \| baro \| gps`, `none \| dropout \| noise_burst \| bias_drift \| stuck \| latency`) |
| `/ws/stream` | `WS` | Live telemetry packets + bidirectional commands (`set_fault`, `pause`, `resume`, `set_hz`, `reset`) |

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

---

## License

MIT — see [LICENSE](LICENSE).
