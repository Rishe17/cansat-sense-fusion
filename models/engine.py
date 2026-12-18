"""
Unified SenseFusion Engine (Layers 1 through 7)
===============================================
Runs three estimators side-by-side on each incoming telemetry packet:
  1. Pure Kalman   (physics-only EKF)
  2. Pure AI       (cross-modal heteroscedastic temporal ensemble)
  3. Hybrid        (SenseFusion: EKF + AI pseudo-obs + adaptive R + conformal calibration)

Plus:
  - Per-sensor health & reliability estimation (0.0 - 1.0)
  - Provenance separation (OBSERVED | AI-INFERRED | STALE)
  - Clean re-acquisition + RTS backward smoother
  - Live calibration tracking (claimed 90% vs empirical coverage & NEES)
  - Decision under uncertainty (NOMINAL | CAUTIOUS | SAFE_MODE)
"""

from __future__ import annotations

import os
import json
import math
from collections import deque
from dataclasses import asdict
from typing import Dict, Any, Optional, List, Deque

import numpy as np

from data.simulator import ModalityMeasurements, GroundTruthState
from models.health import SensorHealthMonitor, SensorHealthState
from models.ekf import CanSatSenseEKF
from models.imputer import CrossModalImputerEnsemble
from models.calibration import SplitConformalCalibrator


DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved", "imputer_ensemble.json")
DEFAULT_CAL_PATH = os.path.join(os.path.dirname(__file__), "saved", "calibration_config.json")


class SenseFusionEngine:
    """Orchestrates health monitoring, AI imputation, EKF fusion, RTS recovery, and calibration."""

    def __init__(
        self,
        dt: float = 0.2,
        model_path: str = DEFAULT_MODEL_PATH,
        cal_path: str = DEFAULT_CAL_PATH,
    ):
        self.dt = float(dt)
        self.health_monitor = SensorHealthMonitor()
        self.ekf_hybrid = CanSatSenseEKF(dt=self.dt)
        self.ekf_pure = CanSatSenseEKF(dt=self.dt)

        self.imputer: Optional[CrossModalImputerEnsemble] = None
        if os.path.exists(model_path):
            self.imputer = CrossModalImputerEnsemble.load(model_path)

        self.conformal = SplitConformalCalibrator(target_alpha=0.10)
        self.conformal_obs = SplitConformalCalibrator(target_alpha=0.10)
        if os.path.exists(cal_path):
            with open(cal_path, "r", encoding="utf-8") as f:
                cal_cfg = json.load(f)
            self.conformal.scale_factor = float(cal_cfg.get("hybrid_scale_factor", 1.0))
            self.conformal_obs.scale_factor = float(cal_cfg.get("observed_scale_factor", self.conformal.scale_factor))

        self.reset()

    def reset(self) -> None:
        self.health_monitor.reset()
        self.ekf_hybrid.reset()
        self.ekf_pure.reset()

        self._window: List[Dict[str, float]] = []
        self._z_anchor: float = 0.5
        self._vz_anchor: float = 0.0
        self._dt_since_obs: float = 0.0
        self._anchor_initialized: bool = False

        # Track outage windows to trigger RTS smoothing upon recovery
        self._was_outage: bool = False
        self._outage_start_step: Optional[int] = None
        self._last_rts_patch: List[Dict[str, float]] = []

        # Live calibration tracking (when ground truth is present)
        self._cov_hits: Deque[int] = deque(maxlen=120)
        self._nees_hist: Deque[float] = deque(maxlen=120)
        self._sq_err_hybrid: Deque[float] = deque(maxlen=120)
        self._sq_err_kalman: Deque[float] = deque(maxlen=120)
        self._sq_err_ai: Deque[float] = deque(maxlen=120)

    def _update_ai_anchor(
        self,
        raw: ModalityMeasurements,
        health: Dict[str, SensorHealthState],
        hybrid_est_z: float,
        hybrid_est_vz: float,
    ) -> None:
        baro_ok = (raw.baro_alt_m is not None) and (not health["baro"].gated)
        gps_ok = (raw.gps_fix == 1 and raw.gps_alt_m is not None) and (not health["gps"].gated)
        imu_ok = (raw.az is not None) and (not health["imu"].gated)

        if not self._anchor_initialized:
            if baro_ok or gps_ok:
                self._z_anchor = float(raw.gps_alt_m if gps_ok else raw.baro_alt_m)
                self._anchor_initialized = True

        self._window.append({
            "ax": float(raw.ax or 0.0),
            "ay": float(raw.ay or 0.0),
            "az": float(raw.az or 1.0),
            "gx": float(raw.gx or 0.0),
            "gy": float(raw.gy or 0.0),
            "baro_alt": float(raw.baro_alt_m if raw.baro_alt_m is not None else self._z_anchor),
            "gps_alt": float(raw.gps_alt_m if raw.gps_alt_m is not None else self._z_anchor),
            "m_imu": 1.0 if imu_ok else 0.0,
            "m_baro": 1.0 if baro_ok else 0.0,
            "m_gps": 1.0 if gps_ok else 0.0,
        })
        if len(self._window) > 24:
            self._window.pop(0)

        if baro_ok or gps_ok:
            if baro_ok and gps_ok:
                new_z = 0.75 * float(raw.baro_alt_m - self.ekf_hybrid.x[3]) + 0.25 * float(raw.gps_alt_m)
            elif gps_ok:
                new_z = float(raw.gps_alt_m)
            else:
                new_z = float(raw.baro_alt_m - self.ekf_hybrid.x[3])
            self._vz_anchor = 0.6 * self._vz_anchor + 0.4 * ((new_z - self._z_anchor) / self.dt)
            self._z_anchor = new_z
            self._dt_since_obs = 0.0
        else:
            self._dt_since_obs += self.dt
            # Keep anchor gently synced if outage exceeds training horizon (>9s)
            if self._dt_since_obs > 9.0:
                self._z_anchor = hybrid_est_z
                self._vz_anchor = hybrid_est_vz
                self._dt_since_obs = 0.0

    def step(
        self,
        t_now: float,
        raw: ModalityMeasurements,
        truth: Optional[GroundTruthState] = None,
    ) -> Dict[str, Any]:
        # 1. Predict prior with EKF kinematics (including IMU accel) for innovation-based health check
        if self.ekf_hybrid.initialized:
            x_prior, P_prior, _ = self.ekf_hybrid.predict(raw, imu_health=None, update_attitude=False)
            z_pred = float(x_prior[0])
            p_z_pred = float(P_prior[0, 0])
            vz_pred = float(x_prior[1])
        else:
            z_pred = float(raw.gps_alt_m if (raw.gps_fix == 1 and raw.gps_alt_m is not None) else (raw.baro_alt_m or 0.5))
            p_z_pred = 4.0
            vz_pred = 0.0
        dynamic = abs(vz_pred) > 1.0

        # 2. Evaluate health of all 3 modalities (Layer 3)
        health = self.health_monitor.evaluate(
            raw=raw,
            t_now=t_now,
            z_pred=z_pred,
            p_z_pred=p_z_pred,
            vz_pred=vz_pred,
            baro_bias_est=float(self.ekf_hybrid.x[3]),
            system_is_dynamic=dynamic,
        )

        # 3. Update temporal AI context & get cross-modal prediction (Layer 2)
        self._update_ai_anchor(raw, health, float(self.ekf_hybrid.x[0]), float(self.ekf_hybrid.x[1]))
        ai_pseudo = None
        ai_details = {"z_ai": float(self.ekf_hybrid.x[0]), "std_ai": 2.0, "std_aleatoric": 1.5, "std_epistemic": 0.5}
        if self.imputer is not None and self.imputer.is_trained:
            z_ai, var_ai, ai_details = self.imputer.predict(
                self._window, self._z_anchor, self._vz_anchor, self._dt_since_obs
            )
            ai_pseudo = (z_ai, var_ai)

        # 4. Step both Pure Kalman and Hybrid SenseFusion filters (Layer 1)
        pure_res = self.ekf_pure.step(t_now=t_now, raw=raw, health=health, ai_pseudo=None)
        hybrid_res = self.ekf_hybrid.step(t_now=t_now, raw=raw, health=health, ai_pseudo=ai_pseudo)

        # Apply regime-conditional Split Conformal calibration multiplier (Layer 5)
        z_std_raw = hybrid_res["z_std"]
        active_cal = self.conformal_obs if hybrid_res["provenance"] == "OBSERVED" else self.conformal
        z_std_cal = float(active_cal.calibrate_std(z_std_raw))
        z_crit_90 = 1.64485
        ci90_low = max(0.0, hybrid_res["z_est"] - z_crit_90 * z_std_cal)
        ci90_high = hybrid_res["z_est"] + z_crit_90 * z_std_cal

        # 5. Clean Recovery & RTS Backward Smoother trigger (Layer 6)
        any_alt_down = health["baro"].gated or health["gps"].gated
        reacquiring_now = health["baro"].reacquiring or health["gps"].reacquiring
        rts_triggered = False
        rts_patch: List[Dict[str, float]] = []

        if any_alt_down and not self._was_outage:
            self._was_outage = True
            self._outage_start_step = max(0, self.ekf_hybrid.step_count - 3)
        elif not any_alt_down and self._was_outage and not reacquiring_now:
            # Sensor just finished clean recovery -> run RTS smoother over outage window!
            self._was_outage = False
            tail = (self.ekf_hybrid.step_count - (self._outage_start_step or 0)) + 4
            rts_patch = self.ekf_hybrid.run_rts_smoother(tail_window=max(10, min(tail, 120)))
            self._last_rts_patch = rts_patch
            self._outage_start_step = None
            rts_triggered = True

        # 6. Decision Under Uncertainty (Layer 7)
        if z_std_cal >= 8.0 or hybrid_res["provenance"] == "STALE":
            mission_mode = "SAFE_RECOVERY_MODE"
            decision_action = "High uncertainty: payload triggers locked, redundant telemetry active"
        elif z_std_cal >= 3.2 or hybrid_res["provenance"] == "AI-INFERRED":
            mission_mode = "CAUTIOUS_AI_BRIDGE"
            decision_action = "Operating on calibrated AI-inferred state with widened bounds"
        else:
            mission_mode = "NOMINAL_OBSERVED"
            decision_action = "All nominal autonomy & landing prognostics enabled"

        # 7. Live Calibration & Accuracy Metrics (when truth is available)
        live_metrics: Dict[str, Any] = {}
        if truth is not None:
            yt = float(truth.z_true)
            inside = 1 if (ci90_low <= yt <= ci90_high) else 0
            self._cov_hits.append(inside)
            nees_val = ((yt - hybrid_res["z_est"]) ** 2) / max(1e-4, z_std_cal ** 2)
            self._nees_hist.append(min(nees_val, 50.0))

            self._sq_err_hybrid.append((yt - hybrid_res["z_est"]) ** 2)
            self._sq_err_kalman.append((yt - pure_res["z_est"]) ** 2)
            self._sq_err_ai.append((yt - ai_details["z_ai"]) ** 2)

            live_metrics = {
                "claimed_coverage_pct": 90.0,
                "achieved_coverage_pct": round(100.0 * float(np.mean(self._cov_hits)), 1),
                "live_nees": round(float(np.mean(self._nees_hist)), 2),
                "rolling_rmse_hybrid": round(math.sqrt(float(np.mean(self._sq_err_hybrid))), 2),
                "rolling_rmse_kalman": round(math.sqrt(float(np.mean(self._sq_err_kalman))), 2),
                "rolling_rmse_ai": round(math.sqrt(float(np.mean(self._sq_err_ai))), 2),
            }

        return {
            "t": round(float(t_now), 3),
            "step": self.ekf_hybrid.step_count - 1,
            "truth": asdict(truth) if truth is not None else None,
            "raw": asdict(raw),
            "health": {k: asdict(v) for k, v in health.items()},
            "hybrid": {
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in hybrid_res.items()},
                "z_std_cal": round(z_std_cal, 3),
                "ci90_low": round(ci90_low, 3),
                "ci90_high": round(ci90_high, 3),
            },
            "pure_kalman": {
                "z_est": round(pure_res["z_est"], 3),
                "vz_est": round(pure_res["vz_est"], 3),
                "z_std": round(pure_res["z_std"], 3),
            },
            "pure_ai": ai_details,
            "rts_triggered": rts_triggered,
            "rts_patch": rts_patch,
            "decision": {
                "mode": mission_mode,
                "action": decision_action,
                "uncertainty_sigma_m": round(z_std_cal, 2),
            },
            "live_metrics": live_metrics,
        }
