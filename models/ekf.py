"""
Principled State-Space EKF + RTS Smoother (Layers 1, 4, 6)
==========================================================
State vector: x = [z, v_z, b_imu, b_baro]^T
  - z      : Altitude AGL (m)
  - v_z    : Vertical velocity (m/s)
  - b_imu  : Vertical accelerometer bias (m/s^2)
  - b_baro : Barometric Venturi/thermal altitude bias (m)

Key properties:
  1. Missing-data native: skipped sensor updates let covariance P grow honestly.
  2. Multi-modal fusion: IMU drives prediction; Baro, GPS, and AI pseudo-obs update state.
  3. Adaptive R: degraded sensors are down-weighted continuously via health scores.
  4. RTS Backward Smoother: retroactively refines past outage windows when sensors return.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

from data.simulator import G_ACCEL, ModalityMeasurements
from models.health import SensorHealthState


@dataclass
class EKFStepRecord:
    step: int
    t: float
    x_pred: np.ndarray
    P_pred: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray
    F: np.ndarray


class CanSatSenseEKF:
    """
    4-state Extended Kalman Filter with optional AI pseudo-measurement fusion
    and Rauch-Tung-Striebel (RTS) backward smoother.
    """

    def __init__(self, dt: float = 0.2, enable_bias_states: bool = True):
        self.dt = float(dt)
        self.enable_bias_states = enable_bias_states
        self.reset()

    def reset(self, z0: float = 0.5) -> None:
        self.x = np.array([float(z0), 0.0, 0.0, 0.0], dtype=float)
        self.P = np.diag([2.0, 1.0, 0.15, 1.5]).astype(float)
        self.pitch_deg = 0.0
        self.roll_deg = 0.0
        self.initialized = False
        self.history: List[EKFStepRecord] = []
        self.step_count = 0

    def _compute_earth_az(
        self, raw: ModalityMeasurements, imu_ok: bool, update_attitude: bool = True
    ) -> Tuple[float, bool]:
        """Project body-frame acceleration onto vertical axis using complementary attitude."""
        if not imu_ok or raw.ax is None or raw.ay is None or raw.az is None:
            return 0.0, False

        ax, ay, az = float(raw.ax), float(raw.ay), float(raw.az)
        gx = float(raw.gx or 0.0)
        gy = float(raw.gy or 0.0)

        acc_pitch = math.degrees(math.atan2(ay, az))
        acc_roll = math.degrees(math.atan2(-ax, math.sqrt(ay * ay + az * az)))
        alpha = 0.90
        pitch_next = alpha * (self.pitch_deg + gx * self.dt) + (1.0 - alpha) * acc_pitch
        roll_next = alpha * (self.roll_deg + gy * self.dt) + (1.0 - alpha) * acc_roll
        if update_attitude:
            self.pitch_deg = pitch_next
            self.roll_deg = roll_next

        p_rad = math.radians(pitch_next)
        r_rad = math.radians(roll_next)
        a_vert_g = -ax * math.sin(r_rad) + ay * math.sin(p_rad) * math.cos(r_rad) + az * math.cos(p_rad) * math.cos(r_rad)
        a_net_mps2 = (a_vert_g - 1.0) * G_ACCEL
        return float(np.clip(a_net_mps2, -35.0, 35.0)), True

    def predict(
        self,
        raw: ModalityMeasurements,
        imu_health: Optional[SensorHealthState] = None,
        update_attitude: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt = self.dt
        imu_ok = (
            raw.az is not None
            and (imu_health is None or (not imu_health.gated and imu_health.score >= 0.25))
        )
        u_az, has_u = self._compute_earth_az(raw, imu_ok, update_attitude=update_attitude)

        # State transition matrix F
        F = np.eye(4, dtype=float)
        F[0, 1] = dt
        if has_u:
            F[0, 2] = -0.5 * dt * dt
            F[1, 2] = -dt

        # Predict state
        x_pred = self.x.copy()
        if has_u:
            a_corr = u_az - x_pred[2]
            x_pred[0] = self.x[0] + self.x[1] * dt + 0.5 * a_corr * dt * dt
            x_pred[1] = self.x[1] + a_corr * dt
        else:
            # Missing IMU: constant-velocity propagation with higher process uncertainty
            x_pred[0] = self.x[0] + self.x[1] * dt

        # Process noise Q: grows substantially when IMU is degraded/missing
        q_acc = 0.45 if has_u else 4.5
        if imu_health is not None and has_u and imu_health.score < 0.85:
            q_acc *= 1.0 / max(imu_health.score, 0.2)

        Q = np.zeros((4, 4), dtype=float)
        Q[0, 0] = 0.25 * (dt ** 4) * q_acc
        Q[0, 1] = Q[1, 0] = 0.5 * (dt ** 3) * q_acc
        Q[1, 1] = (dt ** 2) * q_acc
        Q[2, 2] = 1e-3 * dt
        Q[3, 3] = 0.25 * dt  # Track Venturi aerodynamic & thermal baro drift

        P_pred = F @ self.P @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)
        return x_pred, P_pred, F

    def _scalar_update(
        self,
        x: np.ndarray,
        P: np.ndarray,
        z_meas: float,
        H: np.ndarray,
        r_var: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        y = float(z_meas) - float(H @ x)
        HP = H @ P
        S = float(HP @ H.T) + float(r_var)
        if S <= 1e-9:
            return x, P
        K = (P @ H.T) / S  # shape (4,)
        x_new = x + K * y
        I_KH = np.eye(4) - np.outer(K, H)
        # Joseph form for guaranteed numerical symmetry & PSD
        P_new = I_KH @ P @ I_KH.T + np.outer(K, K) * float(r_var)
        P_new = 0.5 * (P_new + P_new.T)
        return x_new, P_new

    def step(
        self,
        t_now: float,
        raw: ModalityMeasurements,
        health: Dict[str, SensorHealthState],
        ai_pseudo: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Execute one predict + available-sensor update cycle.
        ai_pseudo: optional (z_ai_mean, z_ai_var) from cross-modal ML imputer.
        """
        if not self.initialized:
            init_z = raw.gps_alt_m if (raw.gps_fix == 1 and raw.gps_alt_m is not None) else (raw.baro_alt_m or 0.5)
            self.x[0] = float(init_z)
            self.initialized = True

        x_pred, P_pred, F = self.predict(raw, health.get("imu"))
        x_upd = x_pred.copy()
        P_upd = P_pred.copy()

        used_obs = []
        used_ai = False

        # 1. Barometer measurement update (if healthy / not gated)
        baro_h = health["baro"]
        if raw.baro_alt_m is not None and not baro_h.gated:
            r_baro = (0.45 ** 2) * baro_h.r_multiplier
            H_baro = np.array([1.0, 0.0, 0.0, 1.0], dtype=float)
            x_upd, P_upd = self._scalar_update(x_upd, P_upd, raw.baro_alt_m, H_baro, r_baro)
            used_obs.append("baro")

        # 2. GPS measurement update (if healthy / not gated)
        gps_h = health["gps"]
        if raw.gps_fix == 1 and raw.gps_alt_m is not None and not gps_h.gated:
            # If reacquiring, rapidly absorb initial offset into baro bias or gate smoothly
            r_gps = (1.65 ** 2) * gps_h.r_multiplier
            H_gps = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            x_upd, P_upd = self._scalar_update(x_upd, P_upd, raw.gps_alt_m, H_gps, r_gps)
            used_obs.append("gps")

        # 3. Hybrid AI pseudo-measurement update (fuses AI Venturi/cross-modal correction)
        need_ai = ("baro" not in used_obs) or ("gps" not in used_obs)
        if ai_pseudo is not None and (need_ai or "gps" not in used_obs):
            z_ai, var_ai = ai_pseudo
            if np.isfinite(z_ai) and np.isfinite(var_ai):
                r_ai = float(np.clip(var_ai, 0.35, 120.0))
                if len(used_obs) == 0:
                    # Dual altimetry blackout: blend AI prediction conservatively with IMU propagation
                    r_ai *= 3.0
                else:
                    # One altimeter alive: AI supplies cross-modal bias-corrected pseudo-GPS/baro
                    r_ai *= 1.4
                H_ai = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                x_upd, P_upd = self._scalar_update(x_upd, P_upd, float(z_ai), H_ai, r_ai)
                used_ai = True

        # Keep altitude physically non-negative near ground
        x_upd[0] = max(0.0, float(x_upd[0]))

        self.x = x_upd
        self.P = P_upd
        self.history.append(EKFStepRecord(
            step=self.step_count,
            t=float(t_now),
            x_pred=x_pred.copy(),
            P_pred=P_pred.copy(),
            x_filt=x_upd.copy(),
            P_filt=P_upd.copy(),
            F=F.copy(),
        ))
        self.step_count += 1

        # Determine provenance tag (Layer 4)
        imu_ok = not health["imu"].gated
        if len(used_obs) >= 1 and ("gps" in used_obs or "baro" in used_obs) and not used_ai:
            provenance = "OBSERVED"
        elif used_ai or imu_ok or len(used_obs) > 0:
            provenance = "AI-INFERRED" if used_ai else ("OBSERVED" if len(used_obs) > 0 else "AI-INFERRED")
        else:
            provenance = "STALE"

        # If all 3 modalities are dead/gated and no AI pseudo-obs, explicitly mark AI-INFERRED/STALE
        if len(used_obs) == 0 and not used_ai:
            provenance = "STALE" if not imu_ok else "AI-INFERRED"

        z_std = math.sqrt(max(1e-6, float(self.P[0, 0])))
        vz_std = math.sqrt(max(1e-6, float(self.P[1, 1])))

        return {
            "z_est": float(self.x[0]),
            "vz_est": float(self.x[1]),
            "b_imu": float(self.x[2]),
            "b_baro": float(self.x[3]),
            "z_std": z_std,
            "vz_std": vz_std,
            "pitch_deg": round(self.pitch_deg, 2),
            "roll_deg": round(self.roll_deg, 2),
            "provenance": provenance,
            "used_obs": used_obs,
            "used_ai": used_ai,
        }

    def run_rts_smoother(self, tail_window: Optional[int] = None) -> List[Dict[str, float]]:
        """
        Rauch-Tung-Striebel (RTS) backward pass over recorded filter states.
        Retroactively reduces outage uncertainty & corrects trajectory drift
        once sensors return.
        """
        n = len(self.history)
        if n < 2:
            return []

        start_idx = max(0, n - tail_window) if tail_window is not None else 0
        recs = self.history[start_idx:]
        m = len(recs)

        x_s = [r.x_filt.copy() for r in recs]
        P_s = [r.P_filt.copy() for r in recs]

        for k in range(m - 2, -1, -1):
            P_next_pred = recs[k + 1].P_pred
            F_next = recs[k + 1].F
            try:
                C_k = recs[k].P_filt @ F_next.T @ np.linalg.inv(P_next_pred + 1e-9 * np.eye(4))
            except np.linalg.LinAlgError:
                C_k = recs[k].P_filt @ F_next.T @ np.linalg.pinv(P_next_pred)

            x_s[k] = recs[k].x_filt + C_k @ (x_s[k + 1] - recs[k + 1].x_pred)
            P_s[k] = recs[k].P_filt + C_k @ (P_s[k + 1] - P_next_pred) @ C_k.T
            P_s[k] = 0.5 * (P_s[k] + P_s[k].T)
            x_s[k][0] = max(0.0, float(x_s[k][0]))

        return [
            {
                "step": recs[i].step,
                "t": recs[i].t,
                "z_rts": round(float(x_s[i][0]), 3),
                "vz_rts": round(float(x_s[i][1]), 3),
                "z_std_rts": round(math.sqrt(max(1e-6, float(P_s[i][0, 0]))), 3),
            }
            for i in range(m)
        ]
