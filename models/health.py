"""
Sensor Health Monitor (Layer 3) & Re-Acquisition Gate (Layer 6)
===============================================================
Monitors IMU, BARO, and GPS continuously for all 5 failure modes:
  - Dropout (missing packet / gps_fix == 0)
  - Stuck / Frozen (rolling variance collapse while system is moving)
  - Latency / Out-of-order (stale or non-advancing timestamps)
  - Noise burst (excessive rolling variance / high NIS spikes)
  - Bias drift (persistent signed innovation / high rolling NIS)

Outputs a continuous reliability score h_i in [0.0, 1.0], status label,
adaptive noise multiplier, and Mahalanobis gating flag.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Deque
import numpy as np

from data.simulator import ModalityMeasurements


@dataclass
class SensorHealthState:
    modality: str
    score: float            # 0.0 (dead) to 1.0 (healthy)
    status: str             # HEALTHY | DEGRADED | REACQUIRING | DROPPED | STUCK | LATENCY | NOISE_BURST | BIAS_DRIFT
    fault_hint: str         # Human-readable cause
    nis: float              # Latest Normalized Innovation Squared
    rolling_nis: float      # Rolling mean NIS
    r_multiplier: float     # Adaptive R inflation factor (>= 1.0)
    gated: bool             # True if measurement rejected this step
    stale_age_sec: float    # Age of last fresh sample
    reacquiring: bool       # True during post-outage trust ramp


class ModalityTracker:
    def __init__(self, modality: str, window: int = 8):
        self.modality = modality
        self.values: Deque[float] = deque(maxlen=window)
        self.innovations: Deque[float] = deque(maxlen=window)
        self.nis_hist: Deque[float] = deque(maxlen=window)
        self.last_fresh_ts: Optional[float] = None
        self.last_sensor_ts: Optional[float] = None
        self.was_down: bool = False
        self.recovery_ticks: int = 0
        self.recovery_ramp_len: int = 8
        self.smoothed_score: float = 1.0

    def reset(self) -> None:
        self.values.clear()
        self.innovations.clear()
        self.nis_hist.clear()
        self.last_fresh_ts = None
        self.last_sensor_ts = None
        self.was_down = False
        self.recovery_ticks = 0
        self.smoothed_score = 1.0


class SensorHealthMonitor:
    """Monitors reliability of IMU, BARO, and GPS streams."""

    def __init__(self, chi2_gate: float = 16.0):
        self.chi2_gate = float(chi2_gate)
        self.trackers: Dict[str, ModalityTracker] = {
            "imu": ModalityTracker("imu", window=8),
            "baro": ModalityTracker("baro", window=8),
            "gps": ModalityTracker("gps", window=8),
        }

    def reset(self) -> None:
        for tr in self.trackers.values():
            tr.reset()

    def evaluate(
        self,
        raw: ModalityMeasurements,
        t_now: float,
        z_pred: float,
        p_z_pred: float,
        vz_pred: float,
        baro_bias_est: float,
        system_is_dynamic: bool,
    ) -> Dict[str, SensorHealthState]:
        results: Dict[str, SensorHealthState] = {}
        results["imu"] = self._eval_imu(raw, t_now, vz_pred, system_is_dynamic)
        baro_dyn_r = (0.45 ** 2) + ((0.08 * abs(vz_pred)) ** 2)
        results["baro"] = self._eval_scalar(
            "baro", raw.baro_alt_m, raw.baro_ts, t_now,
            pred_val=z_pred + baro_bias_est, p_var=p_z_pred,
            nominal_r=baro_dyn_r, dynamic=system_is_dynamic,
        )
        gps_val = raw.gps_alt_m if raw.gps_fix == 1 else None
        results["gps"] = self._eval_scalar(
            "gps", gps_val, raw.gps_ts, t_now,
            pred_val=z_pred, p_var=p_z_pred,
            nominal_r=1.65 ** 2, dynamic=system_is_dynamic,
        )
        return results

    def _eval_imu(
        self,
        raw: ModalityMeasurements,
        t_now: float,
        vz_pred: float,
        dynamic: bool,
    ) -> SensorHealthState:
        tr = self.trackers["imu"]
        if raw.az is None or raw.imu_ts is None:
            tr.was_down = True
            tr.recovery_ticks = 0
            tr.smoothed_score = 0.0
            age = (t_now - tr.last_fresh_ts) if tr.last_fresh_ts is not None else 0.0
            return SensorHealthState(
                modality="imu", score=0.0, status="DROPPED",
                fault_hint="No IMU packets received", nis=0.0, rolling_nis=0.0,
                r_multiplier=1e6, gated=True, stale_age_sec=round(age, 2), reacquiring=False,
            )

        # Latency check
        if tr.last_sensor_ts is not None and (raw.imu_ts <= tr.last_sensor_ts or (t_now - raw.imu_ts) > 0.6):
            age = max(0.0, t_now - raw.imu_ts)
            score = 0.15
            tr.was_down = True
            tr.smoothed_score = score
            return SensorHealthState(
                modality="imu", score=score, status="LATENCY",
                fault_hint=f"Delayed/out-of-order IMU packet ({age:.1f}s lag)",
                nis=0.0, rolling_nis=0.0, r_multiplier=25.0, gated=True,
                stale_age_sec=round(age, 2), reacquiring=False,
            )

        tr.last_sensor_ts = raw.imu_ts
        tr.last_fresh_ts = t_now
        tr.values.append(float(raw.az))

        # Stuck check
        if len(tr.values) >= 5 and float(np.std(tr.values)) < 1e-4:
            tr.was_down = True
            tr.smoothed_score = 0.10
            return SensorHealthState(
                modality="imu", score=0.10, status="STUCK",
                fault_hint="IMU registers frozen (zero sample variance)",
                nis=0.0, rolling_nis=0.0, r_multiplier=100.0, gated=True,
                stale_age_sec=0.0, reacquiring=False,
            )

        # Innovation-like check against expected ~1g + small acceleration
        # During normal parachute descent, specific force magnitude is near 1.0g
        accel_err = abs(float(raw.az) - 1.0)
        nis = (accel_err ** 2) / (0.18 ** 2)
        tr.nis_hist.append(min(nis, 50.0))
        rolling_nis = float(np.mean(tr.nis_hist))
        val_std = float(np.std(tr.values)) if len(tr.values) >= 4 else 0.02

        status = "HEALTHY"
        hint = "Nominal 6-DOF IMU stream"
        raw_score = 1.0

        if val_std > 0.25 and abs(float(raw.gx or 0.0)) > 0.0 and rolling_nis > 4.0:
            # Check if high-frequency jitter without matching pitch oscillation
            raw_score = max(0.15, 1.0 / (1.0 + 0.22 * rolling_nis))
            status = "NOISE_BURST" if val_std > 0.35 else "BIAS_DRIFT"
            hint = f"Anomalous IMU residual (rolling NIS={rolling_nis:.1f})"
        elif rolling_nis > 5.0 and len(tr.values) >= 5 and abs(float(np.mean(tr.values)) - 1.0) > 0.25 and not dynamic:
            raw_score = 0.35
            status = "BIAS_DRIFT"
            hint = "Sustained accelerometer bias offset"

        # Clean recovery trust ramp
        reacquiring = False
        if tr.was_down:
            tr.recovery_ticks += 1
            ramp = min(1.0, tr.recovery_ticks / tr.recovery_ramp_len)
            if ramp < 1.0:
                reacquiring = True
                raw_score = min(raw_score, 0.25 + 0.75 * ramp)
                status = "REACQUIRING"
                hint = f"Ramping IMU trust ({tr.recovery_ticks}/{tr.recovery_ramp_len})"
            else:
                tr.was_down = False

        tr.smoothed_score = 0.6 * tr.smoothed_score + 0.4 * raw_score
        score = round(float(np.clip(tr.smoothed_score, 0.0, 1.0)), 3)
        gated = score < 0.22
        r_mult = 1.0 / max(score ** 2, 0.02)

        return SensorHealthState(
            modality="imu", score=score, status=status, fault_hint=hint,
            nis=round(nis, 2), rolling_nis=round(rolling_nis, 2),
            r_multiplier=round(r_mult, 2), gated=gated,
            stale_age_sec=0.0, reacquiring=reacquiring,
        )

    def _eval_scalar(
        self,
        modality: str,
        val: Optional[float],
        sensor_ts: Optional[float],
        t_now: float,
        pred_val: float,
        p_var: float,
        nominal_r: float,
        dynamic: bool,
    ) -> SensorHealthState:
        tr = self.trackers[modality]
        if val is None or sensor_ts is None:
            tr.was_down = True
            tr.recovery_ticks = 0
            tr.smoothed_score = 0.0
            age = (t_now - tr.last_fresh_ts) if tr.last_fresh_ts is not None else 0.0
            return SensorHealthState(
                modality=modality, score=0.0, status="DROPPED",
                fault_hint=f"No {modality.upper()} packets received",
                nis=0.0, rolling_nis=0.0, r_multiplier=1e6, gated=True,
                stale_age_sec=round(age, 2), reacquiring=False,
            )

        # Latency / non-advancing timestamp check
        if tr.last_sensor_ts is not None and (sensor_ts <= tr.last_sensor_ts or (t_now - sensor_ts) > 0.6):
            age = max(0.0, t_now - sensor_ts)
            tr.was_down = True
            tr.smoothed_score = 0.15
            return SensorHealthState(
                modality=modality, score=0.15, status="LATENCY",
                fault_hint=f"Stale/delayed {modality.upper()} packet ({age:.1f}s lag)",
                nis=0.0, rolling_nis=0.0, r_multiplier=30.0, gated=True,
                stale_age_sec=round(age, 2), reacquiring=False,
            )

        tr.last_sensor_ts = sensor_ts
        tr.last_fresh_ts = t_now
        tr.values.append(float(val))

        # Stuck/frozen detection: zero variance across last 5 samples while altitude is changing or noisy
        if len(tr.values) >= 5 and float(np.std(tr.values)) < 1e-4:
            tr.was_down = True
            tr.smoothed_score = 0.08
            return SensorHealthState(
                modality=modality, score=0.08, status="STUCK",
                fault_hint=f"{modality.upper()} output frozen at {val:.2f}m",
                nis=0.0, rolling_nis=0.0, r_multiplier=100.0, gated=True,
                stale_age_sec=0.0, reacquiring=False,
            )

        # Innovation & NIS test
        innov = float(val) - float(pred_val)
        s_var = max(1e-3, float(p_var) + float(nominal_r))
        nis = (innov ** 2) / s_var
        tr.innovations.append(innov)
        tr.nis_hist.append(min(nis, 100.0))

        rolling_nis = float(np.mean(tr.nis_hist))
        mean_innov = float(np.mean(tr.innovations)) if len(tr.innovations) >= 4 else innov
        std_innov = float(np.std(tr.innovations)) if len(tr.innovations) >= 4 else 0.0

        status = "HEALTHY"
        hint = f"Nominal {modality.upper()} stream"
        raw_score = 1.0
        gated = False

        # Distinguish Bias Drift vs Noise Burst using signed mean innovation vs innovation std
        if nis > self.chi2_gate or rolling_nis > 3.5:
            raw_score = float(np.clip(1.0 / (1.0 + 0.25 * max(rolling_nis - 1.5, nis * 0.25)), 0.05, 0.85))
            if abs(mean_innov) > 1.8 * max(1.0, std_innov) and len(tr.innovations) >= 4:
                status = "BIAS_DRIFT"
                hint = f"Sustained {modality.upper()} bias drift ({mean_innov:+.2f}m)"
            else:
                status = "NOISE_BURST"
                hint = f"High {modality.upper()} variance / NIS={nis:.1f}"
            if nis > self.chi2_gate * 1.6:
                gated = True

        # Post-outage re-acquisition gate & trust ramp
        reacquiring = False
        if tr.was_down:
            tr.recovery_ticks += 1
            if tr.recovery_ticks <= 2 and nis > self.chi2_gate:
                # Reject initial post-outage jump!
                gated = True
                reacquiring = True
                raw_score = 0.20
                status = "REACQUIRING"
                hint = f"Gated post-outage {modality.upper()} jump ({innov:+.1f}m)"
            elif tr.recovery_ticks <= tr.recovery_ramp_len:
                reacquiring = True
                ramp = tr.recovery_ticks / tr.recovery_ramp_len
                raw_score = min(raw_score, 0.25 + 0.75 * ramp)
                status = "REACQUIRING"
                hint = f"Recalibrating {modality.upper()} ({tr.recovery_ticks}/{tr.recovery_ramp_len})"
            else:
                tr.was_down = False

        tr.smoothed_score = 0.55 * tr.smoothed_score + 0.45 * raw_score
        score = round(float(np.clip(tr.smoothed_score, 0.0, 1.0)), 3)
        if score < 0.18:
            gated = True
        r_mult = 1.0 / max(score ** 2, 0.02)

        return SensorHealthState(
            modality=modality, score=score, status=status, fault_hint=hint,
            nis=round(nis, 2), rolling_nis=round(rolling_nis, 2),
            r_multiplier=round(r_mult, 2), gated=gated,
            stale_age_sec=0.0, reacquiring=reacquiring,
        )
