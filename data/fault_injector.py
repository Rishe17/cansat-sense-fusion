"""
Modality Fault Injector
=======================
Injects 5 realistic failure modes independently into IMU, BARO, or GPS:
  - none        : healthy physical measurement
  - dropout     : missing packets / null observations
  - noise_burst : sudden variance explosion (e.g., wind-gust pitot spike)
  - bias_drift  : slow accumulating offset (sneaky thermal or gyro drift)
  - stuck       : frozen last-known value (plausible-looking stale hold)
  - latency     : delayed / out-of-order packets from ring buffer

Also tracks transition from fault -> none to optionally inject realistic
post-recovery initial offset so re-acquisition gating can be demonstrated.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Deque
import copy
import numpy as np

from data.simulator import ModalityMeasurements


VALID_MODES = ("none", "dropout", "noise_burst", "bias_drift", "stuck", "latency")
MODALITIES = ("imu", "baro", "gps")


@dataclass
class ModalityFaultSpec:
    mode: str = "none"
    severity: float = 1.0
    started_at_t: float = 0.0
    # Internal state
    drift_accum: float = 0.0
    stuck_snapshot: Optional[Dict[str, Any]] = None
    return_bias_remaining: float = 0.0
    return_bias_value: float = 0.0


class FaultInjector:
    """Stateful fault injector for the 3 CanSat sensor modalities."""

    def __init__(self, seed: int = 777, latency_steps: int = 10):
        self.rng = np.random.default_rng(seed)
        self.latency_steps = max(2, int(latency_steps))
        self.specs: Dict[str, ModalityFaultSpec] = {m: ModalityFaultSpec() for m in MODALITIES}
        self._history: Dict[str, Deque[Dict[str, Any]]] = {
            m: deque(maxlen=self.latency_steps + 2) for m in MODALITIES
        }

    def reset(self) -> None:
        self.specs = {m: ModalityFaultSpec() for m in MODALITIES}
        for q in self._history.values():
            q.clear()

    def set_fault(
        self,
        modality: str,
        mode: str,
        severity: float = 1.0,
        t_now: float = 0.0,
        inject_return_bias: bool = True,
    ) -> Dict[str, Any]:
        modality = modality.lower()
        mode = mode.lower()
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality: {modality}")
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown fault mode: {mode}")

        prev = self.specs[modality]
        if prev.mode != "none" and mode == "none" and inject_return_bias:
            # Simulate realistic post-outage return bias / re-lock transient
            bias = 6.5 if modality in ("gps", "baro") else 0.45
            self.specs[modality] = ModalityFaultSpec(
                mode="none",
                severity=1.0,
                started_at_t=t_now,
                return_bias_remaining=2.0,
                return_bias_value=bias,
            )
        else:
            self.specs[modality] = ModalityFaultSpec(
                mode=mode,
                severity=max(0.2, float(severity)),
                started_at_t=t_now,
                stuck_snapshot=prev.stuck_snapshot if mode == "stuck" else None,
            )
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            m: {
                "mode": s.mode,
                "severity": s.severity,
                "started_at_t": round(s.started_at_t, 2),
                "drift_accum": round(s.drift_accum, 3),
            }
            for m, s in self.specs.items()
        }

    def apply(self, raw: ModalityMeasurements, t_now: float, dt: float = 0.2) -> ModalityMeasurements:
        out = copy.copy(raw)

        # Save healthy snapshots for latency buffer
        self._history["imu"].append({
            "ax": raw.ax, "ay": raw.ay, "az": raw.az,
            "gx": raw.gx, "gy": raw.gy, "gz": raw.gz, "imu_ts": raw.imu_ts,
        })
        self._history["baro"].append({
            "pressure_hpa": raw.pressure_hpa, "temp_c": raw.temp_c,
            "baro_alt_m": raw.baro_alt_m, "baro_ts": raw.baro_ts,
        })
        self._history["gps"].append({
            "lat": raw.lat, "lon": raw.lon, "gps_alt_m": raw.gps_alt_m,
            "gps_fix": raw.gps_fix, "gps_ts": raw.gps_ts,
        })

        out = self._apply_imu(out, dt)
        out = self._apply_baro(out, dt)
        out = self._apply_gps(out, dt)
        return out

    def _apply_imu(self, out: ModalityMeasurements, dt: float) -> ModalityMeasurements:
        s = self.specs["imu"]
        if s.mode == "none":
            if s.return_bias_remaining > 0:
                s.return_bias_remaining = max(0.0, s.return_bias_remaining - dt)
                if out.az is not None:
                    out.az += s.return_bias_value * (s.return_bias_remaining / 2.0)
            return out

        if s.mode == "dropout":
            out.ax = out.ay = out.az = out.gx = out.gy = out.gz = None
            out.imu_ts = None
        elif s.mode == "noise_burst":
            k = 14.0 * s.severity
            if out.az is not None:
                out.ax += float(self.rng.normal(0.0, 0.04 * k))
                out.ay += float(self.rng.normal(0.0, 0.04 * k))
                out.az += float(self.rng.normal(0.0, 0.08 * k))
                out.gx += float(self.rng.normal(0.0, 4.0 * k))
                out.gy += float(self.rng.normal(0.0, 4.0 * k))
        elif s.mode == "bias_drift":
            s.drift_accum += 0.12 * s.severity * dt
            if out.az is not None:
                out.az += s.drift_accum
                out.gx += s.drift_accum * 18.0
        elif s.mode == "stuck":
            if s.stuck_snapshot is None:
                s.stuck_snapshot = {
                    "ax": out.ax, "ay": out.ay, "az": out.az,
                    "gx": out.gx, "gy": out.gy, "gz": out.gz,
                }
            for k, v in s.stuck_snapshot.items():
                setattr(out, k, v)
        elif s.mode == "latency":
            buf = self._history["imu"]
            delayed = buf[0] if len(buf) > 1 else buf[-1]
            for k, v in delayed.items():
                setattr(out, k, v)
        return out

    def _apply_baro(self, out: ModalityMeasurements, dt: float) -> ModalityMeasurements:
        s = self.specs["baro"]
        if s.mode == "none":
            if s.return_bias_remaining > 0 and out.baro_alt_m is not None:
                s.return_bias_remaining = max(0.0, s.return_bias_remaining - dt)
                out.baro_alt_m += s.return_bias_value * (s.return_bias_remaining / 2.0)
            return out

        if s.mode == "dropout":
            out.pressure_hpa = out.temp_c = out.baro_alt_m = None
            out.baro_ts = None
        elif s.mode == "noise_burst":
            k = 14.0 * s.severity
            if out.baro_alt_m is not None:
                out.baro_alt_m += float(self.rng.normal(0.0, 0.9 * k))
                out.pressure_hpa -= float(self.rng.normal(0.0, 0.11 * k))
        elif s.mode == "bias_drift":
            s.drift_accum += 1.65 * s.severity * dt
            if out.baro_alt_m is not None:
                out.baro_alt_m += s.drift_accum
        elif s.mode == "stuck":
            if s.stuck_snapshot is None:
                s.stuck_snapshot = {
                    "pressure_hpa": out.pressure_hpa,
                    "temp_c": out.temp_c,
                    "baro_alt_m": out.baro_alt_m,
                }
            for k, v in s.stuck_snapshot.items():
                setattr(out, k, v)
        elif s.mode == "latency":
            buf = self._history["baro"]
            delayed = buf[0] if len(buf) > 1 else buf[-1]
            for k, v in delayed.items():
                setattr(out, k, v)
        return out

    def _apply_gps(self, out: ModalityMeasurements, dt: float) -> ModalityMeasurements:
        s = self.specs["gps"]
        if s.mode == "none":
            if s.return_bias_remaining > 0 and out.gps_alt_m is not None:
                s.return_bias_remaining = max(0.0, s.return_bias_remaining - dt)
                out.gps_alt_m += s.return_bias_value * (s.return_bias_remaining / 2.0)
            return out

        if s.mode == "dropout":
            out.lat = out.lon = out.gps_alt_m = None
            out.gps_fix = 0
            out.gps_ts = None
        elif s.mode == "noise_burst":
            k = 12.0 * s.severity
            if out.gps_alt_m is not None:
                out.gps_alt_m += float(self.rng.normal(0.0, 2.2 * k))
                out.lat += float(self.rng.normal(0.0, 2e-4 * k))
        elif s.mode == "bias_drift":
            s.drift_accum += 2.2 * s.severity * dt
            if out.gps_alt_m is not None:
                out.gps_alt_m += s.drift_accum
        elif s.mode == "stuck":
            if s.stuck_snapshot is None:
                s.stuck_snapshot = {
                    "lat": out.lat, "lon": out.lon,
                    "gps_alt_m": out.gps_alt_m, "gps_fix": out.gps_fix,
                }
            for k, v in s.stuck_snapshot.items():
                setattr(out, k, v)
        elif s.mode == "latency":
            buf = self._history["gps"]
            delayed = buf[0] if len(buf) > 1 else buf[-1]
            for k, v in delayed.items():
                setattr(out, k, v)
        return out
