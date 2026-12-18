"""
CanSat Physics Simulator (Ground Truth + 3 Physical Modalities)
================================================================
Simulates a 350g CanSat ascent/apogee/parachute-descent flight calibrated to
empirical noise floors measured from real MPU6050 + BMP280 + NEO-6M hardware
in Maneet-Bhuyan/Cansat (baro sigma ~0.42m, accel sigma ~0.011g, gyro ~1.1 deg/s).

Produces ground-truth kinematics alongside three distinct sensor modalities:
  1. IMU  (MPU6050): ax, ay, az [g], gx, gy, gz [deg/s]
  2. BARO (BMP280):  pressure [hPa], temp [C], baro_alt [m]
  3. GPS  (NEO-6M):  lat [deg], lon [deg], gps_alt [m], gps_fix [0/1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List
import numpy as np


G_ACCEL = 9.80665
DEFAULT_DT = 0.2  # 5 Hz real-time telemetry rate


@dataclass
class GroundTruthState:
    step: int
    t: float
    z_true: float
    vz_true: float
    az_net_mps2: float
    pitch_true: float
    roll_true: float
    phase: str
    lat_true: float
    lon_true: float


@dataclass
class ModalityMeasurements:
    # IMU (MPU6050)
    ax: Optional[float]
    ay: Optional[float]
    az: Optional[float]
    gx: Optional[float]
    gy: Optional[float]
    gz: Optional[float]
    imu_ts: Optional[float]
    # BARO (BMP280)
    pressure_hpa: Optional[float]
    temp_c: Optional[float]
    baro_alt_m: Optional[float]
    baro_ts: Optional[float]
    # GPS (NEO-6M)
    lat: Optional[float]
    lon: Optional[float]
    gps_alt_m: Optional[float]
    gps_fix: int
    gps_ts: Optional[float]


@dataclass
class SimFrame:
    truth: GroundTruthState
    raw: ModalityMeasurements

    def to_dict(self) -> Dict[str, Any]:
        return {"truth": asdict(self.truth), "raw": asdict(self.raw)}


def hypsometric_pressure_hpa(alt_m: float, p0: float = 1013.25) -> float:
    alt_clamped = max(-50.0, min(alt_m, 10000.0))
    return float(p0 * ((1.0 - (0.0065 * alt_clamped) / 288.15) ** 5.255))


class CanSatFlightSimulator:
    """
    Continuous-step CanSat ascent-apogee-descent physics simulator.
    Supports deterministic seeding for reproducible benchmarks and live streaming.
    """

    def __init__(
        self,
        dt: float = DEFAULT_DT,
        apogee_m: float = 420.0,
        ascent_v: float = 12.0,
        terminal_v: float = -6.5,
        seed: int = 42,
        scenario: str = "nominal",
    ):
        self.dt = float(dt)
        self.apogee_m = float(apogee_m)
        self.ascent_v = float(ascent_v)
        self.terminal_v = float(terminal_v)
        self.seed = int(seed)
        self.scenario = scenario
        self.rng = np.random.default_rng(self.seed)

        # Calibrated noise floors (matching real Cognitive CanSat bench data)
        self.sigma_baro_m = 0.45
        self.sigma_gps_m = 1.65
        self.sigma_accel_g = 0.015
        self.sigma_gyro_dps = 1.15
        self.sigma_temp_c = 0.165
        self.cp_venturi = 0.48

        self.reset(seed=seed, scenario=scenario)

    def reset(self, seed: Optional[int] = None, scenario: Optional[str] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        if scenario is not None:
            self.scenario = scenario
        self.rng = np.random.default_rng(self.seed)

        self.step_idx = 0
        self.t = 0.0
        self.z = 0.5
        self.vz = 0.0
        self.prev_vz = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.prev_pitch = 0.0
        self.prev_roll = 0.0
        self.lat = 12.971600
        self.lon = 77.594600
        self.phase = "PAD_IDLE"
        self._apogee_reached = False
        self._chute_open = False
        self._touchdown = False
        self._pad_hold_sec = 4.0
        self._ascent_end_t = self._pad_hold_sec + (self.apogee_m / max(1.0, self.ascent_v))

        # Scenario-specific aerodynamic parameters
        self._gust_amp = 0.45 if self.scenario == "wind_shear" else 0.14
        self._pendulum_amp = 22.0 if self.scenario == "pendulum_resonance" else 9.0
        self._freefall_delay = 5.0 if self.scenario == "delayed_chute" else 0.0

    def step(self) -> SimFrame:
        t = self.t
        dt = self.dt

        # 1. Ground-truth flight kinematics
        if self._touchdown:
            self.phase = "TOUCHDOWN"
            target_vz = 0.0
            self.vz = 0.0
            self.z = 0.25
            self.pitch = 0.5 * math.sin(0.5 * t)
            self.roll = 0.5 * math.cos(0.5 * t)
        elif t < self._pad_hold_sec:
            self.phase = "PAD_IDLE"
            self.vz = 0.0
            self.z = 0.5
            self.pitch = 0.3 * math.sin(t)
            self.roll = 0.3 * math.cos(t)
        elif not self._apogee_reached:
            self.phase = "ASCENT"
            # Smooth ascent up to apogee
            rem = max(0.0, self._ascent_end_t - t)
            if rem > 2.5:
                target_vz = self.ascent_v + 0.6 * math.sin(0.5 * t)
            else:
                target_vz = self.ascent_v * (rem / 2.5)
            self.vz = 0.75 * self.vz + 0.25 * target_vz
            self.z += self.vz * dt
            self.pitch = 3.5 * math.sin(0.8 * t)
            self.roll = 3.0 * math.cos(0.7 * t)
            if t >= self._ascent_end_t or (self.vz <= 0.1 and self.z > 20.0):
                self._apogee_reached = True
                self._apogee_t = t
                self.phase = "APOGEE_BURST"
        else:
            tau = t - self._apogee_t
            if tau < 1.6 + self._freefall_delay:
                # Ballistic transition / ejection tumble before canopy inflation
                self.phase = "APOGEE_BURST"
                target_vz = max(-24.0, -G_ACCEL * tau * 0.75)
                self.vz = 0.85 * self.vz + 0.15 * target_vz
                self.pitch = 38.0 * math.sin(3.4 * tau)
                self.roll = 32.0 * math.cos(2.9 * tau)
            else:
                self._chute_open = True
                self.phase = "PARACHUTE_DESCENT"
                gust = self._gust_amp * (math.sin(1.3 * t) + 0.5 * math.cos(2.7 * t))
                target_vz = self.terminal_v + gust
                self.vz = 0.82 * self.vz + 0.18 * target_vz
                self.pitch = self._pendulum_amp * math.sin(1.85 * tau)
                self.roll = (self._pendulum_amp * 0.85) * math.cos(1.65 * tau)

            self.z += self.vz * dt
            if self.z <= 0.25:
                self.z = 0.25
                self.vz = 0.0
                self._touchdown = True
                self.phase = "TOUCHDOWN"

        # Horizontal wind drift
        wind_n = 0.000018 if self.scenario == "wind_shear" else 0.000007
        wind_e = 0.000012 if self.scenario == "wind_shear" else 0.000005
        if self.phase in ("ASCENT", "APOGEE_BURST", "PARACHUTE_DESCENT"):
            self.lat += wind_n * dt * (1.0 + 0.2 * math.sin(0.4 * t))
            self.lon += wind_e * dt * (1.0 + 0.2 * math.cos(0.3 * t))

        az_net = (self.vz - self.prev_vz) / dt
        pitch_rate = (self.pitch - self.prev_pitch) / dt
        roll_rate = (self.roll - self.prev_roll) / dt

        self.prev_vz = self.vz
        self.prev_pitch = self.pitch
        self.prev_roll = self.roll

        truth = GroundTruthState(
            step=self.step_idx,
            t=round(t, 3),
            z_true=round(self.z, 4),
            vz_true=round(self.vz, 4),
            az_net_mps2=round(az_net, 4),
            pitch_true=round(self.pitch, 3),
            roll_true=round(self.roll, 3),
            phase=self.phase,
            lat_true=round(self.lat, 7),
            lon_true=round(self.lon, 7),
        )

        # 2. Generate 3 physical sensor modalities from truth
        p_rad = math.radians(self.pitch)
        r_rad = math.radians(self.roll)
        # Specific force in body frame (1g gravity + vertical acceleration)
        specific_z_g = (G_ACCEL + az_net) / G_ACCEL
        ax_true = -specific_z_g * math.sin(r_rad)
        ay_true = specific_z_g * math.sin(p_rad) * math.cos(r_rad)
        az_true = specific_z_g * math.cos(p_rad) * math.cos(r_rad)

        ax = float(ax_true + self.rng.normal(0.0, self.sigma_accel_g))
        ay = float(ay_true + self.rng.normal(0.0, self.sigma_accel_g))
        az = float(az_true + self.rng.normal(0.0, self.sigma_accel_g))
        gx = float(pitch_rate + self.rng.normal(0.0, self.sigma_gyro_dps))
        gy = float(roll_rate + self.rng.normal(0.0, self.sigma_gyro_dps))
        gz = float(8.0 * math.sin(0.5 * t) + self.rng.normal(0.0, self.sigma_gyro_dps))

        # Barometric altitude with aerodynamic Venturi pressure depression
        tilt_sin = min(1.0, math.hypot(ax_true, ay_true) / max(0.2, math.sqrt(ax_true**2 + ay_true**2 + az_true**2)))
        venturi_bias = min(12.0, self.cp_venturi * (1.0 + 0.30 * tilt_sin) * (self.vz ** 2) / G_ACCEL)
        baro_alt = float(self.z + venturi_bias + self.rng.normal(0.0, self.sigma_baro_m))
        temp_c = float(26.0 - 0.0065 * self.z + self.rng.normal(0.0, self.sigma_temp_c))
        press_hpa = float(hypsometric_pressure_hpa(baro_alt) + self.rng.normal(0.0, 0.06))

        # GPS reading (slightly lower rate / higher noise)
        gps_alt = float(self.z + self.rng.normal(0.0, self.sigma_gps_m))
        lat_meas = float(self.lat + self.rng.normal(0.0, 1.2e-5))
        lon_meas = float(self.lon + self.rng.normal(0.0, 1.2e-5))

        raw = ModalityMeasurements(
            ax=round(ax, 4), ay=round(ay, 4), az=round(az, 4),
            gx=round(gx, 3), gy=round(gy, 3), gz=round(gz, 3),
            imu_ts=round(t, 3),
            pressure_hpa=round(press_hpa, 3),
            temp_c=round(temp_c, 2),
            baro_alt_m=round(baro_alt, 3),
            baro_ts=round(t, 3),
            lat=round(lat_meas, 7),
            lon=round(lon_meas, 7),
            gps_alt_m=round(gps_alt, 3),
            gps_fix=1,
            gps_ts=round(t, 3),
        )

        self.step_idx += 1
        self.t += dt
        return SimFrame(truth=truth, raw=raw)

    def generate_trajectory(self, max_steps: int = 500) -> List[SimFrame]:
        frames: List[SimFrame] = []
        touchdown_ticks = 0
        for _ in range(max_steps):
            fr = self.step()
            frames.append(fr)
            if fr.truth.phase == "TOUCHDOWN":
                touchdown_ticks += 1
                if touchdown_ticks >= 15:
                    break
        return frames
