"""
Serial & Replay Telemetry Adapters
==================================
Normalizes either:
  1. Physical CanSat USB/LoRa serial CSV lines (13+ fields)
  2. Real recorded flight CSV logs (e.g., 08_sensor_glitch_gps_recovery.csv)
into ModalityMeasurements for the SenseFusion core.
"""

from __future__ import annotations

import csv
import time
from typing import Optional, List, Dict, Any
from data.simulator import ModalityMeasurements, GroundTruthState, SimFrame

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    serial = None
    HAS_SERIAL = False


def list_serial_ports() -> List[Dict[str, str]]:
    if not HAS_SERIAL:
        return []
    return [
        {"device": p.device, "description": p.description or "Unknown", "hwid": p.hwid or ""}
        for p in serial.tools.list_ports.comports()
    ]


def parse_cansat_csv_line(line: str, t_now: float) -> Optional[ModalityMeasurements]:
    """
    Parse 13-field CanSat CSV line:
    temp,pressure,alt,gx,gy,gz,ax,ay,az,lat,lon,humidity,batteryVoltage
    """
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 12:
        return None
    try:
        temp, press, alt, gx, gy, gz, ax, ay, az, lat, lon = [float(x) for x in parts[:11]]
    except ValueError:
        return None

    gps_fix = 1 if (abs(lat) > 0.001 and abs(lon) > 0.001) else 0
    return ModalityMeasurements(
        ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz, imu_ts=t_now,
        pressure_hpa=press, temp_c=temp, baro_alt_m=alt, baro_ts=t_now,
        lat=lat if gps_fix else None,
        lon=lon if gps_fix else None,
        gps_alt_m=alt if gps_fix else None,
        gps_fix=gps_fix,
        gps_ts=t_now if gps_fix else None,
    )


def load_csv_replay_frames(csv_path: str, dt: float = 0.8) -> List[SimFrame]:
    """Load a recorded CanSat CSV file into SimFrame objects (with pseudo-truth from smooth trajectory)."""
    rows: List[Dict[str, float]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append({k: float(v) for k, v in r.items() if k != "timestamp" and v not in ("", None)})
            except ValueError:
                continue

    frames: List[SimFrame] = []
    for i, r in enumerate(rows):
        t = round(i * dt, 3)
        alt = r.get("altitude", 0.0)
        prev_alt = rows[i - 1].get("altitude", alt) if i > 0 else alt
        vz = (alt - prev_alt) / dt if i > 0 else 0.0
        lat = r.get("lat", 0.0)
        lon = r.get("lon", 0.0)
        gps_fix = 1 if (abs(lat) > 0.001 and abs(lon) > 0.001) else 0

        truth = GroundTruthState(
            step=i, t=t, z_true=alt, vz_true=round(vz, 3), az_net_mps2=0.0,
            pitch_true=r.get("pitch", 0.0), roll_true=r.get("roll", 0.0),
            phase="REPLAY", lat_true=lat, lon_true=lon,
        )
        raw = ModalityMeasurements(
            ax=r.get("ax"), ay=r.get("ay"), az=r.get("az"),
            gx=r.get("gx"), gy=r.get("gy"), gz=r.get("gz"), imu_ts=t,
            pressure_hpa=r.get("pressure"), temp_c=r.get("temp"),
            baro_alt_m=alt, baro_ts=t,
            lat=lat if gps_fix else None, lon=lon if gps_fix else None,
            gps_alt_m=alt if gps_fix else None, gps_fix=gps_fix,
            gps_ts=t if gps_fix else None,
        )
        frames.append(SimFrame(truth=truth, raw=raw))
    return frames


class SerialTelemetryReader:
    """Non-blocking line reader for physical CanSat USB/LoRa receiver."""

    def __init__(self, port: str = "COM4", baud: int = 115200):
        self.port = port
        self.baud = baud
        self._ser = None
        self._t0 = time.time()

    def connect(self) -> bool:
        if not HAS_SERIAL:
            return False
        self._ser = serial.Serial(self.port, self.baud, timeout=0.1)
        self._t0 = time.time()
        return True

    def read_measurement(self) -> Optional[ModalityMeasurements]:
        if self._ser is None or not self._ser.is_open:
            return None
        raw_bytes = self._ser.readline()
        if not raw_bytes:
            return None
        line = raw_bytes.decode("utf-8", errors="ignore").strip()
        return parse_cansat_csv_line(line, round(time.time() - self._t0, 3))

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
