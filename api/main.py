"""
FastAPI Backend + Real-Time WebSocket Stream for Cognitive CanSat SenseFusion
=============================================================================
Streams live telemetry, sensor health scores (0-1), AI-inferred vs observed
provenance, calibrated 90% uncertainty bands, RTS backward recovery curves,
and uncertainty-driven Safe Mode decisions.
"""

from __future__ import annotations

import os
import sys
import json
import asyncio
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.simulator import CanSatFlightSimulator, SimFrame
from data.fault_injector import FaultInjector, VALID_MODES, MODALITIES
from data.serial_bridge import list_serial_ports, load_csv_replay_frames, SerialTelemetryReader
from models.engine import SenseFusionEngine
from analysis.train_and_benchmark import REPORT_PATH


WEB_DIR = os.path.join(BASE_DIR, "web")
SCENARIO_DIR = os.path.join(BASE_DIR, "data", "scenarios")


app = FastAPI(
    title="Cognitive CanSat — SenseFusion API",
    description="Missing-sensor intelligence with EKF, heteroscedastic AI imputation, conformal calibration, and RTS recovery.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionConfigRequest(BaseModel):
    source: str = Field(default="simulator", description="simulator | replay | serial")
    scenario: str = Field(default="nominal")
    seed: int = Field(default=2026)
    apogee_m: float = Field(default=380.0)
    replay_file: Optional[str] = None
    serial_port: str = Field(default="COM4")
    serial_baud: int = Field(default=115200)
    auto_demo: bool = Field(default=False)


class FaultRequest(BaseModel):
    modality: str
    mode: str
    severity: float = 1.0


class StreamState:
    def __init__(self) -> None:
        self.source: str = "simulator"
        self.scenario: str = "nominal"
        self.seed: int = 2026
        self.apogee_m: float = 380.0
        self.auto_demo: bool = False
        self.paused: bool = False
        self.hz: float = 5.0

        self.sim = CanSatFlightSimulator(dt=0.2, apogee_m=self.apogee_m, seed=self.seed, scenario=self.scenario)
        self.injector = FaultInjector(seed=777)
        self.engine = SenseFusionEngine(dt=0.2)

        self.replay_frames: List[SimFrame] = []
        self.replay_idx: int = 0
        self.serial_reader: Optional[SerialTelemetryReader] = None
        self.sim_t: float = 0.0
        self.sim_step: int = 0
        self.events: List[Dict[str, Any]] = []

    def reset(self, cfg: Optional[SessionConfigRequest] = None) -> Dict[str, Any]:
        if self.serial_reader is not None:
            self.serial_reader.close()
            self.serial_reader = None

        if cfg is not None:
            self.source = cfg.source
            self.scenario = cfg.scenario
            self.seed = cfg.seed
            self.apogee_m = cfg.apogee_m
            self.auto_demo = cfg.auto_demo

        self.injector.reset()
        self.events.clear()
        self.sim_t = 0.0
        self.sim_step = 0
        self.replay_idx = 0

        if self.source == "replay":
            fname = (cfg.replay_file if cfg and cfg.replay_file else None) or "08_sensor_glitch_gps_recovery.csv"
            safe_name = os.path.basename(fname)
            fpath = os.path.join(SCENARIO_DIR, safe_name)
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"Replay CSV not found: {safe_name}")
            self.replay_frames = load_csv_replay_frames(fpath, dt=0.8)
            self.engine = SenseFusionEngine(dt=0.8)
            self.hz = 3.0
        elif self.source == "serial":
            port = cfg.serial_port if cfg else "COM4"
            baud = cfg.serial_baud if cfg else 115200
            self.serial_reader = SerialTelemetryReader(port=port, baud=baud)
            self.serial_reader.connect()
            self.engine = SenseFusionEngine(dt=0.2)
            self.hz = 5.0
        else:
            self.sim = CanSatFlightSimulator(dt=0.2, apogee_m=self.apogee_m, seed=self.seed, scenario=self.scenario)
            self.engine = SenseFusionEngine(dt=0.2)
            self.hz = 5.0

        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "scenario": self.scenario,
            "seed": self.seed,
            "paused": self.paused,
            "hz": self.hz,
            "auto_demo": self.auto_demo,
            "faults": self.injector.get_status(),
            "imputer_loaded": bool(self.engine.imputer and self.engine.imputer.is_trained),
            "conformal_scale": round(self.engine.conformal.scale_factor, 4),
        }

    def _apply_auto_demo_script(self, step_idx: int, t_now: float) -> None:
        """Optional scripted fault choreography for effortless 1-take video recording."""
        schedule = {
            35: ("gps", "dropout", "Scripted: GPS canopy dropout"),
            75: ("baro", "noise_burst", "Scripted: Barometer wind-gust noise burst"),
            105: ("baro", "none", "Scripted: Barometer noise cleared"),
            125: ("gps", "none", "Scripted: GPS re-acquired (RTS recovery)"),
            155: ("baro", "bias_drift", "Scripted: Sneaky barometer thermal drift"),
            195: ("baro", "none", "Scripted: Barometer recalibrated"),
            220: ("baro", "stuck", "Scripted: BMP280 I2C register frozen"),
            250: ("baro", "none", "Scripted: BMP280 recovered"),
        }
        if step_idx in schedule:
            mod, mode, label = schedule[step_idx]
            self.injector.set_fault(mod, mode, severity=1.0, t_now=t_now)
            self.events.append({"t": round(t_now, 2), "event": label, "modality": mod, "mode": mode})

    def next_frame(self) -> Optional[Dict[str, Any]]:
        if self.source == "replay":
            if self.replay_idx >= len(self.replay_frames):
                return None
            fr = self.replay_frames[self.replay_idx]
            self.replay_idx += 1
            t_now = fr.truth.t
            dt = 0.8
            truth = fr.truth
            raw = fr.raw
        elif self.source == "serial":
            if self.serial_reader is None:
                return None
            meas = self.serial_reader.read_measurement()
            if meas is None:
                return None
            t_now = round(self.sim_t, 3)
            self.sim_t += 0.2
            dt = 0.2
            truth = None
            raw = meas
        else:
            fr = self.sim.step()
            t_now = fr.truth.t
            dt = self.sim.dt
            truth = fr.truth
            raw = fr.raw
            if fr.truth.phase == "TOUCHDOWN" and self.sim_step > 60 and fr.truth.step > 320:
                # Loop or pause gently at end of flight
                pass

        if self.auto_demo:
            self._apply_auto_demo_script(self.sim_step, t_now)

        corrupted = self.injector.apply(raw, t_now=t_now, dt=dt)
        packet = self.engine.step(t_now=t_now, raw=corrupted, truth=truth)
        packet["faults"] = self.injector.get_status()
        packet["events"] = self.events[-12:]
        packet["source"] = self.source
        self.sim_step += 1
        return packet


stream_state = StreamState()


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    return {"status": "ok", **stream_state.status()}


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    if not os.path.exists(REPORT_PATH):
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/scenarios")
def get_scenarios() -> Dict[str, Any]:
    replay_files = []
    if os.path.exists(SCENARIO_DIR):
        replay_files = sorted(f for f in os.listdir(SCENARIO_DIR) if f.endswith(".csv"))
    return {
        "simulator_scenarios": ["nominal", "wind_shear", "pendulum_resonance", "delayed_chute"],
        "replay_files": replay_files,
        "serial_ports": list_serial_ports(),
        "fault_modes": list(VALID_MODES),
        "modalities": list(MODALITIES),
    }


@app.post("/api/session/reset")
def reset_session(cfg: SessionConfigRequest) -> Dict[str, Any]:
    try:
        return {"status": "reset", **stream_state.reset(cfg)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/fault")
def inject_fault(req: FaultRequest) -> Dict[str, Any]:
    try:
        t_now = stream_state.sim.t if stream_state.source == "simulator" else stream_state.sim_t
        status = stream_state.injector.set_fault(req.modality, req.mode, severity=req.severity, t_now=t_now)
        action = "RESTORED" if req.mode == "none" else f"INJECTED {req.mode.upper()}"
        stream_state.events.append({
            "t": round(t_now, 2),
            "event": f"{req.modality.upper()}: {action}",
            "modality": req.modality,
            "mode": req.mode,
        })
        return {"status": "ok", "faults": status}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            # Handle any non-blocking control messages sent by UI
            try:
                msg_text = await asyncio.wait_for(ws.receive_text(), timeout=0.01)
                cmd = json.loads(msg_text)
                kind = cmd.get("cmd")
                if kind == "set_fault":
                    t_now = stream_state.sim.t
                    stream_state.injector.set_fault(cmd["modality"], cmd["mode"], severity=float(cmd.get("severity", 1.0)), t_now=t_now)
                    stream_state.events.append({
                        "t": round(t_now, 2),
                        "event": f"{cmd['modality'].upper()}: {'RESTORED' if cmd['mode']=='none' else cmd['mode'].upper()}",
                        "modality": cmd["modality"],
                        "mode": cmd["mode"],
                    })
                elif kind == "pause":
                    stream_state.paused = True
                elif kind == "resume":
                    stream_state.paused = False
                elif kind == "set_hz":
                    stream_state.hz = max(1.0, min(20.0, float(cmd.get("hz", 5.0))))
                elif kind == "reset":
                    stream_state.reset()
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass

            if not stream_state.paused:
                pkt = stream_state.next_frame()
                if pkt is not None:
                    await ws.send_json(pkt)
                elif stream_state.source == "replay":
                    await ws.send_json({"done": True, "source": "replay"})
                    stream_state.paused = True

            await asyncio.sleep(1.0 / max(1.0, stream_state.hz))
    except WebSocketDisconnect:
        pass


if os.path.exists(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
