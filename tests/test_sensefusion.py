"""Comprehensive unit and API integration tests for Cognitive CanSat SenseFusion."""

import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.simulator import CanSatFlightSimulator
from data.fault_injector import FaultInjector
from data.serial_bridge import parse_cansat_csv_line
from models.ekf import CanSatSenseEKF
from models.health import SensorHealthMonitor
from models.engine import SenseFusionEngine
from api.main import (
    stream_state,
    serve_index,
    get_health,
    get_scenarios,
    get_benchmarks,
    reset_session,
    inject_fault,
    SessionConfigRequest,
    FaultRequest,
)


def test_simulator_three_modalities():
    sim = CanSatFlightSimulator(dt=0.2, apogee_m=300.0, seed=123)
    frames = sim.generate_trajectory(max_steps=300)
    assert len(frames) > 60
    mid = frames[len(frames) // 2]
    assert mid.raw.ax is not None
    assert mid.raw.baro_alt_m is not None
    assert mid.raw.gps_alt_m is not None
    assert mid.raw.gps_fix == 1


def test_fault_injector_all_five_modes():
    sim = CanSatFlightSimulator(seed=10)
    inj = FaultInjector(seed=99)
    frames = [sim.step() for _ in range(30)]

    # Dropout
    inj.set_fault("gps", "dropout", t_now=frames[5].truth.t)
    d = inj.apply(frames[5].raw, t_now=frames[5].truth.t)
    assert d.gps_alt_m is None and d.gps_fix == 0

    # Stuck
    inj.set_fault("baro", "stuck", t_now=frames[6].truth.t)
    s1 = inj.apply(frames[6].raw, t_now=frames[6].truth.t)
    s2 = inj.apply(frames[10].raw, t_now=frames[10].truth.t)
    assert s1.baro_alt_m == s2.baro_alt_m

    # Bias drift grows over steps
    inj.set_fault("baro", "bias_drift", t_now=frames[11].truth.t)
    b1 = inj.apply(frames[11].raw, t_now=frames[11].truth.t)
    b2 = inj.apply(frames[15].raw, t_now=frames[15].truth.t)
    assert (b2.baro_alt_m - frames[15].raw.baro_alt_m) > (b1.baro_alt_m - frames[11].raw.baro_alt_m)

    # Latency shifts timestamp backwards
    inj.set_fault("gps", "latency", t_now=frames[16].truth.t)
    lat_pkt = inj.apply(frames[16].raw, t_now=frames[16].truth.t)
    assert lat_pkt.gps_ts < frames[16].raw.gps_ts

    # Noise burst
    inj.set_fault("gps", "noise_burst", t_now=frames[17].truth.t)
    nb = inj.apply(frames[17].raw, t_now=frames[17].truth.t)
    assert nb.gps_alt_m is not None


def test_ekf_covariance_grows_on_dropout_and_rts_recovers():
    sim = CanSatFlightSimulator(dt=0.2, apogee_m=320.0, seed=55)
    frames = sim.generate_trajectory(max_steps=260)
    inj = FaultInjector(seed=55)
    hm = SensorHealthMonitor()
    ekf = CanSatSenseEKF(dt=0.2)

    stds_healthy = []
    stds_outage = []
    for k, fr in enumerate(frames[:140]):
        if k == 50:
            inj.set_fault("gps", "dropout", t_now=fr.truth.t)
            inj.set_fault("baro", "dropout", t_now=fr.truth.t)
        if k == 80:
            inj.set_fault("gps", "none", t_now=fr.truth.t)
            inj.set_fault("baro", "none", t_now=fr.truth.t)

        corrupted = inj.apply(fr.raw, t_now=fr.truth.t, dt=0.2)
        x_prior, P_prior, _ = ekf.predict(corrupted, update_attitude=False) if ekf.initialized else (np.zeros(4), np.eye(4), np.eye(4))
        health = hm.evaluate(corrupted, fr.truth.t, float(x_prior[0]), float(P_prior[0, 0]), float(x_prior[1]), float(ekf.x[3]), True)
        res = ekf.step(fr.truth.t, corrupted, health)

        if 20 <= k < 50:
            stds_healthy.append(res["z_std"])
        elif 55 <= k < 80:
            stds_outage.append(res["z_std"])

    assert np.mean(stds_outage) > np.mean(stds_healthy) * 2.0
    assert stds_outage[-1] > stds_outage[0]

    rts = ekf.run_rts_smoother(tail_window=80)
    assert len(rts) == 80
    assert min(r["z_std_rts"] for r in rts) < max(stds_outage)


def test_health_monitor_detects_stuck_and_reacquiring():
    sim = CanSatFlightSimulator(seed=33)
    inj = FaultInjector(seed=33)
    engine = SenseFusionEngine(dt=0.2)

    statuses = []
    for k in range(100):
        fr = sim.step()
        if k == 30:
            inj.set_fault("baro", "stuck", t_now=fr.truth.t)
        if k == 48:
            inj.set_fault("baro", "none", t_now=fr.truth.t)
        corrupted = inj.apply(fr.raw, t_now=fr.truth.t, dt=0.2)
        res = engine.step(fr.truth.t, corrupted, truth=fr.truth)
        statuses.append((res["health"]["baro"]["status"], res["health"]["baro"]["score"]))

    stuck_seen = any(st == "STUCK" and sc < 0.25 for st, sc in statuses[33:48])
    reacq_seen = any(st == "REACQUIRING" for st, _ in statuses[48:65])
    assert stuck_seen
    assert reacq_seen


def test_serial_csv_parser():
    line = "25.1,1010.2,25.5,1.2,-0.5,0.3,0.01,0.02,0.99,12.9716,77.5946,55.0,7.4"
    m = parse_cansat_csv_line(line, 1.0)
    assert m is not None
    assert m.gps_fix == 1
    assert abs(m.baro_alt_m - 25.5) < 1e-6


def test_api_handlers_and_streaming_pipeline():
    health = get_health()
    assert health["status"] == "ok"
    assert health["imputer_loaded"] is True

    scen = get_scenarios()
    assert "nominal" in scen["simulator_scenarios"]
    assert "08_sensor_glitch_gps_recovery.csv" in scen["replay_files"]

    bench = get_benchmarks()
    assert "during_fault_outages" in bench
    assert bench["during_fault_outages"]["hybrid_sensefusion"]["rmse_m"] < bench["during_fault_outages"]["pure_kalman"]["rmse_m"]

    index_resp = serve_index()
    assert os.path.exists(index_resp.path)

    # Simulator stream + fault injection + recovery + RTS
    reset_resp = reset_session(SessionConfigRequest(source="simulator", scenario="nominal", seed=2026))
    assert reset_resp["status"] == "reset"

    for _ in range(15):
        pkt = stream_state.next_frame()
        assert pkt is not None and pkt["hybrid"]["provenance"] == "OBSERVED"

    fault_resp = inject_fault(FaultRequest(modality="gps", mode="dropout"))
    assert fault_resp["faults"]["gps"]["mode"] == "dropout"
    pkt_gps_down = stream_state.next_frame()
    assert pkt_gps_down["health"]["gps"]["status"] == "DROPPED"

    inject_fault(FaultRequest(modality="baro", mode="dropout"))
    pkt_dual = stream_state.next_frame()
    assert pkt_dual["hybrid"]["provenance"] in ("AI-INFERRED", "STALE")

    # Restore both and advance past re-acquisition ramp -> triggers RTS smoother
    inject_fault(FaultRequest(modality="gps", mode="none"))
    inject_fault(FaultRequest(modality="baro", mode="none"))
    rts_seen = False
    for _ in range(15):
        p_rec = stream_state.next_frame()
        if p_rec and p_rec["rts_triggered"]:
            rts_seen = True
            assert len(p_rec["rts_patch"]) >= 10
    assert rts_seen

    # CSV Replay mode using real CanSat test scenario
    rep_resp = reset_session(SessionConfigRequest(source="replay", replay_file="08_sensor_glitch_gps_recovery.csv"))
    assert rep_resp["source"] == "replay"
    p_rep = stream_state.next_frame()
    assert p_rep is not None and p_rep["source"] == "replay"
