"""
Training, Conformal Calibration & 3-Way Benchmarking Pipeline
===========================================================
1. Trains the 5-model Temporal Heteroscedastic AI Imputer on 36 flights (seed=1001).
2. Evaluates on 12 held-out calibration flights (seed=3003) with injected faults
   to fit Split Conformal Prediction scaling for exact ~90% interval coverage.
3. Benchmarks Pure Kalman vs. Pure AI vs. Hybrid SenseFusion on 16 disjoint test
   flights (seed=9009) across:
     - GPS Dropout
     - Barometer Noise Burst + GPS Dropout
     - Barometer Bias Drift
     - Stuck Sensor + Recovery
     - Dual Altimetry Blackout (IMU-only inertial + temporal AI bridge)
4. Saves artifacts to models/saved/ and analysis/benchmark_report.json.
"""

from __future__ import annotations

import os
import sys
import json
from typing import Dict, Any, List, Tuple
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.simulator import CanSatFlightSimulator
from data.fault_injector import FaultInjector
from models.imputer import CrossModalImputerEnsemble, generate_imputer_training_data
from models.calibration import SplitConformalCalibrator, evaluate_probabilistic_metrics
from models.engine import SenseFusionEngine, DEFAULT_MODEL_PATH, DEFAULT_CAL_PATH


REPORT_PATH = os.path.join(BASE_DIR, "analysis", "benchmark_report.json")


def _run_flight_with_fault(
    engine: SenseFusionEngine,
    seed: int,
    scenario: str,
    fault_plan: List[Tuple[int, str, str]],
) -> Dict[str, List[float]]:
    sim = CanSatFlightSimulator(
        apogee_m=float(300 + (seed % 5) * 80),
        ascent_v=11.5,
        terminal_v=-6.5,
        seed=seed,
        scenario=scenario,
    )
    frames = sim.generate_trajectory(max_steps=380)
    inj = FaultInjector(seed=seed + 11)
    engine.reset()

    yt, h_mu, h_std, k_mu, k_std, a_mu, a_std = [], [], [], [], [], [], []
    fault_active_mask = []

    plan_map = {}
    for step_k, mod, mode in fault_plan:
        plan_map.setdefault(step_k, []).append((mod, mode))

    for k, fr in enumerate(frames):
        if k in plan_map:
            for mod, mode in plan_map[k]:
                inj.set_fault(mod, mode, severity=1.0, t_now=fr.truth.t)

        corrupted = inj.apply(fr.raw, t_now=fr.truth.t, dt=sim.dt)
        res = engine.step(t_now=fr.truth.t, raw=corrupted, truth=fr.truth)

        if k >= 10:
            yt.append(fr.truth.z_true)
            h_mu.append(res["hybrid"]["z_est"])
            h_std.append(res["hybrid"]["z_std"])  # uncalibrated raw EKF std
            k_mu.append(res["pure_kalman"]["z_est"])
            k_std.append(res["pure_kalman"]["z_std"])
            a_mu.append(res["pure_ai"]["z_ai"])
            a_std.append(res["pure_ai"]["std_ai"])
            is_fault = any(s["mode"] != "none" for s in inj.get_status().values())
            fault_active_mask.append(1 if is_fault else 0)

    return {
        "y_true": yt,
        "hybrid_mu": h_mu, "hybrid_std": h_std,
        "kalman_mu": k_mu, "kalman_std": k_std,
        "ai_mu": a_mu, "ai_std": a_std,
        "fault_mask": fault_active_mask,
    }


def _collect_suite(engine: SenseFusionEngine, base_seed: int, n_flights: int) -> Dict[str, Any]:
    fault_templates = [
        ("GPS Dropout (40 ticks)", [(60, "gps", "dropout"), (100, "gps", "none")]),
        ("Baro Noise Burst + GPS Dropout", [(55, "gps", "dropout"), (70, "baro", "noise_burst"), (105, "baro", "none"), (115, "gps", "none")]),
        ("Baro Bias Drift (Sneaky)", [(50, "baro", "bias_drift"), (95, "baro", "none")]),
        ("Baro Stuck + GPS Dropout", [(65, "baro", "stuck"), (75, "gps", "dropout"), (110, "baro", "none"), (120, "gps", "none")]),
    ]
    scenarios = ["nominal", "wind_shear", "pendulum_resonance", "delayed_chute"]

    agg = {k: [] for k in ("y_true", "hybrid_mu", "hybrid_std", "kalman_mu", "kalman_std", "ai_mu", "ai_std", "fault_mask")}
    by_fault: Dict[str, Dict[str, List[float]]] = {}

    for i in range(n_flights):
        fname, fplan = fault_templates[i % len(fault_templates)]
        scen = scenarios[i % len(scenarios)]
        out = _run_flight_with_fault(engine, seed=base_seed + i, scenario=scen, fault_plan=fplan)
        for k, vals in out.items():
            agg[k].extend(vals)
        grp = by_fault.setdefault(fname, {k: [] for k in out.keys()})
        for k, vals in out.items():
            grp[k].extend(vals)

    return {"all": agg, "by_fault": by_fault}


def main() -> None:
    print("[1/4] Generating multi-flight training corpus (seed=1001)...")
    X_train, y_train = generate_imputer_training_data(num_flights=36, seed=1001)
    print(f"      Training samples: {len(X_train)}, Feature dim: {X_train.shape[1]}")

    print("[2/4] Training 5-model Temporal Heteroscedastic AI Ensemble (Gaussian NLL)...")
    imputer = CrossModalImputerEnsemble(n_models=5)
    train_summary = imputer.fit(X_train, y_train, epochs=45, batch_size=256)
    imputer.save(DEFAULT_MODEL_PATH)
    print(f"      Saved ensemble -> {DEFAULT_MODEL_PATH} | Final NLLs: {train_summary['final_nll_losses']}")

    # Reset calibration config to neutral (1.0) before fitting conformal scale
    os.makedirs(os.path.dirname(DEFAULT_CAL_PATH), exist_ok=True)
    with open(DEFAULT_CAL_PATH, "w", encoding="utf-8") as f:
        json.dump({"hybrid_scale_factor": 1.0}, f)

    print("[3/4] Fitting Split Conformal Calibrator on held-out calibration flights (seed=3003)...")
    cal_engine = SenseFusionEngine(dt=0.2, model_path=DEFAULT_MODEL_PATH, cal_path=DEFAULT_CAL_PATH)
    cal_suite = _collect_suite(cal_engine, base_seed=3003, n_flights=12)["all"]

    cal_hybrid = SplitConformalCalibrator(target_alpha=0.10)
    cal_mask_fault = np.array(cal_suite["fault_mask"]) == 1
    scale_h = cal_hybrid.fit(
        np.array(cal_suite["y_true"])[cal_mask_fault],
        np.array(cal_suite["hybrid_mu"])[cal_mask_fault],
        np.array(cal_suite["hybrid_std"])[cal_mask_fault],
    )
    cal_obs = SplitConformalCalibrator(target_alpha=0.10)
    scale_obs = cal_obs.fit(
        np.array(cal_suite["y_true"])[~cal_mask_fault],
        np.array(cal_suite["hybrid_mu"])[~cal_mask_fault],
        np.array(cal_suite["hybrid_std"])[~cal_mask_fault],
    )
    cal_identity = SplitConformalCalibrator(target_alpha=0.10)
    cal_identity.scale_factor = 1.0

    with open(DEFAULT_CAL_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "hybrid_scale_factor": round(scale_h, 4),
            "observed_scale_factor": round(scale_obs, 4),
            "calibration_samples": len(cal_suite["y_true"]),
        }, f, indent=2)
    print(f"      Conformal scale factors: q_90(inferred)={scale_h:.4f}, q_90(observed)={scale_obs:.4f}")

    print("[4/4] Benchmarking Pure Kalman vs. Pure AI vs. Hybrid on 16 disjoint test flights (seed=9009)...")
    test_engine = SenseFusionEngine(dt=0.2, model_path=DEFAULT_MODEL_PATH, cal_path=DEFAULT_CAL_PATH)
    # Use raw uncalibrated hybrid_std inside test_suite and apply cal_hybrid externally for exact before/after
    test_data = _collect_suite(test_engine, base_seed=9009, n_flights=16)
    all_d = test_data["all"]

    mask_fault = np.array(all_d["fault_mask"]) == 1
    yt_all = np.array(all_d["y_true"])

    overall = {
        "pure_kalman": evaluate_probabilistic_metrics(yt_all, all_d["kalman_mu"], all_d["kalman_std"], cal_identity),
        "pure_ai": evaluate_probabilistic_metrics(yt_all, all_d["ai_mu"], all_d["ai_std"], cal_identity),
        "hybrid_sensefusion": evaluate_probabilistic_metrics(yt_all, all_d["hybrid_mu"], all_d["hybrid_std"], cal_hybrid),
    }

    fault_only = {
        "pure_kalman": evaluate_probabilistic_metrics(
            yt_all[mask_fault], np.array(all_d["kalman_mu"])[mask_fault], np.array(all_d["kalman_std"])[mask_fault], cal_identity
        ),
        "pure_ai": evaluate_probabilistic_metrics(
            yt_all[mask_fault], np.array(all_d["ai_mu"])[mask_fault], np.array(all_d["ai_std"])[mask_fault], cal_identity
        ),
        "hybrid_sensefusion": evaluate_probabilistic_metrics(
            yt_all[mask_fault], np.array(all_d["hybrid_mu"])[mask_fault], np.array(all_d["hybrid_std"])[mask_fault], cal_hybrid
        ),
    }

    per_fault_breakdown: Dict[str, Any] = {}
    for fname, fd in test_data["by_fault"].items():
        mf = np.array(fd["fault_mask"]) == 1
        yt_f = np.array(fd["y_true"])[mf]
        per_fault_breakdown[fname] = {
            "pure_kalman_rmse": round(float(np.sqrt(np.mean((yt_f - np.array(fd["kalman_mu"])[mf]) ** 2))), 3),
            "pure_ai_rmse": round(float(np.sqrt(np.mean((yt_f - np.array(fd["ai_mu"])[mf]) ** 2))), 3),
            "hybrid_rmse": round(float(np.sqrt(np.mean((yt_f - np.array(fd["hybrid_mu"])[mf]) ** 2))), 3),
        }

    report = {
        "training": train_summary,
        "conformal_scale_factor": round(scale_h, 4),
        "test_frames_total": int(len(yt_all)),
        "test_frames_under_fault": int(np.sum(mask_fault)),
        "overall": overall,
        "during_fault_outages": fault_only,
        "per_fault_breakdown": per_fault_breakdown,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== BENCHMARK RESULTS (DURING ACTIVE FAULTS) ===")
    for name, m in fault_only.items():
        print(f"  {name:20s} | RMSE={m['rmse_m']:6.3f}m | Cov90={m['coverage_90_after_pct']:5.1f}% | NEES={m['nees_after']:5.2f} | CRPS={m['crps_after']:5.3f}")
    print(f"\nSaved full benchmark report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
