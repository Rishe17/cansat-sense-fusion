"""
Cross-Modal Temporal AI Imputer with Heteroscedastic Uncertainty (Layer 2)
==========================================================================
Deep Ensemble (M=5) of Temporal Residual Neural Networks trained with
Gaussian Negative Log-Likelihood (NLL) and Adam optimizer.

Given a sliding window of historical context (W=8 ticks) across IMU, BARO, GPS,
modality availability masks, and the latest kinematic anchor (z_anchor, vz_anchor),
each ensemble member outputs:
  - mu_m      : predicted altitude residual delta_z relative to anchor (m)
  - log_var_m : predicted aleatoric log-variance

Combined ensemble output:
  - mu        = mean(mu_m) + z_anchor
  - var_alea  = mean(exp(log_var_m))
  - var_epist = var(mu_m)
  - var_total = var_alea + var_epist

This gives both aleatoric uncertainty AND epistemic disagreement when modalities
drop out simultaneously or enter unfamiliar regimes.
"""

from __future__ import annotations

import os
import json
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from data.simulator import CanSatFlightSimulator, ModalityMeasurements


WINDOW_LEN = 8
# Per-step features (8 features x 8 steps = 64 temporal inputs + 3 context scalars = 67 inputs)
# [ax, ay, az_centered, gx_norm, gy_norm, baro_rel, gps_rel, mask_baro, mask_gps, mask_imu] -> 10 per step
STEP_DIM = 10
INPUT_DIM = WINDOW_LEN * STEP_DIM + 2  # + [vz_anchor, dt_since_obs]


def _silu(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * s


def _silu_grad(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return s + x * s * (1.0 - s)


class HeteroscedasticMLP:
    """2-hidden-layer MLP with dual [mu, log_var] outputs trained via Gaussian NLL."""

    def __init__(self, in_dim: int, hidden1: int = 48, hidden2: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), (in_dim, hidden1))
        self.b1 = np.zeros(hidden1)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / hidden1), (hidden1, hidden2))
        self.b2 = np.zeros(hidden2)
        self.W3 = rng.normal(0.0, 0.05, (hidden2, 2))
        self.b3 = np.array([0.0, -0.5], dtype=float)

        # Adam state
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0

    def _params(self) -> Dict[str, np.ndarray]:
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        z1 = X @ self.W1 + self.b1
        a1 = _silu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _silu(z2)
        out = a2 @ self.W3 + self.b3
        mu = out[:, 0]
        log_var = np.clip(out[:, 1], -5.0, 6.0)
        cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "mu": mu, "log_var": log_var}
        return mu, log_var, cache

    def train_step(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
    ) -> float:
        n = len(X)
        mu, log_var, c = self.forward(X)
        inv_var = np.exp(-log_var)
        err = mu - y

        # Gaussian NLL = 0.5 * mean(log_var + err^2 * exp(-log_var))
        loss = float(0.5 * np.mean(log_var + (err ** 2) * inv_var))

        d_mu = (err * inv_var) / n
        d_lv = 0.5 * (1.0 - (err ** 2) * inv_var) / n
        d_out = np.stack([d_mu, d_lv], axis=1)

        dW3 = c["a2"].T @ d_out + weight_decay * self.W3
        db3 = np.sum(d_out, axis=0)
        da2 = d_out @ self.W3.T
        dz2 = da2 * _silu_grad(c["z2"])

        dW2 = c["a1"].T @ dz2 + weight_decay * self.W2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * _silu_grad(c["z1"])

        dW1 = c["X"].T @ dz1 + weight_decay * self.W1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        params = self._params()
        for k, g in grads.items():
            g_clip = np.clip(g, -5.0, 5.0)
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g_clip
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g_clip ** 2)
            m_hat = self._m[k] / (1.0 - beta1 ** self._t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return loss

    def to_dict(self) -> Dict[str, Any]:
        return {k: v.tolist() for k, v in self._params().items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HeteroscedasticMLP":
        W1 = np.array(d["W1"], dtype=float)
        obj = cls(W1.shape[0], W1.shape[1], np.array(d["W2"]).shape[1])
        obj.W1 = W1
        obj.b1 = np.array(d["b1"], dtype=float)
        obj.W2 = np.array(d["W2"], dtype=float)
        obj.b2 = np.array(d["b2"], dtype=float)
        obj.W3 = np.array(d["W3"], dtype=float)
        obj.b3 = np.array(d["b3"], dtype=float)
        return obj


def build_feature_vector(
    window_records: List[Dict[str, float]],
    z_anchor: float,
    vz_anchor: float,
    dt_since_obs: float,
) -> np.ndarray:
    """
    Encode the last WINDOW_LEN steps relative to z_anchor so predictions
    are scale-invariant across any launch/apogee altitude.
    """
    padded = list(window_records[-WINDOW_LEN:])
    while len(padded) < WINDOW_LEN:
        padded.insert(0, padded[0] if padded else {
            "ax": 0.0, "ay": 0.0, "az": 1.0, "gx": 0.0, "gy": 0.0,
            "baro_alt": z_anchor, "gps_alt": z_anchor,
            "m_imu": 1.0, "m_baro": 1.0, "m_gps": 1.0,
        })

    feats: List[float] = []
    for rec in padded:
        m_imu = rec["m_imu"]
        m_baro = rec["m_baro"]
        m_gps = rec["m_gps"]
        ax = rec["ax"] * m_imu
        ay = rec["ay"] * m_imu
        az_c = (rec["az"] - 1.0) * m_imu
        gx = (rec["gx"] / 50.0) * m_imu
        gy = (rec["gy"] / 50.0) * m_imu
        baro_rel = ((rec["baro_alt"] - z_anchor) / 10.0) * m_baro
        gps_rel = ((rec["gps_alt"] - z_anchor) / 10.0) * m_gps
        feats.extend([ax, ay, az_c, gx, gy, baro_rel, gps_rel, m_imu, m_baro, m_gps])

    feats.append(vz_anchor / 10.0)
    feats.append(min(dt_since_obs, 15.0) / 5.0)
    return np.array(feats, dtype=float)


class CrossModalImputerEnsemble:
    """5-model temporal heteroscedastic deep ensemble for missing-modality reconstruction."""

    def __init__(self, n_models: int = 5):
        self.n_models = n_models
        self.models: List[HeteroscedasticMLP] = [
            HeteroscedasticMLP(INPUT_DIM, 48, 24, seed=100 + i) for i in range(n_models)
        ]
        self.x_mean = np.zeros(INPUT_DIM, dtype=float)
        self.x_std = np.ones(INPUT_DIM, dtype=float)
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 45, batch_size: int = 256) -> Dict[str, Any]:
        self.x_mean = np.mean(X, axis=0)
        self.x_std = np.where(np.std(X, axis=0) < 1e-4, 1.0, np.std(X, axis=0))
        Xn = (X - self.x_mean) / self.x_std

        rng = np.random.default_rng(2026)
        n = len(Xn)
        final_losses: List[float] = []

        for m_idx, model in enumerate(self.models):
            # Bootstrap sampling per ensemble member for genuine epistemic diversity
            boot_idx = rng.integers(0, n, size=n)
            Xm, ym = Xn[boot_idx], y[boot_idx]
            loss_last = 0.0
            for ep in range(epochs):
                perm = rng.permutation(n)
                lr = 2.5e-3 * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
                lr = max(lr, 3e-4)
                ep_loss = 0.0
                batches = 0
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    ep_loss += model.train_step(Xm[idx], ym[idx], lr=lr)
                    batches += 1
                loss_last = ep_loss / max(1, batches)
            final_losses.append(round(loss_last, 4))

        self.is_trained = True
        return {"ensemble_size": self.n_models, "final_nll_losses": final_losses, "samples": n}

    def predict(
        self,
        window_records: List[Dict[str, float]],
        z_anchor: float,
        vz_anchor: float,
        dt_since_obs: float,
    ) -> Tuple[float, float, Dict[str, float]]:
        x = build_feature_vector(window_records, z_anchor, vz_anchor, dt_since_obs)
        xn = ((x - self.x_mean) / self.x_std)[None, :]

        mus = []
        alea_vars = []
        for m in self.models:
            mu, lv, _ = m.forward(xn)
            mus.append(float(mu[0]))
            alea_vars.append(float(np.exp(lv[0])))

        mu_arr = np.array(mus, dtype=float)
        delta_z = float(np.mean(mu_arr))
        var_epist = float(np.var(mu_arr))
        var_alea = float(np.mean(alea_vars))
        var_total = max(0.15, var_alea + var_epist)

        z_pred = max(0.0, float(z_anchor + delta_z))
        details = {
            "z_ai": round(z_pred, 3),
            "std_ai": round(math.sqrt(var_total), 3),
            "std_aleatoric": round(math.sqrt(var_alea), 3),
            "std_epistemic": round(math.sqrt(var_epist), 3),
        }
        return z_pred, var_total, details

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "n_models": self.n_models,
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "models": [m.to_dict() for m in self.models],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "CrossModalImputerEnsemble":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls(n_models=int(payload["n_models"]))
        obj.x_mean = np.array(payload["x_mean"], dtype=float)
        obj.x_std = np.array(payload["x_std"], dtype=float)
        obj.models = [HeteroscedasticMLP.from_dict(md) for md in payload["models"]]
        obj.is_trained = True
        return obj


def generate_imputer_training_data(num_flights: int = 36, seed: int = 1001) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate training pairs (X, y_delta_z) across randomized CanSat flights and
    simulated modality masks (all-on, GPS-off, Baro-off, GPS+Baro-off, IMU-off).
    """
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    scenarios = ["nominal", "wind_shear", "pendulum_resonance", "delayed_chute"]

    for idx in range(num_flights):
        apogee = float(rng.uniform(220.0, 750.0))
        ascent_v = float(rng.uniform(9.0, 15.0))
        term_v = -float(rng.uniform(5.2, 7.6))
        scen = scenarios[idx % len(scenarios)]
        sim = CanSatFlightSimulator(apogee_m=apogee, ascent_v=ascent_v, terminal_v=term_v, seed=seed + idx, scenario=scen)
        frames = sim.generate_trajectory(max_steps=420)

        window: List[Dict[str, float]] = []
        z_anchor = frames[0].truth.z_true
        vz_anchor = 0.0
        steps_since_obs = 0

        # Choose random outage blocks per flight
        gps_off_start = int(rng.integers(25, max(26, len(frames) // 2)))
        gps_off_end = min(len(frames) - 1, gps_off_start + int(rng.integers(20, 65)))
        baro_off_start = int(rng.integers(40, max(41, len(frames) - 30)))
        baro_off_end = min(len(frames) - 1, baro_off_start + int(rng.integers(15, 45)))

        for k, fr in enumerate(frames):
            r = fr.raw
            m_gps = 0.0 if (gps_off_start <= k <= gps_off_end) else 1.0
            m_baro = 0.0 if (baro_off_start <= k <= baro_off_end) else 1.0
            m_imu = 0.0 if (idx % 6 == 0 and baro_off_start <= k <= baro_off_start + 15) else 1.0

            rec = {
                "ax": float(r.ax or 0.0), "ay": float(r.ay or 0.0), "az": float(r.az or 1.0),
                "gx": float(r.gx or 0.0), "gy": float(r.gy or 0.0),
                "baro_alt": float(r.baro_alt_m or z_anchor),
                "gps_alt": float(r.gps_alt_m or z_anchor),
                "m_imu": m_imu, "m_baro": m_baro, "m_gps": m_gps,
            }
            window.append(rec)

            if k >= 5:
                feat = build_feature_vector(window, z_anchor, vz_anchor, steps_since_obs * sim.dt)
                target_delta = float(fr.truth.z_true - z_anchor)
                # Clip extreme outliers while covering long outages
                if abs(target_delta) < 180.0:
                    X_list.append(feat)
                    y_list.append(target_delta)

            # Update anchor whenever an altimetry sensor is healthy, otherwise propagate with anchor velocity
            if m_gps == 1.0 or m_baro == 1.0:
                if m_baro == 1.0 and m_gps == 1.0:
                    new_anchor = 0.75 * float(r.baro_alt_m) + 0.25 * float(r.gps_alt_m)
                elif m_gps == 1.0:
                    new_anchor = float(r.gps_alt_m)
                else:
                    new_anchor = float(r.baro_alt_m)
                vz_anchor = 0.6 * vz_anchor + 0.4 * ((new_anchor - z_anchor) / sim.dt)
                z_anchor = new_anchor
                steps_since_obs = 0
            else:
                steps_since_obs += 1
                if steps_since_obs > 45:
                    # Periodically re-anchor during ultra-long synthetic outage to limit drift range
                    z_anchor = fr.truth.z_true + float(rng.normal(0.0, 2.0))
                    vz_anchor = fr.truth.vz_true
                    steps_since_obs = 0

    return np.vstack(X_list), np.array(y_list, dtype=float)
