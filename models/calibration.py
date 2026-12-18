"""
Calibrated Uncertainty & Conformal Wrapper (Layer 5)
====================================================
Implements:
  1. Split Conformal Prediction scale factor q_conf on normalized residuals |y - mu| / sigma
  2. Empirical Coverage at multiple nominal quantiles (reliability diagram before vs. after)
  3. NEES (Normalized Estimation Error Squared) for Kalman filter consistency
  4. Exact closed-form Gaussian CRPS (Continuous Ranked Probability Score)
"""

from __future__ import annotations

import math
from typing import Dict, Any, List, Sequence
import numpy as np
from scipy.special import erf


NOMINAL_LEVELS = [0.50, 0.70, 0.80, 0.90, 0.95]


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (x ** 2)) / math.sqrt(2.0 * math.pi)


def gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Closed-form Continuous Ranked Probability Score for Gaussian forecasts."""
    s = np.maximum(1e-4, sigma)
    z = (y_true - mu) / s
    crps = s * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def compute_nees(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Mean Normalized Estimation Error Squared (target ~1.0 for 1D state)."""
    var = np.maximum(1e-4, sigma ** 2)
    return float(np.mean(((y_true - mu) ** 2) / var))


def empirical_coverage(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray, level: float = 0.90) -> float:
    """Fraction of ground-truth points inside the central `level` Gaussian interval."""
    from scipy.stats import norm
    z_crit = float(norm.ppf(0.5 + level / 2.0))
    inside = np.abs(y_true - mu) <= (z_crit * np.maximum(1e-4, sigma))
    return float(np.mean(inside))


class SplitConformalCalibrator:
    """
    Distribution-free multiplicative conformal wrapper for uncertainty bands.
    Fits scale factor q_90 such that +/- q_90 * z_0.90 * sigma achieves 90% coverage.
    """

    def __init__(self, target_alpha: float = 0.10):
        self.target_alpha = float(target_alpha)
        self.scale_factor: float = 1.0
        self.n_cal: int = 0

    def fit(self, y_cal: np.ndarray, mu_cal: np.ndarray, sigma_cal: np.ndarray) -> float:
        from scipy.stats import norm
        s = np.maximum(1e-3, sigma_cal)
        z_90 = float(norm.ppf(1.0 - self.target_alpha / 2.0))  # ~1.64485
        nonconformity = np.abs(y_cal - mu_cal) / (z_90 * s)
        n = len(nonconformity)
        q_level = min(1.0, ((1.0 - self.target_alpha) * (n + 1)) / max(1, n))
        self.scale_factor = float(np.clip(np.quantile(nonconformity, q_level), 0.5, 10.0))
        self.n_cal = n
        return self.scale_factor

    def calibrate_std(self, sigma_raw: np.ndarray | float) -> np.ndarray | float:
        return sigma_raw * self.scale_factor

    def reliability_diagram(
        self,
        y_true: np.ndarray,
        mu: np.ndarray,
        sigma_raw: np.ndarray,
    ) -> List[Dict[str, float]]:
        sigma_cal = self.calibrate_std(sigma_raw)
        rows: List[Dict[str, float]] = []
        for lvl in NOMINAL_LEVELS:
            cov_before = empirical_coverage(y_true, mu, sigma_raw, level=lvl)
            cov_after = empirical_coverage(y_true, mu, sigma_cal, level=lvl)
            rows.append({
                "nominal": round(lvl * 100.0, 1),
                "before_pct": round(cov_before * 100.0, 2),
                "after_pct": round(cov_after * 100.0, 2),
            })
        return rows


def evaluate_probabilistic_metrics(
    y_true: Sequence[float],
    mu: Sequence[float],
    sigma_raw: Sequence[float],
    calibrator: SplitConformalCalibrator,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(mu, dtype=float)
    sr = np.maximum(1e-3, np.asarray(sigma_raw, dtype=float))
    sc = calibrator.calibrate_std(sr)

    rmse = float(np.sqrt(np.mean((yt - ym) ** 2)))
    mae = float(np.mean(np.abs(yt - ym)))
    cov90_before = empirical_coverage(yt, ym, sr, 0.90)
    cov90_after = empirical_coverage(yt, ym, sc, 0.90)
    nees_before = compute_nees(yt, ym, sr)
    nees_after = compute_nees(yt, ym, sc)
    crps_before = gaussian_crps(yt, ym, sr)
    crps_after = gaussian_crps(yt, ym, sc)

    return {
        "rmse_m": round(rmse, 3),
        "mae_m": round(mae, 3),
        "coverage_90_before_pct": round(cov90_before * 100.0, 2),
        "coverage_90_after_pct": round(cov90_after * 100.0, 2),
        "nees_before": round(nees_before, 3),
        "nees_after": round(nees_after, 3),
        "crps_before": round(crps_before, 3),
        "crps_after": round(crps_after, 3),
        "conformal_scale": round(calibrator.scale_factor, 4),
        "reliability": calibrator.reliability_diagram(yt, ym, sr),
    }
