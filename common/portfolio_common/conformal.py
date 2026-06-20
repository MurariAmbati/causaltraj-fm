"""Split-conformal prediction for distribution-free uncertainty.

Used by the regression-style deliverables (condensate size in P2, pseudotime in
P4) to attach calibrated prediction intervals with a finite-sample coverage
guarantee, no Gaussian assumption required.
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(cal_residuals: np.ndarray, alpha: float = 0.1) -> float:
    """The (1-alpha) conformal quantile of absolute calibration residuals.

    Uses the finite-sample-correct rank ceil((n+1)(1-alpha))/n so that marginal
    coverage is guaranteed to be at least 1-alpha (Vovk; Lei et al. 2018).
    """
    r = np.sort(np.abs(np.asarray(cal_residuals, dtype=float)))
    n = len(r)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return float(r[k - 1])


def split_conformal_intervals(point_pred: np.ndarray, q: float):
    """Symmetric intervals point +/- q. Returns (lower, upper)."""
    point_pred = np.asarray(point_pred, dtype=float)
    return point_pred - q, point_pred + q


def empirical_coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= lower) & (y <= upper)))
