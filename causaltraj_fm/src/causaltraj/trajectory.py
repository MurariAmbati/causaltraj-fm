"""Diffusion-pseudotime estimation with calibrated uncertainty.

The estimator follows the diffusion-pseudotime recipe (Haghverdi et al., Nature
Methods 2016) in pure NumPy:

1. Build a symmetric k-nearest-neighbour graph on cells in feature space.
2. Form a Gaussian-kernel affinity ``W`` on the kNN edges, row-normalise to a
   transition matrix ``T``.
3. Eigendecompose ``T``; the leading non-trivial eigenvector is a smooth
   diffusion coordinate that monotonically parameterises the trajectory.
4. Anchor it to a root cell and orient so pseudotime increases away from the
   root. Pseudotime is the (sign-fixed, min-max scaled) diffusion coordinate.

Uncertainty comes in two flavours, both routed through the shared rigor lib:

* **Subsample ensemble** -- refit pseudotime on bootstrap subsamples; the
  per-cell spread is an uncertainty estimate (used to *flag* the confounded
  regime in E5).
* **Split conformal** -- using a held-out calibration set with a known target
  (here the ground-truth pseudotime in simulation, or a high-quality reference
  ordering), :func:`conformal_pseudotime_intervals` returns intervals with a
  finite-sample marginal coverage guarantee via ``pc.conformal_quantile``.

Everything is numpy/scipy only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

import portfolio_common as pc


def _knn_affinity(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetric Gaussian-kernel affinity restricted to mutual kNN edges."""
    n = X.shape[0]
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    # per-cell local scale = distance to k-th neighbour (adaptive bandwidth)
    idx = np.argsort(D, axis=1)[:, :k]
    sigma = D[np.arange(n), idx[:, -1]]
    sigma = np.clip(sigma, 1e-9, None)
    W = np.zeros((n, n))
    for i in range(n):
        for j in idx[i]:
            w = np.exp(-D[i, j] ** 2 / (sigma[i] * sigma[j]))
            W[i, j] = w
            W[j, i] = max(W[j, i], w)  # symmetrise (mutual edge)
    return W


def diffusion_pseudotime(
    X: np.ndarray,
    *,
    k: int = 15,
    root: Optional[int] = None,
    n_comps: int = 5,
) -> np.ndarray:
    """Estimate pseudotime via the leading diffusion coordinate.

    Parameters
    ----------
    X : (n_cells, n_features)
        Cell-by-feature matrix (any modality or concatenation thereof).
    k : int
        Neighbourhood size for the kNN graph.
    root : int, optional
        Root cell index. If ``None``, the cell with the most extreme leading
        diffusion coordinate is used as the root and pseudotime is measured
        away from it.
    n_comps : int
        Number of diffusion components to compute (only the leading non-trivial
        one parameterises pseudotime; extras stabilise the eigensolver).

    Returns
    -------
    (n_cells,) array
        Pseudotime in [0, 1].
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    W = _knn_affinity(X, k=min(k, n - 1))
    d = W.sum(axis=1)
    d = np.clip(d, 1e-12, None)
    # symmetric normalisation -> real spectrum
    Dinv_sqrt = 1.0 / np.sqrt(d)
    S = (W * Dinv_sqrt[:, None]) * Dinv_sqrt[None, :]
    # leading eigenvectors of the symmetric transition operator
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    # vecs[:,0] is the stationary (trivial) component; the next is the trajectory
    psi = vecs[:, 1] * Dinv_sqrt  # map back to the random-walk eigenvector
    # orient + scale
    if root is None:
        root = int(np.argmin(psi))
    if psi[root] > psi.mean():
        psi = -psi
    pt = psi - psi.min()
    rng = pt.max() - pt.min()
    if rng > 0:
        pt = pt / rng
    return pt


def dpt_pseudotime(
    X: np.ndarray,
    *,
    root: Optional[int] = None,
    k: int = 15,
    n_comps: int = 10,
) -> np.ndarray:
    """Rooted, multi-component diffusion pseudotime (Haghverdi et al. 2016 DPT).

    The single leading diffusion coordinate (:func:`diffusion_pseudotime`) is
    fragile on branching manifolds, where it can latch onto the dominant branch
    rather than the lineage of interest. DPT instead defines pseudotime as the
    **diffusion distance from a root cell** in a multi-component diffusion map,
    weighting component ``k`` by ``lambda_k / (1 - lambda_k)`` so slow (long-
    range) components dominate -- exactly what scanpy/Palantir use, and far more
    robust on real, branchy data.

    Parameters
    ----------
    X : (n_cells, n_features)
    root : int, optional
        Index of the root cell (earliest in pseudotime). If ``None``, the cell
        with the most extreme leading diffusion coordinate is used.
    k, n_comps : neighbourhood size and number of diffusion components.

    Returns
    -------
    (n_cells,) pseudotime in [0, 1] (distance from root, min-max scaled).
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    W = _knn_affinity(X, k=min(k, n - 1))
    d = np.clip(W.sum(axis=1), 1e-12, None)
    Dinv_sqrt = 1.0 / np.sqrt(d)
    S = (W * Dinv_sqrt[:, None]) * Dinv_sqrt[None, :]
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    psi = vecs * Dinv_sqrt[:, None]          # random-walk eigenvectors
    K = int(min(n_comps, len(vals) - 1))
    lam = np.clip(vals[1:1 + K], 0.0, 1.0 - 1e-6)
    scale = lam / (1.0 - lam)                 # DPT component weighting
    coords = psi[:, 1:1 + K] * scale[None, :]
    if root is None:
        root = int(np.argmin(coords[:, 0]))
    pt = np.sqrt(((coords - coords[root]) ** 2).sum(axis=1))
    rng = pt.max() - pt.min()
    return (pt - pt.min()) / rng if rng > 0 else pt


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall-tau rank correlation (magnitude is orientation-invariant)."""
    tau, _ = kendalltau(a, b)
    return float(abs(tau)) if np.isfinite(tau) else 0.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    rho, _ = spearmanr(a, b)
    return float(abs(rho)) if np.isfinite(rho) else 0.0


def ensemble_pseudotime(
    X: np.ndarray,
    *,
    k: int = 15,
    n_boot: int = 12,
    subsample: float = 0.8,
    seed: int = 0,
):
    """Subsample-ensemble pseudotime with a per-cell uncertainty (std).

    Each bootstrap refits diffusion pseudotime on a random ``subsample`` of
    cells; per-cell predictions are aligned by sign (Spearman to the full-data
    estimate) before aggregating. Returns ``(mean_pt, std_pt)``. The mean std is
    the scalar the confounder-detection check in E5 thresholds.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    rng = pc.rng(seed)
    base = diffusion_pseudotime(X, k=k)
    preds = np.full((n_boot, n), np.nan)
    m = max(int(subsample * n), k + 2)
    for b in range(n_boot):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        pt = diffusion_pseudotime(X[idx], k=min(k, m - 1))
        # orient this bootstrap to the base ordering on the shared cells
        if spearmanr(pt, base[idx]).correlation < 0:
            pt = 1.0 - pt
        preds[b, idx] = pt
    mean_pt = np.nanmean(preds, axis=0)
    std_pt = np.nanstd(preds, axis=0)
    # cells never sampled -> fall back to base estimate, max uncertainty
    miss = np.isnan(mean_pt)
    mean_pt[miss] = base[miss]
    std_pt[miss] = np.nanmax(std_pt[~miss]) if (~miss).any() else 0.0
    return mean_pt, std_pt


def conformal_pseudotime_intervals(
    point_pred: np.ndarray,
    cal_pred: np.ndarray,
    cal_true: np.ndarray,
    *,
    alpha: float = 0.1,
):
    """Split-conformal intervals for pseudotime.

    Calibration residuals ``|cal_pred - cal_true|`` give the conformal radius
    ``q`` (``pc.conformal_quantile``); the test intervals ``point_pred +/- q``
    enjoy marginal coverage >= 1 - alpha. Returns ``(lower, upper, q)``.
    """
    resid = np.asarray(cal_pred, dtype=float) - np.asarray(cal_true, dtype=float)
    q = pc.conformal_quantile(resid, alpha=alpha)
    lower, upper = pc.split_conformal_intervals(point_pred, q)
    return lower, upper, q
