"""Evaluation metrics shared across the portfolio.

Pure NumPy (no sklearn) so the numbers are byte-stable and portable. Where a
metric has a standard definition we follow it exactly and document the formula
in the docstring so a reviewer can check it.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Graph-structure metrics (for the causal-discovery projects P1 / P4)
# --------------------------------------------------------------------------- #
def _binarize(adj: np.ndarray, thresh: float = 0.0) -> np.ndarray:
    return (np.abs(np.asarray(adj, dtype=float)) > thresh).astype(int)


def structural_hamming_distance(true_adj: np.ndarray, est_adj: np.ndarray,
                                thresh: float = 0.0) -> int:
    """SHD between two directed graphs given as adjacency matrices.

    Counts edges that must be added, removed, or reversed to turn ``est`` into
    ``true``. A reversed edge is a single error (not two), the standard
    convention in the NOTEARS / causal-discovery literature.
    """
    A = _binarize(true_adj, thresh)
    B = _binarize(est_adj, thresh)
    d = A.shape[0]
    shd = 0
    for i in range(d):
        for j in range(i + 1, d):
            a_ij, a_ji = A[i, j], A[j, i]
            b_ij, b_ji = B[i, j], B[j, i]
            if (a_ij, a_ji) == (b_ij, b_ji):
                continue
            # any disagreement on this unordered pair is one structural edit
            shd += 1
    return shd


def edge_prf(true_adj: np.ndarray, est_adj: np.ndarray, thresh: float = 0.0):
    """Directed-edge precision / recall / F1 (off-diagonal entries)."""
    A = _binarize(true_adj, thresh)
    B = _binarize(est_adj, thresh)
    np.fill_diagonal(A, 0)
    np.fill_diagonal(B, 0)
    tp = int(np.sum((A == 1) & (B == 1)))
    fp = int(np.sum((A == 0) & (B == 1)))
    fn = int(np.sum((A == 1) & (B == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


# --------------------------------------------------------------------------- #
# Ranking / classification
# --------------------------------------------------------------------------- #
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U), ties handled by average ranks.

    Equivalent to sklearn's roc_auc_score but dependency-free and deterministic.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    sum_pos = ranks[pos].sum()
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    """Coefficient of determination, 1 - SS_res / SS_tot."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 10) -> float:
    """Standard ECE with equal-width bins over predicted probability."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels).astype(int)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        if not np.any(m):
            continue
        conf = probs[m].mean()
        acc = labels[m].mean()
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Mean CRPS for Gaussian forecasts (closed form, Gneiting & Raftery 2007)."""
    from scipy.stats import norm

    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.clip(np.asarray(sigma, dtype=float), 1e-12, None)
    z = (y - mu) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1)
                    + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))
