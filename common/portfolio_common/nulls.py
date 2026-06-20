"""Null-hypothesis machinery: permutation tests and multiplicity control.

Every headline claim in the portfolio is checked against a permutation null and
corrected for multiple comparisons. Keeping these here guarantees all five
projects use the identical, audited implementation.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def permutation_test(stat_fn: Callable[[np.ndarray, np.ndarray], float],
                     x: np.ndarray, y: np.ndarray, *, n_perm: int = 2000,
                     seed: int = 0, two_sided: bool = True):
    """Permutation test for an association statistic ``stat_fn(x, y)``.

    The label vector ``y`` is shuffled to build the null. Returns the observed
    statistic, the null distribution, and a (+1 smoothed) p-value so p is never
    exactly zero -- the conservative convention for permutation inference.
    """
    rng = np.random.default_rng(seed)
    obs = float(stat_fn(x, y))
    y = np.asarray(y)
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        null[i] = stat_fn(x, rng.permutation(y))
    if two_sided:
        count = np.sum(np.abs(null) >= abs(obs))
    else:
        count = np.sum(null >= obs)
    p = (count + 1) / (n_perm + 1)
    return {"observed": obs, "null": null, "p_value": float(p)}


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05):
    """Benjamini-Hochberg FDR control.

    Returns a boolean rejection mask and BH-adjusted q-values (monotone,
    clipped to 1). Order is preserved relative to the input.
    """
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    # enforce monotonicity from the largest p downward
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    qvals = np.empty(n, dtype=float)
    qvals[order] = q
    # rejection: largest k with ranked[k] <= alpha*k/n
    thresh = alpha * np.arange(1, n + 1) / n
    passed = ranked <= thresh
    if passed.any():
        kmax = np.max(np.where(passed)[0])
        reject_sorted = np.arange(n) <= kmax
    else:
        reject_sorted = np.zeros(n, dtype=bool)
    reject = np.empty(n, dtype=bool)
    reject[order] = reject_sorted
    return reject, qvals
