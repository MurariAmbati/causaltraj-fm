"""ICA-based LiNGAM for causal ordering of TF activations (Shimizu et al. 2006).

LiNGAM recovers a causal ordering of variables under three assumptions that the
simulator (:mod:`causaltraj.data`) satisfies by construction: the data follow a
**linear** structural equation model, the graph is **acyclic**, and the
disturbances are **non-Gaussian**. Under these, the model

    x = B x + e ,   e independent non-Gaussian

is fully identifiable. The classic estimator:

1. Run ICA on the (mean-centred) data ``X`` to get an unmixing matrix ``W`` such
   that ``W X^T`` has independent components.
2. Permute rows of ``W`` to make the diagonal as non-zero as possible (solve the
   assignment that maximises ``sum |W_ii|``), giving ``W_perm``.
3. Normalise rows by their diagonal -> ``W_tilde``; then ``B = I - W_tilde`` is
   the strictly-lower-triangularisable mixing matrix.
4. Find the row/column permutation that makes ``B`` as lower-triangular as
   possible (Shimizu's iterative smallest-absolute-element pruning); the
   resulting order is the **causal order**.

Here we apply LiNGAM to the TF-activation series ordered along pseudotime to
recover *which TF activation causes which* -- the dimension velocity methods
lack. The headline contrast (E2) is against a correlation-only ordering, which
recovers co-occurrence (*when*) but not direction (*which-causes-which*).

The ICA step is a compact FastICA (numpy only); for the small TF panels used
here it is exact enough to recover the planted chain.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau

import portfolio_common as pc


# --------------------------------------------------------------------------- #
# FastICA (deflation, tanh non-linearity) -- numpy only
# --------------------------------------------------------------------------- #
def _whiten(X: np.ndarray):
    """Centre and whiten columns-as-variables data ``X`` of shape (n, d)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(Xc, rowvar=False)
    d, E = np.linalg.eigh(cov)
    d = np.clip(d, 1e-9, None)
    Wh = E @ np.diag(1.0 / np.sqrt(d)) @ E.T
    return Xc @ Wh, Wh


def fastica(X: np.ndarray, *, max_iter: int = 400, tol: float = 1e-8,
            seed: int = 0) -> np.ndarray:
    """Estimate an unmixing matrix ``W`` (d x d) for sources ``s = W (x - mean)``.

    Deflationary FastICA with the ``g(u) = tanh(u)`` contrast. Returns ``W`` in
    the *original* (un-whitened) coordinates so ``B = I - rownorm(perm(W))`` is
    directly interpretable.
    """
    n, d = X.shape
    Xw, Wh = _whiten(X)
    rng = pc.rng(seed)
    W = np.zeros((d, d))
    for i in range(d):
        w = rng.normal(size=d)
        w /= np.linalg.norm(w)
        for _ in range(max_iter):
            wx = Xw @ w
            g = np.tanh(wx)
            gp = 1.0 - g ** 2
            w_new = (Xw.T @ g) / n - gp.mean() * w
            # Gram-Schmidt deflation against already-found components
            for j in range(i):
                w_new -= (w_new @ W[j]) * W[j]
            nrm = np.linalg.norm(w_new)
            if nrm < 1e-12:
                w_new = rng.normal(size=d)
                nrm = np.linalg.norm(w_new)
            w_new /= nrm
            if np.abs(np.abs(w_new @ w) - 1.0) < tol:
                w = w_new
                break
            w = w_new
        W[i] = w
    # back out of whitened space: s = W_white (Xw) = W_white Wh (x-mean)
    return W @ Wh


def _lower_triangularise_order(B: np.ndarray) -> np.ndarray:
    """Shimizu's algorithm: find the causal order making B lower-triangular.

    Iteratively find the variable whose row (in the current set) has the
    smallest summed absolute influence from the remaining variables -- that is
    the next root in the causal order. Returns a topological order (parents
    before children).
    """
    d = B.shape[0]
    remaining = list(range(d))
    order = []
    Bm = np.abs(B).copy()
    while remaining:
        # row sums over remaining columns: a true source has ~zero incoming
        scores = {i: Bm[i][remaining].sum() for i in remaining}
        nxt = min(scores, key=scores.get)
        order.append(nxt)
        remaining.remove(nxt)
    return np.array(order)


def lingam_order(X: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Estimate the LiNGAM causal order of the columns of ``X``.

    Parameters
    ----------
    X : (n_samples, d)
        Variables to order (here: TF-activation series along pseudotime).

    Returns
    -------
    (d,) int array
        Estimated topological causal order (root first).
    """
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    W = fastica(X, seed=seed)
    # permute rows so the diagonal is maximally non-zero (assignment problem on
    # -log|W| ; equivalently maximise sum log|W_ii|)
    cost = -np.log(np.abs(W) + 1e-12)
    row_ind, col_ind = linear_sum_assignment(cost)
    Wp = np.zeros_like(W)
    Wp[col_ind] = W[row_ind]
    # normalise rows by diagonal -> W_tilde, B = I - W_tilde
    diag = np.diag(Wp).copy()
    diag[np.abs(diag) < 1e-12] = 1e-12
    Wt = Wp / diag[:, None]
    B = np.eye(d) - Wt
    return _lower_triangularise_order(B)


def correlation_order(X: np.ndarray) -> np.ndarray:
    """Baseline ordering from co-activation only (what velocity/correlation gives).

    Orders variables by the pseudotime at which their activation crests, i.e.
    by ``argmax`` position / mean activation timing. This recovers *when* each
    TF activates but carries no direction information -- it cannot distinguish a
    cause from a co-varying effect, and collapses when two TFs activate
    near-simultaneously. We order by mean rank of activation magnitude.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    # "activation timing": weighted-mean sample index by activation magnitude
    pos = np.arange(n)[:, None]
    w = X - X.min(axis=0, keepdims=True)
    w = np.clip(w, 0, None)
    denom = w.sum(axis=0)
    denom[denom == 0] = 1.0
    timing = (w * pos).sum(axis=0) / denom
    return np.argsort(timing)


def order_accuracy(true_order: np.ndarray, est_order: np.ndarray) -> float:
    """Fraction of ordered variable pairs placed in the correct relative order.

    For a planted chain this equals 1.0 when the full causal order is recovered,
    and 0.5 for a random ordering. Direction-aware (asymmetric) by construction.
    """
    true_rank = np.empty(len(true_order), dtype=int)
    true_rank[true_order] = np.arange(len(true_order))
    est_rank = np.empty(len(est_order), dtype=int)
    est_rank[est_order] = np.arange(len(est_order))
    d = len(true_order)
    correct = 0
    total = 0
    for i in range(d):
        for j in range(i + 1, d):
            total += 1
            if np.sign(true_rank[i] - true_rank[j]) == \
               np.sign(est_rank[i] - est_rank[j]):
                correct += 1
    return correct / total if total else 0.0


def order_kendall_tau(true_order: np.ndarray, est_order: np.ndarray) -> float:
    """Kendall-tau between the rank vectors of two orderings (in [-1, 1])."""
    true_rank = np.empty(len(true_order), dtype=int)
    true_rank[true_order] = np.arange(len(true_order))
    est_rank = np.empty(len(est_order), dtype=int)
    est_rank[est_order] = np.arange(len(est_order))
    tau, _ = kendalltau(true_rank, est_rank)
    return float(tau) if np.isfinite(tau) else 0.0
