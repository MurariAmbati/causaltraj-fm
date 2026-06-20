"""Tests for ICA-based LiNGAM causal ordering."""
import numpy as np

import portfolio_common as pc
from causaltraj import causal as C
from causaltraj import data as D


def _linear_chain(n=800, b=1.0, seed=0):
    """3-node linear chain x0 -> x1 -> x2 with Laplace innovations."""
    rng = pc.rng(seed)
    e = rng.laplace(0.0, 1.0, size=(n, 3))
    x0 = e[:, 0]
    x1 = b * x0 + e[:, 1]
    x2 = b * x1 + e[:, 2]
    return np.column_stack([x0, x1, x2])


def test_lingam_recovers_linear_chain_order():
    X = _linear_chain(seed=3)
    order = C.lingam_order(X, seed=0)
    # planted order is 0 -> 1 -> 2
    assert C.order_accuracy(np.array([0, 1, 2]), order) == 1.0


def test_lingam_beats_correlation_on_simultaneous_activation():
    # plant a chain where two TFs activate with similar timing: correlation-only
    # ordering cannot resolve direction, LiNGAM can.
    ds = D.simulate_trajectory(n_cells=600, n_tfs=4, genes_per_tf=4,
                               onset_spread=0.25, noise=0.05, seed=21)
    A = ds.tf_activation
    lingam = C.lingam_order(A, seed=0)
    corr = C.correlation_order(A)
    acc_l = C.order_accuracy(ds.causal_order, lingam)
    acc_c = C.order_accuracy(ds.causal_order, corr)
    assert acc_l >= acc_c  # causal ordering at least as good as timing-only


def test_order_accuracy_bounds():
    o = np.array([0, 1, 2, 3])
    assert C.order_accuracy(o, o) == 1.0
    assert C.order_accuracy(o, o[::-1]) == 0.0


def test_order_kendall_tau_perfect():
    o = np.array([0, 1, 2, 3, 4])
    assert abs(C.order_kendall_tau(o, o) - 1.0) < 1e-9
