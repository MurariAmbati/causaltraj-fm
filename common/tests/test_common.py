"""Unit tests for the shared rigor spine. These guard every downstream claim."""
import numpy as np
import portfolio_common as pc


def test_auroc_matches_definition():
    # perfect ranking
    assert pc.auroc([0, 1, 2, 3], [0, 0, 1, 1]) == 1.0
    # perfectly wrong ranking
    assert pc.auroc([3, 2, 1, 0], [0, 0, 1, 1]) == 0.0
    # random-ish chance ~ 0.5 on a tie-heavy vector
    assert abs(pc.auroc([1, 1, 1, 1], [0, 1, 0, 1]) - 0.5) < 1e-9


def test_shd_reversed_edge_is_one():
    A = np.array([[0, 1], [0, 0]])
    B = np.array([[0, 0], [1, 0]])  # same skeleton, reversed
    assert pc.structural_hamming_distance(A, B) == 1
    assert pc.structural_hamming_distance(A, A) == 0


def test_edge_prf():
    true = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    est = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])  # missed one edge
    m = pc.edge_prf(true, est)
    assert m["precision"] == 1.0
    assert abs(m["recall"] - 0.5) < 1e-9


def test_bh_controls_fdr_on_null():
    rng = pc.rng(0)
    # all-null p-values are ~U(0,1); BH at 0.05 should reject very few
    p = rng.uniform(size=1000)
    reject, q = pc.benjamini_hochberg(p, 0.05)
    assert reject.mean() < 0.05
    assert np.all((q >= 0) & (q <= 1))


def test_bh_detects_strong_signal():
    p = np.concatenate([np.full(10, 1e-6), np.random.default_rng(1).uniform(size=90)])
    reject, _ = pc.benjamini_hochberg(p, 0.05)
    assert reject[:10].all()


def test_permutation_pvalue_smoothed():
    rng = pc.rng(2)
    x = rng.normal(size=100)
    y = rng.normal(size=100)  # independent -> large p
    res = pc.permutation_test(lambda a, b: float(np.corrcoef(a, b)[0, 1]),
                              x, y, n_perm=200, seed=3)
    assert 0 < res["p_value"] <= 1.0  # never exactly zero


def test_conformal_marginal_coverage():
    rng = pc.rng(4)
    cal = rng.normal(size=2000)
    q = pc.conformal_quantile(cal, alpha=0.1)
    yt = rng.normal(size=20000)
    lo, hi = pc.split_conformal_intervals(np.zeros_like(yt), q)
    cov = pc.empirical_coverage(yt, lo, hi)
    assert cov >= 0.88  # ~0.90 target, allow finite-sample slack


def test_crps_standard_normal_at_mean():
    # closed form: CRPS(N(0,1), 0) = 1/sqrt(pi) ... = 0.2337
    val = pc.crps_gaussian([0.0], [0.0], [1.0])
    assert abs(val - 0.23369) < 1e-3


def test_hash_is_deterministic_and_sensitive():
    a = np.arange(10.0)
    assert pc.hash_array(a) == pc.hash_array(a.copy())
    b = a.copy(); b[3] += 1e-3
    assert pc.hash_array(a) != pc.hash_array(b)
