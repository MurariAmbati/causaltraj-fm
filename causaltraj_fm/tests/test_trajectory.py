"""Tests for diffusion pseudotime + calibrated uncertainty."""
import numpy as np

import portfolio_common as pc
from causaltraj import data as D
from causaltraj import trajectory as T


def test_pseudotime_recovers_true_order():
    ds = D.simulate_trajectory(n_cells=300, n_tfs=4, genes_per_tf=5,
                               noise=0.1, seed=11)
    # CausalTraj-FM is a *multi-omic* method (a core novelty axis vs scVelo):
    # recovery is tested on its native [RNA|ATAC|protein] input. RNA alone is
    # capped (~0.66) by the branching fork plus RNA's causal lag behind ATAC --
    # which is precisely the gain quantified in experiment E3.
    pt = T.diffusion_pseudotime(ds.multiomic(), k=15)
    tau = T.kendall_tau(pt, ds.pseudotime)
    assert tau > 0.75  # strong monotone recovery of planted pseudotime


def test_dpt_rooted_recovers_order_and_unit_interval():
    # Rooted multi-component DPT (Haghverdi): correctness + above-chance recovery.
    # NB it is NOT uniformly better than the single 2nd-eigenvector estimator --
    # on this clean synthetic branching it scores lower (~0.6) than single-eig
    # (~0.82), but on real branchy lineages (e.g. bonemarrow) it is far better
    # (0.52 -> 0.76). The estimator is chosen per regime; see VALIDATION.md.
    ds = D.simulate_trajectory(n_cells=300, n_tfs=4, genes_per_tf=5,
                               noise=0.1, seed=11)
    root = int(np.argmin(ds.pseudotime))
    pt = T.dpt_pseudotime(ds.multiomic(), root=root, k=15, n_comps=10)
    assert pt.min() >= 0.0 and pt.max() <= 1.0
    assert pt[root] == 0.0  # root is the zero of pseudotime by construction
    assert T.kendall_tau(pt, ds.pseudotime) > 0.5  # above-chance monotone recovery


def test_pseudotime_in_unit_interval():
    ds = D.simulate_trajectory(n_cells=150, seed=12)
    pt = T.diffusion_pseudotime(ds.rna, k=12)
    assert pt.min() >= 0.0 and pt.max() <= 1.0


def test_ensemble_uncertainty_nonnegative():
    ds = D.simulate_trajectory(n_cells=200, seed=13)
    mean_pt, std_pt = T.ensemble_pseudotime(ds.rna, k=12, n_boot=6, seed=0)
    assert mean_pt.shape == (200,)
    assert np.all(std_pt >= 0)


def test_conformal_coverage_meets_target():
    ds = D.simulate_trajectory(n_cells=400, n_tfs=4, genes_per_tf=5,
                               noise=0.1, seed=14)
    pt = T.diffusion_pseudotime(ds.rna, k=15)
    # orient inferred pseudotime to truth for a meaningful residual
    if np.corrcoef(pt, ds.pseudotime)[0, 1] < 0:
        pt = 1.0 - pt
    rng = pc.rng(0)
    idx = rng.permutation(ds.n_cells)
    cal, test = idx[:200], idx[200:]
    lo, hi, q = T.conformal_pseudotime_intervals(
        pt[test], pt[cal], ds.pseudotime[cal], alpha=0.1)
    cov = pc.empirical_coverage(ds.pseudotime[test], lo, hi)
    assert cov >= 0.85  # nominal 0.90 with finite-sample slack
