"""Tests for the multi-omic branching simulator."""
import numpy as np
import pytest

import portfolio_common as pc
from causaltraj import data as D


def test_shapes_and_modalities():
    ds = D.simulate_trajectory(n_cells=200, n_tfs=4, genes_per_tf=5, seed=1)
    g = 4 * 5
    assert ds.rna.shape == (200, g)
    assert ds.atac.shape == (200, g)
    assert ds.protein.shape == (200, g)
    assert ds.tf_activation.shape == (200, 4)
    assert ds.multiomic().shape == (200, 3 * g)
    assert ds.causal_order.tolist() == list(range(4))


def test_pseudotime_monotone_along_trajectory():
    # cells are stored in true pseudotime order; activations should rise along it
    ds = D.simulate_trajectory(n_cells=400, n_tfs=4, genes_per_tf=4,
                               noise=0.05, seed=2)
    assert np.all(np.diff(ds.pseudotime) >= 0)  # stored in increasing order
    # mean TF activation correlates strongly & positively with pseudotime
    mean_act = ds.tf_activation.mean(axis=1)
    from scipy.stats import spearmanr
    rho = spearmanr(ds.pseudotime, mean_act).correlation
    assert rho > 0.7


def test_temporal_lag_atac_leads_protein():
    # ATAC accessibility should lead protein in pseudotime (causal lag planted)
    ds = D.simulate_trajectory(n_cells=400, n_tfs=3, genes_per_tf=4,
                               lag_rna=0.1, noise=0.02, seed=3)
    # crest position (weighted mean index) of total ATAC < total protein
    pos = np.arange(ds.n_cells)
    def crest(M):
        w = np.clip(M.sum(1) - M.sum(1).min(), 0, None)
        return (w * pos).sum() / w.sum()
    assert crest(ds.atac) <= crest(ds.protein) + 5  # ATAC not later than protein


def test_deterministic_seed():
    a = D.simulate_trajectory(n_cells=120, seed=7)
    b = D.simulate_trajectory(n_cells=120, seed=7)
    assert pc.hash_array(a.rna) == pc.hash_array(b.rna)


def test_confounder_injection_changes_data():
    clean = D.simulate_trajectory(n_cells=150, seed=5, confounder_strength=0.0)
    conf = D.simulate_trajectory(n_cells=150, seed=5, confounder_strength=2.0)
    assert clean.confounded is False
    assert conf.confounded is True
    assert pc.hash_array(clean.rna) != pc.hash_array(conf.rna)


def test_count_trajectory_is_sparse_nonneg_and_keeps_truth():
    ds = D.simulate_trajectory_counts(n_cells=200, n_tfs=4, genes_per_tf=5,
                                      dropout=0.4, seed=0)
    assert ds.multiomic.shape == (200, 3 * 20)
    assert ds.multiomic.min() >= 0.0            # log1p of non-negative counts
    assert 0.15 < ds.meta["sparsity"] < 0.95    # genuinely sparse like real data
    assert ds.pseudotime.shape == (200,)
    assert ds.causal_order.tolist() == list(range(4))
    sl = ds.modality_slices()
    assert sl["rna"].stop == 20 and sl["protein"].stop == 60


def test_count_corpus_consistent_dims():
    corpus = D.simulate_count_corpus(3, n_cells=100, n_tfs=4, genes_per_tf=5,
                                     base_seed=10)
    assert len(corpus) == 3
    w = corpus[0].multiomic.shape[1]
    assert all(c.multiomic.shape[1] == w for c in corpus)


def test_counts_harder_than_clean_for_diffusion():
    # the realistic count model should make raw pseudotime recovery harder
    from causaltraj import trajectory as T
    clean = D.simulate_trajectory(n_cells=300, n_tfs=5, genes_per_tf=6, seed=0)
    counts = D.simulate_trajectory_counts(n_cells=300, n_tfs=5, genes_per_tf=6,
                                          dropout=0.4, seed=0)
    tau_clean = T.kendall_tau(T.diffusion_pseudotime(clean.multiomic(), k=15),
                              clean.pseudotime)
    tau_counts = T.kendall_tau(T.diffusion_pseudotime(counts.multiomic, k=15),
                               counts.pseudotime)
    assert tau_clean > tau_counts  # counts are genuinely harder


def test_paul15_realdata_path_guarded():
    sc = pytest.importorskip("scanpy")  # skip cleanly if scanpy absent
    try:
        out = D.load_paul15()
    except Exception:
        pytest.skip("paul15 dataset not fetchable in this environment")
    assert out["source"] == "paul15"
    assert out["X"].ndim == 2
