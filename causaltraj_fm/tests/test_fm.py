"""Tests for the (optional, torch-lazy) foundation-model encoder."""
import numpy as np
import pytest

from causaltraj import fm
from causaltraj import data as D
from causaltraj import trajectory as T


def test_scaling_recipe_importable_without_torch():
    rec = fm.scaling_recipe()
    assert rec["status"] == "NOT_YET_PRETRAINED"
    assert rec["target_param_count"] == 200_000_000
    assert rec["pretrain_cells"] == 50_000_000


def test_smoke_forward_tiny_cpu():
    pytest.importorskip("torch")
    out = fm.smoke_forward(n_cells=4, n_genes=64, seq_len=10, seed=0)
    assert out["pseudotime_shape"] == (4,)
    assert out["embedding_shape"] == (4, 32)
    assert out["param_count"] > 0
    # pseudotime head is sigmoid -> within [0, 1]
    assert all(0.0 <= v <= 1.0 for v in out["pseudotime"])


def test_train_denoising_fm_embed_shape_and_runs_cpu():
    pytest.importorskip("torch")
    # tiny corpus, tiny model, CPU, few epochs -> fast smoke
    corpus = D.simulate_count_corpus(2, n_cells=120, n_tfs=4, genes_per_tf=4,
                                     base_seed=0)
    X = np.concatenate([c.multiomic for c in corpus])
    model = fm.train_denoising_fm(X, d_model=24, depth=1, n_heads=4, epochs=8,
                                  batch=256, n_modalities=3, seed=0, device="cpu")
    emb = model.embed(corpus[0].multiomic)
    assert emb.shape == (120, 24)
    den = model.denoise(corpus[0].multiomic)
    assert den.shape == corpus[0].multiomic.shape
    # embedding yields a usable pseudotime (finite, in range)
    pt = T.diffusion_pseudotime(emb, k=12)
    assert np.isfinite(pt).all() and pt.min() >= 0 and pt.max() <= 1


def test_impute_preserves_observed_and_fills_zeros():
    pytest.importorskip("torch")
    corpus = D.simulate_count_corpus(2, n_cells=120, n_tfs=4, genes_per_tf=4,
                                     base_seed=0)
    X = np.concatenate([c.multiomic for c in corpus])
    model = fm.train_denoising_fm(X, d_model=24, depth=1, n_heads=4, epochs=8,
                                  batch=256, n_modalities=3, seed=0, device="cpu")
    Xt = corpus[0].multiomic
    imp = model.impute(Xt, fill_zeros_only=True)
    assert imp.shape == Xt.shape
    obs = Xt != 0
    # observed (non-zero) entries are preserved EXACTLY; only zeros are filled
    assert np.allclose(imp[obs], Xt[obs])
    zeros = Xt == 0
    assert np.any(zeros) and not np.allclose(imp[zeros], 0.0)

