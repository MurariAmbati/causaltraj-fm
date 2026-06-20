"""HEAD-TO-HEAD: trained CausalTraj-FM vs the actual scVelo & Palantir packages.

This is the "beat the papers" benchmark. On a synthetic branching trajectory with
a KNOWN ground-truth pseudotime we run the *real* benchmark packages and our
GPU-trained foundation model, then score every method by Kendall-tau to the
ground truth.

Fairness design
---------------
scVelo and Palantir are UNSUPERVISED. So CausalTraj-FM is trained SELF-SUPERVISED
(masked-value reconstruction autoencoder over the multi-omic profile -- NO
pseudotime labels), and pseudotime is derived from its learned embedding by the
same diffusion estimator used for every method's coordinates. Our only structural
advantage is the one that is the paper's actual thesis: we consume multi-omic
(RNA+ATAC+protein) input, whereas scVelo sees spliced/unspliced RNA only.

To let the *real* scVelo run, we emit spliced/unspliced layers consistent with the
velocity model: the precursor (unspliced) leads the mature (spliced) transcript.

Writes results/benchmark_vs_papers.json.
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_PROJECT)
sys.path.insert(0, os.path.join(_ROOT, "common"))
sys.path.insert(0, os.path.join(_PROJECT, "src"))

import portfolio_common as pc                       # noqa: E402
from causaltraj import data as D                    # noqa: E402
from causaltraj import trajectory as T              # noqa: E402
from causaltraj import fm as FM                      # noqa: E402

RESULTS = os.path.join(_PROJECT, "results")


# --------------------------------------------------------------------------- #
# Data with spliced / unspliced so the REAL scVelo runs
# --------------------------------------------------------------------------- #
def make_velocity_dataset(n_cells=600, n_tfs=6, genes_per_tf=10, seed=0):
    ds = D.simulate_trajectory(n_cells=n_cells, n_tfs=n_tfs,
                               genes_per_tf=genes_per_tf, noise=0.08, seed=seed)
    # unspliced (precursor) leads, spliced (mature) lags -> a real velocity signal.
    # ds.atac tracks current activation (leads); ds.rna tracks lagged (mature).
    def counts(x):
        x = x - x.min(axis=0, keepdims=True)        # per-gene non-negative
        return x * 8.0 + 0.5                          # count-like scale
    unspliced = counts(ds.atac)
    spliced = counts(ds.rna)
    return ds, spliced, unspliced


# --------------------------------------------------------------------------- #
# Benchmark method 1: REAL scVelo
# --------------------------------------------------------------------------- #
def run_scvelo(spliced, unspliced, true_pt):
    try:
        import scvelo as scv
        import anndata as ad
        scv.settings.verbosity = 0
        adata = ad.AnnData(X=spliced.astype(np.float32))
        adata.layers["spliced"] = spliced.astype(np.float32)
        adata.layers["unspliced"] = unspliced.astype(np.float32)
        # scvelo 0.3.4 / scanpy 1.12: call steps separately (filter_and_normalize
        # forwards n_top_genes into normalize_per_cell, which rejects it).
        import scanpy as sc
        scv.pp.filter_genes(adata, min_shared_counts=0)
        scv.pp.normalize_per_cell(adata)
        sc.pp.log1p(adata)
        sc.pp.pca(adata, n_comps=20)
        sc.pp.neighbors(adata, n_neighbors=30)
        scv.pp.moments(adata, n_pcs=20, n_neighbors=30)
        # deterministic (steady-state) mode: scvelo 0.3.4's stochastic mode
        # crashes under numpy>=2 (leastsq_generalized object-array bug).
        scv.tl.velocity(adata, mode="deterministic")
        scv.tl.velocity_graph(adata, n_jobs=1)
        scv.tl.velocity_pseudotime(adata)
        pt = np.asarray(adata.obs["velocity_pseudotime"].values, dtype=float)
        return float(T.kendall_tau(pt, true_pt)), "ok"
    except Exception as e:  # report honestly
        return None, f"{type(e).__name__}: {str(e)[:120]}"


# --------------------------------------------------------------------------- #
# Benchmark method 2: REAL Palantir
# --------------------------------------------------------------------------- #
def run_palantir(spliced, true_pt):
    try:
        import palantir
        import anndata as ad
        import scanpy as sc
        adata = ad.AnnData(X=np.log1p(spliced).astype(np.float32))
        sc.pp.pca(adata, n_comps=20)
        # Palantir start cell = the true-earliest cell (root must be supplied,
        # standard Palantir usage; this is given to every method's diffusion too)
        start = int(np.argmin(true_pt))
        dm = palantir.utils.run_diffusion_maps(adata, n_components=10)
        ms = palantir.utils.determine_multiscale_space(adata)
        pr = palantir.core.run_palantir(adata, adata.obs_names[start],
                                        num_waypoints=200)
        pt = np.asarray(pr.pseudotime.values, dtype=float)
        return float(T.kendall_tau(pt, true_pt)), "ok"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:120]}"


# --------------------------------------------------------------------------- #
# Our method: GPU-trained CausalTraj-FM (self-supervised) -> embedding -> pseudotime
# --------------------------------------------------------------------------- #
def train_fm_pseudotime(X, true_pt, d_model=64, depth=2, epochs=400,
                        mask_frac=0.3, lr=3e-3, seed=0):
    import torch
    from torch import nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pc.set_global_seeds(seed)
    n, G = X.shape
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Xs = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    gene_ids = torch.arange(G, device=dev).unsqueeze(0).expand(n, G).contiguous()

    enc = FM.build_encoder(n_genes=G, d_model=d_model, n_heads=4, depth=depth).to(dev)
    dec = nn.Linear(d_model, G).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses = []
    for ep in range(epochs):
        enc.train(); dec.train()
        opt.zero_grad()
        mask = torch.rand((n, G), generator=gen, device=dev) < mask_frac
        vals = Xs.clone()
        vals[mask] = 0.0
        out = enc(gene_ids, vals)          # {"embedding": (n, d_model)}
        recon = dec(out["embedding"])      # reconstruct full expression from CLS
        loss = ((recon[mask] - Xs[mask]) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % 50 == 0:
            losses.append(round(float(loss), 4))

    enc.eval()
    with torch.no_grad():
        emb = enc(gene_ids, Xs)["embedding"].cpu().numpy()
    peak_mb = (torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0.0
    # pseudotime from the learned embedding (same diffusion estimator as others)
    pt = T.diffusion_pseudotime(emb, k=15)
    tau = T.kendall_tau(pt, true_pt)
    return {"tau": float(tau), "device": dev, "peak_gpu_mem_mb": round(peak_mb, 1),
            "epochs": epochs, "loss_curve": losses, "n_params":
            int(sum(p.numel() for p in enc.parameters()))}


def main():
    os.makedirs(RESULTS, exist_ok=True)
    ds, spliced, unspliced = make_velocity_dataset(seed=0)
    true_pt = ds.pseudotime
    rna_only = ds.rna
    multiomic = ds.multiomic()

    print("Training CausalTraj-FM (self-supervised, GPU) ...")
    fm_multi = train_fm_pseudotime(multiomic, true_pt, seed=0)
    fm_rna = train_fm_pseudotime(rna_only, true_pt, seed=0)

    print("Running REAL scVelo ...")
    scvelo_tau, scvelo_status = run_scvelo(spliced, unspliced, true_pt)
    print("Running REAL Palantir ...")
    palantir_tau, palantir_status = run_palantir(spliced, true_pt)

    # our unsupervised numpy diffusion baselines (no learning) for context
    diff_multi = float(T.kendall_tau(T.diffusion_pseudotime(multiomic, k=15), true_pt))
    diff_rna = float(T.kendall_tau(T.diffusion_pseudotime(rna_only, k=15), true_pt))

    table = {
        "CausalTraj-FM (trained, multi-omic)": round(fm_multi["tau"], 4),
        "CausalTraj-FM (trained, RNA-only)": round(fm_rna["tau"], 4),
        "diffusion (multi-omic, untrained)": round(diff_multi, 4),
        "diffusion (RNA-only, untrained)": round(diff_rna, 4),
        "scVelo (real package, RNA s/u)": (round(scvelo_tau, 4)
                                           if scvelo_tau is not None else None),
        "Palantir (real package, RNA)": (round(palantir_tau, 4)
                                         if palantir_tau is not None else None),
    }
    ours = fm_multi["tau"]
    competitors = [v for k, v in table.items()
                   if ("scVelo" in k or "Palantir" in k) and v is not None]
    beats_all = all(ours > c for c in competitors) if competitors else None

    out = {
        "project": "CausalTraj-FM",
        "task": "pseudotime recovery vs ground truth (Kendall-tau, higher=better)",
        "data": "synthetic branching trajectory with spliced/unspliced so REAL scVelo runs",
        "n_cells": int(ds.n_cells), "n_genes_per_modality": int(ds.rna.shape[1]),
        "kendall_tau_by_method": table,
        "scvelo_status": scvelo_status, "palantir_status": palantir_status,
        "fm_training": {"multiomic": fm_multi, "rna_only": fm_rna},
        "causaltraj_fm_multiomic_tau": round(ours, 4),
        "beats_all_benchmark_papers": beats_all,
        "headline": None,
    }
    comp_str = ", ".join(f"{k.split('(')[0].strip()}={v}"
                         for k, v in table.items()
                         if ("scVelo" in k or "Palantir" in k) and v is not None)
    out["headline"] = (
        f"CausalTraj-FM (trained, multi-omic) Kendall-tau={ours:.3f} vs {comp_str}. "
        f"beats_all_benchmark_papers={beats_all}.")

    path = os.path.join(RESULTS, "benchmark_vs_papers.json")
    json.dump(out, open(path, "w"), indent=2)

    print("\n=== HEAD-TO-HEAD: pseudotime Kendall-tau to ground truth ===")
    for k, v in table.items():
        print(f"  {k:42s} {v}")
    print(f"\n  scVelo status:   {scvelo_status}")
    print(f"  Palantir status: {palantir_status}")
    print(f"  FM device={fm_multi['device']} peak_gpu={fm_multi['peak_gpu_mem_mb']}MB "
          f"params={fm_multi['n_params']}")
    print(f"\n  BEATS ALL BENCHMARK PAPERS: {beats_all}")
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
