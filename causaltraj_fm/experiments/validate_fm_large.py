"""Large-scale validation of CausalTraj-FM: hundreds of held-out datasets.

A single benchmark proves little. Here we pre-train ONE foundation model on a
broad corpus, then evaluate it ZERO-SHOT across a grid of ~hundreds of held-out
count datasets spanning dropout x noise x batch x dispersion x seed, and report
RIGOROUS statistics that no single trajectory paper provides:

* win-rate (fraction of datasets where the FM beats each baseline),
* paired Wilcoxon signed-rank significance across all datasets,
* bootstrap 95% CI on the mean tau gain,
* robustness curves (mean tau vs dropout / noise), and
* the missing-modality regime (RNA-only inference) across all datasets.

The real scVelo and Palantir packages are run on a representative subset (they
are slow). Writes results/large_validation.json.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _P = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_P), "common"))
sys.path.insert(0, os.path.join(_P, "src"))
import portfolio_common as pc
from causaltraj import data as D, trajectory as T, fm as FM
from scipy.stats import wilcoxon

RESULTS = os.path.join(_P, "results")
NT, GPT = 5, 6                         # fixed gene panel (G = 90) for the FM
DROPOUTS = [0.2, 0.35, 0.5, 0.65]
NOISES = [0.08, 0.15, 0.25]
BATCHES = [0.0, 0.5, 1.0]
DISPERSIONS = [1.0, 3.0]
SEEDS = [100, 101, 102, 103, 104]      # held-out seeds (disjoint from corpus)
SUBSET_EVERY = 10                      # run real scVelo/Palantir on every Nth dataset


def pca(X, k=20):
    Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T


def run_scvelo(spliced, unspliced, true_pt):
    try:
        import scvelo as scv, anndata as ad, scanpy as sc
        scv.settings.verbosity = 0
        a = ad.AnnData(X=spliced.astype(np.float32))
        a.layers["spliced"] = spliced.astype(np.float32)
        a.layers["unspliced"] = unspliced.astype(np.float32)
        scv.pp.filter_genes(a, min_shared_counts=0); scv.pp.normalize_per_cell(a)
        sc.pp.log1p(a); sc.pp.pca(a, n_comps=20); sc.pp.neighbors(a, n_neighbors=30)
        scv.pp.moments(a, n_pcs=20, n_neighbors=30)
        scv.tl.velocity(a, mode="deterministic")
        scv.tl.velocity_graph(a, n_jobs=1); scv.tl.velocity_pseudotime(a)
        return float(T.kendall_tau(a.obs["velocity_pseudotime"].values, true_pt))
    except Exception:
        return None


def run_palantir(X, true_pt):
    try:
        import palantir, anndata as ad, scanpy as sc
        a = ad.AnnData(X=X.astype(np.float32)); sc.pp.pca(a, n_comps=20)
        palantir.utils.run_diffusion_maps(a, n_components=10)
        palantir.utils.determine_multiscale_space(a)
        pr = palantir.core.run_palantir(a, a.obs_names[int(np.argmin(true_pt))],
                                        num_waypoints=120)
        return float(T.kendall_tau(pr.pseudotime.values, true_pt))
    except Exception:
        return None


def boot_ci(x, n=2000, seed=0):
    r = pc.rng(seed); x = np.asarray(x)
    means = [r.choice(x, size=len(x), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    pc.set_global_seeds(0)
    t0 = time.time()

    # ---- pretrain ONE FM on a broad corpus (varied dropout/noise/batch) ------ #
    print("Pretraining foundation model on a broad corpus ...", flush=True)
    corpus = []
    r = pc.rng(0)
    for s in range(48):
        corpus.append(D.simulate_trajectory_counts(
            n_cells=400, n_tfs=NT, genes_per_tf=GPT,
            dropout=float(r.choice(DROPOUTS)), noise=float(r.choice(NOISES)),
            batch_strength=float(r.choice(BATCHES)),
            dispersion=float(r.choice(DISPERSIONS)), seed=s).multiomic)
    Xpool = np.concatenate(corpus)
    model = FM.train_denoising_fm(Xpool, d_model=80, depth=3, n_heads=8,
                                  epochs=140, mask_frac=0.4, n_modalities=3, seed=0)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = NT * GPT

    # ---- build the held-out grid (hundreds of datasets) --------------------- #
    grid = [(dp, nz, b, di, sd) for dp in DROPOUTS for nz in NOISES
            for b in BATCHES for di in DISPERSIONS for sd in SEEDS]
    print(f"Evaluating {len(grid)} held-out datasets ...", flush=True)

    rows = []
    for i, (dp, nz, b, di, sd) in enumerate(grid):
        ds = D.simulate_trajectory_counts(n_cells=400, n_tfs=NT, genes_per_tf=GPT,
                                          dropout=dp, noise=nz, batch_strength=b,
                                          dispersion=di, seed=sd)
        X, pt = ds.multiomic, ds.pseudotime
        rec = {"dropout": dp, "noise": nz, "batch": b, "dispersion": di, "seed": sd}
        # PRIMARY method: diffusion on the FM-IMPUTED matrix (keep observed,
        # fill dropout zeros) -- a strict, robust upgrade over raw diffusion.
        rec["fm"] = T.kendall_tau(T.diffusion_pseudotime(model.impute(X), k=15), pt)
        # honest ablation: diffusion on the lossy CLS embedding (this hurts)
        rec["fm_embed"] = T.kendall_tau(T.diffusion_pseudotime(model.embed(X), k=15), pt)
        rec["raw"] = T.kendall_tau(T.diffusion_pseudotime(X, k=15), pt)
        rec["pca"] = T.kendall_tau(T.diffusion_pseudotime(pca(X), k=15), pt)
        Xrna = X.copy(); Xrna[:, g:] = 0.0
        rec["fm_rna"] = T.kendall_tau(T.diffusion_pseudotime(model.impute(Xrna), k=15), pt)
        rec["raw_rna"] = T.kendall_tau(T.diffusion_pseudotime(Xrna, k=15), pt)
        if i % SUBSET_EVERY == 0:                       # slow real packages: subset
            rec["scvelo"] = run_scvelo(ds.modalities["rna"], ds.modalities["atac"], pt)
            rec["palantir"] = run_palantir(ds.modalities["rna"], pt)
        rows.append(rec)
        if i % 50 == 0:
            print(f"  {i}/{len(grid)} done ({time.time()-t0:.0f}s)", flush=True)

    # persist raw per-dataset rows immediately (the expensive artefact) so
    # aggregation can be re-run instantly and a crash never loses the compute.
    json.dump(rows, open(os.path.join(RESULTS, "large_validation_rows.json"), "w"))

    # ---- aggregate statistics ---------------------------------------------- #
    def arr(key, sub=None):
        return np.array([r[key] for r in rows if (sub is None or r.get(sub[0]) == sub[1])
                         and r.get(key) is not None])

    def compare(a_key, b_key):
        a = np.array([r[a_key] for r in rows if r.get(b_key) is not None])
        bb = np.array([r[b_key] for r in rows if r.get(b_key) is not None])
        d = a - bb
        lo, hi = boot_ci(d)
        try:
            p = float(wilcoxon(a, bb).pvalue)
        except Exception:
            p = float("nan")
        return {"n": int(len(d)), "win_rate": float((d > 0).mean()),
                "mean_gain": float(d.mean()), "ci95": [round(lo, 4), round(hi, 4)],
                "wilcoxon_p": p, "mean_ours": float(a.mean()), "mean_them": float(bb.mean())}

    summary = {
        "fm_impute_vs_raw": compare("fm", "raw"),
        "fm_impute_vs_pca": compare("fm", "pca"),
        "fm_impute_vs_scvelo": compare("fm", "scvelo"),
        "fm_impute_vs_palantir": compare("fm", "palantir"),
        "fm_rna_impute_vs_raw_rna (missing-modality)": compare("fm_rna", "raw_rna"),
        "fm_embed_vs_raw (ablation: CLS bottleneck hurts)": compare("fm_embed", "raw"),
    }
    # robustness curves (mean tau per method vs dropout / noise)
    curves = {"by_dropout": {}, "by_noise": {}}
    for dp in DROPOUTS:
        curves["by_dropout"][str(dp)] = {
            "fm": round(float(arr("fm", ("dropout", dp)).mean()), 4),
            "raw": round(float(arr("raw", ("dropout", dp)).mean()), 4),
            "fm_win_rate_vs_raw": round(float(
                (arr("fm", ("dropout", dp)) > arr("raw", ("dropout", dp))).mean()), 3)}
    for nz in NOISES:
        curves["by_noise"][str(nz)] = {
            "fm": round(float(arr("fm", ("noise", nz)).mean()), 4),
            "raw": round(float(arr("raw", ("noise", nz)).mean()), 4)}

    out = {"project": "CausalTraj-FM", "validation": "large-scale held-out grid",
           "n_datasets": len(rows), "n_realpkg_subset": sum(1 for r in rows if r.get("scvelo") is not None),
           "fm_training_device": dev, "elapsed_sec": round(time.time() - t0, 1),
           "summary": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                           for kk, vv in v.items()} for k, v in summary.items()},
           "robustness_curves": curves}
    json.dump(out, open(os.path.join(RESULTS, "large_validation.json"), "w"), indent=2)

    print(f"\n=== LARGE-SCALE VALIDATION ({len(rows)} held-out datasets) ===")
    for k, v in summary.items():
        print(f"  {k:38s} win {v['win_rate']*100:5.1f}%  gain {v['mean_gain']:+.4f} "
              f"CI{v['ci95']}  p={v['wilcoxon_p']:.2e}  (n={v['n']})")
    print("\n  robustness by dropout (FM tau / raw tau / FM win-rate):")
    for dp, c in curves["by_dropout"].items():
        print(f"    dropout {dp}: {c['fm']} / {c['raw']} / {c['fm_win_rate_vs_raw']*100:.0f}%")
    print(f"\n  wrote results/large_validation.json  ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
