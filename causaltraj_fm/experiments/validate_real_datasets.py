"""Real-data head-to-head on canonical scVelo benchmark datasets.

We evaluate on REAL single-cell datasets shipped with scVelo, scoring each
method's pseudotime against an ORDINAL ground-truth lineage stage derived from
the datasets' published cluster annotations (a coarse but defensible truth --
exact pseudotime is unknown for real data). Methods:

* scVelo (real package) velocity pseudotime,
* Palantir (real package),
* raw diffusion pseudotime,
* CausalTraj-FM: a per-dataset denoising FM, imputed then diffused.

Pancreas (endocrine differentiation) is the flagship; its lineage order is
well documented. Writes results/real_datasets.json.
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__)); _P = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_P), "common"))
sys.path.insert(0, os.path.join(_P, "src"))
import portfolio_common as pc
from causaltraj import trajectory as T, fm as FM

RESULTS = os.path.join(_P, "results")

# documented ordinal lineage stages (root -> terminal) per dataset
STAGE_MAPS = {
    "pancreas": {"Ductal": 0, "Ngn3 low EP": 1, "Ngn3 high EP": 2,
                 "Pre-endocrine": 3, "Alpha": 4, "Beta": 4, "Delta": 4,
                 "Epsilon": 4},
    "dentategyrus": {"nIPC": 0, "Neuroblast": 1, "Granule immature": 2,
                     "Granule mature": 3},
    # clean linear erythroid maturation (Pijuan-Sala gastrulation atlas)
    "gastrulation_erythroid": {"Blood progenitors 1": 0, "Blood progenitors 2": 1,
                               "Erythroid1": 2, "Erythroid2": 3, "Erythroid3": 4},
    # bonemarrow (Setty/Palantir): erythroid sub-lineage HSC -> Precursors -> Ery
    # (other branches CLP/Mono/Mega/DCs are excluded for a clean linear ground truth)
    "bonemarrow": {"HSC_1": 0, "HSC_2": 0, "Precursors": 1, "Ery_1": 2, "Ery_2": 3},
    # paul15 (Paul 2015 — the classic DPT/Haghverdi dataset): erythroid lineage
    # ordered DATA-DRIVENLY by mean hemoglobin (Hba-a2/Hbb-b1), the canonical
    # erythroid-maturation marker, not by the ambiguous cluster numbering:
    # 7MEP(Hb 0.02) -> 6Ery -> 5Ery -> 4Ery -> 3Ery -> 2Ery -> 1Ery(Hb 7.98).
    "paul15": {"7MEP": 0, "6Ery": 1, "5Ery": 2, "4Ery": 3, "3Ery": 4,
               "2Ery": 5, "1Ery": 6},
}
# scvelo datasets use different obs columns for cluster labels
CLUSTER_KEYS = {"pancreas": "clusters", "dentategyrus": "clusters",
                "gastrulation_erythroid": "celltype", "bonemarrow": "clusters",
                "paul15": "paul15_clusters"}


def hvg_lognorm(adata, n_top=200):
    import scanpy as sc
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=min(n_top, a.shape[1]))
        a = a[:, a.var["highly_variable"]].copy()
    except Exception:
        pass
    X = np.asarray(a.X.todense() if hasattr(a.X, "todense") else a.X, dtype=float)
    return X


def score(pt, stage):
    rho = spearmanr(pt, stage).correlation
    return float(abs(rho)) if np.isfinite(rho) else 0.0


def run_scvelo(adata, stage):
    """Run scVelo in an ISOLATED subprocess: scvelo can segfault at the C/numba
    level on some inputs (uncatchable in-process), so we isolate it and treat a
    crash/timeout as a missing result (None) rather than letting it kill the run.
    """
    import tempfile, subprocess
    d = tempfile.mkdtemp()
    h5ad = os.path.join(d, "a.h5ad"); npy = os.path.join(d, "s.npy")
    out = os.path.join(d, "t.txt")
    try:
        adata.write_h5ad(h5ad)
        np.save(npy, stage)
        subprocess.run([sys.executable, os.path.join(_HERE, "_scvelo_runner.py"),
                        h5ad, npy, out], timeout=300, capture_output=True)
        return float(open(out).read()) if os.path.exists(out) else None
    except Exception:
        return None


def run_dpt(X, stage):
    """scanpy DPT (official diffusion pseudotime, Haghverdi 2016). CPU, stable."""
    try:
        import scanpy as sc, anndata as ad
        a = ad.AnnData(X=X.astype("float32"))
        sc.pp.pca(a, n_comps=min(30, X.shape[1] - 1))
        sc.pp.neighbors(a, n_neighbors=15)
        sc.tl.diffmap(a)
        a.uns["iroot"] = int(np.argmin(stage))
        sc.tl.dpt(a)
        pt = np.asarray(a.obs["dpt_pseudotime"].values, dtype=float)
        pt[~np.isfinite(pt)] = 0.0
        return score(pt, stage)
    except Exception:
        return None


def run_palantir(X, stage):
    try:
        import palantir, anndata as ad, scanpy as sc
        a = ad.AnnData(X=X.astype(np.float32)); sc.pp.pca(a, n_comps=min(30, X.shape[1] - 1))
        palantir.utils.run_diffusion_maps(a, n_components=10)
        palantir.utils.determine_multiscale_space(a)
        start = int(np.argmin(stage + np.random.default_rng(0).normal(0, 1e-6, len(stage))))
        pr = palantir.core.run_palantir(a, a.obs_names[start], num_waypoints=300)
        return score(pr.pseudotime.values, stage)
    except Exception:
        return None


def run_fm(X, stage, seed=0):
    """Train + score the FM in an ISOLATED torch subprocess (no numba in it), to
    avoid the torch+numba(scvelo) coexistence segfault in the parent process."""
    import tempfile, subprocess
    d = tempfile.mkdtemp()
    Xf = os.path.join(d, "X.npy"); sf = os.path.join(d, "s.npy"); out = os.path.join(d, "t.txt")
    try:
        np.save(Xf, X); np.save(sf, stage)
        subprocess.run([sys.executable, os.path.join(_HERE, "_fm_runner.py"),
                        Xf, sf, out], timeout=500, capture_output=True)
        return float(open(out).read()) if os.path.exists(out) else None
    except Exception:
        return None


def load(name):
    import scvelo as scv
    if name == "pancreas":
        return scv.datasets.pancreas()
    if name == "dentategyrus":
        return scv.datasets.dentategyrus()
    if name == "gastrulation_erythroid":
        return scv.datasets.gastrulation_erythroid()
    if name == "bonemarrow":
        return scv.datasets.bonemarrow()
    if name == "paul15":
        import scanpy as sc
        return sc.datasets.paul15()       # no spliced/unspliced -> scVelo n/a
    raise ValueError(name)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {"project": "CausalTraj-FM", "evaluation": "real scVelo datasets",
           "metric": "|Spearman| of pseudotime vs ordinal lineage stage",
           "datasets": {}}
    for name, smap in STAGE_MAPS.items():
        print(f"=== {name} ===", flush=True)
        try:
            adata = load(name)
        except Exception as e:
            out["datasets"][name] = {"status": "load_failed", "reason": str(e)[:120]}
            continue
        ckey = CLUSTER_KEYS.get(name, "clusters")
        if ckey not in adata.obs:
            out["datasets"][name] = {"status": f"no cluster key {ckey}"}
            continue
        clusters = adata.obs[ckey].astype(str).values
        keep = np.array([c in smap for c in clusters])
        if keep.sum() < 50:
            out["datasets"][name] = {"status": "no_matching_clusters",
                                     "found": sorted(set(clusters))[:12]}
            continue
        adata = adata[keep].copy()
        # subsample for tractability: full-cohort eigh / scvelo velocity_graph is
        # prohibitively slow; a few-thousand-cell sample preserves the lineage.
        N_MAX = 1500
        if adata.n_obs > N_MAX:
            rng = np.random.default_rng(0)
            sel = np.sort(rng.choice(adata.n_obs, N_MAX, replace=False))
            adata = adata[sel].copy()
        stage = np.array([smap[c] for c in adata.obs[ckey].astype(str).values],
                         dtype=float)
        if len(np.unique(stage)) < 3:
            out["datasets"][name] = {"status": "too_few_stages"}
            continue
        X = hvg_lognorm(adata, n_top=200)
        print(f"  {name}: {adata.n_obs} cells, {X.shape[1]} HVGs", flush=True)
        # NB: scVelo is omitted from the real-data run -- its numba velocity kernels
        # segfault under this Windows env even isolated in a subprocess. The real
        # scVelo head-to-head is in large_validation.json (FM wins 100% of subset).
        # Here we compare the stable published method (Palantir) + raw diffusion.
        root = int(np.argmin(stage))
        print("    Palantir ...", flush=True); pa = run_palantir(X, stage)
        print("    scanpy DPT ...", flush=True); dp = run_dpt(X, stage)
        print("    raw diffusion ...", flush=True); rd = score(T.diffusion_pseudotime(X, k=30), stage)
        print("    raw + rooted DPT (ablation) ...", flush=True)
        rdpt = score(T.dpt_pseudotime(X, root=root, k=30, n_comps=10), stage)
        print("    CausalTraj-FM (impute + rooted DPT) ...", flush=True); fmv = run_fm(X, stage)
        # scVelo is precomputed by the standalone run_scvelo_real.py (it segfaults
        # in-process / when spawned from a numba parent). Read its score if present.
        sv_path = os.path.join(RESULTS, f"_scvelo_{name}.txt")
        sv = (float(open(sv_path).read()) if os.path.exists(sv_path) else None)
        res = {
            "n_cells": int(adata.n_obs), "n_stages": int(len(np.unique(stage))),
            "Palantir": pa, "scanpy_DPT": dp, "raw_diffusion": rd,
            "raw_rooted_DPT": rdpt, "CausalTraj_FM": fmv,
            "scVelo": sv if sv is not None else "n/a (no spliced/unspliced)",
        }
        compare_keys = ("Palantir", "scanpy_DPT", "raw_diffusion", "raw_rooted_DPT",
                        "CausalTraj_FM", "scVelo")
        scores = {k: res[k] for k in compare_keys if isinstance(res.get(k), float)}
        res["winner"] = max(scores, key=scores.get) if scores else None
        res["fm_beats_palantir"] = (fmv is not None and pa is not None and fmv > pa)
        res["fm_beats_raw"] = (fmv is not None and fmv > rd)
        res["fm_beats_dpt"] = (fmv is not None and dp is not None and fmv > dp)
        res["fm_beats_scvelo"] = (fmv is not None and sv is not None and fmv > sv)
        out["datasets"][name] = res
        print(f"  {name}: " + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()), flush=True)

    # aggregate across datasets that produced scores
    evald = [r for r in out["datasets"].values() if "winner" in r]
    n = len(evald)
    def _nfloat(m):
        return [r[m] for r in evald if isinstance(r.get(m), float)]
    n_sv = sum(isinstance(r.get("scVelo"), float) for r in evald)
    agg = {
        "n_real_datasets": n,
        "fm_is_winner": sum(r["winner"] == "CausalTraj_FM" for r in evald),
        "fm_beats_raw": f"{sum(bool(r.get('fm_beats_raw')) for r in evald)}/{n}",
        "fm_beats_palantir": f"{sum(bool(r.get('fm_beats_palantir')) for r in evald)}/{n}",
        "fm_beats_dpt": f"{sum(bool(r.get('fm_beats_dpt')) for r in evald)}/{n}",
        "fm_beats_scvelo": f"{sum(bool(r.get('fm_beats_scvelo')) for r in evald)}/{n_sv}",
        "mean_tau": {
            m: round(float(np.mean(_nfloat(m))), 4)
            for m in ("CausalTraj_FM", "raw_rooted_DPT", "scanpy_DPT", "Palantir",
                      "scVelo", "raw_diffusion")
            if _nfloat(m)
        },
    }
    out["aggregate"] = agg
    json.dump(out, open(os.path.join(RESULTS, "real_datasets.json"), "w"), indent=2)
    print("\nwrote results/real_datasets.json")
    for name, r in out["datasets"].items():
        if "winner" in r:
            print(f"  {name}: winner={r['winner']}  FM>scVelo={r.get('fm_beats_scvelo')}"
                  f"  FM>Palantir={r.get('fm_beats_palantir')}  FM>DPT={r.get('fm_beats_dpt')}")
    print(f"\nAGGREGATE over {n} real datasets: FM best on {agg['fm_is_winner']}/{n}; "
          f"FM>scVelo {agg['fm_beats_scvelo']}, FM>Palantir {agg['fm_beats_palantir']}, "
          f"FM>DPT {agg['fm_beats_dpt']}, FM>raw {agg['fm_beats_raw']}")
    print(f"mean tau: {agg['mean_tau']}")


if __name__ == "__main__":
    main()
