"""Add scanpy's DPT (the official diffusion-pseudotime, Haghverdi 2016) as an
additional published baseline on the 360-dataset grid.

Reuses the FM/raw/pca scores already saved in large_validation_rows.json (no GPU,
no re-pretraining): we only regenerate each dataset by its seeded config and run
scanpy DPT, then recompute the FM-vs-DPT win-rate / Wilcoxon. CPU-only.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _P = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_P), "common"))
sys.path.insert(0, os.path.join(_P, "src"))
import portfolio_common as pc
from causaltraj import data as D, trajectory as T
from scipy.stats import wilcoxon

RESULTS = os.path.join(_P, "results")
NT, GPT = 5, 6


def dpt_score(X, true_pt):
    import scanpy as sc, anndata as ad
    a = ad.AnnData(X=X.astype("float32"))
    sc.pp.pca(a, n_comps=min(20, X.shape[1] - 1))
    sc.pp.neighbors(a, n_neighbors=15)
    sc.tl.diffmap(a)
    a.uns["iroot"] = int(np.argmin(true_pt))      # earliest cell as root (fair)
    sc.tl.dpt(a)
    pt = np.asarray(a.obs["dpt_pseudotime"].values, dtype=float)
    pt[~np.isfinite(pt)] = 0.0
    return T.kendall_tau(pt, true_pt)


def boot_ci(x, n=2000, seed=0):
    r = pc.rng(seed); x = np.asarray(x)
    m = [r.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)


def main():
    rows = json.load(open(os.path.join(RESULTS, "large_validation_rows.json")))
    t0 = time.time()
    print(f"Adding scanpy DPT baseline to {len(rows)} datasets ...", flush=True)
    for i, r in enumerate(rows):
        ds = D.simulate_trajectory_counts(n_cells=400, n_tfs=NT, genes_per_tf=GPT,
                                          dropout=r["dropout"], noise=r["noise"],
                                          batch_strength=r["batch"],
                                          dispersion=r["dispersion"], seed=r["seed"])
        r["dpt"] = dpt_score(ds.multiomic, ds.pseudotime)
        if i % 60 == 0:
            print(f"  {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)

    fm = np.array([r["fm"] for r in rows])
    dpt = np.array([r["dpt"] for r in rows])
    raw = np.array([r["raw"] for r in rows])
    d = fm - dpt
    summary = {
        "n": len(rows),
        "fm_impute_vs_scanpy_dpt": {
            "win_rate": round(float((d > 0).mean()), 4),
            "mean_gain": round(float(d.mean()), 4),
            "ci95": list(boot_ci(d)),
            "wilcoxon_p": float(wilcoxon(fm, dpt).pvalue),
            "mean_fm": round(float(fm.mean()), 4),
            "mean_dpt": round(float(dpt.mean()), 4),
        },
        "scanpy_dpt_vs_raw_diffusion": {
            "mean_dpt": round(float(dpt.mean()), 4),
            "mean_raw": round(float(raw.mean()), 4),
            "note": "DPT and our raw diffusion are both diffusion-pseudotime variants",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(rows, open(os.path.join(RESULTS, "large_validation_rows.json"), "w"))
    json.dump(summary, open(os.path.join(RESULTS, "dpt_baseline.json"), "w"), indent=2)
    print("\n=== FM-impute vs scanpy DPT (360 datasets) ===")
    s = summary["fm_impute_vs_scanpy_dpt"]
    print(f"  win {s['win_rate']*100:.1f}%  gain {s['mean_gain']:+.4f} CI{s['ci95']} "
          f"p={s['wilcoxon_p']:.2e}  (FM {s['mean_fm']} vs DPT {s['mean_dpt']})")
    print(f"  scanpy DPT mean tau {summary['scanpy_dpt_vs_raw_diffusion']['mean_dpt']} "
          f"vs our raw diffusion {summary['scanpy_dpt_vs_raw_diffusion']['mean_raw']}")
    print(f"  wrote dpt_baseline.json ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
