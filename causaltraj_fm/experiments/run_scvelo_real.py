"""Standalone scVelo runner for a REAL dataset (own process, numba only, no torch).

scVelo segfaults when its numba kernels coexist with torch or are spawned from a
numba-loaded parent; running it as its OWN top-level process avoids that. Loads a
real scVelo dataset (which has spliced/unspliced), subsamples, runs deterministic
velocity pseudotime, and writes |Spearman| vs the ordinal lineage stage.

The whole body is under ``if __name__ == '__main__'`` because scVelo uses
multiprocessing internally and Windows 'spawn' re-imports the module -- without
the guard that re-import re-runs the work and warns/hangs.

Usage:  python run_scvelo_real.py <dataset> <out.txt>
"""
import sys, os, warnings


def main():
    warnings.filterwarnings("ignore")
    import numpy as np
    from scipy.stats import spearmanr

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "vrd", os.path.join(here, "validate_real_datasets.py"))
    vrd = importlib.util.module_from_spec(spec); spec.loader.exec_module(vrd)

    import scvelo as scv
    import scanpy as sc

    name, out = sys.argv[1], sys.argv[2]
    smap = vrd.STAGE_MAPS[name]
    ckey = vrd.CLUSTER_KEYS.get(name, "clusters")
    a = vrd.load(name)
    cl = a.obs[ckey].astype(str).values
    a = a[np.array([c in smap for c in cl])].copy()
    if a.n_obs > 1500:
        sel = np.sort(np.random.default_rng(0).choice(a.n_obs, 1500, replace=False))
        a = a[sel].copy()
    stage = np.array([smap[c] for c in a.obs[ckey].astype(str).values], float)

    scv.settings.verbosity = 0
    scv.pp.filter_genes(a, min_shared_counts=10)
    scv.pp.normalize_per_cell(a)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=30)
    sc.pp.neighbors(a, n_neighbors=30)
    scv.pp.moments(a, n_pcs=30, n_neighbors=30)
    scv.tl.velocity(a, mode="deterministic")
    scv.tl.velocity_graph(a, n_jobs=1)
    scv.tl.velocity_pseudotime(a)
    pt = np.asarray(a.obs["velocity_pseudotime"].values, dtype=float)
    rho = spearmanr(pt, stage).correlation
    val = float(abs(rho)) if np.isfinite(rho) else 0.0
    open(out, "w").write(str(val))
    print(f"scVelo {name}: |Spearman|={val:.4f} (n={a.n_obs})", flush=True)


if __name__ == "__main__":
    main()
