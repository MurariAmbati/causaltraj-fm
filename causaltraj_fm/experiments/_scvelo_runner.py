"""Isolated scVelo runner (called as a subprocess so a C/numba segfault in
scvelo cannot kill the parent validation). Reads an .h5ad + a stage .npy,
computes deterministic velocity pseudotime, writes |Spearman| vs stage to a file.
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import anndata as ad
import scanpy as sc
import scvelo as scv
from scipy.stats import spearmanr

h5ad, npy, out = sys.argv[1], sys.argv[2], sys.argv[3]
a = ad.read_h5ad(h5ad)
stage = np.load(npy)
scv.settings.verbosity = 0
scv.pp.filter_genes(a, min_shared_counts=0)
scv.pp.normalize_per_cell(a)
sc.pp.log1p(a)
sc.pp.pca(a, n_comps=30)
sc.pp.neighbors(a, n_neighbors=30)
scv.pp.moments(a, n_pcs=30, n_neighbors=30)
scv.tl.velocity(a, mode="deterministic")
scv.tl.velocity_graph(a, n_jobs=1)
scv.tl.velocity_pseudotime(a)
pt = a.obs["velocity_pseudotime"].values
rho = spearmanr(pt, stage).correlation
val = float(abs(rho)) if np.isfinite(rho) else 0.0
open(out, "w").write(str(val))
print("scvelo_ok", val)
