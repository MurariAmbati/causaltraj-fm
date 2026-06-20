"""Isolated FM runner (subprocess): trains the denoising FM with torch in a
clean process with NO numba/scvelo loaded, avoiding the torch+numba coexistence
segfault seen when scvelo is imported in the same process. Reads X.npy + stage.npy,
trains, imputes, diffuses, writes |Spearman| vs stage.
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_P = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_P), "common"))
sys.path.insert(0, os.path.join(_P, "src"))
from causaltraj import fm as FM, trajectory as T          # noqa: E402
from scipy.stats import spearmanr                          # noqa: E402

Xf, sf, out = sys.argv[1], sys.argv[2], sys.argv[3]
X = np.load(Xf); stage = np.load(sf)
model = FM.train_denoising_fm(X, d_model=64, depth=2, n_heads=8, epochs=120,
                              mask_frac=0.4, batch=256, n_modalities=0, seed=0)
# rooted multi-component DPT on the FM-imputed matrix (root = earliest-stage cell);
# robust on branchy lineages where the single-eigenvector estimator fails.
root = int(np.argmin(stage))
pt = T.dpt_pseudotime(model.impute(X), root=root, k=30, n_comps=10)
rho = spearmanr(pt, stage).correlation
open(out, "w").write(str(float(abs(rho)) if np.isfinite(rho) else 0.0))
print("fm_ok")
