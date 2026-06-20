"""Branching-trajectory multi-omic simulator with a KNOWN causal TF cascade.

The generator is the validation backbone of CausalTraj-FM: because the
pseudotime and the causal transcription-factor (TF) activation order are
*planted*, recovery precision/recall, Kendall-tau, SHD and order-accuracy are
all genuinely measurable rather than asserted.

Generative model
----------------
**Pseudotime.** Each cell is assigned a latent pseudotime ``t in [0, 1]``. A
fraction of cells follow branch 0, the rest branch 1; the branch point sits at
``t_branch``. Pseudotime is the single ordering coordinate the trajectory
estimator must recover.

**Causal TF cascade.** ``K`` transcription factors activate in a planted linear
chain ``TF_0 -> TF_1 -> ... -> TF_{K-1}``. Activation of ``TF_k`` is a smooth
sigmoid in pseudotime centred at ``onset_k`` with ``onset_0 < onset_1 < ...``;
crucially each TF's activation is generated as a *linear non-Gaussian* function
of its parent plus an independent non-Gaussian (Laplace) innovation::

    a_0(t) = sigmoid(t; onset_0) + e_0
    a_k    = b * a_{k-1} + sigmoid(t; onset_k)_residual + e_k ,   e_k ~ Laplace

This is exactly the LiNGAM data-generating assumption (linear, acyclic,
non-Gaussian innovations), so the planted order ``0 -> 1 -> ... -> K-1`` is
identifiable from the activation series alone -- the property E2 exploits.

**Multi-omic with temporal lag.** Each TF drives a small gene module across
three modalities with a realistic causal lag *ATAC opens -> RNA rises ->
protein rises*. ATAC accessibility tracks ``a_k(t)``; RNA tracks ``a_k(t - lag_rna)``;
protein tracks ``a_k(t - 2*lag_rna)``. The lag is what lets multi-omic inputs
(E3) sharpen both pseudotime and causal-direction recovery beyond RNA alone.

**Cell-cycle confounder (E5).** An optional rapidly-dividing/cell-cycle signal
injects a strong oscillatory component shared across genes and uncorrelated
with the differentiation pseudotime -- the documented scVelo failure mode. It
inflates apparent variance along a spurious axis and degrades both pseudotime
and causal recovery.

A real-data path (:func:`load_paul15`) lazily tries scanpy's paul15
hematopoiesis dataset and is skipped cleanly when scanpy is absent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import portfolio_common as pc


def _sigmoid(x: np.ndarray, steepness: float = 12.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-steepness * x))


@dataclass
class TrajectoryDataset:
    """Container for a simulated multi-omic branching trajectory.

    Attributes
    ----------
    rna, atac, protein : (n_cells, n_genes) arrays
        Paired modalities. ``n_genes = K * genes_per_tf``.
    tf_activation : (n_cells, K) array
        The latent TF activation series (ground-truth causal variables).
    pseudotime : (n_cells,) array
        Ground-truth pseudotime in [0, 1].
    branch : (n_cells,) int array
        Branch label (0 or 1).
    causal_order : (K,) int array
        Ground-truth topological order of TF activations.
    tf_onsets : (K,) array
        Planted activation onset pseudotimes (strictly increasing).
    confounded : bool
        Whether the cell-cycle confounder was injected.
    """

    rna: np.ndarray
    atac: np.ndarray
    protein: np.ndarray
    tf_activation: np.ndarray
    pseudotime: np.ndarray
    branch: np.ndarray
    causal_order: np.ndarray
    tf_onsets: np.ndarray
    confounded: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.rna.shape[0]

    @property
    def n_tfs(self) -> int:
        return self.tf_activation.shape[1]

    def multiomic(self) -> np.ndarray:
        """Concatenated [RNA | ATAC | protein] feature matrix."""
        return np.concatenate([self.rna, self.atac, self.protein], axis=1)


def simulate_trajectory(
    n_cells: int = 600,
    n_tfs: int = 5,
    genes_per_tf: int = 6,
    *,
    branch_frac: float = 0.5,
    t_branch: float = 0.4,
    chain_coef: float = 0.9,
    lag_rna: float = 0.08,
    onset_spread: float = 0.7,
    noise: float = 0.15,
    confounder_strength: float = 0.0,
    seed: int = 0,
) -> TrajectoryDataset:
    """Simulate a branching multi-omic trajectory with a planted TF cascade.

    Parameters
    ----------
    n_cells, n_tfs, genes_per_tf
        Sizes. ``n_genes = n_tfs * genes_per_tf`` per modality.
    branch_frac
        Fraction of cells in branch 1 (after the branch point).
    t_branch
        Pseudotime at which the two branches diverge.
    chain_coef
        Linear coefficient ``b`` coupling ``a_k`` to its parent ``a_{k-1}``
        (the LiNGAM mixing strength that makes the order identifiable).
    lag_rna
        Causal lag in pseudotime units: ATAC leads RNA by ``lag_rna`` and RNA
        leads protein by ``lag_rna``.
    onset_spread
        TF onsets are spread across ``[0.1, 0.1 + onset_spread]``.
    noise
        Std of Gaussian observation noise added per modality.
    confounder_strength
        If > 0, inject the cell-cycle/rapid-division confounder (E5).
    seed
        Reproducibility seed (uses ``pc.rng``).

    Returns
    -------
    TrajectoryDataset
    """
    rng = pc.rng(seed)
    K = int(n_tfs)

    # --- pseudotime + branching -------------------------------------------- #
    t = rng.uniform(0.0, 1.0, size=n_cells)
    t.sort()  # store cells in true pseudotime order for clean monotonicity tests
    branch = np.zeros(n_cells, dtype=int)
    post = t > t_branch
    # assign a branch label only after the branch point
    flip = rng.uniform(size=n_cells) < branch_frac
    branch[post & flip] = 1

    # --- planted TF activation cascade (LiNGAM-generating) ----------------- #
    onsets = np.linspace(0.1, 0.1 + onset_spread, K)
    causal_order = np.arange(K)  # planted topological order 0 -> 1 -> ... -> K-1

    a = np.zeros((n_cells, K))
    # branch divergence: branch 1 cells shift later TFs' drive (a real fork)
    branch_shift = 0.15 * branch

    def laplace(scale: float, size) -> np.ndarray:
        # non-Gaussian innovation -> LiNGAM identifiability
        return rng.laplace(0.0, scale, size=size)

    for k in range(K):
        drive = _sigmoid(t - onsets[k] - (branch_shift if k >= 2 else 0.0))
        innov = laplace(0.25, n_cells)
        if k == 0:
            a[:, k] = drive + innov
        else:
            a[:, k] = chain_coef * a[:, k - 1] + drive + innov

    # --- multi-omic readout with temporal lag ------------------------------ #
    # build lagged activation by interpolating each TF curve over pseudotime
    def lagged_activation(shift: float) -> np.ndarray:
        out = np.empty_like(a)
        for k in range(K):
            out[:, k] = np.interp(t - shift, t, a[:, k])
        return out

    a_atac = a                          # accessibility leads
    a_rna = lagged_activation(lag_rna)  # RNA follows ATAC
    a_prot = lagged_activation(2 * lag_rna)

    def expand(act: np.ndarray) -> np.ndarray:
        # each TF drives `genes_per_tf` genes with random positive loadings
        loadings = rng.uniform(0.5, 1.5, size=(K, genes_per_tf))
        cols = []
        for k in range(K):
            cols.append(np.outer(act[:, k], loadings[k]))
        return np.concatenate(cols, axis=1)

    rna = expand(a_rna)
    atac = expand(a_atac)
    protein = expand(a_prot)

    # --- optional cell-cycle / rapid-division confounder (E5) -------------- #
    confounded = confounder_strength > 0.0
    if confounded:
        # a strong oscillation in a latent cell-cycle phase, shared across genes,
        # uncorrelated with differentiation pseudotime -> spurious variance axis
        phase = rng.uniform(0.0, 2 * np.pi, size=n_cells)
        cc = np.sin(phase)[:, None]
        for M in (rna, atac, protein):
            g = M.shape[1]
            shared = rng.uniform(0.5, 1.5, size=(1, g))
            M += confounder_strength * cc * shared

    # observation noise
    rna = rna + rng.normal(0.0, noise, size=rna.shape)
    atac = atac + rng.normal(0.0, noise, size=atac.shape)
    protein = protein + rng.normal(0.0, noise, size=protein.shape)

    return TrajectoryDataset(
        rna=rna,
        atac=atac,
        protein=protein,
        tf_activation=a,
        pseudotime=t,
        branch=branch,
        causal_order=causal_order,
        tf_onsets=onsets,
        confounded=confounded,
        meta={
            "source": "synthetic",
            "n_tfs": K,
            "genes_per_tf": genes_per_tf,
            "chain_coef": chain_coef,
            "lag_rna": lag_rna,
            "confounder_strength": confounder_strength,
            "rna_hash": pc.hash_array(rna),
        },
    )


def load_paul15(n_tfs: int = 6):
    """Lazily load scanpy's paul15 hematopoiesis dataset for the real-data path.

    Returns a dict with ``X`` (cells x genes log-expression), a list of TF gene
    names actually found in the dataset, and the cell-type labels. Raises
    ``ImportError`` (so callers can ``pytest.importorskip``/skip) when scanpy is
    not installed or the dataset cannot be fetched.

    The TF panel is a curated set of canonical myeloid/erythroid regulators with
    a roughly known temporal activation order along hematopoietic differentiation
    (Gata1/Gata2 early erythroid, Spi1/Cebpa myeloid, Klf1 late erythroid),
    used by E6 to order TF activations with LiNGAM on real data.
    """
    try:
        import scanpy as sc  # noqa: F401
    except Exception as e:  # pragma: no cover - environment dependent
        raise ImportError("scanpy not available for paul15 real-data path") from e

    adata = sc.datasets.paul15()
    # canonical hematopoietic TFs with an approximate known activation order
    tf_panel = ["Gata2", "Gata1", "Klf1", "Spi1", "Cebpa", "Fli1",
                "Zfpm1", "Mpo", "Elane", "Car2"]
    present = [g for g in tf_panel if g in list(adata.var_names)]
    X = np.asarray(adata.X, dtype=float)
    return {
        "X": X,
        "tf_genes": present,
        "var_names": list(adata.var_names),
        "obs_names": list(adata.obs_names),
        "cell_types": list(adata.obs.get("paul15_clusters", [])),
        "source": "paul15",
    }


# --------------------------------------------------------------------------- #
# Realistic single-cell COUNT model (sparse, dropout, library size, batch)
# --------------------------------------------------------------------------- #
def _field_to_counts(field: np.ndarray, rng: np.random.Generator, *,
                     dropout: float = 0.4, depth: float = 40.0,
                     dispersion: float = 2.0,
                     batch_factor: Optional[np.ndarray] = None,
                     gain: float = 0.9) -> np.ndarray:
    """Map a continuous latent expression field to log-normalised counts.

    Pipeline (the standard scRNA-seq forward model):

    1. ``rate = exp(gain * centred field)`` -> a positive, log-normal expression
       rate, normalised to a per-cell relative abundance;
    2. multiply by a per-cell **library size** ``lib ~ LogNormal`` and an optional
       per-gene multiplicative **batch factor**;
    3. sample **negative-binomial** counts (mean = rate*lib, size = dispersion)
       to capture overdispersion;
    4. apply Bernoulli **dropout** (technical zeros);
    5. CP-median normalise and ``log1p`` (the routine scanpy preprocessing).

    The result is sparse and noisy like real data, so raw kNN/diffusion degrades
    and a learned denoiser has something to recover.
    """
    f = field - field.mean(axis=0, keepdims=True)
    rate = np.exp(gain * f)
    rate = rate / rate.mean(axis=1, keepdims=True)
    lib = rng.lognormal(np.log(depth), 0.4, size=(field.shape[0], 1))
    mu = rate * lib
    if batch_factor is not None:
        mu = mu * batch_factor[None, :]
    mu = np.clip(mu, 1e-6, 1e4)
    # negative-binomial: p = size/(size+mu), mean == mu
    p = dispersion / (dispersion + mu)
    counts = rng.negative_binomial(dispersion, p).astype(float)
    counts[rng.random(counts.shape) < dropout] = 0.0
    sf = counts.sum(axis=1, keepdims=True)
    sf[sf == 0] = 1.0
    return np.log1p(counts / sf * np.median(counts.sum(axis=1)))


@dataclass
class CountTrajectoryDataset:
    """Realistic-count version of :class:`TrajectoryDataset`.

    ``multiomic`` is the log-normalised [RNA | ATAC | protein] matrix (the model
    input); ``raw_counts`` keeps the pre-normalisation integer counts; the latent
    ``pseudotime``/``causal_order``/``tf_activation`` ground truth is inherited
    from the underlying continuous trajectory.
    """
    multiomic: np.ndarray                 # (n_cells, 3 * genes_per_modality)
    modalities: Dict[str, np.ndarray]     # per-modality log-normalised matrices
    pseudotime: np.ndarray
    branch: np.ndarray
    causal_order: np.ndarray
    tf_activation: np.ndarray
    n_genes_per_modality: int
    confounded: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.multiomic.shape[0]

    def modality_slices(self):
        g = self.n_genes_per_modality
        return {"rna": slice(0, g), "atac": slice(g, 2 * g),
                "protein": slice(2 * g, 3 * g)}


def simulate_trajectory_counts(
    n_cells: int = 400, n_tfs: int = 5, genes_per_tf: int = 8, *,
    dropout: float = 0.4, depth: float = 40.0, dispersion: float = 2.0,
    batch_strength: float = 0.5, noise: float = 0.12,
    confounder_strength: float = 0.0, seed: int = 0,
) -> CountTrajectoryDataset:
    """Branching multi-omic trajectory observed through a realistic count model.

    Wraps :func:`simulate_trajectory` (which provides the latent program and the
    ground-truth pseudotime/causal order) and renders each modality as sparse,
    dropout-ridden, library-size-variable, batch-confounded counts via
    :func:`_field_to_counts`. ``batch_strength`` controls a per-gene batch factor
    applied to the RNA modality (a per-section/sample effect).
    """
    ds = simulate_trajectory(n_cells=n_cells, n_tfs=n_tfs,
                             genes_per_tf=genes_per_tf, noise=noise,
                             confounder_strength=confounder_strength, seed=seed)
    rng = pc.rng(seed + 7_777)
    gpm = ds.rna.shape[1]
    bf = rng.lognormal(0.0, batch_strength, size=gpm) if batch_strength > 0 else None
    rna = _field_to_counts(ds.rna, rng, dropout=dropout, depth=depth,
                           dispersion=dispersion, batch_factor=bf)
    atac = _field_to_counts(ds.atac, rng, dropout=dropout, depth=depth,
                            dispersion=dispersion)
    prot = _field_to_counts(ds.protein, rng, dropout=dropout * 0.5,
                            depth=depth, dispersion=dispersion)
    multiomic = np.concatenate([rna, atac, prot], axis=1)
    return CountTrajectoryDataset(
        multiomic=multiomic,
        modalities={"rna": rna, "atac": atac, "protein": prot},
        pseudotime=ds.pseudotime, branch=ds.branch,
        causal_order=ds.causal_order, tf_activation=ds.tf_activation,
        n_genes_per_modality=gpm, confounded=ds.confounded,
        meta={"source": "synthetic_counts", "dropout": dropout,
              "depth": depth, "dispersion": dispersion,
              "batch_strength": batch_strength,
              "sparsity": float((multiomic == 0).mean())},
    )


def simulate_count_corpus(n_trajectories: int, *, base_seed: int = 0,
                          n_tfs: int = 5, genes_per_tf: int = 8, **kw):
    """A corpus of independent count trajectories for FM pre-training."""
    return [simulate_trajectory_counts(n_tfs=n_tfs, genes_per_tf=genes_per_tf,
                                       seed=base_seed + i, **kw)
            for i in range(n_trajectories)]
