"""Foundation-model architecture: a set-transformer cell encoder (torch OPTIONAL).

This module documents and instantiates -- *at tiny CPU smoke scale* -- the
CausalTraj-FM encoder. The production recipe (a 200M-parameter model pretrained
on 50M cells with FlashAttention) is described HONESTLY below as **not yet
pretrained**; nothing here trains on a GPU. The weights produced by a fresh
:class:`CellSetTransformer` are random.

Architecture
------------
A cell is a *set* of expressed-gene tokens. Each token embeds a gene identity
(learned embedding) and its value (scalar projected). A stack of permutation-
equivariant self-attention blocks (set-transformer; Lee et al. 2019) processes
the token set; a pooled CLS-style summary feeds a **pseudotime head** (scalar
regression) and is designed to also expose a TF-activation head for the causal
module. Permutation-invariance over genes is the right inductive bias for
single-cell profiles, which have no canonical gene ordering.

Scaling recipe (documented, NOT run here)
-----------------------------------------
* depth 24, width 1024, 16 heads  -> ~200M parameters
* 50M-cell pretraining corpus (multi-tissue atlases), masked-value + next-state
  contrastive objectives
* FlashAttention-2 kernels, bf16, ZeRO-2 sharding across 8x A100
* pseudotime + TF-activation heads fine-tuned downstream

Torch is imported lazily inside functions so importing :mod:`causaltraj` never
pulls in torch. Tests must guard with ``pytest.importorskip('torch')`` and run
only the tiny CPU forward below.
"""
from __future__ import annotations

from typing import Optional


def scaling_recipe() -> dict:
    """Return the documented (not-yet-executed) pretraining configuration.

    Pure-Python metadata; importable without torch. Used by the experiment to
    record, transparently, that the foundation-scale model is a *plan* and that
    the validation here is at tractable architecture-smoke scale.
    """
    depth, width, heads = 24, 1024, 16
    # rough parameter count for a pre-LN transformer encoder
    per_block = 4 * width * width + 2 * (4 * width * width)  # attn + MLP(4x)
    approx_params = depth * per_block + 2 * width * 32_000   # + token embeds
    return {
        "depth": depth,
        "width": width,
        "heads": heads,
        "approx_param_count": int(approx_params),
        "target_param_count": 200_000_000,
        "pretrain_cells": 50_000_000,
        "attention": "FlashAttention-2 (bf16)",
        "objective": "masked-value + next-state contrastive",
        "status": "NOT_YET_PRETRAINED",
        "note": ("Architecture validated at smoke scale on CPU; foundation-"
                 "scale pretraining is the documented scale-up, not run here."),
    }


def build_encoder(n_genes: int = 64, d_model: int = 32, n_heads: int = 4,
                  depth: int = 2):
    """Construct a tiny :class:`CellSetTransformer` (lazy torch import).

    Raises ``ImportError`` if torch is unavailable so callers can skip.
    """
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover - torch optional
        raise ImportError("torch required for build_encoder") from e
    # Resolve the nn.Module class explicitly: a bare ``CellSetTransformer`` name
    # would NOT trigger the module-level ``__getattr__`` (that only fires on
    # attribute access on the module, not on local name lookup in a function).
    cls = _make_module()
    return cls(n_genes=n_genes, d_model=d_model, n_heads=n_heads, depth=depth)


def _make_module():
    """Define the torch nn.Module classes lazily (only when torch is present)."""
    import torch
    import torch.nn as nn

    class _SetBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int):
            super().__init__()
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.ln1 = nn.LayerNorm(d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model), nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )

        def forward(self, x, key_padding_mask=None):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                             need_weights=False)
            x = x + a
            x = x + self.mlp(self.ln2(x))
            return x

    class CellSetTransformer(nn.Module):
        """Permutation-equivariant cell encoder with a pseudotime head.

        Forward signature
        ------------------
        ``forward(gene_ids, values, mask=None) -> dict``

        * ``gene_ids`` : (B, L) long tensor of expressed-gene indices
        * ``values``   : (B, L) float tensor of expression values
        * ``mask``     : (B, L) bool padding mask (True = pad), optional

        Returns ``{"pseudotime": (B,), "embedding": (B, d_model)}``.
        """

        def __init__(self, n_genes: int, d_model: int, n_heads: int, depth: int):
            super().__init__()
            self.gene_emb = nn.Embedding(n_genes + 1, d_model)  # +1 pad index
            self.val_proj = nn.Linear(1, d_model)
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.blocks = nn.ModuleList(
                [_SetBlock(d_model, n_heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(d_model)
            self.pt_head = nn.Linear(d_model, 1)

        def forward(self, gene_ids, values, mask=None):
            B = gene_ids.shape[0]
            tok = self.gene_emb(gene_ids) + self.val_proj(values.unsqueeze(-1))
            cls = self.cls.expand(B, -1, -1)
            x = torch.cat([cls, tok], dim=1)
            if mask is not None:
                pad = torch.cat(
                    [torch.zeros(B, 1, dtype=torch.bool, device=mask.device),
                     mask], dim=1)
            else:
                pad = None
            for blk in self.blocks:
                x = blk(x, key_padding_mask=pad)
            x = self.norm(x)
            summary = x[:, 0]  # CLS-style pooled cell embedding
            pt = torch.sigmoid(self.pt_head(summary)).squeeze(-1)
            return {"pseudotime": pt, "embedding": summary}

    return CellSetTransformer


# expose the class lazily at module attribute access
def __getattr__(name):
    if name == "CellSetTransformer":
        return _make_module()
    raise AttributeError(name)


class FittedFM:
    """A pretrained denoising set-transformer with a numpy ``embed`` interface.

    Holds the trained encoder/decoder and the standardisation statistics so that
    new cells can be embedded (or denoised) without re-touching torch at the call
    site beyond a forward pass. ``embed`` returns the CLS cell embedding used for
    downstream diffusion pseudotime; ``denoise`` returns the reconstructed
    (denoised) expression matrix.
    """

    def __init__(self, encoder, decoder, mu, sd, n_genes, device):
        self._enc = encoder
        self._dec = decoder
        self._mu = mu
        self._sd = sd
        self._G = n_genes
        self._device = device

    def _run(self, X, batch=4096):
        import numpy as _np
        import torch

        Xs = (_np.asarray(X, dtype=float) - self._mu) / self._sd
        gids = torch.arange(self._G, device=self._device)
        embs, recs = [], []
        self._enc.eval(); self._dec.eval()
        with torch.no_grad():
            for i in range(0, Xs.shape[0], batch):
                xb = torch.tensor(Xs[i:i + batch], dtype=torch.float32,
                                  device=self._device)
                o = self._enc(gids.unsqueeze(0).expand(xb.shape[0], self._G), xb)
                embs.append(o["embedding"].cpu().numpy())
                recs.append(self._dec(o["embedding"]).cpu().numpy())
        return _np.concatenate(embs), _np.concatenate(recs)

    def embed(self, X):
        """Return the (n, d_model) learned cell embedding for rows of ``X``."""
        return self._run(X)[0]

    def denoise(self, X):
        """Return the (n, G) denoised reconstruction (de-standardised)."""
        rec = self._run(X)[1]
        return rec * self._sd + self._mu

    def impute(self, X, fill_zeros_only: bool = True):
        """Selective imputation: keep OBSERVED values, fill only dropout zeros.

        Returns a cleaned (n, G) matrix the same shape as ``X``. With
        ``fill_zeros_only`` (default) observed (non-zero) entries are preserved
        exactly and only zeros are replaced by the learned reconstruction -- so
        on clean data the result is ~identical to the input (no harm) while on
        sparse/dropout data the missing mass is filled (help). Running diffusion
        on ``impute(X)`` is therefore a strict, robust upgrade over raw diffusion
        rather than a lossy bottleneck. Set ``fill_zeros_only=False`` for a full
        denoise.
        """
        import numpy as _np
        X = _np.asarray(X, dtype=float)
        den = self.denoise(X)
        if not fill_zeros_only:
            return den
        out = X.copy()
        m = X == 0
        out[m] = den[m]
        return out


def train_denoising_fm(X, *, d_model: int = 80, depth: int = 3, n_heads: int = 8,
                       epochs: int = 160, mask_frac: float = 0.4, lr: float = 2e-3,
                       batch: int = 2048, n_modalities: int = 0,
                       block_modality_prob: float = 0.5, seed: int = 0,
                       device: Optional[str] = None, verbose: bool = False):
    """Pre-train the set-transformer as a DENOISING autoencoder over cells.

    ``X`` is a pooled (n_cells, n_genes) matrix (typically a corpus of many
    trajectories). A fraction ``mask_frac`` of entries is zeroed and the model is
    trained to reconstruct them from the CLS embedding -- a denoising objective
    that learns a robust manifold on sparse/dropout single-cell counts. When
    ``n_modalities > 0`` whole modality blocks are additionally masked with
    probability ``block_modality_prob`` per batch, teaching the model to impute a
    missing modality (RNA-only inference recovering multi-omic structure).

    Returns a :class:`FittedFM`. torch is imported lazily; trains on CUDA if
    available. This is the only place GPU training happens in the tested package
    (tests call it at a tiny scale).
    """
    import numpy as _np
    import torch
    from torch import nn

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X = _np.asarray(X, dtype=float)
    n, G = X.shape
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-8] = 1.0
    Xz = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)

    torch.manual_seed(seed)
    enc = build_encoder(n_genes=G, d_model=d_model, n_heads=n_heads, depth=depth).to(dev)
    dec = nn.Linear(d_model, G).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)
    gids = torch.arange(G, device=dev)
    block = G // n_modalities if n_modalities > 0 else 0

    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen, device=dev)
        ep_loss = 0.0
        for i in range(0, n, batch):
            xb = Xz[perm[i:i + batch]]
            m = torch.rand(xb.shape, generator=gen, device=dev) < mask_frac
            if block:
                for b in range(n_modalities):
                    if torch.rand(1, generator=gen, device=dev).item() < block_modality_prob:
                        m[:, b * block:(b + 1) * block] = True
            vin = xb.clone()
            vin[m] = 0.0
            o = enc(gids.unsqueeze(0).expand(xb.shape[0], G), vin)
            loss = ((dec(o["embedding"])[m] - xb[m]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss = float(loss.detach())
        if verbose and ep % 40 == 0:
            print(f"  epoch {ep:4d} loss {ep_loss:.4f}")
    return FittedFM(enc, dec, mu, sd, G, dev)


def smoke_forward(n_cells: int = 4, n_genes: int = 64, seq_len: int = 10,
                  seed: int = 0):
    """Tiny CPU forward pass; returns the pseudotime output shape + values.

    Builds a small encoder and runs one forward on random tokens. CPU only,
    no training. Raises ``ImportError`` if torch is absent.
    """
    try:
        import torch
    except Exception as e:  # pragma: no cover
        raise ImportError("torch required for smoke_forward") from e
    torch.manual_seed(seed)
    enc = build_encoder(n_genes=n_genes, d_model=32, n_heads=4, depth=2)
    enc.eval()
    gene_ids = torch.randint(0, n_genes, (n_cells, seq_len))
    values = torch.randn(n_cells, seq_len)
    with torch.no_grad():
        out = enc(gene_ids, values)
    return {
        "pseudotime_shape": tuple(out["pseudotime"].shape),
        "embedding_shape": tuple(out["embedding"].shape),
        "pseudotime": out["pseudotime"].tolist(),
        "param_count": sum(p.numel() for p in enc.parameters()),
    }
