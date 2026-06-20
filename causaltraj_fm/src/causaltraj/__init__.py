"""CausalTraj-FM: causally-grounded multi-omic trajectory inference.

CausalTraj-FM extends kinetic trajectory inference (cf. scVelo, Bergen et al.,
Nature Methods 2022) along three axes that velocity methods structurally lack:

1. **Causal TF attribution** (:mod:`causaltraj.causal`): an ICA-based LiNGAM
   (Shimizu et al. 2006) over transcription-factor activation series ordered
   along pseudotime recovers a *causal ordering* of TF activations -- which TF
   causes which -- not merely co-expression. Velocity tells you *when* a state
   changes; LiNGAM tells you *which-causes-which*.

2. **Multi-omic inputs** (:mod:`causaltraj.data`): paired RNA + ATAC
   accessibility + protein with a realistic temporal lag (ATAC opens -> RNA
   rises -> protein rises). The extra modalities carry causal-direction
   information that an RNA-only velocity model cannot use.

3. **Calibrated uncertainty** (:mod:`causaltraj.trajectory`): a diffusion
   pseudotime estimator wrapped in split-conformal / subsample-ensemble
   intervals with a finite-sample coverage guarantee.

The package is numpy/scipy only at import time; torch is a lazily-imported
optional accelerator used by :mod:`causaltraj.fm` (the documented but not-yet-
pretrained 200M-parameter / 50M-cell foundation-model architecture).
"""
from . import data, trajectory, causal, fm

__all__ = ["data", "trajectory", "causal", "fm"]
__version__ = "0.1.0"
