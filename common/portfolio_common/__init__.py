"""Shared rigor spine for the five-project Nature-tier portfolio.

A single audited home for reproducibility, metrics, permutation nulls,
multiplicity control, and conformal uncertainty so every project reports
numbers computed the identical way.
"""
from .repro import rng, set_global_seeds, hash_array
from .metrics import (
    structural_hamming_distance,
    edge_prf,
    auroc,
    r2_score,
    expected_calibration_error,
    crps_gaussian,
)
from .nulls import permutation_test, benjamini_hochberg
from .conformal import (
    conformal_quantile,
    split_conformal_intervals,
    empirical_coverage,
)

__all__ = [
    "rng", "set_global_seeds", "hash_array",
    "structural_hamming_distance", "edge_prf", "auroc", "r2_score",
    "expected_calibration_error", "crps_gaussian",
    "permutation_test", "benjamini_hochberg",
    "conformal_quantile", "split_conformal_intervals", "empirical_coverage",
]

__version__ = "0.1.0"
