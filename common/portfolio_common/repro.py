"""Reproducibility primitives shared across the portfolio.

Everything is seeded through a single entry point so that any experiment can be
re-run bit-for-bit. ``hash_array`` gives a content fingerprint we print into
results JSON so a reviewer can confirm two runs produced identical arrays.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np


def rng(seed: int = 0) -> np.random.Generator:
    """Return a fresh, independent NumPy Generator for ``seed``.

    We use the modern Generator API (PCG64) rather than the legacy global
    ``np.random`` state so that parallel experiments never share mutable state.
    """
    return np.random.default_rng(seed)


def set_global_seeds(seed: int = 0) -> None:
    """Seed every RNG we might touch (numpy legacy, python ``random``, torch).

    torch is optional; we only seed it if it is importable so the core science
    stays dependency-light and CPU-runnable.
    """
    import random as _random

    _random.seed(seed)
    np.random.seed(seed)
    try:  # torch is an optional accelerator, not a hard dependency
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch simply absent
        pass


def hash_array(a: np.ndarray, *, decimals: Optional[int] = 9) -> str:
    """Deterministic SHA256 over an array's rounded bytes.

    Rounding before hashing makes the fingerprint robust to sub-ULP noise from
    different BLAS backends while still catching any real numerical drift. This
    is the same trick the rest of the portfolio uses for parity gates.
    """
    arr = np.ascontiguousarray(a, dtype=np.float64)
    if decimals is not None:
        arr = np.round(arr, decimals)
    h = hashlib.sha256()
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(arr.tobytes())
    return h.hexdigest()
