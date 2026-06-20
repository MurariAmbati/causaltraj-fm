"""Root pytest config: put the shared rigor lib and the project src on sys.path.

Run from the repo root with ``python -m pytest``. No install step needed on any
platform. (Layout mirrors the larger portfolio the project was developed in, so
the experiment scripts' relative-path bootstraps work unchanged.)
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "common"))           # portfolio_common
for entry in sorted(os.listdir(ROOT)):
    src = os.path.join(ROOT, entry, "src")
    if os.path.isdir(src):
        sys.path.insert(0, src)                            # causaltraj
