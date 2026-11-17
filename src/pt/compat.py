"""Compatibility shims for the pinned 2022-2023 research code.

numpy 1.24 removed the `np.float` / `np.int` / `np.bool` aliases that ByteTrack,
TrackEval and parts of OC-SORT still use. Rather than pinning numpy to an old
version (which breaks everything else), re-add the aliases for those imports only.
"""
from __future__ import annotations


def apply_legacy_numpy_aliases() -> None:
    import numpy as np

    for name, value in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, value)
