"""Lightweight loader for deduplicated CellGemma LFC/residual .npz caches."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_cache_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load cached prediction arrays, resolving shared decoder gene symbols if stored externally."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as arr:
        out = {k: arr[k] for k in arr.files}
    if "genes" not in out and "dataset" in out:
        ds = str(out["dataset"].item() if out["dataset"].ndim == 0 else out["dataset"][0])
        gpath = p.parent.parent / "decoder_genes.npz"
        with np.load(gpath, allow_pickle=False) as gfile:
            out["genes"] = gfile[ds]
    return out
