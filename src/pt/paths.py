"""Locate the repository from anywhere: source checkout, installed package, or container.

`Path(__file__).parents[2]` works from `src/pt/...` but not from site-packages, which is exactly
where the container installs the package (`/usr/local/lib/python3.11/site-packages/pt/`). There the
computed root pointed at `/usr/local/lib/python3.11`, so `third_party/ByteTrack` was not found and
`import yolox` failed.

Resolution order:
1. `$PT_ROOT` if set (the image sets it to /app),
2. the nearest ancestor of this file that holds both `third_party/` and `configs/`,
3. the current working directory.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def repo_root() -> Path:
    env = os.environ.get("PT_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if not p.is_dir():
            raise RuntimeError(f"PT_ROOT={env} is not a directory")
        return p
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / "third_party").is_dir() and (cand / "configs").is_dir():
            return cand
    return Path.cwd()


def third_party(name: str) -> Path:
    """Path to a pinned clone, e.g. third_party('ByteTrack')."""
    return repo_root() / "third_party" / name
