"""Synthetic MOT17-shaped sequences.

They exist so the evaluation harness and the occlusion protocol can be tested
without the 11 GB download: the numbers they produce say nothing about tracking
quality, they only check that the plumbing computes what it claims.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make_sequence(root: Path, seq: str = "MOT17-99-DPM", n_frames: int = 60, n_ids: int = 6,
                  width: int = 1920, height: int = 1080) -> Path:
    """Write a MOT17-format sequence (seqinfo.ini + gt/gt.txt) with scripted occlusions."""
    seq_dir = Path(root) / "MOT17" / "train" / seq
    (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
    (seq_dir / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={seq}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\n"
        f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n"
    )
    lines = []
    rng = np.random.default_rng(0)
    for k in range(n_ids):
        x0 = 120 + k * 280
        y0 = 300 + 40 * k
        vx = 6.0 * (1 if k % 2 == 0 else -1)
        bw, bh = 60, 150
        # each id is hidden for a different window, >= 3 frames long
        occ_start = 15 + 4 * k
        occ_len = 3 + (k % 4)
        for fr in range(1, n_frames + 1):
            x = x0 + vx * fr + rng.normal(0, 0.5)
            vis = 0.2 if occ_start <= fr < occ_start + occ_len else 1.0
            lines.append(f"{fr},{k + 1},{x:.2f},{y0:.2f},{bw},{bh},1,1,{vis:.2f}")
    (seq_dir / "gt" / "gt.txt").write_text("\n".join(lines) + "\n")
    return seq_dir


def perfect_results(seq_dir: Path, out: Path) -> Path:
    """Oracle tracker: GT boxes with GT ids, as MOTChallenge columns."""
    rows = [ln.split(",") for ln in (Path(seq_dir) / "gt" / "gt.txt").read_text().split() if ln]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},1,-1,-1,-1\n" for r in rows))
    return out


def shuffled_results(seq_dir: Path, out: Path, seed: int = 1) -> Path:
    """Same boxes, ids permuted independently in every frame: perfect detection, broken identity."""
    rows = [ln.split(",") for ln in (Path(seq_dir) / "gt" / "gt.txt").read_text().split() if ln]
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_frame: dict[str, list[list[str]]] = {}
    for r in rows:
        by_frame.setdefault(r[0], []).append(r)
    lines = []
    for fr, group in by_frame.items():
        ids = list(range(1, len(group) + 1))
        rng.shuffle(ids)
        for r, new_id in zip(group, ids):
            lines.append(f"{fr},{new_id},{r[2]},{r[3]},{r[4]},{r[5]},1,-1,-1,-1\n")
    out.write_text("".join(lines))
    return out
