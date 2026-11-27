"""Sample the reliability score over cached detections and write it to JSON.

Feeds Figure 5 of the paper and the numbers quoted in Section 7/8, so the histogram and the
percentages come from one calculation.

    python tools/reliability_stats.py    # results/_reports/reliability.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from pt import io_mot, reliability  # noqa: E402

GROUPS = {"mot17_dev": "yolo_x_mot20", "mot17_heldout": "yolo_x_mot20", "mot20_train": "yolo_x_mot17"}


def collect() -> dict:
    """Sample r_j per split. One implementation: the report's figure and the paper's figure both
    call this, so their histograms and percentages cannot drift apart."""
    out = {}
    for split, det_id in GROUPS.items():
        split_file = REPO / "splits" / f"{split}.txt"
        seqs = [s.strip() for s in split_file.read_text().splitlines()
                if s.strip() and not s.startswith("#")]
        rng = np.random.default_rng(0)
        vals = []
        for seq in seqs:
            dets = io_mot.load_dets(REPO / "data" / "cache" / "dets" / det_id / f"{seq}.npy")
            if len(dets) == 0:
                continue
            frames = rng.choice(np.unique(dets[:, 0]),
                                size=min(60, len(np.unique(dets[:, 0]))), replace=False)
            for f in frames:
                d = dets[dets[:, 0] == f]
                if len(d) > 1:
                    vals.append(reliability.reliability(d[:, 5], d[:, 1:5], "overlap"))
        r = np.concatenate(vals) if vals else np.zeros(0)
        keep = rng.choice(len(r), size=min(4000, len(r)), replace=False) if len(r) else []
        out[split] = {
            "n": int(len(r)),
            "mean": float(r.mean()) if len(r) else 0.0,
            "median": float(np.median(r)) if len(r) else 0.0,
            "frac_below_0.5": float((r < 0.5).mean()) if len(r) else 0.0,
            "samples": [round(float(v), 4) for v in r[keep]],
        }
    return out


def main() -> int:
    out = collect()
    for split, st in out.items():
        print(f"{split}: n={st['n']} mean={st['mean']:.3f} "
              f"median={st['median']:.3f} below0.5={100*st['frac_below_0.5']:.1f}%")
    dest = REPO / "results" / "_reports" / "reliability.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
