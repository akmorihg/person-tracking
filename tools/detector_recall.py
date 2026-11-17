"""Measure the cached detector against the labels, independently of any tracker.

This is the number that explains a low DetA: how many labelled pedestrians does a
detection box overlap at IoU >= 0.5, and how does that change when we only count
persons that are actually visible (visibility >= 0.5)?

    python tools/detector_recall.py --split mot17_dev --dets data/cache/dets/yolo_x_mot20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pt import io_mot, reliability  # noqa: E402


def recall_sequence(seq_dir: Path, dets: np.ndarray, iou_thr: float = 0.5,
                    score_floor: float = 0.1) -> dict:
    gt = io_mot.pedestrians(io_mot.load_gt(seq_dir))
    dets = dets[dets[:, 5] >= score_floor]
    n_gt = n_gt_vis = n_matched = n_matched_vis = n_det = n_det_matched = 0
    frames = np.union1d(np.unique(gt[:, 0]), np.unique(dets[:, 0])) if len(dets) else np.unique(gt[:, 0])
    for f in frames:
        g = gt[gt[:, 0] == f]
        d = dets[dets[:, 0] == f]
        n_gt += len(g)
        n_det += len(d)
        if len(g) == 0 or len(d) == 0:
            continue
        iou = reliability.iou_matrix(g[:, 2:6], d[:, 1:5])   # dets: frame,x1,y1,x2,y2,score
        hit_d = np.zeros(len(d), bool)
        for gi in range(len(g)):
            j = int(np.argmax(iou[gi]))
            if iou[gi, j] >= iou_thr:
                n_matched += 1
                hit_d[j] = True
                if g[gi, 8] >= 0.5:
                    n_matched_vis += 1
        n_det_matched += int(hit_d.sum())
        n_gt_vis += int((g[:, 8] >= 0.5).sum())
    return {
        "seq": seq_dir.name,
        "gt_boxes": n_gt,
        "gt_visible": n_gt_vis,
        "dets": n_det,
        "recall": n_matched / max(n_gt, 1),
        "recall_visible": n_matched_vis / max(n_gt_vis, 1),
        "det_precision_proxy": n_det_matched / max(n_det, 1),
        "dets_per_frame": n_det / max(int(frames[-1]), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mot17_dev")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--score-floor", type=float, default=0.1)
    args = ap.parse_args(argv)
    split = Path(args.split)
    if not split.exists():
        split = Path("splits") / f"{args.split}.txt"
    seqs = [s for s in split.read_text().splitlines() if s.strip() and not s.startswith("#")]
    rows = []
    for seq in seqs:
        bench = "MOT20" if seq.startswith("MOT20") else "MOT17"
        seq_dir = Path(args.data) / bench / "train" / seq
        dets = io_mot.load_dets(Path(args.dets) / f"{seq}.npy")
        rows.append(recall_sequence(seq_dir, dets, score_floor=args.score_floor))
    hdr = f"{'sequence':<18}{'gt':>8}{'visible':>9}{'dets':>8}{'recall':>8}{'rec@vis':>9}{'prec~':>8}{'det/fr':>8}"
    print(hdr)
    for r in rows:
        print(f"{r['seq']:<18}{r['gt_boxes']:>8}{r['gt_visible']:>9}{r['dets']:>8}"
              f"{r['recall']:>8.3f}{r['recall_visible']:>9.3f}{r['det_precision_proxy']:>8.3f}"
              f"{r['dets_per_frame']:>8.1f}")
    tot = {k: sum(r[k] for r in rows) for k in ("gt_boxes", "gt_visible", "dets")}
    print(f"{'ALL':<18}{tot['gt_boxes']:>8}{tot['gt_visible']:>9}{tot['dets']:>8}"
          f"{sum(r['recall'] * r['gt_boxes'] for r in rows) / tot['gt_boxes']:>8.3f}"
          f"{sum(r['recall_visible'] * r['gt_visible'] for r in rows) / tot['gt_visible']:>9.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
