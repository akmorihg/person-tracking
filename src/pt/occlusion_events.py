"""Occlusion-event protocol (proposal section 5, frozen before evaluation).

Definition
----------
event      : a ground-truth identity whose visibility < 0.5 for >= 3 consecutive
             annotated frames.
eligible   : that identity was matched to a predicted id (IoU >= 0.5, Hungarian
             per frame) in the last frame before the event.
outcome    : in the first `window` frames after visibility returns to >= 0.5,
             same_id (matched id equals the pre-event id), changed_id (matched a
             different id), or failed (never matched in the window).
censored   : the identity never returns within the sequence; counted, not scored.

Frame counts are not time: a 5-frame window is 0.36 s in MOT17-05 (14 fps) and
0.17 s in MOT17-10 (30 fps). Per-sequence rates are reported for that reason.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import reliability as rel


def _match_frame(gt_f: np.ndarray, trk_f: np.ndarray, iou_thr: float) -> dict[int, int]:
    if len(gt_f) == 0 or len(trk_f) == 0:
        return {}
    from scipy.optimize import linear_sum_assignment

    iou = rel.iou_matrix(gt_f[:, 2:6], trk_f[:, 2:6])
    r, c = linear_sum_assignment(-iou)
    return {int(gt_f[i, 1]): int(trk_f[j, 1]) for i, j in zip(r, c) if iou[i, j] >= iou_thr}


def analyze(gt: np.ndarray, tracks: np.ndarray, iou_thr: float = 0.5, min_vis: float = 0.5,
            min_frames: int = 3, window: int = 5) -> tuple[dict, list[dict]]:
    """gt: (N,10) from io_mot.load_gt (pedestrians only); tracks: (N,7) frame,id,x1,y1,x2,y2,score."""
    gt = gt[gt[:, 7] == 1] if gt.size else gt
    frames = sorted({int(f) for f in gt[:, 0]})
    per_frame_gt = {f: gt[gt[:, 0] == f] for f in frames}
    per_frame_trk = {f: tracks[tracks[:, 0] == f] for f in frames}
    matches = {f: _match_frame(per_frame_gt[f], per_frame_trk[f], iou_thr) for f in frames}

    ids = sorted({int(i) for i in gt[:, 1]})
    events: list[dict] = []
    for gid in ids:
        rows = gt[gt[:, 1] == gid]
        rows = rows[np.argsort(rows[:, 0])]
        fr = rows[:, 0].astype(int)
        vis = rows[:, 8]
        hidden = vis < min_vis
        i = 0
        while i < len(fr):
            if not hidden[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(fr) and hidden[j + 1]:
                j += 1
            if (j - i + 1) >= min_frames:
                before = fr[i] - 1
                after_frames = fr[j + 1:] if j + 1 < len(fr) else np.array([], dtype=int)
                back = after_frames[after_frames > fr[j]][:window] if len(after_frames) else np.array([], dtype=int)
                base = matches.get(before, {}).get(gid)
                if len(back) == 0:
                    outcome = "censored"
                elif base is None:
                    outcome = "ineligible"
                else:
                    seen = [matches[f].get(gid) for f in back]
                    seen = [s for s in seen if s is not None]
                    if not seen:
                        outcome = "failed"
                    elif any(s == base for s in seen):
                        outcome = "same_id"
                    else:
                        outcome = "changed_id"
                events.append({"gt_id": gid, "start": int(fr[i]), "end": int(fr[j]),
                               "n_hidden": int(j - i + 1), "outcome": outcome})
            i = j + 1

    scored = [e for e in events if e["outcome"] not in ("censored", "ineligible")]
    summary = {
        "n_events": len(events),
        "n_scored": len(scored),
        "mean_hidden_frames": float(np.mean([e["n_hidden"] for e in events])) if events else 0.0,
    }
    for k in ("same_id", "changed_id", "failed"):
        summary[k] = sum(e["outcome"] == k for e in scored)
    summary["n_censored"] = sum(e["outcome"] == "censored" for e in events)
    summary["n_ineligible"] = sum(e["outcome"] == "ineligible" for e in events)
    if scored:
        summary["same_id_rate"] = summary["same_id"] / len(scored)
        summary["changed_or_failed_rate"] = (summary["changed_id"] + summary["failed"]) / len(scored)
    else:
        summary["same_id_rate"] = None
        summary["changed_or_failed_rate"] = None
    return summary, events


def per_identity(gt: np.ndarray, tracks: np.ndarray, **kw) -> dict[str, dict]:
    """Run analyze() per GT identity so sequences of different length stay comparable."""
    out = {}
    for gid in np.unique(gt[gt[:, 7] == 1][:, 1]) if gt.size else []:
        sub_gt = gt[gt[:, 1] == gid]
        summary, _ = analyze(sub_gt, tracks, **kw)
        out[int(gid)] = summary
    return out
