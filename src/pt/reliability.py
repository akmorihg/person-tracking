"""The contribution: reliability-weighted motion/appearance association.

Everything here is pure numpy and dependency free so it can be unit-tested and
imported by the tracker without pulling in torch.

Definitions follow the proposal (Eq. 1):

    r_j        = s_j * (1 - max_{k != j} IoU(b_j, b_k))      (max over other current detections)
    c_app(i,j) = 0.5 * (1 - cos(e_i, f_j))                    in [0, 1]
    c_mot(i,j) = 1 - (IoU + OCM) / (1 + inertia)              in [0, 1]
    c(i,j)     = (1 - lam * r_j) * c_mot + lam * r_j * c_app

with the max over an empty set defined as 0, and OC-SORT's angle term
(already multiplied by its weight and by the detection score) denoted OCM.

Memory: a track's appearance template is initialised from a detection and then
updated by a normalised EMA, but only when r_j >= tau; otherwise the template is
retained unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------- boxes


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (n,4) and (m,4) xyxy boxes -> (n, m)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def max_overlap_with_others(boxes: np.ndarray) -> np.ndarray:
    """Per-detection max IoU against the *other* detections of the same frame (0 if alone)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.zeros(1)
    m = iou_matrix(boxes, boxes)
    np.fill_diagonal(m, 0.0)
    return m.max(axis=1)


def reliability(scores: np.ndarray, boxes: np.ndarray, mode: str = "overlap") -> np.ndarray:
    """r_j. mode='overlap' (proposal) or mode='conf' (ablation iv: r_j = s_j)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if mode == "conf":
        return scores
    if mode != "overlap":
        raise ValueError(f"unknown reliability mode: {mode}")
    overlap = max_overlap_with_others(boxes)
    return scores * (1.0 - overlap)


# --------------------------------------------------------------- appearance


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def appearance_cost(det_embs: np.ndarray, trk_embs: np.ndarray) -> np.ndarray:
    """0.5 * (1 - cosine), in [0, 1]; 1.0 where a template is missing (masked later)."""
    det = l2_normalize(det_embs)
    trk = l2_normalize(trk_embs)
    if det.size == 0 or trk.size == 0:
        return np.zeros((len(det), len(trk)))
    sim = np.clip(det @ trk.T, -1.0, 1.0)
    return 0.5 * (1.0 - sim)


# ------------------------------------------------------------------- motion


def motion_cost(iou: np.ndarray, ocm: np.ndarray, inertia: float) -> np.ndarray:
    """Normalise OC-SORT's first-stage score (IoU + OCM) from [0, 1+inertia] to a cost in [0, 1]."""
    score = np.asarray(iou, dtype=np.float64) + np.asarray(ocm, dtype=np.float64)
    return np.clip(1.0 - score / (1.0 + inertia), 0.0, 1.0)


def fuse(c_mot: np.ndarray, c_app: np.ndarray, r: np.ndarray, lam: float,
         has_appearance: np.ndarray | None = None) -> np.ndarray:
    """c = (1 - lam * r) * c_mot + lam * r * c_app, row-wise in r_j.

    Rows/columns without an appearance template keep c_mot (proposal: "tracks lacking
    appearance templates use motion alone").
    """
    c_mot = np.asarray(c_mot, dtype=np.float64)
    c_app = np.asarray(c_app, dtype=np.float64)
    if c_mot.shape != c_app.shape:
        raise ValueError(f"shape mismatch {c_mot.shape} vs {c_app.shape}")
    if c_mot.size == 0:
        return c_mot
    w = (lam * np.asarray(r, dtype=np.float64).reshape(-1))[:, None] * np.ones((1, c_mot.shape[1]))
    if has_appearance is not None:
        w = w * np.asarray(has_appearance, dtype=np.float64)[None, :]
    return (1.0 - w) * c_mot + w * c_app


# --------------------------------------------------------------- assignment

BIG = 1e5


def gated_assignment(cost: np.ndarray, iou: np.ndarray, tau_gate: float, tau_match: float,
                     iou_threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian on the fused cost with a motion gate and a post-match cost ceiling.

    Returns (matched (K,2) [det_idx, trk_idx], unmatched_dets, unmatched_trks).
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty((0, 2), dtype=int), np.arange(n), np.arange(m)

    from scipy.optimize import linear_sum_assignment

    allowed = (iou >= tau_gate) & (cost <= tau_match)
    work = np.where(allowed, cost, BIG)
    # A pair that is not allowed must never be preferred over leaving a row/column unmatched.
    rows, cols = linear_sum_assignment(work)
    pairs = np.stack([rows, cols], axis=1)

    keep = allowed[pairs[:, 0], pairs[:, 1]] & (iou[pairs[:, 0], pairs[:, 1]] >= iou_threshold)
    matched = pairs[keep]
    unmatched_dets = np.setdiff1d(np.arange(n), matched[:, 0]) if len(matched) else np.arange(n)
    unmatched_trks = np.setdiff1d(np.arange(m), matched[:, 1]) if len(matched) else np.arange(m)
    return matched.astype(int), unmatched_dets.astype(int), unmatched_trks.astype(int)


# ------------------------------------------------------------------- memory


@dataclass
class MemoryStats:
    n_init: int = 0
    n_update: int = 0
    n_skipped: int = 0
    r_values: list[float] = field(default_factory=list)

    def as_dict(self, tau: float = 0.5) -> dict:
        r = np.asarray(self.r_values, dtype=np.float64) if self.r_values else np.zeros(1)
        return {
            "n_init": self.n_init,
            "n_update": self.n_update,
            "n_skipped": self.n_skipped,
            "n_obs": len(self.r_values),
            "r_mean": float(r.mean()) if self.r_values else None,
            "r_p10": float(np.percentile(r, 10)) if self.r_values else None,
            "frac_below_tau": float((r < tau).mean()) if self.r_values else None,
        }


class AppearanceMemory:
    """Per-track appearance template with selective (reliability-gated) EMA updates."""

    def __init__(self, alpha: float = 0.9, tau: float = 0.5, mode: str = "selective",
                 dim: int | None = None):
        if mode not in ("selective", "always"):
            raise ValueError(f"unknown update mode: {mode}")
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.mode = mode
        self.dim = dim
        self._templates: dict[int, np.ndarray] = {}
        self.stats = MemoryStats()

    def has(self, tid: int) -> bool:
        return tid in self._templates

    def get(self, tid: int) -> np.ndarray | None:
        return self._templates.get(tid)

    def maybe_init(self, tid: int, emb: np.ndarray, r: float) -> None:
        self.stats.r_values.append(float(r))
        if self.mode == "selective" and r < self.tau:
            self.stats.n_skipped += 1
            return
        self._templates[tid] = l2_normalize(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
        self.stats.n_init += 1

    def maybe_update(self, tid: int, emb: np.ndarray, r: float) -> None:
        self.stats.r_values.append(float(r))
        if self.mode == "selective" and r < self.tau:
            self.stats.n_skipped += 1
            return
        emb = l2_normalize(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
        cur = self._templates.get(tid)
        if cur is None:
            self._templates[tid] = emb
            self.stats.n_init += 1
            return
        mixed = self.alpha * cur + (1.0 - self.alpha) * emb
        self._templates[tid] = mixed / max(np.linalg.norm(mixed), 1e-12)
        self.stats.n_update += 1

    def drop(self, tid: int) -> None:
        self._templates.pop(tid, None)

    def matrix(self, tids: list[int], dim: int) -> tuple[np.ndarray, np.ndarray]:
        """(M, D) template matrix for tids plus (M,) has-template mask."""
        if not tids:
            return np.zeros((0, dim), dtype=np.float32), np.zeros(0, dtype=bool)
        out = np.zeros((len(tids), dim), dtype=np.float32)
        mask = np.zeros(len(tids), dtype=bool)
        for i, tid in enumerate(tids):
            t = self._templates.get(tid)
            if t is not None:
                out[i] = t
                mask[i] = True
        return out, mask
