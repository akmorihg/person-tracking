"""Hybrid-SORT adapter (AAAI 2024) over the pinned third_party/HybridSORT clone.

Hybrid-SORT adds weak cues (confidence state, height state) to the OC-SORT association and is
training-free: `Hybrid_Sort.update(dets, img_info, img_size)` takes the same five-column detections
as OC-SORT and needs no images and no embeddings. That makes it the cleanest external comparison in
this repo: identical cached detections, identical lifecycle settings, nothing learned.

The ReID variant (`Hybrid_Sort_ReID`) is deliberately not wired: its FastReID weights are trained on
MOT17/MOT20, which is the leakage the study avoids everywhere else.

    args: their CLI defaults for every switch we do not use, TCM enabled (the paper's contribution).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from ..paths import third_party

HYBRID_ROOT = third_party("HybridSORT")


def _args(track_thresh: float, use_byte: bool) -> SimpleNamespace:
    """Their CLI defaults from utils/args.py, with the two TCM switches on."""
    return SimpleNamespace(
        track_thresh=track_thresh,
        low_thresh=0.1,
        use_byte=use_byte,
        TCM_first_step=True,
        TCM_byte_step=True,
        TCM_first_step_weight=1.0,
        TCM_byte_step_weight=1.0,
        high_score_matching_thresh=0.8,
        low_score_matching_thresh=0.5,
        alpha=0.8,
        dataset="mot17",
        adapfs=False,
        ECC=False,
        EG_weight_high_score=0.0,
        EG_weight_low_score=0.0,
        with_longterm_reid=False,
        with_longterm_reid_correction=False,
        longterm_reid_weight=0.0,
        longterm_reid_weight_low=0.0,
        longterm_reid_correction_thresh=1.0,
        longterm_reid_correction_thresh_low=1.0,
        longterm_bank_length=30,
        kalman_GPR=False,
        use_nsa_kalman=False,
        nsa_kalman_interval=10,
        nsa_kalman_interval_sec=1,
    )


def _scalar_predict(kbt_cls) -> None:
    """Make `KalmanBoxTracker.predict` return floats.

    Upstream returns `np.clip(self.kf.x[3], ...)`, a shape-(1,) array, and then assigns it into a
    row of a 6-column array (`trk[:] = [..., kalman_score, simple_score]`), which raises
    "setting an array element with a sequence" on the non-ReID path. The released try/except was
    written for both scalar and array scores; making the scores scalars takes the working branch.
    Patched here rather than in the pinned clone so the checkout stays byte-identical.
    """
    import numpy as np

    if getattr(kbt_cls, "_pt_scalar_patched", False):
        return
    original = kbt_cls.predict

    def predict(self):
        pos, kalman_score, simple_score = original(self)
        return pos, float(np.ravel(kalman_score)[0]), float(np.ravel(simple_score)[0])

    kbt_cls.predict = predict
    kbt_cls._pt_scalar_patched = True


class HybridSortTracker:
    """Same call contract as RAOCSort: update(dets[N,5], img_info, img_size, embs=None)."""

    name = "hybridsort"

    def __init__(self, det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3, delta_t=3,
                 inertia=0.2, use_byte=False, **kwargs):
        if not (HYBRID_ROOT / "trackers" / "hybrid_sort_tracker" / "hybrid_sort.py").exists():
            raise FileNotFoundError(f"HybridSORT not found at {HYBRID_ROOT}; "
                                    f"run ./scripts/fetch_third_party.sh")
        if str(HYBRID_ROOT) not in sys.path:
            sys.path.insert(0, str(HYBRID_ROOT))
        from pt.compat import apply_legacy_numpy_aliases

        apply_legacy_numpy_aliases()
        from trackers.hybrid_sort_tracker import hybrid_sort as hs

        _scalar_predict(hs.KalmanBoxTracker)
        Hybrid_Sort = hs.Hybrid_Sort

        self._impl = Hybrid_Sort(_args(det_thresh, use_byte), det_thresh=det_thresh,
                                 iou_threshold=iou_threshold, asso_func="iou", delta_t=delta_t,
                                 inertia=inertia, use_byte=use_byte)
        # lifecycle knobs the class does not take directly
        self._impl.max_age = int(max_age)
        self._impl.min_hits = int(min_hits)
        self.memory = None

    def update(self, output_results, img_info, img_size, embs=None):
        if output_results is None or len(output_results) == 0:
            output_results = np.zeros((0, 5), dtype=np.float64)
        return self._impl.update(np.asarray(output_results, dtype=np.float64), img_info, img_size)
