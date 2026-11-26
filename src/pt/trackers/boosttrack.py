"""BoostTrack / BoostTrack++ adapter (Stanojevic & Todorovic, 2024) over third_party/BoostTrack.

Why this one: it is the strongest *runnable* entry on the archived MOTChallenge boards — #4 on MOT20
at 66.19 HOTA, and first among online methods when it was submitted. The entries above it (SPAM,
RTAT, TIFTrack, MHO) publish no usable code, and TrackTrack's repository ships placeholders instead
of checkpoints, so their numbers cannot be reproduced here at all.

Two substitutions, both stated in the report:

* **Encoder.** Their `EmbeddingComputer` loads a FastReID model trained on MOT17/MOT20. We inject the
  shared OSNet embeddings instead, matched per detection by bounding box, so BoostTrack and our
  variants see identical appearance vectors. Their `external.adaptors.fastreid_adaptor` import is
  stubbed because the model is never constructed.
* **Camera motion compensation is off.** Their ECC needs a per-sequence cache that only their own
  download provides; `use_ecc=False` is their switch for it.

Their association is untouched: detection/tracklet confidence boosting, Mahalanobis and shape
similarity, and the adaptive embedding update all run as published, with their default weights
(lambda_iou .5, lambda_mhd .25, lambda_shape .25, lambda_emb 3.0).
"""
from __future__ import annotations

import sys
import types

import numpy as np

from ..paths import third_party

BUSH_ROOT = third_party("BoostTrack")


def _load():
    """Import their tracker with our encoder injected later. Returns (BoostTrack, settings)."""
    if not (BUSH_ROOT / "tracker" / "boost_track.py").exists():
        raise FileNotFoundError(f"BoostTrack not found at {BUSH_ROOT}; "
                                f"run ./scripts/fetch_third_party.sh")
    for p in (str(BUSH_ROOT), str(BUSH_ROOT / "external"),
              str(BUSH_ROOT / "external" / "deep-person-reid")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from pt.compat import apply_legacy_numpy_aliases

    apply_legacy_numpy_aliases()

    for name in ("external.adaptors", "external.adaptors.fastreid_adaptor"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)

    class _StubFastReID:  # never constructed: the embedder is replaced by the shim below
        def __init__(self, *a, **k):
            raise RuntimeError("FastReID is stubbed; this adapter injects external embeddings")

    sys.modules["external.adaptors.fastreid_adaptor"].FastReID = _StubFastReID

    import default_settings  # noqa: PLC0415
    import tracker.boost_track as bt  # noqa: PLC0415

    return bt.BoostTrack, default_settings


class _BoxEmbeddingShim:
    """Returns the cached embeddings for the boxes BoostTrack asks about, matched by coordinates.

    Their update boosts detection scores and then filters by det_thresh, so the rows reaching the
    embedder are a subset of ours in the same order; the box coordinates are unchanged (the rescale
    factor is 1.0 with a dummy image tensor), which makes an exact lookup safe.
    """

    def __init__(self):
        self._lookup: dict[tuple, int] = {}
        self._embs = None

    def set_frame(self, boxes: np.ndarray, embs: np.ndarray) -> None:
        self._lookup = {}
        for i, row in enumerate(np.asarray(boxes, dtype=np.float64)):
            self._lookup.setdefault(tuple(np.round(row[:4], 3)), i)
        self._embs = np.asarray(embs, dtype=np.float32)

    def compute_embedding(self, img, bbox, tag):
        assert self._embs is not None, "set_frame must run before compute_embedding"
        rows = np.asarray(bbox, dtype=np.float64)
        idx = []
        for r in rows:
            key = tuple(np.round(r[:4], 3))
            if key not in self._lookup:
                raise KeyError(f"embedding lookup failed for box {key} (tag {tag})")
            idx.append(self._lookup[key])
        return self._embs[idx].reshape(len(idx), -1)


class BoostTrackTracker:
    name = "boosttrack"

    def __init__(self, det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3,
                 dataset="mot17", use_embedding=True, use_cmc=False, **kwargs):
        BoostTrack, ds = _load()
        g = ds.GeneralSettings
        g.values.update(det_thresh=float(det_thresh), iou_threshold=float(iou_threshold),
                        max_age=int(max_age), min_hits=int(min_hits),
                        use_embedding=bool(use_embedding), use_ecc=bool(use_cmc),
                        dataset=dataset, test_dataset=False)
        # their dataset-specific det_thresh (mot17 .6 / mot20 .4) would override our lifecycle
        g.dataset_specific_settings = {k: dict(v, det_thresh=float(det_thresh))
                                       for k, v in g.dataset_specific_settings.items()}
        # empty fps table -> their max_age() falls back to 30 instead of 2x the sequence rate
        g.video_to_frame_rate = {}

        self._impl = BoostTrack(video_name=None)
        self._impl.max_age = int(max_age)
        self._shim = _BoxEmbeddingShim() if use_embedding else None
        if self._shim is not None:
            self._impl.embedder = self._shim
        self._counter = 0
        self.memory = None

    def update(self, output_results, img_info, img_size, embs=None):
        dets = np.asarray(output_results, dtype=np.float64)
        if dets.size == 0:
            dets = np.zeros((0, 5), dtype=np.float64)
        if self._shim is not None:
            if embs is None:
                raise ValueError("BoostTrackTracker needs appearance embeddings; pass --emb-id")
            embs = np.asarray(embs, dtype=np.float32)
            if len(embs) != len(dets):
                raise ValueError(f"detections {len(dets)} vs embeddings {len(embs)}")
            self._shim.set_frame(dets, embs)

        import torch  # noqa: PLC0415

        dummy_t = torch.zeros(1, 3, 1, 1)
        dummy_n = np.zeros((1, 1, 3), np.uint8)
        self._counter += 1
        out = self._impl.update(dets, dummy_t, dummy_n, f"pt:{self._counter}")
        if out is None or len(out) == 0:
            return np.empty((0, 5))
        return np.asarray(out, dtype=np.float64)[:, :5]  # their rows carry a trailing confidence
