"""Deep OC-SORT (ICIP 2023) adapter over the pinned third_party/Deep-OC-SORT clone.

Two things are substituted, and both are stated in the report:

* **Encoder.** Their `EmbeddingComputer` loads a FastReID model per dataset, trained on MOT17/MOT20
  — the leakage this study avoids. Instead the embeddings computed once with the shared OSNet
  (MSMT17) cache are injected, so Deep OC-SORT and our variants see identical appearance vectors.
  Their `external.adaptors.fastreid_adaptor` import is stubbed because it drags in fast_reid/yacs
  for a model that is never called.
* **Camera-motion compensation is off.** Their `CMCComputer` reads precomputed affine transforms
  from `./cache/cmc_files/<dataset>_ablation/`, which we do not have; `cmc_off=True` is their own
  switch for that, and the report marks the run accordingly.

Everything else is their code: the association, the adaptive weighting (w_association_emb,
aw_param), the embedding update (alpha_fixed_emb) and their Kalman variant.
"""
from __future__ import annotations

import sys
import types

import numpy as np

from ..paths import third_party

DEEP_ROOT = third_party("Deep-OC-SORT")


def _load():
    if not (DEEP_ROOT / "trackers" / "ocsort_embedding" / "ocsort.py").exists():
        raise FileNotFoundError(f"Deep-OC-SORT not found at {DEEP_ROOT}; "
                                f"run ./scripts/fetch_third_party.sh")
    for p in (str(DEEP_ROOT), str(DEEP_ROOT / "external"),
              str(DEEP_ROOT / "external" / "deep-person-reid")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from pt.compat import apply_legacy_numpy_aliases

    apply_legacy_numpy_aliases()

    for name in ("external.adaptors", "external.adaptors.fastreid_adaptor"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)

    class _StubFastReID:  # never constructed: the embedder is replaced below
        def __init__(self, *a, **k):
            raise RuntimeError("FastReID is stubbed; this adapter injects external embeddings")

    sys.modules["external.adaptors.fastreid_adaptor"].FastReID = _StubFastReID

    # `trackers` is a top-level package name that OC-SORT, ByteTrack and Deep-OC-SORT all use, and
    # Deep OC-SORT re-imports `.kalmanfilter` lazily at track-creation time. So the deep package has
    # to keep the `trackers` name; bind OC-SORT first (its modules are fully imported at that point
    # and hold direct references), then let the deep clone take the name over.
    from ._ocsort_ref import load as _load_ocsort_ref  # noqa: PLC0415

    _load_ocsort_ref()
    for k in [k for k in sys.modules if k == "trackers" or k.startswith("trackers.")]:
        del sys.modules[k]
    sys.path.insert(0, str(DEEP_ROOT))
    import trackers.ocsort_embedding.ocsort as mod  # noqa: PLC0415

    # CMC is switched off, so their constructor's cache-directory read is skipped entirely.
    mod.CMCComputer = lambda *a, **k: None
    return mod.OCSort


class _EmbeddingShim:
    """Stands in for their EmbeddingComputer and returns the frame's cached embeddings."""

    def __init__(self):
        self.next: np.ndarray | None = None

    def compute_embedding(self, img, bbox, tag, is_numpy=True):
        if self.next is None:
            raise RuntimeError("no embeddings supplied for this frame")
        if len(self.next) != len(bbox):
            raise ValueError(f"embedding/detection mismatch: {len(self.next)} vs {len(bbox)}")
        return self.next


class DeepOCSortTracker:
    name = "deepocsort"

    def __init__(self, det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3, delta_t=3,
                 inertia=0.2, w_association_emb=0.75, alpha_fixed_emb=0.95, aw_param=0.5,
                 new_kf=True, **kwargs):
        self._det_thresh = float(det_thresh)
        self._counter = 0
        self._shim = _EmbeddingShim()
        OCSort = _load()
        args = types.SimpleNamespace(dataset="mot17")
        self._impl = OCSort(det_thresh=det_thresh, max_age=max_age, min_hits=min_hits,
                            iou_threshold=iou_threshold, delta_t=delta_t, inertia=inertia,
                            w_association_emb=w_association_emb,
                            alpha_fixed_emb=alpha_fixed_emb, aw_param=aw_param,
                            embedding_off=False, cmc_off=True, aw_off=False,
                            new_kf_off=not new_kf, args=args)
        self._impl.embedder = self._shim
        self.memory = None

    def update(self, output_results, img_info, img_size, embs=None):
        dets = np.asarray(output_results, dtype=np.float64)
        if dets.size == 0:
            dets = np.zeros((0, 5), dtype=np.float64)
        if embs is None:
            raise ValueError("DeepOCSortTracker needs appearance embeddings; pass --emb-id")
        embs = np.asarray(embs, dtype=np.float32)
        if len(embs) != len(dets):
            raise ValueError(f"detections {len(dets)} vs embeddings {len(embs)}")
        # their update filters by det_thresh before calling the embedder, so mirror that filter
        keep = dets[:, 4] > self._det_thresh if len(dets) else np.zeros(0, bool)
        self._shim.next = embs[keep] if keep.any() else np.zeros((0, embs.shape[1]), np.float32)

        import torch  # noqa: PLC0415

        dummy_t = torch.zeros(1, 3, 1, 1)
        dummy_n = np.zeros((1, 1, 3), np.uint8)
        self._counter += 1
        out = self._impl.update(dets, dummy_t, dummy_n, f"pt:{self._counter}")
        return np.empty((0, 5)) if out is None else out
