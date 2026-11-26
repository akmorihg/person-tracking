"""The two external trackers must survive a handful of frames through our call contract.

No dataset and no trained weights: the point is that their association code runs at all, which is
where the pinned clones break first (their packages share the top-level name `trackers`, Hybrid-SORT
returns array-typed scores, Deep-OC-SORT needs a dummy image tensor and its CMC cache).
"""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

H, W = 480, 640


def _frames(n=6, n_boxes=2):
    out = []
    for f in range(n):
        rows = []
        for k in range(n_boxes):
            x = 40 + 120 * k + 3 * f
            rows.append([x, 100, x + 40, 220, 0.9])
        out.append(np.asarray(rows, float))
    return out


def test_hybridsort_runs_and_keeps_ids():
    from pt.trackers.hybridsort import HybridSortTracker

    trk = HybridSortTracker(det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3)
    seen = []
    for dets in _frames():
        res = trk.update(dets, (H, W), (H, W))
        if len(res):
            seen.append(sorted(int(v) for v in res[:, 4]))
    assert seen, "Hybrid-SORT produced no tracks"
    assert len(set(map(tuple, seen[-3:]))) == 1, f"ids were not stable: {seen[-3:]}"


def test_deepocsort_runs_with_injected_embeddings():
    from pt.trackers.deepocsort import DeepOCSortTracker

    rng = np.random.default_rng(0)
    trk = DeepOCSortTracker(det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3,
                            w_association_emb=0.75, alpha_fixed_emb=0.95, aw_param=0.5)
    seen = []
    for dets in _frames():
        embs = rng.normal(size=(len(dets), 512)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        res = trk.update(dets, (H, W), (H, W), embs=embs)
        if len(res):
            seen.append(sorted(int(v) for v in res[:, 4]))
    assert seen, "Deep OC-SORT produced no tracks"


def test_boosttrack_runs_with_injected_embeddings():
    from pt.trackers.boosttrack import BoostTrackTracker

    rng = np.random.default_rng(1)
    trk = BoostTrackTracker(det_thresh=0.45, max_age=30, min_hits=1, iou_threshold=0.3)
    seen = []
    for dets in _frames():
        embs = rng.normal(size=(len(dets), 512)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        res = trk.update(dets, (H, W), (H, W), embs=embs)
        if len(res):
            seen.append(sorted(int(v) for v in res[:, 4]))
    assert seen, "BoostTrack produced no tracks"
    assert len(set(map(tuple, seen[-3:]))) == 1, f"ids were not stable: {seen[-3:]}"


def test_boosttrack_requires_embeddings():
    from pt.trackers.boosttrack import BoostTrackTracker

    trk = BoostTrackTracker(det_thresh=0.45)
    with pytest.raises(ValueError):
        trk.update(_frames(1)[0], (H, W), (H, W), embs=None)


def test_deepocsort_requires_embeddings():
    from pt.trackers.deepocsort import DeepOCSortTracker

    trk = DeepOCSortTracker(det_thresh=0.45)
    with pytest.raises(ValueError):
        trk.update(_frames(1)[0], (H, W), (H, W), embs=None)
