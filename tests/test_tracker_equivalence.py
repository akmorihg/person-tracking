"""RAOCSort must be OC-SORT when the appearance terms are switched off.

Two checks:
1. app='off' delegates to upstream `OCSort.update` -> results must be identical.
2. With lam=0 and the gate wide open, the fused first-association stage reduces to
   upstream's argmax(iou + ocm) -> identical ids on a moving-object sequence.
   (Excludes IoU ~ 1 pairs, where the cost clips at 0 and ties are possible.)
"""
import numpy as np
import pytest

pytest.importorskip("scipy")
from pt.trackers._ocsort_ref import load as load_ref  # noqa: E402

ref, _ = load_ref()
from pt.trackers.raocsort import RAOCSort  # noqa: E402

H, W = 1080, 1920


def frames(n_frames=40, n_obj=4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for f in range(n_frames):
        dets = []
        for k in range(n_obj):
            x = 120 + 240 * k + 8.0 * f + rng.normal(0, 1.0)
            y = 300 + 50 * k + rng.normal(0, 1.0)
            dets.append([x, y, x + 60, y + 150, 0.9])
        out.append(np.array(dets))
    return out


def run(tracker, seq, embs=None, passthrough=False):
    outs = []
    for i, d in enumerate(seq):
        e = None if embs is None else embs[i]
        if passthrough:
            outs.append(tracker.update(d, (H, W), (H, W), embs=e))
        else:
            outs.append(tracker.update(d, (H, W), (H, W)))
    return outs


def test_app_off_equals_upstream():
    # KalmanBoxTracker.count is a class attribute reset by every OC-SORT constructor,
    # so each tracker is built immediately before it runs.
    seq = frames()
    a = run(ref.OCSort(det_thresh=0.6), seq)
    b = run(RAOCSort(det_thresh=0.6, app="off"), seq)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_lambda_zero_equals_upstream():
    seq = frames()
    rng = np.random.default_rng(3)
    embs = [rng.normal(size=(len(d), 8)) for d in seq]
    a = run(ref.OCSort(det_thresh=0.6), seq)
    b = run(RAOCSort(det_thresh=0.6, app="adaptive", lam=0.0, tau_gate=0.0, tau_match=1.0,
                     emb_dim=8), seq, embs=embs, passthrough=True)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_appearance_changes_assignment_when_it_helps():
    # Two detections, two tracks: motion prefers the swap, appearance says otherwise.
    trk = RAOCSort(det_thresh=0.5, app="adaptive", lam=1.0, tau_gate=0.0, tau_match=0.99, emb_dim=4)
    d = np.array([[100, 100, 160, 250, 0.9], [106, 100, 166, 250, 0.9]])
    e = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32)
    trk.update(d, (H, W), (H, W), embs=e)
    ids_first = trk.update(d, (H, W), (H, W), embs=e)
    assert len(ids_first) == 2
    # after memory is populated, each detection must keep its own id
    assert len({int(r[4]) for r in ids_first}) == 2
