import numpy as np
import pytest

from pt import reliability as rel


def test_iou_basics():
    a = np.array([[0, 0, 10, 20]], float)
    assert rel.iou_matrix(a, a)[0, 0] == pytest.approx(1.0)
    assert rel.iou_matrix(a, np.array([[100, 0, 110, 20]], float))[0, 0] == 0.0
    half = np.array([[5, 0, 15, 20]], float)
    assert rel.iou_matrix(a, half)[0, 0] == pytest.approx(1 / 3)
    assert rel.iou_matrix(np.zeros((0, 4)), a).shape == (0, 1)


def test_max_overlap_alone_is_zero():
    assert rel.max_overlap_with_others(np.array([[0, 0, 10, 20]], float))[0] == 0.0
    assert rel.max_overlap_with_others(np.zeros((0, 4))).shape == (0,)


def test_reliability_overlap_matches_worked_example():
    boxes = np.array([[0, 0, 10, 20], [5, 0, 15, 20], [100, 0, 110, 20]], float)
    r = rel.reliability(np.array([0.9, 0.6, 0.8]), boxes, "overlap")
    assert r == pytest.approx([0.6, 0.4, 0.8])


def test_reliability_conf_ignores_overlap():
    boxes = np.array([[0, 0, 10, 20], [5, 0, 15, 20]], float)
    assert rel.reliability(np.array([0.9, 0.6]), boxes, "conf") == pytest.approx([0.9, 0.6])


def test_motion_cost_normalisation():
    # upstream score = IoU + OCM, max 1 + inertia; cost = 1 - score/(1+inertia)
    assert rel.motion_cost(np.array([[0.0]]), np.array([[0.0]]), inertia=0.2)[0, 0] == pytest.approx(1.0)
    assert rel.motion_cost(np.array([[1.0]]), np.array([[0.0]]), inertia=0.2)[0, 0] == pytest.approx(1 - 1 / 1.2)
    # best case (IoU 1 plus the full angle bonus) is exactly 0 and never negative
    assert rel.motion_cost(np.array([[1.0]]), np.array([[0.2]]), inertia=0.2)[0, 0] == pytest.approx(0.0)
    # monotone: more IoU can never cost more
    iou = np.linspace(0, 1, 11).reshape(-1, 1)
    c = rel.motion_cost(iou, np.zeros_like(iou), inertia=0.2).ravel()
    assert np.all(np.diff(c) <= 1e-12)


def test_fuse_degenerate_cases():
    c_mot = np.array([[0.3, 0.7]])
    c_app = np.array([[0.9, 0.1]])
    assert rel.fuse(c_mot, c_app, np.array([0.0]), 1.0)[0] == pytest.approx([0.3, 0.7])
    assert rel.fuse(c_mot, c_app, np.array([1.0]), 0.0)[0] == pytest.approx([0.3, 0.7])
    assert rel.fuse(c_mot, c_app, np.array([1.0]), 1.0)[0] == pytest.approx([0.9, 0.1])
    mid = rel.fuse(c_mot, c_app, np.array([0.5]), 0.5)[0]
    assert mid[0] == pytest.approx(0.75 * 0.3 + 0.25 * 0.9)


def test_fuse_without_template_keeps_motion():
    c_mot = np.array([[0.3, 0.3]])
    c_app = np.array([[0.9, 0.0]])
    has = np.array([True, False])
    out = rel.fuse(c_mot, c_app, np.array([1.0]), 1.0, has)
    assert out[0, 0] == pytest.approx(0.9)
    assert out[0, 1] == pytest.approx(0.3)


def test_fused_cost_stays_in_unit_interval():
    for cm in (0.0, 1.0):
        for ca in (0.0, 1.0):
            for r in (0.0, 0.5, 1.0):
                for lam in (0.0, 0.5, 1.0):
                    v = rel.fuse(np.array([[cm]]), np.array([[ca]]), np.array([r]), lam)[0, 0]
                    assert 0.0 <= v <= 1.0


def test_appearance_cost_bounds():
    e = np.array([[1.0, 0.0]])
    assert rel.appearance_cost(e, e)[0, 0] == pytest.approx(0.0)
    assert rel.appearance_cost(e, np.array([[0.0, 1.0]]))[0, 0] == pytest.approx(0.5)
    assert rel.appearance_cost(e, np.array([[-1.0, 0.0]]))[0, 0] == pytest.approx(1.0)
    assert rel.appearance_cost(np.zeros((0, 2)), e).shape == (0, 1)


def test_memory_selective_blocks_unreliable_updates():
    mem = rel.AppearanceMemory(alpha=0.9, tau=0.5, mode="selective")
    emb = np.array([1.0, 0.0])
    mem.maybe_init(7, emb, r=0.2)
    assert not mem.has(7)
    mem.maybe_init(7, emb, r=0.8)
    assert mem.has(7)
    before = mem.get(7).copy()
    mem.maybe_update(7, np.array([0.0, 1.0]), r=0.1)
    assert mem.get(7) == pytest.approx(before)
    mem.maybe_update(7, np.array([0.0, 1.0]), r=0.9)
    after = mem.get(7)
    assert after[1] > before[1] and np.isclose(np.linalg.norm(after), 1.0)


def test_memory_always_mode_ignores_tau():
    mem = rel.AppearanceMemory(alpha=0.5, tau=0.99, mode="always")
    mem.maybe_init(1, np.array([1.0, 0.0]), r=0.01)
    assert mem.has(1)
    mem.maybe_update(1, np.array([1.0, 1.0]), r=0.0)
    assert mem.get(1)[1] > 0


def test_memory_matrix_mask():
    mem = rel.AppearanceMemory()
    mem.maybe_init(3, np.array([1.0, 0.0, 0.0]), r=1.0)
    mat, has = mem.matrix([3, 4], dim=3)
    assert mat.shape == (2, 3) and has.tolist() == [True, False]


def test_gated_assignment_rejects_low_iou():
    cost = np.array([[0.1, 0.2]])
    iou = np.array([[0.05, 0.4]])
    matched, ud, ut = rel.gated_assignment(cost, iou, tau_gate=0.2, tau_match=0.9,
                                           iou_threshold=0.3)
    assert matched.tolist() == [[0, 1]]
    assert ud.size == 0 and ut.tolist() == [0]


def test_gated_assignment_respects_cost_ceiling():
    cost = np.array([[0.95, 0.99]])
    iou = np.array([[0.5, 0.5]])
    matched, ud, ut = rel.gated_assignment(cost, iou, tau_gate=0.2, tau_match=0.9,
                                           iou_threshold=0.3)
    assert matched.size == 0 and ud.tolist() == [0]


def test_gated_assignment_prefers_fused_cost_over_iou():
    # det0 overlaps trk0 more, but its appearance is far worse; the fused cost decides.
    iou = np.array([[0.6, 0.5]])
    c_mot = rel.motion_cost(iou, np.zeros_like(iou), inertia=0.2)
    c_app = np.array([[0.99, 0.0]])
    cost = rel.fuse(c_mot, c_app, np.array([1.0]), 0.9)
    matched, _, _ = rel.gated_assignment(cost, iou, 0.2, 0.99, 0.3)
    assert matched.tolist() == [[0, 1]]
