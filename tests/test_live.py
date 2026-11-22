"""Plumbing tests for the live (no-cache) path used by the Telegram demo.

The detector and encoder are injected, so these run in a second and do not need a GPU.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pt.live import LiveTracker, draw_tracks  # noqa: E402


def make_video(path, n_frames=30, w=320, h=240, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), np.uint8)
        x = 20 + 4 * i
        cv2.rectangle(frame, (x, 60), (x + 40, 160), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()


def stub_detector(frame):
    """One box that walks left to right, as ground truth for the fake person."""
    h, w = frame.shape[:2]
    x = 20 + int(round((w - 100) * 0.5))
    return np.array([[x, 60, x + 40, 160, 0.9]], np.float32)


def cfg(app="off"):
    return {"tracker": {"name": "ocsort" if app == "off" else "raocsort", "det_thresh": 0.5,
                        "max_age": 30, "min_hits": 1, "iou_threshold": 0.3, "delta_t": 3,
                        "inertia": 0.2, "app": app},
            "detector": {"score_floor": 0.1},
            "_method_path": "unit-test"}


def test_process_writes_video_and_reports(tmp_path):
    src = tmp_path / "in.mp4"
    make_video(src, n_frames=30)
    trk = LiveTracker(cfg(), stub_detector, embed_fn=None, name="unit-test")
    out = tmp_path / "out.mp4"
    stats = trk.process(src, out, max_seconds=None, max_side=None)

    assert out.exists() and out.stat().st_size > 0
    assert stats["frames"] == 30
    assert stats["ids"] >= 1, "the single walking box should keep one id"
    assert stats["detections"] == 30
    assert stats["processing_fps"] > 0
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()


def test_max_seconds_truncates(tmp_path):
    src = tmp_path / "in.mp4"
    make_video(src, n_frames=40, fps=10)
    trk = LiveTracker(cfg(), stub_detector, name="unit-test")
    stats = trk.process(src, tmp_path / "out.mp4", max_seconds=2.0)
    assert stats["frames"] == 20 and stats["truncated"] is True


def test_max_side_downscales(tmp_path):
    src = tmp_path / "in.mp4"
    make_video(src, n_frames=5, w=640, h=480)
    trk = LiveTracker(cfg(), stub_detector, name="unit-test")
    stats = trk.process(src, tmp_path / "out.mp4", max_side=320)
    assert stats["size"] == "320x240"


def test_draw_tracks_does_not_mutate_shape():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = draw_tracks(frame, np.array([[10, 10, 40, 80, 7]]))
    assert out.shape == frame.shape


def test_video_note_and_document_are_recognised():
    from pt.telegram_bot import _pick_video

    assert _pick_video({"video": {"file_id": "A", "file_size": 10}}) == ("A", 10, "video.mp4")
    assert _pick_video({"document": {"file_id": "B", "mime_type": "video/mp4"}})[0] == "B"
    assert _pick_video({"document": {"file_id": "C", "mime_type": "application/pdf"}}) is None
    assert _pick_video({"video_note": {"file_id": "D"}})[0] == "D"
