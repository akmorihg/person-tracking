"""ByteTrack baseline adapter (B1) over third_party/ByteTrack, using cached detections."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
BT_ROOT = REPO_ROOT / "third_party" / "ByteTrack"


class _Args:
    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False,
                 min_box_area=10, aspect_ratio_thresh=1.6):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.mot20 = mot20
        self.min_box_area = min_box_area
        self.aspect_ratio_thresh = aspect_ratio_thresh


class ByteTracker:
    """Same call contract as RAOCSort: update(dets[N,5], img_info, img_size, embs=None)."""

    name = "bytetrack"

    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False,
                 frame_rate=30, min_box_area=10, aspect_ratio_thresh=1.6):
        if not (BT_ROOT / "yolox" / "tracker" / "byte_tracker.py").exists():
            raise FileNotFoundError(f"ByteTrack not found at {BT_ROOT}; run ./scripts/fetch_third_party.sh")
        if str(BT_ROOT) not in sys.path:
            sys.path.insert(0, str(BT_ROOT))
        from pt.compat import apply_legacy_numpy_aliases

        apply_legacy_numpy_aliases()
        from yolox.tracker.byte_tracker import BYTETracker

        self._impl = BYTETracker(
            _Args(track_thresh, track_buffer, match_thresh, mot20, min_box_area, aspect_ratio_thresh),
            frame_rate=frame_rate,
        )
        self.memory = None

    def update(self, output_results, img_info, img_size, embs=None):
        if output_results is None or len(output_results) == 0:
            output_results = np.zeros((0, 5), dtype=np.float64)
        # ByteTrack.update returns a list of STrack objects (not tlwh/score/id arrays)
        tracks = self._impl.update(np.asarray(output_results, dtype=np.float64), img_info, img_size)
        if not tracks:
            return np.empty((0, 5))
        tlwh = np.asarray([t.tlwh for t in tracks], dtype=np.float64)
        ids = np.asarray([t.track_id for t in tracks], dtype=np.float64)
        xyxy = np.column_stack([tlwh[:, 0], tlwh[:, 1], tlwh[:, 0] + tlwh[:, 2], tlwh[:, 1] + tlwh[:, 3]])
        return np.column_stack([xyxy, ids])
