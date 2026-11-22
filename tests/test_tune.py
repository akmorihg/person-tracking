"""Regression test for the tuning bug found in review.

The tuner used to build one tracker and feed it every sequence in turn, so Kalman state,
track ids and appearance memory leaked between unrelated videos, and ByteTrack always saw
the default 30 fps (MOT17-05 is 14 fps, MOT17-13 is 25). One tracker per sequence, built
with that sequence's frame rate, is the invariant that must not silently regress.
"""
import numpy as np
import pytest

from pt import io_mot
from pt.tune import run_sequences

py = pytest.importorskip("yaml")


class FakeTracker:
    def update(self, dets, img_info, img_size, embs=None):
        return np.empty((0, 5))


def _data(fps_by_seq):
    out = {}
    for seq, fps in fps_by_seq.items():
        out[seq] = {
            "dets": np.zeros((0, 6), np.float32),
            "embs": None,
            "info": io_mot.SeqInfo(name=seq, im_dir="img1", frame_rate=fps, seq_length=5,
                                   im_width=640, im_height=480, im_ext=".jpg"),
        }
    return out


def test_one_tracker_per_sequence_with_that_sequences_fps(tmp_path):
    seen = []

    def factory(cfg, frame_rate=30.0):
        seen.append((len(seen), frame_rate))
        return FakeTracker()

    seqs = ["MOT17-05-DPM", "MOT17-13-DPM", "MOT17-02-DPM"]
    run_sequences({"tracker": {}, "detector": {"score_floor": 0.1}}, seqs,
                  _data({"MOT17-05-DPM": 14.0, "MOT17-13-DPM": 25.0, "MOT17-02-DPM": 30.0}),
                  False, tmp_path, tracker_factory=factory)

    assert [rate for _, rate in seen] == [14.0, 25.0, 30.0], "frame rate not taken from the sequence"
    assert len(seen) == len(seqs), "a tracker instance was reused across sequences"
    assert all(p.exists() for p in (tmp_path / f"{s}.txt" for s in seqs))


def test_tracker_state_does_not_cross_sequences(tmp_path):
    """A stateful tracker must be re-created, not reset: two sequences must not see each other."""
    ids = []

    class CountingTracker:
        counter = 0

        def __init__(self):
            CountingTracker.counter += 1
            self.mine = CountingTracker.counter

        def update(self, dets, img_info, img_size, embs=None):
            ids.append(self.mine)
            return np.empty((0, 5))

    run_sequences({"tracker": {}, "detector": {"score_floor": 0.1}},
                  ["A", "B"], _data({"A": 30.0, "B": 30.0}), False, tmp_path,
                  tracker_factory=lambda cfg, frame_rate=30.0: CountingTracker())
    assert len(set(ids)) == 2, f"tracker instances were shared across sequences: {ids}"
