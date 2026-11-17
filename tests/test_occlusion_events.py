import numpy as np

from pt import io_mot, occlusion_events as oce, synthetic


def _gt(seq_dir):
    return io_mot.pedestrians(io_mot.load_gt(seq_dir))


def test_oracle_keeps_ids(tmp_path):
    seq_dir = synthetic.make_sequence(tmp_path, n_frames=60, n_ids=4)
    synthetic.perfect_results(seq_dir, tmp_path / "oracle.txt")
    gt = _gt(seq_dir)
    tracks = io_mot.read_tracks(tmp_path / "oracle.txt")
    summary, events = oce.analyze(gt, tracks)
    assert summary["n_events"] == 4                      # one scripted occlusion per id
    assert summary["same_id"] == 4
    assert summary["changed_or_failed_rate"] == 0.0
    assert all(e["n_hidden"] >= 3 for e in events)


def test_shuffled_ids_break_recovery(tmp_path):
    seq_dir = synthetic.make_sequence(tmp_path, n_frames=60, n_ids=4)
    synthetic.shuffled_results(seq_dir, tmp_path / "shuf.txt")
    gt = _gt(seq_dir)
    tracks = io_mot.read_tracks(tmp_path / "shuf.txt")
    summary, _ = oce.analyze(gt, tracks)
    assert summary["n_events"] == 4
    assert summary["same_id"] < 4
    assert summary["changed_or_failed_rate"] > 0.0


def test_no_tracks_all_ineligible(tmp_path):
    seq_dir = synthetic.make_sequence(tmp_path, n_frames=60, n_ids=2)
    gt = _gt(seq_dir)
    summary, events = oce.analyze(gt, np.zeros((0, 7)))
    assert summary["n_events"] == 2 and summary["n_ineligible"] == 2
    assert summary["same_id_rate"] is None


def test_window_is_capped(tmp_path):
    seq_dir = synthetic.make_sequence(tmp_path, n_frames=60, n_ids=2)
    gt = _gt(seq_dir)
    synthetic.perfect_results(seq_dir, tmp_path / "oracle.txt")
    tracks = io_mot.read_tracks(tmp_path / "oracle.txt")
    s1, _ = oce.analyze(gt, tracks, window=1)
    s5, _ = oce.analyze(gt, tracks, window=5)
    assert s1["same_id"] == s5["same_id"] == 2
