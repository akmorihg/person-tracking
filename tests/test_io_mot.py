import numpy as np
import pytest

from pt import io_mot


def test_xy_conversions_roundtrip():
    xywh = np.array([[10.0, 20.0, 30.0, 40.0]])
    assert io_mot.xyxy_to_xywh(io_mot.xywh_to_xyxy(xywh)) == pytest.approx(xywh)


def test_seqinfo_and_gt(tmp_path):
    seq = tmp_path / "MOT17-02-DPM"
    (seq / "gt").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=MOT17-02-DPM\nimDir=img1\nframeRate=30\nseqLength=600\n"
        "imWidth=1920\nimHeight=1080\nimExt=.jpg\n")
    (seq / "gt" / "gt.txt").write_text("1,1,10,20,30,40,1,1,0.9\n2,1,12,20,30,40,1,7,0.2\n")
    info = io_mot.read_seqinfo(seq)
    assert (info.seq_length, info.im_width, info.im_height, info.frame_rate) == (600, 1920, 1080, 30.0)
    gt = io_mot.load_gt(seq)
    assert gt.shape == (2, 9)
    assert gt[0, 2:6] == pytest.approx([10, 20, 40, 60])
    assert gt[1, 8] == pytest.approx(0.2)
    ped = io_mot.pedestrians(gt)
    assert len(ped) == 1                       # class 7 row is not a pedestrian


def test_gt_seven_columns(tmp_path):
    seq = tmp_path / "MOT20-01"
    (seq / "gt").mkdir(parents=True)
    (seq / "gt" / "gt.txt").write_text("1,5,0,0,10,10,1\n")
    gt = io_mot.load_gt(seq)
    assert gt.shape[0] == 1
    assert gt[0, 7] == pytest.approx(1.0)      # class defaults to pedestrian
    assert gt[0, 8] == pytest.approx(1.0)      # visibility defaults to 1


def test_result_roundtrip(tmp_path):
    p = tmp_path / "out.txt"
    io_mot.write_results(p, np.array([1, 2]), np.array([3, 4]),
                         np.array([[0, 0, 10, 10], [5, 5, 15, 25]]), np.array([1.0, 0.5]))
    rows = io_mot.read_tracks(p)
    assert rows[:, 0].tolist() == [1, 2]
    assert rows[:, 1].tolist() == [3, 4]
    assert rows[1, 2:6] == pytest.approx([5, 5, 15, 25])
    assert rows[1, 6] == pytest.approx(0.5)
    raw = p.read_text().splitlines()[0].split(",")
    assert raw[:6] == ["1", "3", "0.00", "0.00", "10.00", "10.00"]


def test_det_cache_shape_guard(tmp_path):
    p = tmp_path / "d.npy"
    io_mot.save_dets(p, np.zeros((3, 6)), {"detector": "x"})
    assert io_mot.load_dets(p).shape == (3, 6)
    assert io_mot.read_sidecar(p)["detector"] == "x"
    np.save(p, np.zeros((3, 4)))
    with pytest.raises(ValueError):
        io_mot.load_dets(p)


def test_alignment_guard():
    with pytest.raises(ValueError):
        io_mot.check_alignment(np.zeros((3, 6)), np.zeros((2, 512)))


def test_expected_table_is_internally_consistent():
    mot17_train = sum(v[0] for k, v in io_mot.EXPECTED["MOT17"].items())
    assert mot17_train == 5316                    # published MOT17 train frame count
    dev = sum(io_mot.EXPECTED["MOT17"][f"MOT17-0{s}"][0] for s in ("2", "4", "5", "9"))
    hold = sum(io_mot.EXPECTED["MOT17"][f"MOT17-{s}"][0] for s in ("10", "11", "13"))
    assert (dev, hold) == (3012, 2304)
    assert sum(v[0] for v in io_mot.EXPECTED["MOT20"].values()) == 8931
