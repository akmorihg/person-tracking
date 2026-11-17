"""End-to-end check of the TrackEval wrapper on synthetic data (no dataset needed)."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from pt import synthetic  # noqa: E402
from pt.evaluate import evaluate_methods  # noqa: E402


def test_oracle_beats_shuffled(tmp_path):
    seq_dir = synthetic.make_sequence(tmp_path, n_frames=50, n_ids=5)
    seq = seq_dir.name
    synthetic.perfect_results(seq_dir, tmp_path / "res" / "oracle" / f"{seq}.txt")
    synthetic.shuffled_results(seq_dir, tmp_path / "res" / "shuffled" / f"{seq}.txt")
    df = evaluate_methods({"oracle": tmp_path / "res" / "oracle",
                           "shuffled": tmp_path / "res" / "shuffled"},
                          [seq], {seq: seq_dir}, tmp_path / "eval")
    c = df.set_index(["method", "seq"]).xs("COMBINED", level="seq")
    assert c.loc["oracle", "HOTA"] > 0.95
    assert c.loc["oracle", "AssA"] > 0.95
    assert abs(c.loc["oracle", "DetA"] - c.loc["shuffled", "DetA"]) < 0.02
    assert c.loc["shuffled", "AssA"] < 0.6
    assert c.loc["shuffled", "IDF1"] < 0.4
    assert c.loc["shuffled", "IDSW"] > 0
