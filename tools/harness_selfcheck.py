"""Prove the evaluation harness scores correctly, using no real data.

Builds a MOT17-shaped synthetic sequence, scores a perfect tracker and an
identity-shuffled one with TrackEval, and checks the expected ordering:
perfect -> HOTA ~ 100, DetA ~ 100; shuffled -> same DetA, much lower AssA/IDF1.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from pt import synthetic  # noqa: E402
from pt.evaluate import evaluate_methods  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        seq_dir = synthetic.make_sequence(tmp, n_frames=60, n_ids=6)
        seq = seq_dir.name
        synthetic.perfect_results(seq_dir, tmp / "res" / "oracle" / f"{seq}.txt")
        synthetic.shuffled_results(seq_dir, tmp / "res" / "shuffled" / f"{seq}.txt")
        df = evaluate_methods({"oracle": tmp / "res" / "oracle", "shuffled": tmp / "res" / "shuffled"},
                              [seq], {seq: seq_dir}, tmp / "eval")
    df = df.set_index(["method", "seq"])
    cols = ["HOTA", "AssA", "DetA", "IDF1", "IDSW"]
    print((df[cols] * 100).round(2).to_string(), "\n(values x100 except IDSW)")

    combined = df.xs("COMBINED", level="seq")
    ok = True
    if combined.loc["oracle", "HOTA"] < 0.95:
        print(f"FAIL oracle HOTA {combined.loc['oracle','HOTA']:.3f} < 0.95"); ok = False
    if abs(combined.loc["oracle", "DetA"] - combined.loc["shuffled", "DetA"]) > 0.02:
        print("FAIL DetA should be identical for identical boxes"); ok = False
    if combined.loc["shuffled", "AssA"] > 0.6:
        print(f"FAIL shuffled AssA {combined.loc['shuffled','AssA']:.3f} should be low"); ok = False
    if combined.loc["shuffled", "IDF1"] > 0.4:
        print(f"FAIL shuffled IDF1 {combined.loc['shuffled','IDF1']:.3f} should be low"); ok = False
    print("HARNESS_CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
