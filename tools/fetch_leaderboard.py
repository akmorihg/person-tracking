"""Snapshot the archived MOTChallenge leaderboards into a small, citable JSON.

MOTChallenge submission is closed; the published CSVs are the only official record. They are fetched
once, hashed, and the top rows are stored so the report can quote them without a network call and
without anyone mistaking them for numbers measured here.

    python tools/fetch_leaderboard.py            # writes report/data/leaderboard_*.json
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "report" / "data"
URL = "https://motchallenge.net/results/{bench}/{bench}_results.csv"
COLS = ["short_name", "detector", "HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW", "runtime_s", "hardware"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for bench in ("MOT17", "MOT20"):
        url = URL.format(bench=bench)
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read()
        digest = hashlib.sha256(raw).hexdigest()
        tmp = OUT / f"_{bench}.csv"
        tmp.write_bytes(raw)
        df = pd.read_csv(tmp)
        overall = df[df["sequence"] == "OVERALL"].copy()
        for c in ("HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW"):
            overall[c] = pd.to_numeric(overall[c], errors="coerce")
        top = overall.sort_values("HOTA", ascending=False).head(10)[COLS]
        payload = {
            "benchmark": bench,
            "source": url,
            "sha256": digest,
            "fetched_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rows_in_file": int(len(df)),
            "entries": int(len(overall)),
            "top": top.to_dict(orient="records"),
            "note": "Archived MOTChallenge leaderboard, OVERALL rows. Submission is closed; these are "
                    "test-server results with each entry's own (mostly private) detector and are not "
                    "comparable with local train-sequence evaluations.",
        }
        (OUT / f"leaderboard_{bench}.json").write_text(json.dumps(payload, indent=2))
        tmp.unlink()
        print(f"{bench}: {len(overall)} entries, top HOTA {top.iloc[0]['short_name']} "
              f"{top.iloc[0]['HOTA']:.2f}, sha256 {digest[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
