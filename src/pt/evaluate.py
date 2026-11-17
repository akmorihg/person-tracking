"""TrackEval harness: MOTChallenge GT + our result files -> HOTA/CLEAR/Identity.

Layout expected by TrackEval (verified in trackeval/datasets/mot_challenge_2d_box.py):
    <gt_root>/<BENCHMARK>-<split>/<seq>/gt/gt.txt
    <trk_root>/<BENCHMARK>-<split>/<method>/data/<seq>.txt
so this module builds that tree with symlinks instead of copying 10 GB.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACKEVAL_ROOT = REPO_ROOT / "third_party" / "TrackEval"

KEYS = {
    "HOTA": ["HOTA", "AssA", "DetA", "AssRe", "AssPr", "LocA"],
    "CLEAR": ["MOTA", "IDSW", "FP", "FN", "MT", "ML", "Frag"],
    "Identity": ["IDF1", "IDP", "IDR"],
}


def read_split(path: str | Path) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def benchmark_of(seqs: list[str]) -> str:
    names = {s.split("-")[0] for s in seqs}
    if len(names) != 1:
        raise ValueError(f"mixed benchmarks in one evaluation: {sorted(names)}")
    return names.pop()


def _numpy_legacy_aliases() -> None:
    """The pinned TrackEval still calls np.float / np.int, removed in numpy 1.24."""
    import numpy as np

    for name, value in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, value)


def _import_trackeval():
    if not (TRACKEVAL_ROOT / "trackeval").exists():
        raise FileNotFoundError(f"TrackEval not found at {TRACKEVAL_ROOT}; run ./scripts/fetch_third_party.sh")
    if str(TRACKEVAL_ROOT) not in sys.path:
        sys.path.insert(0, str(TRACKEVAL_ROOT))
    _numpy_legacy_aliases()
    import trackeval  # noqa: PLC0415

    return trackeval


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def build_tree(seqs: list[str], gt_seq_dirs: dict[str, Path], method_dirs: dict[str, Path],
               workdir: Path) -> tuple[Path, Path, Path]:
    bench = benchmark_of(seqs)
    split_fol = f"{bench}-train"
    gt_root = workdir / "gt" / "mot_challenge"
    trk_root = workdir / "trackers" / "mot_challenge"
    for seq in seqs:
        _link(gt_seq_dirs[seq], gt_root / split_fol / seq)
    for method, src_dir in method_dirs.items():
        for seq in seqs:
            src = Path(src_dir) / f"{seq}.txt"
            if not src.exists():
                raise FileNotFoundError(f"missing results for {method}/{seq}: {src}")
            _link(src, trk_root / split_fol / method / "data" / f"{seq}.txt")
    seqmap = workdir / f"{bench}-{'-'.join(seqs[:1])}.seqmap.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    return gt_root, trk_root, seqmap


def evaluate(method_dirs: dict[str, Path], seqs: list[str], gt_seq_dirs: dict[str, Path],
             workdir: Path, metrics: list[str] | None = None) -> pd.DataFrame:
    """Run TrackEval in-process. Returns a DataFrame indexed by (method, seq)."""
    trackeval = _import_trackeval()
    workdir = Path(workdir)
    gt_root, trk_root, seqmap = build_tree(seqs, gt_seq_dirs, method_dirs, workdir)
    bench = benchmark_of(seqs)

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({
        "USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
        "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True,
        "OUTPUT_FOLDER": str(workdir / "eval_out"),
    })
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(trk_root),
        "BENCHMARK": bench, "SPLIT_TO_EVAL": "train",
        "SEQMAP_FILE": str(seqmap), "TRACKERS_TO_EVAL": list(method_dirs),
        "CLASSES_TO_EVAL": ["pedestrian"], "PRINT_CONFIG": False,
        "TRACKER_SUB_FOLDER": "data", "OUTPUT_SUB_FOLDER": "",
    })
    metric_cfg = {"METRICS": metrics or ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5}

    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metric_objs = [getattr(trackeval.metrics, m)(metric_cfg) for m in metric_cfg["METRICS"]]
    res, output_msg = evaluator.evaluate([dataset], metric_objs)

    # TrackEval returns {dataset_name: {tracker: {seq | 'COMBINED_SEQ': {class: {metric: {field: value}}}}}}
    by_tracker = next(iter(res.values()))
    payload = list(by_tracker.values())[0]
    if payload is None:
        raise RuntimeError(f"TrackEval failed on {list(by_tracker)}: {output_msg}")
    rows = []
    for seq_key, by_class in payload.items():
        seq = "COMBINED" if str(seq_key).upper().startswith("COMBINED") else seq_key
        block = by_class.get("pedestrian", by_class) if isinstance(by_class, dict) else {}
        for metric_name, values in block.items():
            if not isinstance(values, dict):
                continue
            for field, val in values.items():
                if field not in KEYS.get(metric_name, []):
                    continue
                arr = np.asarray(val, dtype=np.float64).ravel()
                # HOTA/AssA/DetA/... are vectors over the 19 alpha thresholds; the headline
                # number is the mean, and the alpha=0.5 entry is reported separately.
                rows.append({"seq": seq, "metric": field, "value": float(arr.mean())})
                if arr.size > 1:
                    alphas = 0.05 + 0.05 * np.arange(arr.size)
                    i50 = int(np.argmin(np.abs(alphas - 0.5)))
                    rows.append({"seq": seq, "metric": f"{field}_50", "value": float(arr[i50])})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"TrackEval returned no metrics; raw payload keys: {list(payload)}")
    wide = df.pivot_table(index="seq", columns="metric", values="value", aggfunc="first")
    wide = wide.reindex([s for s in seqs] + ["COMBINED"])
    wide.insert(0, "method", next(iter(method_dirs)))
    return wide.reset_index().rename(columns={"index": "seq"})


def evaluate_methods(method_dirs: dict[str, Path], seqs: list[str], gt_seq_dirs: dict[str, Path],
                     workdir: Path) -> pd.DataFrame:
    frames = [evaluate({m: d}, seqs, gt_seq_dirs, Path(workdir) / m) for m, d in method_dirs.items()]
    return pd.concat(frames, ignore_index=True)


def gt_dirs(seqs: list[str], data_root: Path) -> dict[str, Path]:
    out = {}
    for s in seqs:
        bench = "MOT20" if s.startswith("MOT20") else "MOT17"
        out[s] = Path(data_root) / bench / "train" / s
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Score tracker results with TrackEval")
    ap.add_argument("--methods", nargs="+", required=True, help="names under results/<method>/<split>/")
    ap.add_argument("--split", default="mot17_dev")
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="folder for results.csv (default: results/_reports)")
    ap.add_argument("--pct", action="store_true", help="print metrics x100")
    args = ap.parse_args(argv)

    split_path = Path(args.split)
    if not split_path.exists():
        split_path = Path("splits") / f"{args.split}.txt"
    seqs = read_split(split_path)
    method_dirs = {m: Path(args.results) / m / split_path.stem for m in args.methods}
    missing = {m: d for m, d in method_dirs.items() if not d.is_dir()}
    if missing:
        raise SystemExit(f"missing result dirs: {missing}")

    df = evaluate_methods(method_dirs, seqs, gt_dirs(seqs, Path(args.data)),
                          Path(args.results) / "_eval" / split_path.stem)
    out = Path(args.out) if args.out else Path(args.results) / "_reports"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{split_path.stem}_metrics.csv"
    df.to_csv(csv, index=False)
    show = df.set_index(["method", "seq"])
    numeric = [c for c in show.columns if c != "IDSW"]
    if args.pct:
        show[numeric] = show[numeric] * 100
    print(show.round(3).to_string())
    print(f"\nwrote {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
