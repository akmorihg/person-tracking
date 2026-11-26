"""Run one tracker over cached detections/embeddings and write MOTChallenge results.

    python -m pt.track --method configs/methods/v3_full.yaml --split mot17_dev
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import config as cfgmod
from . import io_mot
from .config import needs_embeddings


def git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_tracker(cfg: dict, frame_rate: float = 30.0):
    t = cfg["tracker"]
    name = t["name"]
    common = dict(det_thresh=float(t["det_thresh"]), max_age=int(t["max_age"]),
                  min_hits=int(t["min_hits"]), iou_threshold=float(t["iou_threshold"]),
                  delta_t=int(t["delta_t"]), inertia=float(t["inertia"]))
    if name == "ocsort":
        from .trackers.raocsort import RAOCSort
        return RAOCSort(app="off", **common)
    if name == "raocsort":
        from .trackers.raocsort import RAOCSort
        app = t.get("app", "adaptive")
        app = "off" if app is False else str(app)   # YAML 1.1 parses bare `off` as False
        return RAOCSort(app=app, reliability=t.get("reliability", "overlap"),
                        update=t.get("update", "selective"), lam=float(t.get("lam", 0.75)),
                        tau=float(t.get("tau", 0.5)), alpha=float(t.get("alpha", 0.9)),
                        tau_gate=float(t.get("tau_gate", 0.2)), tau_match=float(t.get("tau_match", 0.9)),
                        **common)
    if name == "boosttrack":
        from .trackers.boosttrack import BoostTrackTracker
        return BoostTrackTracker(det_thresh=float(t["det_thresh"]), max_age=int(t["max_age"]),
                                 min_hits=int(t["min_hits"]), iou_threshold=float(t["iou_threshold"]),
                                 dataset=str(t.get("dataset", "mot17")))
    if name == "deepocsort":
        from .trackers.deepocsort import DeepOCSortTracker
        return DeepOCSortTracker(det_thresh=float(t["det_thresh"]), max_age=int(t["max_age"]),
                                 min_hits=int(t["min_hits"]), iou_threshold=float(t["iou_threshold"]),
                                 delta_t=int(t["delta_t"]), inertia=float(t["inertia"]),
                                 w_association_emb=float(t.get("w_association_emb", 0.75)),
                                 alpha_fixed_emb=float(t.get("alpha_fixed_emb", 0.95)),
                                 aw_param=float(t.get("aw_param", 0.5)))
    if name == "hybridsort":
        from .trackers.hybridsort import HybridSortTracker
        return HybridSortTracker(det_thresh=float(t["det_thresh"]), max_age=int(t["max_age"]),
                                 min_hits=int(t["min_hits"]), iou_threshold=float(t["iou_threshold"]),
                                 delta_t=int(t["delta_t"]), inertia=float(t["inertia"]),
                                 use_byte=bool(t.get("use_byte", False)))
    if name == "bytetrack":
        from .trackers.bytetrack import ByteTracker
        return ByteTracker(track_thresh=float(t.get("track_thresh", 0.5)),
                           track_buffer=int(t.get("track_buffer", 30)),
                           match_thresh=float(t.get("match_thresh", 0.8)),
                           mot20=bool(t.get("mot20", False)), frame_rate=frame_rate)
    raise NotImplementedError(
        f"tracker '{name}' is not wired yet (Stage 3 work: deepocsort needs the CMC + its own "
        f"association port; see IMPLEMENTATION_PLAN.md section 5)")


def run_sequence(tracker, dets: np.ndarray, embs: np.ndarray | None, seq_info: io_mot.SeqInfo,
                 score_floor: float) -> tuple[np.ndarray, dict]:
    keep = dets[:, 5] >= score_floor
    dets = dets[keep]
    if embs is not None:
        if len(embs) != len(keep):
            raise ValueError("embedding cache does not match detection cache length")
        embs = embs[keep]
    frames = dets[:, 0].astype(int)
    out = []
    h, w = seq_info.shape
    for f in range(1, seq_info.seq_length + 1):
        sel = frames == f
        d = dets[sel][:, [1, 2, 3, 4, 5]].astype(np.float64)
        e = embs[sel] if embs is not None else None
        res = tracker.update(d, (h, w), (h, w), embs=e)
        if len(res):
            out.append(np.column_stack([np.full(len(res), f), res[:, 4], res[:, :4]]))
    rows = np.vstack(out) if out else np.zeros((0, 6))
    stats = {}
    if getattr(tracker, "memory", None) is not None:
        tau = float(getattr(tracker, "memory").tau)
        stats = tracker.memory.stats.as_dict(tau)
    return rows, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, help="configs/methods/*.yaml")
    ap.add_argument("--split", default="mot17_dev", help="name in splits/ or a path")
    ap.add_argument("--det-id", default=None, help="detector cache subfolder")
    ap.add_argument("--emb-id", default=None, help="encoder cache subfolder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default=None, help="data root override (default: configs/base.yaml)")
    ap.add_argument("--limit-frames", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = cfgmod.load(args.method)
    method = cfgmod.method_name(cfg)
    split_path = Path(args.split)
    if not split_path.exists():
        split_path = Path("splits") / f"{args.split}.txt"
    seqs = [s for s in split_path.read_text().splitlines() if s.strip() and not s.startswith("#")]

    data_root = Path(args.data) if args.data else cfgmod.resolve(cfg, "paths.data")
    det_root = data_root / "cache" / "dets" / (args.det_id or cfg["detector"]["id_mot17"])
    emb_root = data_root / "cache" / "emb" / (args.emb_id or cfg["encoder"]["id"])
    out_dir = Path(args.out) if args.out else cfgmod.resolve(cfg, "paths.results") / method / split_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # ByteTrack/OC-SORT/Hybrid-SORT ignore embeddings; this decides whether to load them at all
    want_app = needs_embeddings(cfg)
    manifest = {"method": method, "config": cfg, "split": str(split_path), "sequences": {}}
    all_stats = []

    for seq in seqs:
        seq_dir = data_root / ("MOT20" if seq.startswith("MOT20") else "MOT17") / "train" / seq
        info = io_mot.read_seqinfo(seq_dir)
        dets = io_mot.load_dets(det_root / f"{seq}.npy")
        embs = None
        if want_app:
            emb_path = emb_root / f"{seq}.npy"
            if not emb_path.exists():
                raise FileNotFoundError(f"{emb_path} missing but method needs appearance; run pt.embed first")
            embs = io_mot.load_embs(emb_path)
            io_mot.check_alignment(dets, embs, emb_path)
        if args.limit_frames:
            mask = dets[:, 0] <= args.limit_frames
            dets = dets[mask]
            if embs is not None:
                embs = embs[mask]
        tracker = build_tracker(cfg, frame_rate=info.frame_rate)
        rows, stats = run_sequence(tracker, dets, embs, info, float(cfg["detector"]["score_floor"]))
        io_mot.write_results(out_dir / f"{seq}.txt", rows[:, 0], rows[:, 1], rows[:, 2:6],
                             np.full(len(rows), 1.0))
        manifest["sequences"][seq] = {"n_results": int(len(rows)), "memory": stats,
                                      "seq_length": info.seq_length}
        all_stats.append(stats)
        print(f"{seq}: {len(rows)} boxes" + (f", r_mean={stats.get('r_mean'):.3f}" if stats.get("r_mean") else ""))

    manifest["git"] = {"pt": git_sha(Path.cwd()), "oc_sort": git_sha(Path("third_party/OC_SORT"))}
    manifest["stats_mean"] = {
        k: float(np.mean([s[k] for s in all_stats if s.get(k) is not None]))
        for k in ("r_mean", "frac_below_tau")
        if any(s.get(k) is not None for s in all_stats)
    }
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
