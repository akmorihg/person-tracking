"""End-to-end latency with no caches: decode -> YOLOX -> crops -> OSNet -> association -> write.

Reports per-stage mean/p95 and total FPS for one sequence and one method, on the
documented hardware, batch size 1, after `--warmup` frames.

    python -m pt.benchmark_fps --methods b2_ocsort v3_full --seqs MOT17-02-DPM MOT17-05-DPM
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import io_mot
from .embed_osnet import load_encoder
from .track import build_tracker

from .paths import repo_root

REPO = repo_root()


def _p95(xs):
    return float(np.percentile(xs, 95)) if xs else float("nan")


def bench_sequence(cfg, seq: str, n_frames: int, warmup: int, det_model, enc_model, torch,
                   data_root: Path) -> dict:
    import cv2

    from .detect_yolox import MEAN, STD

    bench = "MOT20" if seq.startswith("MOT20") else "MOT17"
    seq_dir = data_root / bench / "train" / seq
    info = io_mot.read_seqinfo(seq_dir)
    paths = sorted((seq_dir / info.im_dir).glob(f"*{info.im_ext}"))[: n_frames + warmup]
    tracker = build_tracker(cfg, frame_rate=info.frame_rate)
    wants_app = cfg["tracker"]["name"] == "raocsort" and cfg["tracker"].get("app") != "off"
    model, exp, preproc, postprocess, _ = det_model
    enc, _ = enc_model if enc_model else (None, None)
    h, w = info.shape

    times = {k: [] for k in ("decode", "detect", "embed", "associate", "write")}
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        img = cv2.imread(str(p))
        t1 = time.perf_counter()
        img_p, ratio = preproc(img, exp.test_size, MEAN, STD)
        t = torch.from_numpy(img_p).unsqueeze(0).cuda().half()
        with torch.no_grad():
            out = model(t)
        out = postprocess(out, exp.num_classes, exp.test_conf, exp.nmsthre)[0]
        boxes = np.zeros((0, 5))
        if out is not None:
            out = out.float().cpu().numpy()
            b = out[:, :4] / ratio
            s = out[:, 4] * out[:, 5]
            keep = s >= 0.1
            boxes = np.column_stack([b[keep], s[keep]])
        t2 = time.perf_counter()

        embs = None
        if wants_app and enc is not None and len(boxes):
            H, W = img.shape[:2]
            crops = np.zeros((len(boxes), 256, 128, 3), np.float32)
            for k, (x1, y1, x2, y2, _) in enumerate(boxes):
                xa, xb = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 1, W))
                ya, yb = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 1, H))
                patch = img[ya:yb, xa:xb]
                if patch.size:
                    crops[k] = cv2.resize(patch[:, :, ::-1], (128, 256))
            crops = (crops / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            with torch.no_grad():
                embs = enc(torch.from_numpy(crops).permute(0, 3, 1, 2).cuda()).float().cpu().numpy()
            embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        t3 = time.perf_counter()

        res = tracker.update(boxes.astype(np.float64), (h, w), (h, w), embs=embs)
        t4 = time.perf_counter()
        _ = len(res)  # writing is timed as formatting only; I/O is not the research question
        t5 = time.perf_counter()

        if i >= warmup:
            times["decode"].append(t1 - t0)
            times["detect"].append(t2 - t1)
            times["embed"].append(t3 - t2)
            times["associate"].append(t4 - t3)
            times["write"].append(t5 - t4)

    total = sum(sum(v) for v in times.values())
    n = max(len(times["decode"]), 1)
    row = {"seq": seq, "frames": n, "fps": n / total if total else float("nan"),
           "ms_per_frame": 1000 * total / n}
    for k, v in times.items():
        row[f"{k}_ms_mean"] = 1000 * statistics.fmean(v) if v else float("nan")
        row[f"{k}_ms_p95"] = 1000 * _p95(v)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", default=["b2_ocsort", "v1_fixed_lambda", "v3_full"])
    ap.add_argument("--seqs", nargs="+", default=["MOT17-02-DPM", "MOT17-05-DPM"])
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--det-weights", default="checkpoints/yolo_x_mot20.pth.tar")
    ap.add_argument("--emb-weights", default="checkpoints/osnet_ain_ms_d_c.pth.tar")
    ap.add_argument("--out", default="results/_reports/runtime.csv")
    args = ap.parse_args(argv)

    import torch

    from .detect_yolox import BYTETRACK_ROOT, load_model

    base = cfgmod.load("configs/base.yaml")
    data_root = Path(base["paths"]["data"])
    exp_file = BYTETRACK_ROOT / base["detector"]["yolox_exp"]
    det_model = load_model(Path(args.det_weights), exp_file, "cuda", base["detector"]["input_size"])
    enc_model = load_encoder(Path(args.emb_weights), base["encoder"]["model"],
                             int(base["encoder"]["num_classes"]), "cuda")

    rows = []
    for method in args.methods:
        shared = Path("configs/frozen") / f"{method}_shared.yaml"
        plain = Path("configs/frozen") / f"{method}.yaml"
        cfg_path = shared if shared.exists() else plain
        cfg = cfgmod.load(cfg_path if cfg_path.exists() else f"configs/methods/{method}.yaml")
        for seq in args.seqs:
            print(f"{method} on {seq} ...", flush=True)
            row = bench_sequence(cfg, seq, args.frames, args.warmup, det_model, enc_model, torch, data_root)
            row["method"] = method
            rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cols = ["method", "seq", "frames", "fps", "ms_per_frame", "detect_ms_mean", "embed_ms_mean",
            "associate_ms_mean", "decode_ms_mean"]
    print(df[cols].round(2).to_string(index=False))
    (out.with_suffix(".json")).write_text(json.dumps({
        "hardware": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                     "cpu": platform.processor(), "nproc": os.cpu_count(),
                     "ram_gib": round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 1)},
        "rows": rows}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
