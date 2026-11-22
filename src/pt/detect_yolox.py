"""Cache YOLOX person detections for a split.

Uses ByteTrack's YOLOX inference path unchanged (same preproc / postprocess as
tools/demo.py) so cached boxes match the baselines the papers report.

    python -m pt.detect_yolox --split mot17_dev --weights checkpoints/yolo_x_mot20.pth.tar \
        --out data/cache/dets/yolo_x_mot20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import config as cfgmod
from . import io_mot

from .paths import third_party

REPO_ROOT = third_party("ByteTrack").parents[1]
BYTETRACK_ROOT = third_party("ByteTrack")

# ImageNet statistics used by every YOLOX config in ByteTrack (yolox/exp/yolox_base.py).
# They are not exposed as Exp attributes, so pass them explicitly to preproc().
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _torch():
    try:
        import torch  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - environment dependent
        raise SystemExit("torch is not installed: run ./scripts/setup_env.sh --torch") from e
    return torch


def load_model(weights: Path, exp_file: Path, device: str = "cuda", input_size=None):
    torch = _torch()
    if str(BYTETRACK_ROOT) not in sys.path:
        sys.path.insert(0, str(BYTETRACK_ROOT))
    from yolox.data.data_augment import preproc  # noqa: PLC0415
    from yolox.exp import get_exp  # noqa: PLC0415
    from yolox.utils import postprocess  # noqa: PLC0415

    exp = get_exp(str(exp_file), None)
    if input_size is not None:
        # One input size for both arms: the MOT20 exp ships 896x1600, the MOT17 one 800x1440,
        # and the protocol forbids per-dataset settings.
        exp.test_size = tuple(int(x) for x in input_size)
    model = exp.get_model()
    ckpt = torch.load(str(weights), map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    if device == "cuda":
        model.half()
    return model, exp, preproc, postprocess, torch


def detect_sequence(model, exp, preproc, postprocess, torch, seq_dir: Path, score_floor: float,
                    device: str = "cuda") -> np.ndarray:
    import cv2  # noqa: PLC0415

    info = io_mot.read_seqinfo(seq_dir)
    paths = sorted((seq_dir / info.im_dir).glob(f"*{info.im_ext}"))
    if len(paths) != info.seq_length:
        raise ValueError(f"{seq_dir.name}: {len(paths)} images but seqLength={info.seq_length}")
    rows = []
    for i, p in enumerate(paths, start=1):
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"cannot read {p}")
        h0, w0 = img.shape[:2]
        img_p, ratio = preproc(img, exp.test_size, MEAN, STD)
        t = torch.from_numpy(img_p).unsqueeze(0).to(device)
        t = t.half() if device == "cuda" else t.float()
        with torch.no_grad():
            out = model(t)
        # ByteTrack's postprocess has no class_agnostic flag (unlike upstream YOLOX):
        # columns are x1,y1,x2,y2,obj_conf,class_conf,class_id
        out = postprocess(out, exp.num_classes, exp.test_conf, exp.nmsthre)[0]
        if out is None:
            continue
        out = out.float().cpu().numpy()
        boxes = out[:, :4] / ratio
        scores = out[:, 4] * out[:, 5] if out.shape[1] > 6 else out[:, 4]
        keep = scores >= score_floor
        boxes, scores = boxes[keep], scores[keep]
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, w0)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h0)
        for b, s in zip(boxes, scores):
            rows.append([i, b[0], b[1], b[2], b[3], s])
    dets = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 6), np.float32)
    order = np.lexsort((dets[:, 1], dets[:, 0])) if len(dets) else np.arange(0)
    return dets[order]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="configs/methods/b2_ocsort.yaml")
    ap.add_argument("--split", default="mot17_dev")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exp", default=None, help="YOLOX exp file inside third_party/ByteTrack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-floor", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--input-size", type=int, nargs=2, default=None,
                    help="override the exp's test size (default: config detector.input_size)")
    args = ap.parse_args(argv)

    cfg = cfgmod.load(args.method)
    det_cfg = cfg["detector"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exp_file = Path(args.exp) if args.exp else BYTETRACK_ROOT / det_cfg["yolox_exp"]
    score_floor = args.score_floor if args.score_floor is not None else float(det_cfg["score_floor"])

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"missing weights {weights}; run ./scripts/download_weights.sh")
    input_size = args.input_size or det_cfg.get("input_size") or [800, 1440]
    model, exp, preproc, postprocess, torch = load_model(weights, exp_file, args.device, input_size)

    split = Path(args.split)
    if not split.exists():
        split = Path("splits") / f"{args.split}.txt"
    seqs = [s for s in split.read_text().splitlines() if s.strip() and not s.startswith("#")]
    data = cfgmod.resolve(cfg, "paths.data")
    meta = {
        "detector": {"weights": weights.name,
                     "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                     "exp": exp_file.name, "input_size": list(exp.test_size),
                     "nms": float(exp.nmsthre), "test_conf": float(exp.test_conf),
                     "score_floor": score_floor},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "device": args.device},
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for seq in seqs:
        seq_dir = data / ("MOT20" if seq.startswith("MOT20") else "MOT17") / "train" / seq
        t0 = time.time()
        dets = detect_sequence(model, exp, preproc, postprocess, torch, seq_dir, score_floor, args.device)
        io_mot.save_dets(out / f"{seq}.npy", dets, {**meta, "seq": seq, "n_dets": int(len(dets))})
        print(f"{seq}: {len(dets)} detections in {time.time() - t0:.1f}s")
    (out / "detector.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
