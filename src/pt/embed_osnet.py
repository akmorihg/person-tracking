"""Cache OSNet appearance embeddings for the cached detections.

Encoder: osnet_ain_x1_0 with the MSMT17 (+Duke/CUHK) weights Deep-OC-SORT ships
(checkpoints/osnet_ain_ms_d_c.pth.tar). No MOT17/MOT20 data is involved, which is
what makes it usable as the shared encoder for the controlled comparison.

    python -m pt.embed_osnet --split mot17_dev --dets data/cache/dets/yolo_x_mot20 \
        --weights checkpoints/osnet_ain_ms_d_c.pth.tar --out data/cache/emb/osnet_ain_ms_d_c
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import config as cfgmod
from . import io_mot

REPO_ROOT = Path(__file__).resolve().parents[2]
REID_ROOT = REPO_ROOT / "third_party" / "deep-person-reid"


def load_encoder(weights: Path, model_name: str, num_classes: int, device: str = "cuda"):
    try:
        import torch  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise SystemExit("torch is not installed: run ./scripts/setup_env.sh --torch") from e
    if str(REID_ROOT) not in sys.path:
        sys.path.insert(0, str(REID_ROOT))
    import torchreid  # noqa: PLC0415

    model = torchreid.models.build_model(name=model_name, num_classes=num_classes,
                                         loss="softmax", pretrained=False)
    ckpt = torch.load(str(weights), map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    # Deep-OC-SORT saves under DataParallel, so every key carries a "module." prefix.
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # 'classifier' is expected to be unused; anything else missing is a wrong checkpoint.
    bad = [k for k in missing if not k.startswith("classifier")]
    if bad:
        raise RuntimeError(f"encoder checkpoint does not match {model_name}: {len(bad)} missing keys, "
                           f"e.g. {bad[:3]}")
    model.to(device).eval()
    return model, torch


def embed_sequence(model, torch, seq_dir: Path, dets: np.ndarray, crop_hw=(256, 128),
                   batch: int = 128, device: str = "cuda") -> np.ndarray:
    import cv2  # noqa: PLC0415

    info = io_mot.read_seqinfo(seq_dir)
    if len(dets) == 0:
        return np.zeros((0, 512), np.float32)
    paths = {i: p for i, p in enumerate(sorted((seq_dir / info.im_dir).glob(f"*{info.im_ext}")), 1)}
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    h, w = crop_hw
    out = np.zeros((len(dets), 512), np.float32)
    frames = dets[:, 0].astype(int)
    for f in np.unique(frames):
        idx = np.flatnonzero(frames == f)
        p = paths.get(int(f))
        if p is None:
            raise FileNotFoundError(f"{seq_dir.name}: frame {f} has no image")
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        crops = np.zeros((len(idx), h, w, 3), np.float32)
        for k, i in enumerate(idx):
            x1, y1, x2, y2 = dets[i, 1:5]
            x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 1, W))
            y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 1, H))
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                patch = np.zeros((2, 2, 3), np.uint8)
            crops[k] = cv2.resize(patch[:, :, ::-1], (w, h), interpolation=cv2.INTER_LINEAR)
        crops = (crops / 255.0 - mean) / std
        for s in range(0, len(idx), batch):
            chunk = torch.from_numpy(crops[s:s + batch]).permute(0, 3, 1, 2).contiguous()
            chunk = chunk.to(device)
            with torch.no_grad():
                feats = model(chunk).float().cpu().numpy()
            out[idx[s:s + batch]] = feats
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norm, 1e-12)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="configs/methods/v3_full.yaml")
    ap.add_argument("--split", default="mot17_dev")
    ap.add_argument("--dets", required=True, help="detection cache directory")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    cfg = cfgmod.load(args.method)
    enc = cfg["encoder"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, torch = load_encoder(Path(args.weights), enc["model"], int(enc["num_classes"]), args.device)

    split = Path(args.split)
    if not split.exists():
        split = Path("splits") / f"{args.split}.txt"
    seqs = [s for s in split.read_text().splitlines() if s.strip() and not s.startswith("#")]
    data = cfgmod.resolve(cfg, "paths.data")
    meta = {"encoder": {"model": enc["model"], "weights": Path(args.weights).name,
                        "crop_size": list(enc["crop_size"]), "l2_normalize": True},
            "det_cache": str(args.dets),
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for seq in seqs:
        det_path = Path(args.dets) / f"{seq}.npy"
        dets = io_mot.load_dets(det_path)
        seq_dir = data / ("MOT20" if seq.startswith("MOT20") else "MOT17") / "train" / seq
        t0 = time.time()
        embs = embed_sequence(model, torch, seq_dir, dets, tuple(enc["crop_size"]),
                              int(enc["batch_size"]), args.device)
        io_mot.check_alignment(dets, embs, seq)
        io_mot.save_embs(out / f"{seq}.npy", embs, {**meta, "seq": seq, "n_dets": int(len(dets))})
        print(f"{seq}: {embs.shape} in {time.time() - t0:.1f}s")
    (out / "encoder.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
