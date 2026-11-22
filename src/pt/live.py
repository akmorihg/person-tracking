"""Run the tracker on an arbitrary video file (no caches): decode -> detect -> embed -> track -> draw.

This is the path the Telegram demo uses. It shares the tracker and the configuration with the
offline pipeline, so what the bot shows is the same method that the report measures - only the
detections and embeddings are computed on the fly instead of read from a cache.

    from pt.live import build_live_tracker
    trk = build_live_tracker(cfg, "checkpoints/yolo_x_mot20.pth.tar",
                             "checkpoints/osnet_ain_ms_d_c.pth.tar")
    stats = trk.process("in.mp4", "out.mp4", max_seconds=30, max_side=1280)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .track import build_tracker

FFMPEG_FALLBACKS = ("/home/hermes/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg",)


def ffmpeg_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in FFMPEG_FALLBACKS:
        if Path(cand).exists():
            return cand
    return None


def draw_tracks(frame: np.ndarray, res: np.ndarray) -> np.ndarray:
    """res rows are [x1, y1, x2, y2, id]; the palette is stable per id."""
    import cv2

    for row in np.asarray(res).reshape(-1, 5):
        x1, y1, x2, y2 = (int(v) for v in row[:4])
        tid = int(row[4])
        color = COLORS[tid % len(COLORS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = str(tid)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, max(y1, th + 6)), color, -1)
        cv2.putText(frame, label, (x1 + 2, max(y1 - 4, th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return frame


COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
          (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
          (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100), (236, 24, 0),
          (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255)]


class LiveTracker:
    """Detector and encoder are injected as callables so the plumbing is testable without torch."""

    def __init__(self, cfg: dict, detect_fn, embed_fn=None, name: str = "tracker"):
        self.cfg = cfg
        self.detect_fn = detect_fn
        self.embed_fn = embed_fn
        self.name = name
        self.wants_appearance = embed_fn is not None

    # ------------------------------------------------------------------ video
    def process(self, src: str | Path, dst: str | Path, max_seconds: float | None = None,
                max_side: int | None = None, progress=None) -> dict:
        import cv2

        src, dst = Path(src), Path(dst)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError(f"cannot read video size: {src}")

        scale = 1.0
        if max_side and max(width, height) > max_side:
            scale = max_side / float(max(width, height))
        out_w = max(int(round(width * scale)) // 2 * 2, 16)
        out_h = max(int(round(height * scale)) // 2 * 2, 16)
        limit = int(round(fps * max_seconds)) if max_seconds else None

        tracker = build_tracker(self.cfg, frame_rate=fps)
        tmp_out = dst.with_name(dst.stem + "_raw.mp4")
        writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError("VideoWriter could not be opened (mp4v unavailable)")

        seen_ids: set[int] = set()
        per_frame_tracks = []
        n_dets = 0
        n = 0
        t0 = time.perf_counter()
        last_report = t0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if limit is not None and n >= limit:
                    break
                if scale != 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                else:
                    frame = frame[:out_h, :out_w]
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h))

                dets = self.detect_fn(frame)
                dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
                n_dets += len(dets)
                embs = self.embed_fn(frame, dets) if (self.wants_appearance and len(dets)) else None
                res = tracker.update(dets, (out_h, out_w), (out_h, out_w), embs=embs)
                per_frame_tracks.append(len(res))
                if len(res):
                    seen_ids.update(int(v) for v in np.asarray(res)[:, 4])
                writer.write(draw_tracks(frame, res))
                n += 1

                now = time.perf_counter()
                if progress and now - last_report > 5.0:
                    last_report = now
                    frac = None
                    if limit:
                        frac = n / limit
                    elif n_total:
                        frac = n / n_total
                    progress(n, frac, (now - t0) / max(n, 1))
        finally:
            cap.release()
            writer.release()

        elapsed = time.perf_counter() - t0
        transcode = ffmpeg_path()
        if transcode:
            # Telegram/WhatsApp need H.264 in yuv420p to play inline; mp4v does not.
            cmd = [transcode, "-y", "-loglevel", "error", "-i", str(tmp_out),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   "-an", str(dst)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                shutil.move(str(tmp_out), str(dst))
            else:
                tmp_out.unlink(missing_ok=True)
        else:
            shutil.move(str(tmp_out), str(dst))

        return {
            "frames": n,
            "source_frames": n_total,
            "fps_source": round(float(fps), 2),
            "size": f"{out_w}x{out_h}",
            "scale": round(scale, 3),
            "ids": len(seen_ids),
            "detections": n_dets,
            "mean_tracks_per_frame": round(float(np.mean(per_frame_tracks)) if per_frame_tracks else 0.0, 2),
            "seconds": round(elapsed, 1),
            "processing_fps": round(n / elapsed, 2) if elapsed else None,
            "truncated": bool(limit is not None and n >= limit and (n_total == 0 or n < n_total)),
            "method": self.name,
        }


def build_live_tracker(cfg: dict, det_weights: str | Path, emb_weights: str | Path | None,
                       device: str = "cuda") -> LiveTracker:
    """Wire the real YOLOX detector, the OSNet encoder and the configured tracker."""
    from . import config as cfgmod
    from .detect_yolox import BYTETRACK_ROOT, MEAN, STD, load_model
    from .embed_osnet import load_encoder

    det_cfg = cfg["detector"]
    exp_file = BYTETRACK_ROOT / det_cfg["yolox_exp"]
    model, exp, preproc, postprocess, torch = load_model(Path(det_weights), exp_file, device,
                                                         det_cfg.get("input_size"))
    score_floor = float(det_cfg.get("score_floor", 0.1))
    nms = float(exp.nmsthre)

    def detect(frame):
        img_p, ratio = preproc(frame, exp.test_size, MEAN, STD)
        t = torch.from_numpy(img_p).unsqueeze(0).to(device)
        t = t.half() if device == "cuda" else t.float()
        with torch.no_grad():
            out = model(t)
        out = postprocess(out, exp.num_classes, exp.test_conf, nms)[0]
        if out is None:
            return np.zeros((0, 5), np.float32)
        out = out.float().cpu().numpy()
        boxes = out[:, :4] / ratio
        scores = out[:, 4] * out[:, 5]
        keep = scores >= score_floor
        h, w = frame.shape[:2]
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
        return np.column_stack([boxes[keep], scores[keep]]).astype(np.float32)

    embed_fn = None
    wants_app = cfg["tracker"]["name"] == "raocsort" and str(cfg["tracker"].get("app")) != "off"
    if emb_weights and wants_app:
        enc_cfg = cfg["encoder"]
        enc, torch2 = load_encoder(Path(emb_weights), enc_cfg["model"], int(enc_cfg["num_classes"]),
                                   device)
        crop_h, crop_w = enc_cfg["crop_size"]
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)

        def embed_fn(frame, boxes):
            import cv2

            if len(boxes) == 0:
                return None
            H, W = frame.shape[:2]
            crops = np.zeros((len(boxes), crop_h, crop_w, 3), np.float32)
            for k, (x1, y1, x2, y2, _) in enumerate(boxes):
                xa, xb = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 1, W))
                ya, yb = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 1, H))
                patch = frame[ya:yb, xa:xb]
                if patch.size == 0:
                    patch = np.zeros((2, 2, 3), np.uint8)
                crops[k] = cv2.resize(patch[:, :, ::-1], (crop_w, crop_h))
            crops = (crops / 255.0 - mean) / std
            with torch2.no_grad():
                feats = enc(torch2.from_numpy(crops).permute(0, 3, 1, 2).to(device)).float().cpu().numpy()
            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
            return feats

    name = Path(cfg.get("_method_path", "tracker")).stem
    return LiveTracker(cfg, detect, embed_fn, name=name)
