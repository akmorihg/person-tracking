"""MOTChallenge IO: seqinfo, ground truth, detection cache, result files.

Conventions used everywhere in this repo
----------------------------------------
* boxes inside the code are xyxy, pixel coordinates of the original video;
  MOT files store xywh, so conversion happens only at the file boundary.
* the detection cache for one sequence is one .npy of shape (N, 6):
  [frame (1-based), x1, y1, x2, y2, score], sorted by frame then x.
* the embedding cache is one .npy of shape (N, D) row-aligned with the detection
  cache, plus a .json sidecar holding both files' provenance.
"""
from __future__ import annotations

import configparser
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Frame counts and resolutions published on motchallenge.net (checked 2026-11-17).
EXPECTED = {
    "MOT17": {
        "MOT17-02": (600, 1920, 1080, 30),
        "MOT17-04": (1050, 1920, 1080, 30),
        "MOT17-05": (837, 640, 480, 14),
        "MOT17-09": (525, 1920, 1080, 30),
        "MOT17-10": (654, 1920, 1080, 30),
        "MOT17-11": (900, 1920, 1080, 30),
        "MOT17-13": (750, 1920, 1080, 25),
    },
    "MOT20": {
        "MOT20-01": (429, 1920, 1080, 25),
        "MOT20-02": (2782, 1920, 1080, 25),
        "MOT20-03": (2405, 1173, 880, 25),
        "MOT20-05": (3315, 1654, 1080, 25),
    },
}


@dataclass(frozen=True)
class SeqInfo:
    name: str
    im_dir: str
    frame_rate: float
    seq_length: int
    im_width: int
    im_height: int
    im_ext: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.im_height, self.im_width


def canonical(seq: str) -> str:
    """'MOT17-02-DPM' -> 'MOT17-02'."""
    parts = seq.split("-")
    return "-".join(parts[:2])


def read_seqinfo(seq_dir: Path | str) -> SeqInfo:
    seq_dir = Path(seq_dir)
    ini = configparser.ConfigParser()
    if not ini.read(seq_dir / "seqinfo.ini"):
        raise FileNotFoundError(f"missing seqinfo.ini in {seq_dir}")
    s = ini["Sequence"]
    return SeqInfo(
        name=s.get("name", seq_dir.name),
        im_dir=s.get("imDir", "img1"),
        frame_rate=float(s.get("frameRate", 30)),
        seq_length=int(s["seqLength"]),
        im_width=int(s["imWidth"]),
        im_height=int(s["imHeight"]),
        im_ext=s.get("imExt", ".jpg"),
    )


def xywh_to_xyxy(b):
    b = np.asarray(b, dtype=np.float64)
    out = b.copy()
    out[..., 2] = b[..., 0] + b[..., 2]
    out[..., 3] = b[..., 1] + b[..., 3]
    return out


def xyxy_to_xywh(b):
    b = np.asarray(b, dtype=np.float64)
    out = b.copy()
    out[..., 2] = b[..., 2] - b[..., 0]
    out[..., 3] = b[..., 3] - b[..., 1]
    return out


def read_mot_file(path: Path | str) -> np.ndarray:
    """Read a MOT txt file into (N, >=7). Accepts 7-, 9- and 10-column variants.

    Columns: frame, id, x, y, w, h, conf, [class], [visibility], [ignored]
    """
    path = Path(path)
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            rows.append([float(x) for x in parts])
    if not rows:
        return np.zeros((0, 9))
    width = max(len(r) for r in rows)
    out = np.full((len(rows), max(width, 9)), np.nan)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


def load_gt(seq_dir: Path | str) -> np.ndarray:
    """Ground truth as (N, 10): frame, id, x1, y1, x2, y2, conf, class, visibility, ignored-flag."""
    rows = read_mot_file(Path(seq_dir) / "gt" / "gt.txt")
    if rows.size == 0:
        return np.zeros((0, 10))
    xyxy = xywh_to_xyxy(rows[:, 2:6])
    cls = rows[:, 7] if rows.shape[1] > 7 else np.ones(len(rows))
    vis = rows[:, 8] if rows.shape[1] > 8 else np.ones(len(rows))
    conf = rows[:, 6]
    out = np.column_stack([rows[:, 0], rows[:, 1], xyxy, conf, np.nan_to_num(cls, nan=1.0),
                           np.nan_to_num(vis, nan=1.0)])
    return out


def pedestrians(gt: np.ndarray) -> np.ndarray:
    """Rows that count as pedestrian targets (class 1) and are not ignored regions."""
    if gt.size == 0:
        return gt
    return gt[(gt[:, 7] == 1) & (gt[:, 6] > 0)]


# ---------------------------------------------------------------- det cache


def save_dets(path: Path | str, dets: np.ndarray, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(dets, dtype=np.float32))
    if meta is not None:
        write_sidecar(path, meta)


def load_dets(path: Path | str) -> np.ndarray:
    dets = np.load(Path(path))
    if dets.size == 0:
        return np.zeros((0, 6), dtype=np.float32)
    if dets.ndim != 2 or dets.shape[1] != 6:
        raise ValueError(f"{path}: expected (N,6) [frame,x1,y1,x2,y2,score], got {dets.shape}")
    return dets.astype(np.float32)


def save_embs(path: Path | str, embs: np.ndarray, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    embs = np.asarray(embs, dtype=np.float32)
    if embs.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got {embs.shape}")
    np.save(path, embs)
    if meta is not None:
        write_sidecar(path, meta)


def load_embs(path: Path | str) -> np.ndarray:
    return np.load(Path(path)).astype(np.float32)


def check_alignment(dets: np.ndarray, embs: np.ndarray, path: str | Path = "") -> None:
    if len(dets) != len(embs):
        raise ValueError(
            f"detection/embedding cache misaligned at {path}: {len(dets)} dets vs {len(embs)} embeddings"
        )


def write_sidecar(path: Path | str, meta: dict) -> None:
    path = Path(path)
    payload = dict(meta)
    payload["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def read_sidecar(path: Path | str) -> dict:
    path = Path(path)
    side = path.with_suffix(path.suffix + ".json")
    return json.loads(side.read_text()) if side.exists() else {}


# ------------------------------------------------------------- result files


def write_results(path: Path | str, frame: np.ndarray, ids: np.ndarray, boxes_xyxy: np.ndarray,
                  scores: np.ndarray) -> None:
    """Write MOTChallenge tracker output: frame,id,x,y,w,h,conf,-1,-1,-1 (1-based frame and id)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    xywh = xyxy_to_xywh(boxes_xyxy)
    with path.open("w") as fh:
        for f, i, b, s in zip(frame, ids, xywh, scores):
            fh.write(f"{int(f)},{int(i)},{b[0]:.2f},{b[1]:.2f},{b[2]:.2f},{b[3]:.2f},{s:.4f},-1,-1,-1\n")


def read_tracks(path: Path | str) -> np.ndarray:
    """Read our own result file as (N, 7): frame, id, x1, y1, x2, y2, score."""
    rows = read_mot_file(path)
    if rows.size == 0:
        return np.zeros((0, 7))
    xyxy = xywh_to_xyxy(rows[:, 2:6])
    return np.column_stack([rows[:, 0], rows[:, 1], xyxy, rows[:, 6]])
