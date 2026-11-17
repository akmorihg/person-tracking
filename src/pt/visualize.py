"""Draw tracked boxes and ids onto a sequence and write an mp4.

    python -m pt.visualize --results results/b2_ocsort/mot17_dev --seq MOT17-05-DPM \
        --out results/_demos/b2_mot17-05.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import io_mot


def _color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(abs(int(tid)) % (2**32))
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def render(seq_dir: Path, tracks: np.ndarray, out: Path, max_frames: int = 0,
           scale: float = 1.0) -> int:
    import cv2  # noqa: PLC0415

    info = io_mot.read_seqinfo(seq_dir)
    paths = sorted((seq_dir / info.im_dir).glob(f"*{info.im_ext}"))
    by_frame: dict[int, np.ndarray] = {}
    for f in np.unique(tracks[:, 0]).astype(int):
        by_frame[f] = tracks[tracks[:, 0] == f]
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n = 0
    for i, p in enumerate(paths, start=1):
        if max_frames and i > max_frames:
            break
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"cannot read {p}")
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for row in by_frame.get(i, np.zeros((0, 7))):
            x1, y1, x2, y2 = (row[2:6] * scale).astype(int)
            color = _color(int(row[1]))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, str(int(row[1])), (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, 2, cv2.LINE_AA)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                     info.frame_rate, (w, h))
        writer.write(img)
        n += 1
    if writer is not None:
        writer.release()
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, help="folder holding <seq>.txt")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args(argv)
    bench = "MOT20" if args.seq.startswith("MOT20") else "MOT17"
    seq_dir = Path(args.data) / bench / "train" / args.seq
    tracks = io_mot.read_tracks(Path(args.results) / f"{args.seq}.txt")
    n = render(seq_dir, tracks, Path(args.out), args.max_frames, args.scale)
    print(f"wrote {args.out} ({n} frames, {len(tracks)} boxes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
