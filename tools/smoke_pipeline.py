"""Smoke test: cached dets + embeddings -> tracker -> MOT txt -> TrackEval.

Runs the real driver code on a synthetic sequence (numbers are meaningless; the
point is that every stage of the pipeline executes and the plumbing agrees).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from pt import io_mot, synthetic  # noqa: E402


def build(root: Path, seq: str = "MOT17-99-DPM", dim: int = 16) -> tuple[Path, Path]:
    seq_dir = synthetic.make_sequence(root / "data", seq=seq, n_frames=40, n_ids=5)
    info = io_mot.read_seqinfo(seq_dir)
    gt = io_mot.load_gt(seq_dir)
    dets = np.column_stack([gt[:, 0], gt[:, 2:6], np.full(len(gt), 0.9)]).astype(np.float32)
    det_out = root / "data" / "cache" / "dets" / "synth"
    io_mot.save_dets(det_out / f"{seq}.npy", dets, {"detector": "synthetic"})
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(len(dets), dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    emb_out = root / "data" / "cache" / "emb" / "synth"
    io_mot.save_embs(emb_out / f"{seq}.npy", embs, {"encoder": "synthetic"})
    split = root / "elsewhere.txt"
    split.write_text(seq + "\n")
    return split, root


def run(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        split, root = build(tmp)
        py = sys.executable
        methods = [("b2_ocsort", []), ("v3_full", ["--emb-id", "synth"])]
        try:                                    # B1 needs torch + cython_bbox (ByteTrack deps)
            import importlib
            for mod in ("torch", "cython_bbox", "lap"):
                importlib.import_module(mod)
            methods.append(("b1_bytetrack", []))
        except ImportError as e:
            print(f"SKIP b1_bytetrack ({e}); run ./scripts/setup_env.sh --torch")
        for method, extra in methods:
            run([py, "-m", "pt.track", "--method", f"configs/methods/{method}.yaml",
                 "--split", str(split), "--det-id", "synth",
                 "--out", str(tmp / "results" / method / split.stem),
                 "--data", str(tmp / "data"), *extra], cwd=REPO)
        run([py, "-m", "pt.evaluate", "--methods", *[m for m, _ in methods],
             "--split", str(split),
             "--results", str(tmp / "results"), "--data", str(tmp / "data"),
             "--out", str(tmp / "reports")], cwd=REPO)
        for m, _ in methods:
            txt = next((tmp / "results" / m).rglob("*.txt"))
            n = len(txt.read_text().splitlines())
            run_json = (tmp / "results" / m / split.stem / "run.json")
            print(f"{m}: {n} result lines, run.json={run_json.exists()}")
            assert n > 0 and run_json.exists()
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
