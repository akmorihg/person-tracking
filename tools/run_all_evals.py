"""Re-run every tracking + evaluation step from the cached detections and embeddings.

Nothing here touches YOLOX or OSNet: the caches are unchanged, so only the tracker and the
metrics are recomputed. Order matters - tracking first, then one evaluate call per split.

    python tools/run_all_evals.py [--splits mot17_dev mot17_heldout mot20_train]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

METHODS = ["b1_bytetrack", "b2_ocsort", "b3p_deepocsort_shared", "b4_hybridsort",
           "b5_boosttrack_shared", "b5_boosttrack_shared_mot20",
           "v1_fixed_lambda", "v2_adaptive_always", "v3_full", "v4_conf_reliability"]
COMPONENTS = ["component_motion", "component_conf", "component_full", "component_always"]

# split -> (detector cache, encoder cache). The MOT20 arm uses the other detector by protocol.
CACHES = {
    "mot17_dev": ("yolo_x_mot20", "osnet_ain_ms_d_c"),
    "mot17_heldout": ("yolo_x_mot20", "osnet_ain_ms_d_c"),
    "mot20_train": ("yolo_x_mot17", "osnet_ain_mot20"),
}


def config_for(method: str) -> Path:
    for cand in (REPO / "configs" / "component" / f"{method}.yaml",
                 REPO / "configs" / "frozen" / f"{method}_shared.yaml",
                 REPO / "configs" / "frozen" / f"{method}.yaml"):
        if cand.exists():
            return cand
    raise SystemExit(f"no config for {method}")


def run(cmd: list[str]) -> None:
    t = time.time()
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                   text=True)
    print(f"  done in {time.time() - t:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=list(CACHES))
    ap.add_argument("--methods", nargs="+", default=METHODS + COMPONENTS)
    args = ap.parse_args()

    for split in args.splits:
        det_id, emb_id = CACHES[split]
        for method in args.methods:
            run([PY, "-m", "pt.track", "--method", str(config_for(method)), "--split", split,
                 "--det-id", det_id, "--emb-id", emb_id])
        run([PY, "-m", "pt.evaluate", "--methods", *args.methods, "--split", split,
             "--out", "results/_reports"])
    print("ALL_EVALS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
