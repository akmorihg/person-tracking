"""Equal-budget tuning on the dev split only.

Every method gets the same number of trials and, crucially, the *same* draws of the
shared track-lifecycle parameters (det_thresh, max_age, min_hits, iou_threshold,
inertia): trial i uses draws derived from (seed, i) identically for every method, so
a difference between methods is not a difference in how lucky they got.

Objective: HOTA on the dev sequences. Baseline methods get their own parameters
tuned under the same budget, because they are not free of hyperparameters either.

    python -m pt.tune --trials 40 --seed 20261117 --workers 6

Writes results/_tuning/<method>.json (all trials) and configs/frozen/<method>.yaml
(best configuration). Nothing here ever looks at a held-out sequence.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import tempfile
import traceback
from pathlib import Path

import numpy as np
import yaml

from . import config as cfgmod
from . import io_mot

# Shared across every method; drawn once per trial index and reused everywhere.
LIFECYCLE = {
    "det_thresh": [0.35, 0.45, 0.55, 0.65],
    "max_age": [15, 30, 60],
    "min_hits": [1, 3, 5],
    "iou_threshold": [0.2, 0.3, 0.4],
    "inertia": [0.1, 0.2, 0.5],
}

# Method-specific spaces. Same trial budget for each, including the baselines.
SPACES = {
    "b1_bytetrack": {
        "track_thresh": [0.4, 0.5, 0.6],
        "track_buffer": [15, 30, 60],
        "match_thresh": [0.7, 0.8, 0.9],
        "min_box_area": [10, 100],
        "aspect_ratio_thresh": [1.6, 3.0],
    },
    "b2_ocsort": {},
    "v1_fixed_lambda": {"lam": [0.25, 0.5, 0.75, 1.0]},
    "v2_adaptive_always": {"lam": [0.25, 0.5, 0.75, 1.0]},
    "v3_full": {
        "lam": [0.25, 0.5, 0.75, 1.0],
        "tau": [0.3, 0.5, 0.7],
        "alpha": [0.7, 0.9, 0.95],
        "tau_gate": [0.0, 0.1, 0.2, 0.3],
        "tau_match": [0.8, 0.9, 1.0],
    },
    "v4_conf_reliability": {
        "lam": [0.25, 0.5, 0.75, 1.0],
        "tau": [0.5, 0.7, 0.9],
        "alpha": [0.7, 0.9, 0.95],
        "tau_gate": [0.0, 0.1, 0.2, 0.3],
        "tau_match": [0.8, 0.9, 1.0],
    },
}

_STATE: dict = {}


def draw_trials(method: str, n: int, seed: int, fixed_lifecycle: dict | None = None) -> list[dict]:
    """Trial i gets the same lifecycle draw for every method.

    With `fixed_lifecycle`, the shared track-lifecycle settings are *pinned* and only the
    method-specific parameters are searched. The proposal requires the controlled
    appearance variants to share encoder and track-lifecycle settings, so that the
    comparison isolates the association rule rather than which lifecycle draw won on dev.
    """
    out = []
    space = SPACES[method]
    for i in range(n):
        if fixed_lifecycle:
            life = dict(fixed_lifecycle)
        else:
            life = {k: v[np.random.default_rng([seed, i, j]).integers(len(v))]
                    for j, (k, v) in enumerate(sorted(LIFECYCLE.items()))}
        own = {k: v[np.random.default_rng([seed, i, 100 + j]).integers(len(v))]
               for j, (k, v) in enumerate(sorted(space.items()))}
        out.append({**life, **own})
    return out


def _init(seqs, det_root, emb_root, data_root, tmp_root, method_cfgs):
    # One BLAS thread per worker: six workers times default thread pools oversubscribes
    # an 8-core box by 3x and makes the whole sweep slower than a serial one.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch  # noqa: PLC0415

        torch.set_num_threads(1)
    except ImportError:
        pass
    _STATE.update(seqs=seqs, det_root=Path(det_root), emb_root=Path(emb_root),
                  data_root=Path(data_root), tmp_root=Path(tmp_root), method_cfgs=method_cfgs)
    _STATE["data"] = {}
    for seq in seqs:
        dets = io_mot.load_dets(_STATE["det_root"] / f"{seq}.npy")
        emb_path = _STATE["emb_root"] / f"{seq}.npy"
        embs = io_mot.load_embs(emb_path) if emb_path.exists() else None
        if embs is not None:
            io_mot.check_alignment(dets, embs, emb_path)
        bench = "MOT20" if seq.startswith("MOT20") else "MOT17"
        _STATE["data"][seq] = {
            "dets": dets, "embs": embs,
            "info": io_mot.read_seqinfo(_STATE["data_root"] / bench / "train" / seq),
        }


def run_sequences(cfg, seqs, data, want_embs, out_dir, tracker_factory=None) -> None:
    """Track each sequence with its *own* tracker instance and its own frame rate.

    Reusing one tracker across videos carries Kalman state, track ids and appearance memory
    between unrelated scenes, and ByteTrack scales its lost-track buffer by fps
    (MOT17-05 is 14 fps, MOT17-13 is 25, dev is 30). This is the corrected path the tuner uses.
    """
    from .track import build_tracker as default_factory
    from .track import run_sequence

    factory = tracker_factory or default_factory
    out_dir = Path(out_dir)
    for seq in seqs:
        d = data[seq]
        tracker = factory(cfg, frame_rate=d["info"].frame_rate)
        rows, _ = run_sequence(tracker, d["dets"], d["embs"] if want_embs else None,
                               d["info"], float(cfg["detector"]["score_floor"]))
        io_mot.write_results(out_dir / f"{seq}.txt", rows[:, 0], rows[:, 1],
                             rows[:, 2:6], np.ones(len(rows)))


def _trial(task) -> dict:
    method, trial_id, params, want_embs = task
    from . import evaluate as evalmod
    from .config import _deep_merge
    from .track import build_tracker

    # Start from the method's own config (name/app/reliability/update), then overlay the trial
    # parameters. Starting from base.yaml instead would silently run every method as OC-SORT.
    cfg = _deep_merge(_STATE["method_cfgs"][method], {"tracker": params})
    out_dir = _STATE["tmp_root"] / f"{method}_{trial_id:03d}"
    rec = {"method": method, "trial": trial_id, "params": params, "HOTA": None}
    try:
        run_sequences(cfg, _STATE["seqs"], _STATE["data"], want_embs, out_dir / method,
                      tracker_factory=build_tracker)
        gt = evalmod.gt_dirs(_STATE["seqs"], _STATE["data_root"])
        df = evalmod.evaluate_methods({method: out_dir / method}, _STATE["seqs"], gt,
                                      out_dir / "eval")
        combined = df.set_index(["method", "seq"]).xs("COMBINED", level="seq").loc[method]
        rec.update({"HOTA": float(combined["HOTA"]), "AssA": float(combined["AssA"]),
                    "DetA": float(combined["DetA"]), "IDF1": float(combined["IDF1"]),
                    "IDSW": float(combined["IDSW"])})
    except Exception as exc:  # a broken config is a data point, not a crash
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=3)
    finally:
        import shutil

        shutil.rmtree(out_dir, ignore_errors=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", default=list(SPACES))
    ap.add_argument("--split", default="mot17_dev")
    ap.add_argument("--det-id", default="yolo_x_mot20")
    ap.add_argument("--emb-id", default="osnet_ain_ms_d_c")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/_tuning")
    ap.add_argument("--fix-lifecycle", default=None,
                    help="yaml whose track-lifecycle settings are pinned; only method params are searched")
    ap.add_argument("--tag", default=None, help="suffix for the frozen configs, e.g. shared")
    args = ap.parse_args(argv)

    split = Path(args.split)
    if not split.exists():
        split = Path("splits") / f"{args.split}.txt"
    seqs = [s for s in split.read_text().splitlines() if s.strip() and not s.startswith("#")]
    base = cfgmod.load("configs/base.yaml")
    method_cfgs = {m: cfgmod.load(f"configs/methods/{m}.yaml") for m in args.methods}
    data_root = Path(base["paths"]["data"])
    det_root = data_root / "cache" / "dets" / args.det_id
    emb_root = data_root / "cache" / "emb" / args.emb_id
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fixed = None
    if args.fix_lifecycle:
        ref = cfgmod.load(args.fix_lifecycle)["tracker"]
        fixed = {k: ref[k] for k in LIFECYCLE if k in ref}
        print(f"pinned lifecycle from {args.fix_lifecycle}: {fixed}")

    tasks = []
    for method in args.methods:
        want_embs = method != "b2_ocsort" and not method.startswith("b1_")
        for i, params in enumerate(draw_trials(method, args.trials, args.seed, fixed)):
            tasks.append((method, i, params, want_embs))

    tmp_root = Path(tempfile.mkdtemp(prefix="tune_", dir=os.environ.get("TMPDIR", "/tmp")))
    print(f"{len(tasks)} trials over {len(args.methods)} methods, {args.workers} workers")
    results = []
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(seqs, det_root, emb_root, data_root, tmp_root, method_cfgs)) as pool:
        for k, rec in enumerate(pool.imap_unordered(_trial, tasks), 1):
            results.append(rec)
            if k % 10 == 0:
                best = max((r["HOTA"] for r in results if r["HOTA"] is not None), default=float("nan"))
                print(f"  {k}/{len(tasks)} trials, best HOTA so far {best:.4f}")
    pool.join()

    rows = []
    for method in args.methods:
        mine = [r for r in results if r["method"] == method]
        ok = [r for r in mine if r["HOTA"] is not None]
        ok.sort(key=lambda r: (r["HOTA"], r.get("IDF1", 0)), reverse=True)
        (out / f"{method}.json").write_text(json.dumps({"trials": mine, "seed": args.seed,
                                                       "budget": args.trials}, indent=2))
        if not ok:
            print(f"{method}: no trial completed")
            continue
        best_rec = ok[0]
        cfg = cfgmod.load(f"configs/methods/{method}.yaml")
        cfg["tracker"].update(best_rec["params"])
        cfg.pop("_method_path", None)
        frozen = Path("configs/frozen") / f"{method}{'_' + args.tag if args.tag else ''}.yaml"
        frozen.parent.mkdir(parents=True, exist_ok=True)
        header = (f"# Frozen after equal-budget tuning on mot17_dev (seed {args.seed}, "
                  f"{args.trials} trials).\n# Do not edit: a change starts a new freeze.\n")
        frozen.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
        rows.append({"method": method, "HOTA": best_rec["HOTA"], "IDF1": best_rec.get("IDF1"),
                     "IDSW": best_rec.get("IDSW"), "n_ok": len(ok), "n_failed": len(mine) - len(ok),
                     "params": json.dumps(best_rec["params"], sort_keys=True)})
    if rows:
        import pandas as pd

        df = pd.DataFrame(rows).sort_values("HOTA", ascending=False)
        df.to_csv(out / "tuning_summary.csv", index=False)
        print(df[["method", "HOTA", "IDF1", "IDSW", "n_ok"]].round(4).to_string(index=False))
        print(df[["method", "params"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
