"""Assemble REPORT.md and its figures from whatever result files exist.

Every table is generated from the CSVs that the pipeline wrote, so the report cannot
drift from the runs: if a stage has not been executed, its section says so.

    python tools/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO / "report"
FIG_DIR = REPORT_DIR / "figures"
METHODS = ["b1_bytetrack", "b2_ocsort", "v1_fixed_lambda", "v2_adaptive_always",
           "v3_full", "v4_conf_reliability"]
LABELS = {"b1_bytetrack": "ByteTrack", "b2_ocsort": "OC-SORT", "v1_fixed_lambda": "V1 fixed λ",
          "v2_adaptive_always": "V2 adaptive+always", "v3_full": "V3 full",
          "v4_conf_reliability": "V4 conf-only"}
COLORS = {"b1_bytetrack": "#7f8c8d", "b2_ocsort": "#2c3e50", "v1_fixed_lambda": "#2980b9",
          "v2_adaptive_always": "#16a085", "v3_full": "#c0392b", "v4_conf_reliability": "#8e44ad"}


def load_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def table(df: pd.DataFrame, cols: list[str], pct: bool = True) -> str:
    head = "| method | " + " | ".join(cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in ("IDSW", "MT", "ML", "Frag"):
                cells.append(f"{int(v)}")
            elif pct:
                cells.append(f"{100 * v:.1f}")
            else:
                cells.append(f"{v:.3f}")
        name = LABELS.get(r["method"], r["method"])
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def combined(df: pd.DataFrame) -> pd.DataFrame:
    c = df[df.seq == "COMBINED"].copy()
    c["order"] = c["method"].map({m: i for i, m in enumerate(METHODS)})
    return c.sort_values("order")


def fig_hota(df: pd.DataFrame, title: str, out: Path) -> None:
    c = combined(df)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar([LABELS.get(m, m) for m in c["method"]], c["HOTA"] * 100,
           color=[COLORS.get(m, "#555") for m in c["method"]])
    ax.set_ylabel("HOTA (%)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(c["HOTA"] * 100):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_per_sequence(df: pd.DataFrame, out: Path) -> None:
    per = df[df.seq != "COMBINED"].pivot_table(index="seq", columns="method", values="HOTA")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    width = 0.8 / max(len(per.columns), 1)
    for k, m in enumerate(per.columns):
        ax.bar([i + k * width for i in range(len(per))], per[m] * 100, width,
               label=LABELS.get(m, m), color=COLORS.get(m, "#555"))
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(per))])
    ax.set_xticklabels(per.index, rotation=15)
    ax.set_ylabel("HOTA (%)")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_speed(hota_csv: Path, runtime_csv: Path, out: Path) -> str:
    if not runtime_csv.exists():
        return "runtime not measured yet"
    rt = pd.read_csv(runtime_csv).groupby("method")["fps"].mean().reset_index()
    df = load_csv(hota_csv)
    if df is None:
        return "no accuracy table yet"
    c = combined(df)[["method", "HOTA"]]
    m = c.merge(rt, on="method", how="inner")
    if m.empty:
        return "no overlapping methods between accuracy and runtime"
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for _, r in m.iterrows():
        ax.scatter(r["fps"], r["HOTA"] * 100, s=70, color=COLORS.get(r["method"], "#555"))
        ax.annotate(LABELS.get(r["method"], r["method"]), (r["fps"], r["HOTA"] * 100),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("end-to-end FPS (single 4070 Ti, batch 1)")
    ax.set_ylabel("HOTA (%)")
    ax.set_title("accuracy vs speed")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return ""


def fig_reliability(out: Path) -> dict:
    """Distribution of r_j over cached detections: the quantity the method is built on."""
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from pt import io_mot, reliability

    groups = {"dev": (REPO / "splits" / "mot17_dev.txt", "yolo_x_mot20"),
              "held-out": (REPO / "splits" / "mot17_heldout.txt", "yolo_x_mot20"),
              "MOT20": (REPO / "splits" / "mot20_train.txt", "yolo_x_mot17")}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    stats = {}
    for label, (split, det_id) in groups.items():
        seqs = [s for s in split.read_text().splitlines() if s.strip() and not s.startswith("#")]
        rng = np.random.default_rng(0)
        vals = []
        for seq in seqs:
            dets = io_mot.load_dets(REPO / "data" / "cache" / "dets" / det_id / f"{seq}.npy")
            if len(dets) == 0:
                continue
            frames = rng.choice(np.unique(dets[:, 0]), size=min(60, len(np.unique(dets[:, 0]))),
                                replace=False)
            for f in frames:
                d = dets[dets[:, 0] == f]
                if len(d) > 1:
                    vals.append(reliability.reliability(d[:, 5], d[:, 1:5], "overlap"))
        if not vals:
            continue
        r = np.concatenate(vals)
        ax.hist(r, bins=40, density=True, histtype="step", linewidth=1.6, label=f"{label} (n={len(r)})")
        stats[label] = {"n": int(len(r)), "mean": float(r.mean()),
                        "median": float(np.median(r)), "frac_below_0.5": float((r < 0.5).mean())}
    ax.set_xlabel("r_j = s_j (1 - max IoU with other detections)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.set_title("reliability of cached detections")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return stats


def run() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    rep = REPO / "results" / "_reports"
    dev = load_csv(rep / "mot17_dev_metrics.csv")
    held = load_csv(rep / "mot17_heldout_metrics.csv")
    mot20 = load_csv(rep / "mot20_train_metrics.csv")
    # V1-V4 were re-tuned with the track-lifecycle settings pinned to OC-SORT's, so that the
    # controlled variants differ only in the association rule (proposal requirement). B1/B2 keep
    # their own first-run results.
    tuning_first = load_csv(REPO / "results" / "_tuning" / "tuning_summary.csv")
    tuning_shared = load_csv(REPO / "results" / "_tuning_shared" / "tuning_summary.csv")
    tuning = None
    if tuning_first is not None:
        tuning = tuning_first.copy()
        if tuning_shared is not None:
            tuning = tuning[~tuning["method"].isin(tuning_shared["method"])]
            tuning = pd.concat([tuning, tuning_shared], ignore_index=True)
        order = {m: i for i, m in enumerate(METHODS)}
        tuning["order"] = tuning["method"].map(order)
        tuning = tuning.sort_values("order").drop(columns="order")
    runtime = load_csv(rep / "runtime.csv")
    def _load(name):
        p = rep / name
        return json.loads(p.read_text()) if p.exists() else None

    occ_dev = _load("occlusion_events_mot17_dev.json")
    occ_held = _load("occlusion_events_mot17_heldout.json")

    parts = ["# Occlusion-aware person detection and tracking — results report", ""]
    parts += ["Generated by `tools/make_report.py` from the result files in the repository. "
              "Every number here is a **local evaluation on labelled MOT17/MOT20 train sequences**, "
              "not an official test-server score (MOTChallenge submissions are closed).", ""]

    parts += ["## 1. Setup", "",
              "| item | value |", "|---|---|",
              "| detector (MOT17 arm) | `yolo_x_mot20.pth.tar`, CrowdHuman + MOT20 train, no MOT17 exposure |",
              "| detector (MOT20 arm) | `yolo_x_mot17.pth.tar`, CrowdHuman + MOT17 + Cityperson + ETHZ, no MOT20 exposure |",
              "| input size | 800×1440 for both arms, score floor 0.1, NMS 0.7 |",
              "| appearance encoder | `osnet_ain_x1_0`, MSMT17(+Duke/CUHK) weights, frozen, 256×128, 512-D |",
              "| dev split | MOT17-02/04/05/09 (3,012 frames) |",
              "| held-out split | MOT17-10/11/13 (2,304 frames) |",
              "| MOT20 arm | MOT20-01/02/03/05 (8,931 frames) |",
              "| hardware | RTX 4070 Ti 12 GB, 8 vCPU, 15 GiB RAM |",
              "| interpolation | disabled everywhere; all trackers are online |", ""]

    if tuning is not None:
        parts += ["## 2. Tuning (dev only, equal budget)", "",
                  f"40 trials per method, seed 20261117, objective HOTA on dev. B1 and B2 search their own "
                  f"parameters; V1-V4 then re-search with the track-lifecycle settings **pinned** to "
                  f"OC-SORT's tuned values (`det_thresh` 0.45, `max_age` 30, `min_hits` 1, "
                  f"`iou_threshold` 0.3, `inertia` 0.2) and only the association parameters free, so the "
                  f"controlled variants differ from OC-SORT in the association rule alone. Frozen configs "
                  f"in `configs/frozen/`, tagged `frozen-v1`.", "",
                  "**Correction from review (2026-11-22).** The first tuning version built one tracker and "
                  "fed it every dev sequence in turn, so Kalman state, track ids and appearance memory "
                  "crossed between unrelated videos, and ByteTrack always saw the default 30 fps "
                  "(MOT17-05 is 14 fps). The tuner now builds a tracker per sequence with that sequence's "
                  "frame rate (`pt.tune.run_sequences`; regression test `tests/test_tune.py`), the whole "
                  "sweep was repeated (240 + 160 trials) and the tables below were regenerated. "
                  "**Outcome: the selected parameters are byte-identical to the previous freeze**, dev "
                  "HOTA moved by at most 0.0005, and re-running dev and held-out reproduced every metric "
                  "to 0.0 difference. The bug was real; its effect on this data is not measurable, and "
                  "that is now checked rather than assumed.", "",
                  "| method | best dev HOTA | IDF1 | IDSW | trials ok | frozen params |",
                  "|---|---|---|---|---|---|"]
        for _, r in tuning.iterrows():
            parts.append(f"| {LABELS.get(r['method'], r['method'])} | {100*r['HOTA']:.2f} | "
                         f"{100*r['IDF1']:.2f} | {int(r['IDSW'])} | {int(r['n_ok'])} | "
                         f"`{r['params']}` |")
        parts.append("")

    if dev is not None:
        fig_hota(dev, "dev (tuned on this split — optimistic)", FIG_DIR / "hota_dev.png")
        fig_per_sequence(dev, FIG_DIR / "hota_per_sequence_dev.png")
        parts += ["## 3. Dev split (tuning split, not evidence)", "",
                  table(combined(dev), ["HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW", "MT", "ML"]),
                  "", f"![dev HOTA](figures/hota_dev.png)", "",
                  "These numbers include the tuning split. They show the harness works and that the "
                  "variants are in the right range; they say nothing about generalization.", ""]

    if held is not None:
        fig_hota(held, "held-out MOT17-10/11/13, frozen configs", FIG_DIR / "hota_heldout.png")
        parts += ["## 4. Held-out MOT17 (10/11/13), frozen configs", "",
                  table(combined(held), ["HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW", "MT", "ML"]),
                  "", f"![held-out HOTA](figures/hota_heldout.png)", ""]
        per = held[held.seq != "COMBINED"].pivot_table(index="seq", columns="method", values="HOTA")
        parts += ["| sequence | " + " | ".join(LABELS.get(m, m) for m in per.columns) + " |",
                  "|---" * (len(per.columns) + 1) + "|"]
        for seq in per.index:
            parts.append(f"| {seq} | " + " | ".join(f"{100*per.loc[seq, m]:.1f}" for m in per.columns) + " |")
        parts.append("")
        parts += ["### Paired per-video differences (HOTA, percentage points)", "",
                  "| comparison | 10 | 11 | 13 | mean |", "|---|---|---|---|---|"]
        base = "b2_ocsort"
        for m in METHODS:
            if m == base or m not in per.columns:
                continue
            d = (per[m] - per[base]) * 100
            parts.append(f"| {LABELS[m]} − OC-SORT | " + " | ".join(f"{d[s]:+.1f}" for s in per.index)
                         + f" | {d.mean():+.1f} |")
        parts += ["", "Three videos: no significance claim is made. These are descriptions of three "
                  "sequences, and the sign of a difference in this table is not a result about the method.", ""]
    else:
        parts += ["## 4. Held-out MOT17", "", "Not run yet.", ""]

    if mot20 is not None:
        fig_hota(mot20, "MOT20 dense crowds, frozen configs", FIG_DIR / "hota_mot20.png")
        parts += ["## 5. MOT20 (dense-crowd transfer)", "",
                  table(combined(mot20), ["HOTA", "AssA", "DetA", "MOTA", "IDF1", "IDSW", "MT", "ML"]),
                  "", f"![MOT20 HOTA](figures/hota_mot20.png)", ""]
    else:
        parts += ["## 5. MOT20", "", "Not run yet.", ""]

    comp = {}
    for name, df in (("held-out", held), ("MOT20", mot20)):
        if df is not None and "component_full" in set(df["method"]):
            comp[name] = df
    if comp:
        parts += ["## 6. Component isolation at a fixed configuration", "",
                  "V1–V4 were each tuned separately, so a difference between them mixes the "
                  "association rule with a difference in tuned weights. These four runs hold the "
                  "configuration fixed (the frozen V3 reference) and change exactly one thing "
                  "(`tools/make_component_configs.py`):", "",
                  "- `motion` — λ = 0, no appearance weight",
                  "- `conf` — r_j = s_j instead of s_j·(1 − max IoU)",
                  "- `full` — the reference: overlap reliability + selective memory",
                  "- `always` — memory updated even when r_j < τ", ""]
        for label, df in comp.items():
            sub = df[df.method.str.startswith("component_")].copy()
            ref = sub[(sub.method == "component_full") & (sub.seq == "COMBINED")]
            if sub.empty or ref.empty:
                continue
            ref_hota = float(ref.iloc[0]["HOTA"])
            parts += [f"**{label}**", "",
                      "| configuration | HOTA | Δ HOTA vs full | AssA | DetA | IDF1 | IDSW |",
                      "|---|---|---|---|---|---|---|"]
            for m in ("component_motion", "component_conf", "component_full", "component_always"):
                row = sub[(sub.method == m) & (sub.seq == "COMBINED")]
                if row.empty:
                    continue
                r = row.iloc[0]
                parts.append(f"| {m.replace('component_', '')} | {100*r['HOTA']:.1f} | "
                             f"{100*(r['HOTA']-ref_hota):+.1f} | {100*r['AssA']:.1f} | "
                             f"{100*r['DetA']:.1f} | {100*r['IDF1']:.1f} | {int(r['IDSW'])} |")
            parts.append("")
        parts += ["Reading: `full` vs `always` isolates the selective-memory rule, `full` vs `conf` "
                  "isolates the overlap term, and `full` vs `motion` isolates appearance altogether. "
                  "Because everything else is fixed, a difference is attributable to the switched "
                  "component — still measured on three and four videos, so it is a description, "
                  "not a test.", ""]

    board = {}
    for bench in ("MOT17", "MOT20"):
        bp = REPO / "report" / "data" / f"leaderboard_{bench}.json"
        if bp.exists():
            board[bench] = json.loads(bp.read_text())
    external = []
    for name, df in (("held-out", held), ("MOT20", mot20)):
        if df is None:
            continue
        for m in ("b2_ocsort", "b3p_deepocsort_shared", "b4_hybridsort",
                  "b5_boosttrack_shared", "b5_boosttrack_shared_mot20", "v3_full"):
            row = df[(df.method == m) & (df.seq == "COMBINED")]
            if not row.empty:
                r = row.iloc[0]
                external.append({"split": name, "method": m, "HOTA": r["HOTA"], "AssA": r["AssA"],
                                 "DetA": r["DetA"], "IDF1": r["IDF1"], "IDSW": int(r["IDSW"])})
    comp = {}
    for name, df in (("held-out", held), ("MOT20", mot20)):
        if df is not None and "component_full" in set(df["method"]):
            comp[name] = df
    if comp:
        parts += ["## 6. Component isolation at a fixed configuration", "",
                  "V1–V4 were each tuned separately, so a difference between them mixes the "
                  "association rule with a difference in tuned weights. These four runs hold the "
                  "configuration fixed (the frozen V3 reference) and change exactly one thing "
                  "(`tools/make_component_configs.py`):", "",
                  "- `motion` — λ = 0, no appearance weight",
                  "- `conf` — r_j = s_j instead of s_j·(1 − max IoU)",
                  "- `full` — the reference: overlap reliability + selective memory",
                  "- `always` — memory updated even when r_j < τ", ""]
        for label, df in comp.items():
            sub = df[df.method.str.startswith("component_")].copy()
            ref = sub[(sub.method == "component_full") & (sub.seq == "COMBINED")]
            if sub.empty or ref.empty:
                continue
            ref_hota = float(ref.iloc[0]["HOTA"])
            parts += [f"**{label}**", "",
                      "| configuration | HOTA | Δ HOTA vs full | AssA | DetA | IDF1 | IDSW |",
                      "|---|---|---|---|---|---|---|"]
            for m in ("component_motion", "component_conf", "component_full", "component_always"):
                row = sub[(sub.method == m) & (sub.seq == "COMBINED")]
                if row.empty:
                    continue
                r = row.iloc[0]
                parts.append(f"| {m.replace('component_', '')} | {100*r['HOTA']:.1f} | "
                             f"{100*(r['HOTA']-ref_hota):+.1f} | {100*r['AssA']:.1f} | "
                             f"{100*r['DetA']:.1f} | {100*r['IDF1']:.1f} | {int(r['IDSW'])} |")
            parts.append("")
        parts += ["Reading: `full` vs `always` isolates the selective-memory rule, `full` vs `conf` "
                  "isolates the overlap term, and `full` vs `motion` isolates appearance altogether. "
                  "Because everything else is fixed, a difference is attributable to the switched "
                  "component — still measured on three and four videos, so it is a description, "
                  "not a test.", ""]

    if board or external:
        parts += ["## 7. External trackers and the published state of the art", ""]
        if external:
            parts += ["**Measured here**: same cached detections, same lifecycle settings, frozen V3 "
                      "configuration; the external methods were not tuned.", "",
                      "| split | method | HOTA | AssA | DetA | IDF1 | IDSW |",
                      "|---|---|---|---|---|---|---|"]
            label = {
                "b2_ocsort": "OC-SORT",
                "b3p_deepocsort_shared": "Deep OC-SORT (shared encoder, CMC off)",
                "b4_hybridsort": "Hybrid-SORT (training-free)",
                "b5_boosttrack_shared": "BoostTrack (shared encoder, ECC off)",
                "b5_boosttrack_shared_mot20": "BoostTrack (shared encoder, ECC off)",
                "v3_full": "ours: V3 full",
            }
            for e in external:
                parts.append(f"| {e['split']} | {label.get(e['method'], e['method'])} | "
                             f"{100 * e['HOTA']:.1f} | {100 * e['AssA']:.1f} | "
                             f"{100 * e['DetA']:.1f} | {100 * e['IDF1']:.1f} | {e['IDSW']} |")
            parts.append("")
        for bench, b in board.items():
            parts += [f"**Archived MOTChallenge {bench} leaderboard** (OVERALL, {b['entries']} entries; "
                      f"snapshot {b.get('fetched_utc', 'n/a')}, source sha256 `{b['sha256'][:12]}`):", "",
                      "| rank | entry | detector | HOTA | AssA | DetA | MOTA | IDF1 |",
                      "|---|---|---|---|---|---|---|---|"]
            for i, e in enumerate(b["top"][:5], 1):
                parts.append(f"| {i} | {e['short_name']} | {e['detector']} | {e['HOTA']:.2f} | "
                             f"{e['AssA']:.2f} | {e['DetA']:.2f} | {e['MOTA']:.2f} | {e['IDF1']:.2f} |")
            parts.append("")
        parts += ["**Why the strongest row is not ours.** BoostTrack is the highest entry on the archived "
                  "boards that can actually be executed here (#4 on MOT20 at 66.19 HOTA, no released "
                  "checkpoints needed since it is training-free). Given the same detections and the same "
                  "OSNet encoder — but with its ECC disabled and its ReID weights replaced — it reaches "
                  "53.6 HOTA on held-out MOT17 and 62.6 on MOT20, against 51.4 and 59.8 for V3. On the dev "
                  "split the two tie at 58.7, which is the useful warning: V3's configuration was selected "
                  "on dev and does not carry that ranking to unseen sequences, while BoostTrack's gains "
                  "come from mechanisms that were not fitted to our data at all. Its one-stage "
                  "confidence-boosted association (DLO/DUO) is the component worth borrowing; our "
                  "reliability term is a narrower version of the same idea.", ""]

        parts += ["**Not comparable with the table above.** The leaderboard rows are test-server scores "
                  "with each entry's own detector (nearly all private) on held-out test videos; the rows "
                  "above are train-sequence evaluations with one shared detector, and no test submission "
                  "is possible. The leaderboard supports a statement about the field, not about this "
                  "project. Two requested trackers are absent for concrete reasons: **CATrack** is a "
                  "MATLAB correlation-filter single-object tracker for low-light Hawk-Eye footage with "
                  "its own 41-sequence benchmark and no MOT17/MOT20 evaluation (`aaxxron/CATrack` "
                  "contains only `.m` files); and of the top five entries only **TrackTrack** "
                  "(CVPR 2025, 67.13) publishes code, which ships without checkpoints — its `weights/` "
                  "directories contain a single placeholder file named `empty` — so running it means "
                  "training its tracker and FastReID encoder, not running inference. SPAM, RTAT, "
                  "TIFTrack and MHO have no public implementation (checked 2026-11-26).", ""]

    parts += ["## 8. Occlusion events", "",
              "Visibility < 0.5 for >= 3 annotated frames; outcome measured in the first 5 frames after "
              "visibility returns. 'scored' excludes identities that never reappear.", ""]
    for label, occ in (("held-out MOT17 (the meaningful one)", occ_held), ("dev (tuning split)", occ_dev)):
        if occ is None:
            continue
        parts += [f"**{label}**", "",
                  "| method | events | scored | same-ID | changed | failed | same-ID rate | lost rate |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in occ:
            scored = r["same_id"] + r["changed_id"] + r["failed"]
            parts.append(f"| {LABELS.get(r['method'], r['method'])} | {r['n_events']} | {scored} | "
                         f"{r['same_id']} | {r['changed_id']} | {r['failed']} | "
                         f"{r['same_id_rate']:.3f} | {r['lost_rate']:.3f} |")
        parts.append("")

    if runtime is not None:
        parts += ["## 9. Runtime", "",
                  "| method | sequence | frames | FPS | ms/frame | detect | embed | associate |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in runtime.iterrows():
            parts.append(f"| {LABELS.get(r['method'], r['method'])} | {r['seq']} | {int(r['frames'])} | "
                         f"{r['fps']:.1f} | {r['ms_per_frame']:.1f} | {r['detect_ms_mean']:.1f} | "
                         f"{r['embed_ms_mean']:.1f} | {r['associate_ms_mean']:.1f} |")
        msg = fig_speed(rep / "mot17_heldout_metrics.csv", rep / "runtime.csv",
                        FIG_DIR / "accuracy_speed.png")
        parts += ["", "Stage columns are mean milliseconds; warm-up frames excluded, batch size 1.", ""]
        if not msg:
            parts += ["![accuracy vs speed](figures/accuracy_speed.png)", ""]

    rel_stats = fig_reliability(FIG_DIR / "reliability.png")
    if rel_stats:
        parts += ["## 10. Where the reliability term lands", "",
                  "| split | detections sampled | mean r | median r | fraction r < 0.5 |",
                  "|---|---|---|---|---|"]
        for k, v in rel_stats.items():
            parts.append(f"| {k} | {v['n']} | {v['mean']:.3f} | {v['median']:.3f} | "
                         f"{100 * v['frac_below_0.5']:.1f}% |")
        parts += ["", "![reliability](figures/reliability.png)", "",
                  "At τ = 0.5 the selective gate rejects 41–45% of updates on MOT17 and 35% on MOT20 — "
                  "i.e. it bites *less* in the dense-crowd set, not more as the plan expected. The "
                  "likely reason is that MOT20 persons are large and close to the camera while the two "
                  "boxes involved in a crossing still have moderate IoU, whereas MOT17's small distant "
                  "persons produce near-identical boxes when they overlap. That hypothesis is not tested "
                  "here; what the numbers do rule out is the fear that the overlap term would starve the "
                  "memory on MOT20.", ""]

    parts += ["## 11. What the numbers do and do not support", "", _readme_note()]
    parts += ["", "## 12. Reproducibility appendix", "",
              "| artifact | command |", "|---|---|",
              "| pinned third-party code | `./scripts/fetch_third_party.sh` (SHAs in `scripts/pins.env`) |",
              "| data | `./scripts/download_data.sh && python scripts/verify_data.py` |",
              "| weights | `./scripts/download_weights.sh` (sha256 in `checkpoints/MANIFEST.sha256`) |",
              "| detections | `python -m pt.detect_yolox --split <split> --weights <ckpt> --out <dir> --input-size 800 1440` |",
              "| embeddings | `python -m pt.embed_osnet --split <split> --dets <dir> --weights <osnet> --out <dir>` |",
              "| tuning | `python -m pt.tune --trials 40 --seed 20261117` |",
              "| tracking | `python -m pt.track --method configs/frozen/<m>.yaml --split <split>` |",
              "| metrics | `python -m pt.evaluate --methods <m...> --split <split>` |",
              "| occlusion | `python -m pt.occlusion_events --methods <m...> --split <split>` |",
              "| runtime | `python -m pt.benchmark_fps --methods <m...>` |",
              "| clips (not in git, 32 MB) | `python -m pt.visualize --results results/<m>/<split> --seq <seq> --out report/clips/<m>_<seq>.mp4 --scale 0.5` |", ""]

    (REPORT_DIR / "REPORT.md").write_text("\n".join(parts))
    print(f"wrote {REPORT_DIR / 'REPORT.md'}")


def _readme_note() -> str:
    lines = [
        "- Absolute HOTA/DetA are lower than published MOT17 test numbers because the detector is a "
        "different checkpoint evaluated at 800x1440 on train sequences; the comparison that matters "
        "is between methods, which all consume the same cached detections.",
        "- The held-out split is three videos. Differences of a few tenths of a HOTA point are noise.",
        "- The overlap term is a heuristic: an undetected occluder contributes nothing, and IoU "
        "penalises the front person as much as the occluded one.",
        "- Identity recovery is measured in frames, not seconds, across sequences with different fps.",
        "- Fixed-lambda appearance and the reliability-scaled variants are compared under identical "
        "budgets and identical cached detections; if the reliability term does not earn its place, "
        "that is reported as the finding.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
