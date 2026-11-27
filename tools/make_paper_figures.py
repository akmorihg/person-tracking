"""Paper figures, sized for a single column of the manuscript (3.4 x 2.2 in, 8 pt).

The dashboard figures in report/figures are wide and labelled for a screen; the ones here are the
same quantities drawn for print, so nothing in the PDF has to be shrunk to illegibility.

    python tools/make_paper_figures.py     # writes paper/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REP = REPO / "results" / "_reports"
OUT = REPO / "paper" / "figures"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})

NAME = {
    "b5_boosttrack_shared": "BoostTrack", "b5_boosttrack_shared_mot20": "BoostTrack",
    "b4_hybridsort": "Hybrid-SORT", "v3_full": "V3 full", "b1_bytetrack": "ByteTrack",
    "v4_conf_reliability": "V4 conf", "b3p_deepocsort_shared": "Deep OC-SORT",
    "b2_ocsort": "OC-SORT", "v1_fixed_lambda": "V1 fixed", "v2_adaptive_always": "V2 adaptive",
}
COLOR = {"BoostTrack": "#1f77b4", "V3 full": "#d62728", "Hybrid-SORT": "#2ca02c",
         "ByteTrack": "#7f7f7f", "OC-SORT": "#9467bd"}


def combined(split: str) -> pd.DataFrame:
    df = pd.read_csv(REP / f"{split}_metrics.csv")
    return df[df.seq == "COMBINED"].copy()


def bars(split: str, fname: str) -> None:
    df = combined(split)
    df = df[df.method.isin(NAME)].assign(name=lambda d: d.method.map(NAME))
    df = df.drop_duplicates("name").sort_values("HOTA")
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    colors = [COLOR.get(n, "#c7c7c7") for n in df.name]
    ax.barh(df.name, 100 * df.HOTA, color=colors, height=0.72)
    for y, v in enumerate(100 * df.HOTA):
        ax.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=6.5)
    ax.set_xlabel("HOTA (%)")
    lo = 100 * df.HOTA.min()
    ax.set_xlim(lo - 1.2, 100 * df.HOTA.max() + 1.6)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / fname, bbox_inches="tight")
    plt.close(fig)


def per_sequence() -> None:
    df = pd.read_csv(REP / "mot17_heldout_metrics.csv")
    keep = ["b5_boosttrack_shared", "v3_full", "b2_ocsort"]
    sub = df[df.method.isin(keep) & (df.seq != "COMBINED")]
    seqs = sorted(sub.seq.unique())
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    w = 0.26
    for i, m in enumerate(keep):
        vals = [100 * float(sub[(sub.method == m) & (sub.seq == s)].iloc[0]["HOTA"]) for s in seqs]
        ax.bar(np.arange(len(seqs)) + (i - 1) * w, vals, w, label=NAME[m], color=COLOR[NAME[m]])
    ax.set_xticks(np.arange(len(seqs)))
    ax.set_xticklabels([s.replace("MOT17-", "").replace("-DPM", "") for s in seqs])
    ax.set_ylabel("HOTA (%)")
    ax.set_xlabel("held-out sequence")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "perseq.png", bbox_inches="tight")
    plt.close(fig)


def speed() -> None:
    rt = pd.read_csv(REP / "runtime.csv").groupby("method").fps.mean()
    df = combined("mot17_heldout")
    df = df[df.method.isin(rt.index)].assign(name=lambda d: d.method.map(NAME))
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for _, r in df.iterrows():
        ax.scatter(float(rt[r.method]), 100 * float(r.HOTA), s=26,
                   color=COLOR.get(r["name"], "#c7c7c7"),
                   edgecolor="black", linewidth=0.4, zorder=3)
        ax.annotate(r["name"], (float(rt[r.method]), 100 * float(r.HOTA)),
                    textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xlabel("throughput (FPS, MOT17-04/02)")
    ax.set_ylabel("held-out HOTA (%)")
    ax.set_xlim(6, 12)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "speed.png", bbox_inches="tight")
    plt.close(fig)


def reliability() -> None:
    p = REP / "runtime.json"
    src = REPO / "results" / "_reports" / "reliability.json"
    if not src.exists():
        return
    d = json.loads(src.read_text())
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    for label, key, color in (("dev", "mot17_dev", "#7f7f7f"),
                              ("held-out", "mot17_heldout", "#d62728"),
                              ("MOT20", "mot20_train", "#1f77b4")):
        vals = np.asarray(d[key]["samples"], dtype=float)
        if not len(vals):
            continue
        ax.hist(vals, bins=np.linspace(0, 1, 26), density=True, histtype="step",
                linewidth=1.0, label=label, color=color)
    ax.axvline(0.5, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"reliability $r_j$")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "reliability.png", bbox_inches="tight")
    plt.close(fig)


def pipeline() -> None:
    """Block diagram of one frame. Drawn in matplotlib rather than TikZ so it cannot overflow."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    boxes = [
        (2, 38, 30, 19, ["detections", r"$b_j,\, s_j,\, f_j$", "(cached)"]),
        (36, 38, 30, 19, ["reliability", r"$r_j=s_j(1-\max_k \mathrm{IoU})$"]),
        (70, 38, 28, 19, ["fused cost", r"$(1-\lambda r_j)\,c^{\mathrm{mot}}$",
                          r"$+\lambda r_j\, c^{\mathrm{app}}$"]),
        (70, 6, 28, 19, ["gated", "Hungarian", r"$\mathrm{IoU}\geq 0.3$"]),
        (36, 6, 30, 19, ["Kalman predict", "obs.-centric", "velocity"]),
        (2, 6, 30, 19, ["selective memory", "update if", r"$r_j\geq\tau$"]),
    ]
    for x, y, w, h, lines in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                    linewidth=0.6, edgecolor="black", facecolor="#f4f4f4"))
        ax.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center", fontsize=6.0,
                linespacing=1.25)

    arrow = dict(arrowstyle="-|>", linewidth=0.6, color="black", shrinkA=1, shrinkB=1)
    ax.annotate("", xy=(35.4, 47.5), xytext=(32.4, 47.5), arrowprops=arrow)
    ax.annotate("", xy=(69.4, 47.5), xytext=(66.4, 47.5), arrowprops=arrow)
    ax.annotate("", xy=(84.0, 25.6), xytext=(84.0, 37.4), arrowprops=arrow)
    ax.annotate("", xy=(66.4, 15.5), xytext=(69.4, 15.5), arrowprops=arrow)
    ax.annotate("", xy=(32.4, 15.5), xytext=(35.4, 15.5), arrowprops=arrow)
    ax.annotate("", xy=(51.0, 25.6), xytext=(51.0, 5.6), arrowprops=arrow)
    fig.tight_layout(pad=0.05)
    fig.savefig(OUT / "pipeline.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bars("mot17_heldout", "heldout.png")
    bars("mot20_train", "mot20.png")
    per_sequence()
    pipeline()
    speed()
    reliability()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
