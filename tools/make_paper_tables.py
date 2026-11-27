"""Emit the LaTeX tables used by paper/main.tex straight from the result CSVs.

Hand-typed numbers drift from the runs; this script is the only path from results/_reports/*.csv into
the manuscript, so every number in the paper is the number TrackEval produced.

    python tools/make_paper_tables.py      # writes paper/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REP = REPO / "results" / "_reports"
OUT = REPO / "paper" / "tables"

LABEL = {
    "b1_bytetrack": "ByteTrack",
    "b2_ocsort": "OC-SORT",
    "b3p_deepocsort_shared": r"Deep OC-SORT\textsuperscript{\dag}",
    "b4_hybridsort": "Hybrid-SORT",
    "b5_boosttrack_shared": r"BoostTrack\textsuperscript{\dag}",
    "b5_boosttrack_shared_mot20": r"BoostTrack\textsuperscript{\dag}",
    "v1_fixed_lambda": r"V1 fixed $\lambda$",
    "v2_adaptive_always": "V2 adaptive",
    "v3_full": r"\textbf{V3 full (ours)}",
    "v4_conf_reliability": "V4 conf-only",
    "component_motion": r"motion ($\lambda=0$)",
    "component_conf": r"conf ($r_j=s_j$)",
    "component_full": "full (reference)",
    "component_always": "always-update",
}

MAIN_ORDER = ["b5_boosttrack_shared", "b5_boosttrack_shared_mot20", "b4_hybridsort", "v3_full",
              "b1_bytetrack", "v4_conf_reliability", "b3p_deepocsort_shared", "b2_ocsort",
              "v1_fixed_lambda", "v2_adaptive_always"]


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(REP / f"{split}_metrics.csv")
    return df[df.seq == "COMBINED"].copy()


def best_per(df: pd.DataFrame, col: str) -> float:
    return float(df[col].max())


def main_table(df: pd.DataFrame, keep: list[str], caption: str, label: str) -> str:
    rows = [r for r in MAIN_ORDER if r in set(df.method)]
    sub = df[df.method.isin(rows)].set_index("method").loc[rows]
    best = {c: best_per(sub, c) for c in ("HOTA", "AssA", "DetA", "MOTA", "IDF1")}
    best["IDSW"] = float(sub["IDSW"].min())
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"Method & HOTA & AssA & DetA & MOTA & IDF1 & IDSW & MT \\", r"\midrule",
    ]
    for m in rows:
        r = sub.loc[m]
        def cell(key: str, fmt: str = "{:.1f}") -> str:
            v = float(r[key])
            s = fmt.format(100 * v if key != "IDSW" else v)
            return f"\\textbf{{{s}}}" if abs(v - best[key]) < 1e-12 else s
        lines.append(
            f"{LABEL[m]} & {cell('HOTA')} & {cell('AssA')} & {cell('DetA')} & {cell('MOTA')} & "
            f"{cell('IDF1')} & {cell('IDSW', '{:.0f}')} & {int(r['MT'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def component_table(held: pd.DataFrame, mot20: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"Split & Configuration & HOTA & $\Delta$ & AssA & IDF1 & IDSW \\", r"\midrule",
    ]
    for name, df in (("Held-out", held), ("MOT20", mot20)):
        sub = df[df.method.str.startswith("component_")]
        if sub.empty:
            continue
        ref = float(sub[sub.method == "component_full"].iloc[0]["HOTA"])
        for m in ("component_full", "component_always", "component_conf", "component_motion"):
            row = sub[sub.method == m]
            if row.empty:
                continue
            r = row.iloc[0]
            d = 100 * (float(r["HOTA"]) - ref)
            lines.append(
                f"{name} & {LABEL[m]} & {100*float(r['HOTA']):.1f} & {d:+.1f} & "
                f"{100*float(r['AssA']):.1f} & {100*float(r['IDF1']):.1f} & {int(r['IDSW'])} \\\\")
        lines.append(r"\midrule" if name == "Held-out" else r"\bottomrule")
    lines += [r"\end{tabular}",
              r"\caption{Component isolation at a fixed configuration: the frozen V3 weights and "
              r"thresholds are held constant and exactly one mechanism is switched. $\Delta$ is HOTA "
              r"relative to the full method in the same split.}",
              r"\label{tab:component}", r"\end{table}", ""]
    return "\n".join(lines)


def dev_table(dev: pd.DataFrame) -> str:
    return main_table(dev, MAIN_ORDER,
                      "Development split (MOT17-02/04/05/09), used for all hyper-parameter selection. "
                      "Reported for transparency only; it is not evidence.",
                      "tab:dev")


def runtime_table() -> str:
    rt = pd.read_csv(REP / "runtime.csv")
    agg = rt.groupby("method").agg(fps=("fps", "mean"), detect=("detect_ms_mean", "mean"),
                                   assoc=("associate_ms_mean", "mean"),
                                   embed=("embed_ms_mean", "mean"))
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Method & FPS & detect & assoc & embed \\", r"\midrule"]
    for m, r in agg.iterrows():
        name = LABEL.get(str(m), str(m).replace("_", r"\_"))
        lines.append(f"{name} & {float(r['fps']):.1f} & {float(r['detect']):.0f} & "
                     f"{float(r['assoc']):.1f} & {float(r['embed']):.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{End-to-end latency on MOT17-04 at 1080p, single RTX 4070 Ti, batch size 1.}",
              r"\label{tab:runtime}", r"\end{table}", ""]
    return "\n".join(lines)


def occlusion_table() -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Split & Method & events & same-ID & scored \\", r"\midrule"]
    for split, path in (("held-out", "occlusion_events_mot17_heldout.json"),
                        ("dev", "occlusion_events_mot17_dev.json")):
        p = REP / path
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        by_method = {row["method"]: row for row in rows}
        for m in ("b2_ocsort", "v3_full"):
            e = by_method.get(m)
            if not e:
                continue
            scored = int(e["n_events"]) - int(e["n_censored"]) - int(e["n_ineligible"])
            lines.append(f"{split} & {LABEL[m]} & {int(e['n_events'])} & "
                         f"{100*float(e['same_id_rate']):.1f} & {scored} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Identity recovery after an occlusion. An event is $\ge 3$ annotated frames "
              r"with visibility below 0.5; the outcome is the identity observed in the first five "
              r"frames after visibility returns.}",
              r"\label{tab:occlusion}", r"\end{table}", ""]
    return "\n".join(lines)


def leaderboard_table() -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Bench & Entry & HOTA & AssA & IDF1 \\", r"\midrule"]
    for bench in ("MOT17", "MOT20"):
        p = REPO / "report" / "data" / f"leaderboard_{bench}.json"
        if not p.exists():
            continue
        b = json.loads(p.read_text())
        for i, e in enumerate(b["top"][:5]):
            name = f"{i+1}. {e['short_name']}"
            lines.append(f"{bench if i == 0 else ''} & {name} & {float(e['HOTA']):.2f} & "
                         f"{float(e['AssA']):.2f} & {float(e['IDF1']):.2f} \\\\")
        lines.append(r"\midrule" if bench == "MOT17" else r"\bottomrule")
    lines += [r"\end{tabular}",
              r"\caption{Archived MOTChallenge leaderboards (OVERALL rows, snapshot 2026-11-26). All "
              r"entries use their own detector on the held-out test videos, so these numbers are "
              r"context, not a comparison with Table~\ref{tab:heldout}.}",
              r"\label{tab:leaderboard}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dev, held, mot20 = (load("mot17_dev"), load("mot17_heldout"), load("mot20_train"))
    (OUT / "dev.tex").write_text(dev_table(dev))
    (OUT / "heldout.tex").write_text(main_table(
        held, MAIN_ORDER,
        "Held-out MOT17 (10/11/13), frozen configurations, identical cached YOLOX-X detections and "
        "OSNet embeddings. Bold is the best value in the column.",
        "tab:heldout"))
    (OUT / "mot20.tex").write_text(main_table(
        mot20, MAIN_ORDER,
        "MOT20 train (01/02/03/05), dense crowds, frozen configurations. Same detector policy as "
        "Table~\ref{tab:heldout}, swapped checkpoint (A1).",
        "tab:mot20"))
    (OUT / "component.tex").write_text(component_table(held, mot20))
    (OUT / "runtime.tex").write_text(runtime_table())
    (OUT / "occlusion.tex").write_text(occlusion_table())
    (OUT / "leaderboard.tex").write_text(leaderboard_table())
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
