# Final report (CSCI 585)

`main.tex` is the report; `main.pdf` is the compiled result (9 pages, ~7.5 excluding references).

Nothing in the PDF is typed by hand:

| Generated artifact | Source of truth | Generator |
|---|---|---|
| `tables/*.tex` | `results/_reports/*_metrics.csv`, `*.json` | `tools/make_paper_tables.py` |
| `figures/*.png` | the same CSVs | `tools/make_paper_figures.py` |
| `report/data/leaderboard_*.json` | archived MOTChallenge CSVs | `tools/fetch_leaderboard.py` |
| `results/_reports/reliability.json` | cached detections | `tools/reliability_stats.py` |

Rebuild everything with `./build.sh` (needs `tectonic`; it fetches LaTeX packages on first run).

`project_pipeline.ipynb` is the accompanying notebook: sources and third-party/our-work marking at the
top, then one section per pipeline stage.

## Contents against the rubric

| Required section | Where |
|---|---|
| Title, authors | page 1 |
| Abstract (213 words) | page 1 |
| Introduction | §1 |
| Literature review | §2 |
| Dataset (size, source, preprocessing) | §3, Table 1 |
| Methodology (model, algorithm, worked example, alternatives) | §4, Fig. 1, Alg. 1, Table 2 |
| Evaluation metrics (equations) | §5 |
| Results and analysis (baselines, main approach, published comparison, component study, hyper-parameters) | §7, Tables 3–8, Figs. 2–6 |
| Error analysis | §8 |
| Future work | §9 |
| Code | §10 |
| References | last page |
