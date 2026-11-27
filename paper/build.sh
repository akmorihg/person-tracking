#!/usr/bin/env bash
# Rebuild the report: regenerate tables and figures from the result CSVs, then compile.
set -euo pipefail
cd "$(dirname "$0")/.."
./.venv/bin/python tools/reliability_stats.py     # figure input (also used by the report)
./.venv/bin/python tools/make_paper_tables.py
./.venv/bin/python tools/make_paper_figures.py
cd paper
tectonic -X compile main.tex
echo "wrote paper/main.pdf"
