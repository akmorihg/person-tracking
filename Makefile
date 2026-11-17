PY ?= python
.venv/bin/python:
	./scripts/setup_env.sh

.PHONY: env third-party data weights audit test clean-env
env: .venv/bin/python

third-party:
	./scripts/fetch_third_party.sh

data:
	./scripts/download_data.sh

weights:
	./scripts/download_weights.sh

audit: env
	.venv/bin/python scripts/verify_data.py --root data

test: env
	.venv/bin/python -m pytest

# Synthetic TrackEval self-check: no dataset needed, proves the harness scores correctly.
harness-check: env
	.venv/bin/python tools/harness_selfcheck.py

clean-env:
	rm -rf .venv
