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

# ---- Telegram demo bot (containers) ---------------------------------------------------------
# Host setup once: sudo ./scripts/setup_docker.sh  (docker group + NVIDIA container toolkit)
.PHONY: bot-build bot-up bot-gpu bot-logs bot-down bot-check
bot-build:
	docker compose build

bot-up:
	docker compose up -d --build

bot-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

bot-logs:
	docker compose logs -f --tail=50

bot-down:
	docker compose down

bot-check:
	docker compose run --rm bot python -m pt.telegram_bot --check

bot-selftest:
	docker compose run --rm bot python -m pt.telegram_bot --selftest

clean-env:
	rm -rf .venv
