#!/usr/bin/env bash
# Start the Telegram demo bot. The token lives in .env (gitignored), never in this file.
#
#   ./scripts/run_bot.sh            # long polling
#   ./scripts/run_bot.sh --check    # verify token + weights without polling
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then
  set -a; . ./.env; set +a
else
  echo "no .env: copy .env.example to .env and set TELEGRAM_BOT_TOKEN" >&2
  exit 1
fi
exec .venv/bin/python -m pt.telegram_bot "$@"
