#!/bin/sh
# Fail fast with a useful message instead of an obscure traceback from deep inside the tracker.
set -eu

if [ -z "${TELEGRAM_BOT_TOKEN:-}" ]; then
    echo "TELEGRAM_BOT_TOKEN is not set. Put it in .env next to docker-compose.yml (see .env.example)." >&2
    exit 2
fi

for path in /app/third_party/OC_SORT /app/third_party/ByteTrack /app/third_party/TrackEval; do
    if [ ! -d "$path" ]; then
        echo "missing $path — mount ./third_party (run ./scripts/fetch_third_party.sh on the host)" >&2
        exit 2
    fi
done

for w in /app/checkpoints/yolo_x_mot20.pth.tar /app/checkpoints/osnet_ain_ms_d_c.pth.tar; do
    if [ ! -f "$w" ]; then
        echo "missing $w — mount ./checkpoints (run ./scripts/download_weights.sh on the host)" >&2
        exit 2
    fi
done

exec "$@"
