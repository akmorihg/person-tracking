#!/usr/bin/env bash
# Download MOT17 + MOT20 and extract ONLY what the protocol needs:
#   MOT17: train/ , single detector variant (DPM) -> 3,012 dev + 2,304 held-out frames
#   MOT20: train/ only (test labels are not public; nothing to evaluate locally)
# Deleting the 3x duplicate MOT17 variants keeps the footprint near 8 GB instead of 20+.
#
# Usage: ./scripts/download_data.sh [--keep-archives] [--test] [data_root]
set -euo pipefail
cd "$(dirname "$0")/.."

KEEP=0; WITH_TEST=0
args=()
for a in "$@"; do
  case "$a" in
    --keep-archives) KEEP=1 ;;
    --test) WITH_TEST=1 ;;
    *) args+=("$a") ;;
  esac
done
ROOT=${args[0]:-data}
RAW="$ROOT/raw"
mkdir -p "$RAW" "$ROOT/MOT17/train" "$ROOT/MOT20/train"

fetch() {
  local url=$1 out=$2 expect=$3
  if [ -f "$out" ]; then
    local size; size=$(stat -c%s "$out")
    if [ "$size" = "$expect" ]; then echo "ok    $(basename "$out") ($size bytes)"; return 0; fi
    echo "resume $(basename "$out") ($size / $expect bytes)"
  fi
  curl -fL --retry 5 --retry-delay 3 -C - -o "$out" "$url"
  size=$(stat -c%s "$out")
  [ "$size" = "$expect" ] || { echo "FAIL size mismatch: $out $size != $expect" >&2; exit 1; }
  echo "ok    $(basename "$out") ($size bytes)"
}

# Sizes verified 2026-11-17 via HTTP Content-Length on motchallenge.net.
fetch https://motchallenge.net/data/MOT17.zip "$RAW/MOT17.zip" 5860214001
fetch https://motchallenge.net/data/MOT20.zip "$RAW/MOT20.zip" 5028926248

MANIFEST="$RAW/MANIFEST.sha256"
if [ -f "$MANIFEST" ]; then
  echo "-- verifying against $MANIFEST"; ( cd "$RAW" && sha256sum -c MANIFEST.sha256 )
else
  ( cd "$RAW" && sha256sum MOT17.zip MOT20.zip > MANIFEST.sha256 )
  echo "-- recorded $MANIFEST (commit this file: it is the download provenance)"
fi

# python zipfile instead of unzip: no system dependency, and it can skip the two
# duplicate MOT17 variants (same images, identical gt.txt) by pattern.
PY=${PY:-python3}
echo "-- extracting MOT17 train (DPM variant only)"
$PY scripts/extract_mot.py "$RAW/MOT17.zip" "$ROOT" --include 'MOT17/train/MOT17-*-DPM/*'
if [ "$WITH_TEST" = 1 ]; then
  echo "-- extracting MOT17 test (unlabeled, for demo clips only)"
  $PY scripts/extract_mot.py "$RAW/MOT17.zip" "$ROOT" --include 'MOT17/test/MOT17-*-DPM/*'
fi

echo "-- extracting MOT20 train"
$PY scripts/extract_mot.py "$RAW/MOT20.zip" "$ROOT" --include 'MOT20/train/*' 

if [ "$KEEP" = 0 ]; then
  echo "-- removing archives (use --keep-archives to keep them)"
  rm -f "$RAW/MOT17.zip" "$RAW/MOT20.zip"
fi

echo
echo "-- disk used:"; du -sh "$ROOT"
echo "-- run: python scripts/verify_data.py --root $ROOT"
