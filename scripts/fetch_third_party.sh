#!/usr/bin/env bash
# Fetch the pinned third-party code. Idempotent: skips repos already at the pinned SHA.
# Everything it creates lands in third_party/, which is gitignored on purpose:
# the commit SHAs in scripts/pins.env are the source of truth, not a copy of the code.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/pins.env

fetch() {
  local url=$1 sha=$2 dir=$3
  if [ -d "third_party/$dir/.git" ]; then
    local cur; cur=$(git -C "third_party/$dir" rev-parse HEAD)
    if [ "$cur" = "$sha" ]; then echo "ok    $dir @ ${sha:0:7}"; return 0; fi
    echo "sync  $dir (have ${cur:0:7}, want ${sha:0:7})"
    git -C "third_party/$dir" fetch -q origin && git -C "third_party/$dir" checkout -q "$sha"
    return 0
  fi
  echo "clone $dir @ ${sha:0:7}"
  mkdir -p third_party
  git clone -q "$url" "third_party/$dir"
  git -C "third_party/$dir" checkout -q "$sha"
}

fetch "$OC_SORT_REPO"          "$OC_SORT_SHA"          OC_SORT
fetch "$BYTETRACK_REPO"        "$BYTETRACK_SHA"        ByteTrack
fetch "$DEEP_OC_SORT_REPO"     "$DEEP_OC_SORT_SHA"     Deep-OC-SORT
fetch "$DEEP_PERSON_REID_REPO" "$DEEP_PERSON_REID_SHA" deep-person-reid
fetch "$TRACKEVAL_REPO"        "$TRACKEVAL_SHA"        TrackEval
fetch "$HYBRID_SORT_REPO"      "$HYBRID_SORT_SHA"      HybridSORT
fetch "$BOOSTTRACK_REPO"       "$BOOSTTRACK_SHA"       BoostTrack

echo
echo "third_party ready:"
for d in OC_SORT ByteTrack Deep-OC-SORT deep-person-reid TrackEval HybridSORT BoostTrack; do
  printf "  %-16s %s\n" "$d" "$(git -C third_party/$d rev-parse HEAD)"
done
