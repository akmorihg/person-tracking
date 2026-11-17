#!/usr/bin/env bash
# Fetch model weights into checkpoints/ (gitignored) and record their digests.
# Sources are the ones the papers' own repos point at; none of them is redistributed here.
set -euo pipefail
cd "$(dirname "$0")/.."
CK="checkpoints"; mkdir -p "$CK"

need() { command -v "$1" >/dev/null || { echo "missing tool: $1 (pip install gdown)" >&2; exit 1; }; }
have_gdown() { command -v gdown >/dev/null; }

# --- ByteTrack YOLOX-X person detectors (A1: swapped between arms) -------------
# x_mot20: "Train on CrowdHuman and MOT20"            -> use for the MOT17 arm
# x_mot17: "Train on CrowdHuman, MOT17, Cityperson, ETHZ" -> use for the MOT20 arm
declare -A GD=(
  [yolo_x_mot20.pth.tar]=1HX2_JpMOjOIj1Z9rJjoet9XNy_cCAs5U
  [yolo_x_mot17.pth.tar]=1P4mY0Yyd3PPTybgZkjMYhFri88nTmJX5
)

if have_gdown; then
  for f in "${!GD[@]}"; do
    if [ -s "$CK/$f" ]; then echo "ok    $f"; continue; fi
    echo "fetch $f"
    gdown --id "${GD[$f]}" -O "$CK/$f" || echo "WARN: gdown failed for $f (Drive quota). Download manually: https://drive.google.com/file/d/${GD[$f]}/view"
  done

  # --- ReID encoder: osnet_ain_x1_0, MSMT17(+Duke/CUHK) weights ---------------
  # Deep-OC-SORT publishes these in one Drive folder; we need osnet_ain_ms_d_c.pth.tar
  if [ ! -s "$CK/osnet_ain_ms_d_c.pth.tar" ]; then
    echo "fetch osnet_ain_ms_d_c.pth.tar (Drive folder)"
    gdown --folder 1cCOx_fadIOmeU4XRrHgQ_B5D7tEwJOPx -O "$CK/deepocsort_weights" >/dev/null 2>&1 || true
    for f in $(find "$CK" -name 'osnet_ain_ms_d_c.pth.tar' | head -1); do mv "$f" "$CK/osnet_ain_ms_d_c.pth.tar"; done
  fi
else
  cat >&2 <<EOF
gdown is not installed. Either run ./scripts/setup_env.sh --torch, or download by hand:
  $CK/yolo_x_mot20.pth.tar   https://drive.google.com/file/d/1HX2_JpMOjOIj1Z9rJjoet9XNy_cCAs5U/view
  $CK/yolo_x_mot17.pth.tar   https://drive.google.com/file/d/1P4mY0Yyd3PPTybgZkjMYhFri88nTmJX5/view
  $CK/osnet_ain_ms_d_c.pth.tar   https://drive.google.com/drive/folders/1cCOx_fadIOmeU4XRrHgQ_B5D7tEwJOPx
EOF
  exit 1
fi

# Optional: COCO YOLOX-X, only needed if you rerun detection from scratch or take option B.
if [ ! -s "$CK/yolox_x.pth" ]; then
  curl -fL --retry 3 -o "$CK/yolox_x.pth" \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.pth || true
fi

echo
echo "-- digests (commit checkpoints/MANIFEST.sha256, never the weights)"
( cd "$CK" && find . -maxdepth 1 -type f \( -name '*.pth' -o -name '*.pth.tar' \) -print0 \
    | xargs -0 -r sha256sum > MANIFEST.sha256 )
cat "$CK/MANIFEST.sha256" || true
