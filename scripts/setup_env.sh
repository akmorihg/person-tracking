#!/usr/bin/env bash
# Create .venv with the pinned-ish stack. --torch adds torch/torchvision (CUDA 12.1 wheels)
# plus gdown and torchreid is used from third_party/ rather than pip.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-3.11}
WITH_TORCH=0
[ "${1:-}" = "--torch" ] && WITH_TORCH=1

command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }

uv venv --python "$PY" .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -q -e ".[dev]"

if [ "$WITH_TORCH" = 1 ]; then
  # CUDA 12.1 wheels: works on the RTX 4070 Ti (sm_89), driver 595.x or newer.
  # pypi.nvidia.com occasionally times out; uv caches partial downloads, so just retry.
  for i in 1 2 3; do
    uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121 && break
    echo "torch download failed (attempt $i), retrying"; sleep 5
  done
  uv pip install -q opencv-python-headless gdown
  # ByteTrack's tracker imports cv2, lap and cython_bbox even for numpy-only association.
  uv pip install -q lap cython-bbox
fi

./scripts/fetch_third_party.sh
python - <<'PY'
import numpy, scipy, pandas, yaml, sys
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| scipy", scipy.__version__)
try:
    import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
                        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
except ImportError:
    print("torch: not installed (run with --torch for detection/embedding)")
PY
