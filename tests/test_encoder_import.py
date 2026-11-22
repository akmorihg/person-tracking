"""The encoder must build without importing the `torchreid` package.

torchreid/__init__.py imports every dataset and the training engine, so it needs `gdown`
(University1652) and `tensorboard` (engine) even though the bot only wants one model. That chain
is what killed the container image twice. The model module is loaded by file path instead.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]


def test_encoder_builds_without_the_torchreid_package():
    code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(REPO / "src")!r})
        import torch
        from pt.embed_osnet import build_encoder_model
        m = build_encoder_model("osnet_ain_x1_0", 2510).eval()
        with torch.no_grad():
            y = m(torch.zeros(2, 3, 256, 128))
        print("out", tuple(y.shape))
        print("torchreid_imported", "torchreid" in sys.modules)
        print("gdown_imported", "gdown" in sys.modules)
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(REPO), timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    # torchreid returns the 512-D feature (not the 2510-way classifier) in eval mode; that is
    # exactly the embedding the tracker consumes.
    assert "out (2, 512)" in res.stdout, res.stdout
    assert "torchreid_imported False" in res.stdout, "the package __init__ was imported after all"
    assert "gdown_imported False" in res.stdout
