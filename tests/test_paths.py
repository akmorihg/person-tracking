"""Path resolution, including the container case that broke the first image.

The bug: with the package installed into site-packages, `parents[2]` of src/pt/detect_yolox.py is
/usr/local/lib/python3.11, so third_party/ByteTrack was not on sys.path and `import yolox` failed.
"""
import os

from pt import paths


def test_repo_root_finds_the_checkout():
    paths.repo_root.cache_clear()
    root = paths.repo_root()
    assert (root / "configs").is_dir() and (root / "src" / "pt").is_dir()
    assert paths.third_party("ByteTrack").name == "ByteTrack"


def test_pt_root_env_wins(monkeypatch, tmp_path):
    (tmp_path / "third_party").mkdir()
    (tmp_path / "configs").mkdir()
    monkeypatch.setenv("PT_ROOT", str(tmp_path))
    paths.repo_root.cache_clear()
    try:
        assert paths.repo_root() == tmp_path.resolve()
        assert paths.third_party("ByteTrack") == tmp_path.resolve() / "third_party" / "ByteTrack"
    finally:
        monkeypatch.delenv("PT_ROOT", raising=False)
        paths.repo_root.cache_clear()


def test_bad_pt_root_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("PT_ROOT", str(tmp_path / "nope"))
    paths.repo_root.cache_clear()
    try:
        try:
            paths.repo_root()
        except RuntimeError as exc:
            assert "PT_ROOT" in str(exc)
        else:
            raise AssertionError("a missing PT_ROOT should raise")
    finally:
        monkeypatch.delenv("PT_ROOT", raising=False)
        paths.repo_root.cache_clear()


def test_modules_resolve_through_the_shared_helper():
    from pt.detect_yolox import BYTETRACK_ROOT
    from pt.evaluate import TRACKEVAL_ROOT
    from pt.embed_osnet import REID_ROOT
    from pt.trackers.bytetrack import BT_ROOT

    for p in (BYTETRACK_ROOT, TRACKEVAL_ROOT, REID_ROOT, BT_ROOT):
        assert p.is_dir(), f"{p} is not on disk"
