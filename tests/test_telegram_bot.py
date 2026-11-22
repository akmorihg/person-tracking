"""The bot's message handling, exercised against a fake Telegram API (no network)."""
import numpy as np
import pytest

pytest.importorskip("requests")
from pt import telegram_bot as tb  # noqa: E402


class FakeAPI:
    def __init__(self):
        self.messages = []
        self.videos = []
        self._status = 0

    def send_message(self, chat_id, text, reply_to=None):
        self.messages.append(text)
        self._status += 1
        return {"message_id": self._status}

    def edit_message(self, chat_id, message_id, text):
        self.messages.append(text)

    def chat_action(self, *a, **k):
        pass

    def download(self, file_id, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not really a video")
        return dest

    def send_video(self, chat_id, path, caption, **kw):
        self.videos.append(caption)
        return {"message_id": 99}


class FakeTracker:
    def process(self, src, dst, max_seconds=None, progress=None):
        if progress:
            progress(10, 0.5, 0.1)
        dst.write_bytes(b"video")
        return {"frames": 10, "seconds": 1.0, "processing_fps": 10.0, "ids": 2,
                "mean_tracks_per_frame": 1.5, "size": "640x360", "truncated": False}


def msg(text=None, **kw):
    base = {"chat": {"id": 42}, "message_id": 1, "from": {"username": "tester"}}
    if text is not None:
        base["text"] = text
    base.update(kw)
    return base


def test_start_returns_help(tmp_path):
    api = FakeAPI()
    out = tb.handle_message(api, FakeTracker, msg("/start"), tmp_path, 30, "v3")
    assert out == "help" and "Send me a video" in api.messages[0]


def test_text_without_video_asks_for_one(tmp_path):
    api = FakeAPI()
    assert tb.handle_message(api, FakeTracker, msg("hello"), tmp_path, 30, "v3") == "no-video"


def test_oversized_file_is_refused_without_download(tmp_path):
    api = FakeAPI()
    big = {"video": {"file_id": "X", "file_size": 25 * 1024 * 1024}}
    assert tb.handle_message(api, FakeTracker, msg(**big), tmp_path, 30, "v3") == "too-large"
    assert any("20 MB" in m for m in api.messages)


def test_video_is_processed_and_returned(tmp_path):
    api = FakeAPI()
    video = {"video": {"file_id": "V", "file_size": 1024, "file_name": "clip.mp4"}}
    assert tb.handle_message(api, FakeTracker, msg(**video), tmp_path, 30, "v3") == "ok"
    assert api.videos and "2 ids" in api.videos[0]
