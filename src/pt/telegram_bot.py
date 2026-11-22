"""Telegram demo bot: send a video, get it back with tracked person boxes and persistent ids.

    set -a; . ./.env; set +a
    python -m pt.telegram_bot                # long polling
    python -m pt.telegram_bot --once         # handle one poll batch and exit
    python -m pt.telegram_bot --check        # token + model check, no polling

The token is read from the environment (TELEGRAM_BOT_TOKEN) and never logged. Processing runs
the frozen configuration of the method under test, on the fly, with no caches.

Telegram lets a bot download at most 20 MB. Longer clips are refused with an explanation rather
than silently truncated; BOT_MAX_SECONDS also caps what is processed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import requests

API_ROOT = "https://api.telegram.org/bot{token}/{method}"
MAX_DOWNLOAD_MB = 20
HELP = (
    "Send me a video and I will track every person in it, draw a box and a persistent id, and "
    "send the annotated clip back.\n\n"
    "Limits: video up to 20 MB (Telegram's bot download limit) and {sec} s are processed; "
    "longer input is cut at {sec} s.\n"
    "Method: {method} (reliability-weighted association, frozen configuration)."
)


class TelegramError(RuntimeError):
    pass


class TelegramAPI:
    def __init__(self, token: str, timeout: float = 40.0):
        self._token = token  # kept private: never printed, never in a traceback message
        self.timeout = timeout

    def _url(self, method: str) -> str:
        return API_ROOT.format(token=self._token, method=method)

    def call(self, method: str, **params):
        r = requests.post(self._url(method), data=params, timeout=self.timeout)
        try:
            payload = r.json()
        except ValueError:
            raise TelegramError(f"{method}: non-JSON response ({r.status_code})")
        if not payload.get("ok"):
            raise TelegramError(f"{method}: {payload.get('error_code')} {payload.get('description')}")
        return payload["result"]

    # ---------------------------------------------------------------- polling
    def get_updates(self, offset: int | None, timeout: int = 25):
        params = {"timeout": timeout, "allowed_updates": json.dumps(["message"])}
        if offset is not None:
            params["offset"] = offset
        r = requests.post(self._url("getUpdates"), data=params, timeout=timeout + 20)
        payload = r.json()
        if not payload.get("ok"):
            raise TelegramError(f"getUpdates: {payload.get('description')}")
        return payload["result"]

    def send_message(self, chat_id, text: str, reply_to: int | None = None):
        params = {"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"}
        if reply_to:
            params["reply_to_message_id"] = reply_to
        return self.call("sendMessage", **params)

    def edit_message(self, chat_id, message_id, text: str):
        try:
            return self.call("editMessageText", chat_id=chat_id, message_id=message_id, text=text,
                             disable_web_page_preview="true")
        except TelegramError:
            return None  # editing can fail if the text is unchanged; not fatal

    def chat_action(self, chat_id, action: str = "upload_video"):
        try:
            self.call("sendChatAction", chat_id=chat_id, action=action)
        except TelegramError:
            pass

    # ------------------------------------------------------------------ files
    def download(self, file_id: str, dest: Path) -> Path:
        info = self.call("getFile", file_id=file_id)
        path = info["file_path"]
        url = f"https://api.telegram.org/file/bot{self._token}/{path}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=120) as r:
            if r.status_code != 200:
                raise TelegramError(f"download failed: HTTP {r.status_code}")
            with dest.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        return dest

    def send_video(self, chat_id, path: Path, caption: str, duration: int | None = None,
                   width: int | None = None, height: int | None = None, reply_to: int | None = None):
        data = {"chat_id": chat_id, "caption": caption[:1024], "supports_streaming": "true"}
        if duration:
            data["duration"] = int(duration)
        if width:
            data["width"] = int(width)
        if height:
            data["height"] = int(height)
        if reply_to:
            data["reply_to_message_id"] = int(reply_to)
        with path.open("rb") as fh:
            r = requests.post(self._url("sendVideo"), data=data,
                              files={"video": (path.name, fh, "video/mp4")}, timeout=600)
        payload = r.json()
        if payload.get("ok"):
            return payload["result"]
        # Some clients/bots cannot send as video; a document always works.
        with path.open("rb") as fh:
            r = requests.post(self._url("sendDocument"),
                              data={"chat_id": chat_id, "caption": caption[:1024],
                                    **({"reply_to_message_id": int(reply_to)} if reply_to else {})},
                              files={"document": (path.name, fh, "video/mp4")}, timeout=600)
        payload = r.json()
        if not payload.get("ok"):
            raise TelegramError(f"sendVideo/sendDocument failed: {payload.get('description')}")
        return payload["result"]


def _pick_video(message: dict) -> tuple[str, int | None, str] | None:
    """Return (file_id, size, suggested_name) for anything that looks like a video."""
    if "video" in message:
        v = message["video"]
        return v["file_id"], v.get("file_size"), v.get("file_name") or "video.mp4"
    if "video_note" in message:
        v = message["video_note"]
        return v["file_id"], v.get("file_size"), "video_note.mp4"
    doc = message.get("document")
    if doc and str(doc.get("mime_type", "")).startswith("video/"):
        return doc["file_id"], doc.get("file_size"), doc.get("file_name") or "video.mp4"
    anim = message.get("animation")
    if anim:
        return anim["file_id"], anim.get("file_size"), "animation.mp4"
    return None


def handle_message(api: TelegramAPI, tracker_factory, message: dict, workdir: Path,
                   max_seconds: float, method_label: str) -> str:
    chat_id = message["chat"]["id"]
    text = (message.get("text") or "").strip()
    reply_to = message.get("message_id")

    if text.startswith(("/start", "/help")):
        api.send_message(chat_id, HELP.format(sec=int(max_seconds), method=method_label),
                         reply_to=reply_to)
        return "help"

    picked = _pick_video(message)
    if picked is None:
        api.send_message(chat_id, "Send a video (as a video or a file) and I will track the people "
                                  "in it. /help for limits.", reply_to=reply_to)
        return "no-video"

    file_id, size, name = picked
    if size and size > MAX_DOWNLOAD_MB * 1024 * 1024:
        api.send_message(
            chat_id,
            f"That file is {size / 2**20:.0f} MB. Telegram only lets a bot download 20 MB, so I "
            f"cannot fetch it. Please send a shorter clip (or re-send it as a video, which Telegram "
            f"compresses), and I will process up to {int(max_seconds)} s.",
            reply_to=reply_to)
        return "too-large"

    status = api.send_message(chat_id, "Received. Downloading…", reply_to=reply_to)
    status_id = status["message_id"]
    src = workdir / f"{message['message_id']}_{name}"
    dst = workdir / f"{message['message_id']}_tracked.mp4"
    try:
        api.download(file_id, src)
        api.edit_message(chat_id, status_id, "Running detection, appearance and association…")
        tracker = tracker_factory()
        t_start = time.time()
        last = [0.0]

        def progress(n_frames: int, frac: float | None, per_frame: float) -> None:
            now = time.time()
            if now - last[0] < 8:
                return
            last[0] = now
            pct = f" ({frac * 100:.0f}%)" if frac else ""
            api.chat_action(chat_id)
            api.edit_message(chat_id, status_id,
                             f"Tracking… {n_frames} frames{pct}, {1 / max(per_frame, 1e-6):.1f} FPS")

        stats = tracker.process(src, dst, max_seconds=max_seconds, progress=progress)
        caption = (
            f"{stats['frames']} frames tracked in {stats['seconds']} s "
            f"({stats['processing_fps']} FPS) · {stats['ids']} ids · "
            f"{stats['mean_tracks_per_frame']} people/frame · {stats['size']} · {method_label}"
        )
        if stats["truncated"]:
            caption += f"\nProcessed the first {int(max_seconds)} s only."
        api.chat_action(chat_id)
        api.send_video(chat_id, dst, caption, reply_to=reply_to)
        api.edit_message(chat_id, status_id, "Done.")
        return "ok"
    except Exception as exc:  # user-visible failure, logged locally with the traceback
        traceback.print_exc()
        api.send_message(chat_id, f"Processing failed: {type(exc).__name__}: {exc}", reply_to=reply_to)
        return f"error: {exc}"
    finally:
        for p in (src, dst):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def _selftest(cfg, det_weights: str, emb_weights: str, device: str, config: str) -> int:
    """Build the tracker and run it on a synthetic clip: proves models, paths, ffmpeg and GPU."""
    import cv2
    import numpy as np

    from .live import build_live_tracker
    from .paths import repo_root, third_party

    print(f"repo root : {repo_root()}")
    for name in ("ByteTrack", "deep-person-reid", "OC_SORT"):
        print(f"third_party: {name:16s} {third_party(name).is_dir()}")
    print(f"config    : {config}")
    print(f"device    : {device}")

    workdir = Path(tempfile.mkdtemp(prefix="selftest_", dir=os.environ.get("TMPDIR")))
    src, dst = workdir / "in.mp4", workdir / "out.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert w.isOpened(), "cv2 VideoWriter could not open mp4v"
    for i in range(12):
        frame = np.full((240, 320, 3), 40, np.uint8)
        x = 20 + 20 * i
        cv2.rectangle(frame, (x, 60), (x + 40, 150), (220, 220, 220), -1)
        w.write(frame)
    w.release()

    t0 = time.time()
    tracker = build_live_tracker(cfg, det_weights, emb_weights, device=device)
    print(f"models loaded in {time.time() - t0:.1f}s")
    stats = tracker.process(src, dst, max_seconds=5, max_side=640)
    print(json.dumps(stats, indent=2))
    ok = dst.exists() and stats["frames"] == 12
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.environ.get("BOT_METHOD", "configs/frozen/v3_full_shared.yaml"))
    ap.add_argument("--det-weights", default=os.environ.get("BOT_DET_WEIGHTS", "checkpoints/yolo_x_mot20.pth.tar"))
    ap.add_argument("--emb-weights", default=os.environ.get("BOT_EMB_WEIGHTS", "checkpoints/osnet_ain_ms_d_c.pth.tar"))
    ap.add_argument("--max-seconds", type=float, default=float(os.environ.get("BOT_MAX_SECONDS", 30)))
    ap.add_argument("--max-side", type=int, default=int(os.environ.get("BOT_MAX_SIDE", 1280)))
    ap.add_argument("--device", default=os.environ.get("BOT_DEVICE", "auto"),
                    help="cpu | cuda | auto (default: $BOT_DEVICE or auto)")
    ap.add_argument("--once", action="store_true", help="handle one batch of updates and exit")
    ap.add_argument("--check", action="store_true", help="verify token, paths and device, then exit")
    ap.add_argument("--selftest", action="store_true",
                    help="load the models and track a synthetic clip (no Telegram); use it to test an image")
    args = ap.parse_args(argv)

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN is not set (put it in .env and source it, see scripts/run_bot.sh)",
              file=sys.stderr)
        return 2
    api = TelegramAPI(token)

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from . import config as cfgmod

    cfg = cfgmod.load(args.config)
    cfg["_method_path"] = args.config

    if args.selftest:
        return _selftest(cfg, args.det_weights, args.emb_weights, device, args.config)

    if args.check:
        me = api.call("getMe")
        print(f"token ok: @{me['username']} (id {me['id']})")
        print(f"config : {args.config}")
        print(f"device : {device} (requested {args.device}, torch {torch.__version__})")
        print(f"cuda   : available={torch.cuda.is_available()}")
        print(f"weights: {Path(args.det_weights).exists()}, {Path(args.emb_weights).exists()}")
        if device == "cpu":
            print("WARNING: CPU inference runs at roughly 1-2 FPS; keep clips short.")
        return 0

    from .live import build_live_tracker

    def tracker_factory():
        return build_live_tracker(cfg, args.det_weights, args.emb_weights, device=device)

    method_label = Path(args.config).stem
    print(f"listening as @{api.call('getMe')['username']} · method {method_label} · "
          f"device {device} · max {int(args.max_seconds)} s per video", flush=True)

    offset = None
    workdir = Path(tempfile.mkdtemp(prefix="tg_track_", dir=os.environ.get("TMPDIR")))
    while True:
        try:
            updates = api.get_updates(offset, timeout=25)
        except (requests.RequestException, TelegramError) as exc:
            print(f"poll failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5)
            continue
        if not updates:
            continue
        for upd in updates:
            offset = upd["update_id"] + 1
            msg = upd.get("message")
            if not msg:
                continue
            who = msg.get("from", {})
            print(f"[{time.strftime('%H:%M:%S')}] {who.get('username') or who.get('id')}: "
                  f"{'video' if _pick_video(msg) else 'text'}", flush=True)
            try:
                handle_message(api, tracker_factory, msg, workdir, args.max_seconds, method_label)
            except Exception:
                traceback.print_exc()
        if args.once:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
