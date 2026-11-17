#!/usr/bin/env python
"""Download a Google Drive file without gdown (handles the virus-scan interstitial).

    python scripts/gdrive_fetch.py <file_id> <output_path>

Used by scripts/download_weights.sh as a fallback when gdown is unavailable or
rejected by quota. Verifies the HTTP status and the reported size.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def _get(url: str, cookie_jar=None):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=60)


def fetch(file_id: str, out: Path) -> int:
    base = f"https://drive.google.com/uc?export=download&id={file_id}"
    with _get(base) as r:
        ctype = r.headers.get("Content-Type", "")
        body_start = r.read(4096)
        if "text/html" not in ctype:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("wb") as fh:
                shutil.copyfileobj(r, fh)
            return out.stat().st_size

    page = body_start.decode("utf-8", "ignore")
    with _get(base) as r:
        page = r.read().decode("utf-8", "ignore")

    form = re.search(r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>', page, re.S)
    if not form:
        raise SystemExit("could not find the Drive confirmation form; the file may be private or quota-limited")
    action = html.unescape(form.group(1))
    fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', form.group(2)))
    fields.setdefault("id", file_id)
    fields.setdefault("export", "download")
    url = action + "?" + urllib.parse.urlencode(fields)

    out.parent.mkdir(parents=True, exist_ok=True)
    with _get(url) as r, out.open("wb") as fh:
        shutil.copyfileobj(r, fh)
    return out.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file_id")
    ap.add_argument("out")
    args = ap.parse_args(argv)
    size = fetch(args.file_id, Path(args.out))
    print(f"{args.out}: {size / 2**20:.1f} MiB")
    if size < 10 * 2**20:
        print("WARN: smaller than expected for a YOLOX-X checkpoint", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
