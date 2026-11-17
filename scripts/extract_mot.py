#!/usr/bin/env python
"""Extract selected members of a MOT archive (no unzip binary needed).

    python scripts/extract_mot.py data/raw/MOT17.zip data --include 'MOT17/train/MOT17-*-DPM/*'

MOT17.zip duplicates the images three times (one folder per detector variant) with
identical gt.txt; extracting one variant keeps the footprint near 8 GB instead of 20+.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
import zipfile
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("dest")
    ap.add_argument("--include", action="append", default=[],
                    help="fnmatch pattern on member names; repeatable (default: everything)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    with zipfile.ZipFile(args.archive) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        if args.include:
            members = [m for m in members if any(fnmatch.fnmatch(m, p) for p in args.include)]
        if not members:
            print(f"nothing matched {args.include} in {args.archive}", file=sys.stderr)
            return 1
        total = sum(zf.getinfo(m).file_size for m in members)
        print(f"{len(members)} files, {total / 2**30:.2f} GiB uncompressed")
        if args.dry_run:
            for m in members[:10]:
                print("  ", m)
            return 0
        for m in members:
            target = dest / m
            if target.exists() and target.stat().st_size == zf.getinfo(m).file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, target.open("wb") as out:
                while chunk := src.read(1 << 22):
                    out.write(chunk)
    print(f"extracted to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
