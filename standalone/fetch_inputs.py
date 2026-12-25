#!/usr/bin/env python3
# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch the pinned build inputs into new folders (CI; standard library only).

    ENGINE_DATA_URLS='{"networks/dsc-315m-v1.safetensors": "https://...", ...}' \
        python standalone/fetch_inputs.py data --dest <new folder>
    python standalone/fetch_inputs.py stockfish --platform linux-x64 --dest <new folder>

``data`` reads short-lived HTTPS URLs from ENGINE_DATA_URLS (a CI secret) and removes the variable
at once. The secret must name exactly the files of standalone/data_manifest.json (the public
manifest: path, size and SHA-256); every download is bounded by and checked against those pins,
and URLs are never printed or logged. The secret is made on the Mac from the private sources
record (docs/dsc_release/release_2026_12/ENGINE_DATA_SOURCES.json), which maps each path to its
storage key; CI itself never sees storage keys.
``stockfish`` downloads the platform's official sf_18 asset from GitHub (public) and checks the
pinned size and SHA-256 from standalone/stockfish_assets.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path, PurePosixPath

STANDALONE = Path(__file__).resolve().parent
CHUNK = 1024 * 1024


def download(url: str, target: Path, size: int, digest: str, label: str) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"{label}: downloads require HTTPS")
    target.parent.mkdir(parents=True, exist_ok=True)
    h, count = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(url, timeout=120) as source, target.open("xb") as out:
            while chunk := source.read(CHUNK):
                count += len(chunk)
                if count > size:
                    raise ValueError("larger than pinned")
                h.update(chunk)
                out.write(chunk)
    except Exception:
        raise RuntimeError(f"could not download {label}") from None
    if count != size or h.hexdigest() != digest:
        target.unlink(missing_ok=True)
        raise ValueError(f"{label}: size or SHA-256 differs from the pin")
    print(f"verified {label} ({size:,} bytes)", flush=True)


def fetch_data(dest: Path, *, lite: bool = False) -> None:
    pin = "data_manifest_lite.json" if lite else "data_manifest.json"
    manifest = json.loads((STANDALONE / pin).read_text())
    urls = json.loads(os.environ.pop("ENGINE_DATA_URLS", "{}"))
    files = {f["path"]: f for f in manifest["files"]}
    if set(urls) != set(files):
        raise ValueError(f"the URL secret must name exactly the files of {pin}")
    dest.mkdir(parents=True, exist_ok=False)
    for rel, record in files.items():
        path = PurePosixPath(rel)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe manifest path: {rel}")
        download(urls[rel], dest / Path(*path.parts), record["bytes"], record["sha256"], rel)


def fetch_stockfish(platform_tag: str, dest: Path) -> None:
    pins = json.loads((STANDALONE / "stockfish_assets.json").read_text())
    pin = pins["assets"][platform_tag]
    dest.mkdir(parents=True, exist_ok=False)
    download(pins["download_base"] + pin["name"], dest / pin["name"], pin["bytes"], pin["sha256"],
             pin["name"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    d = sub.add_parser("data")
    d.add_argument("--dest", type=Path, required=True)
    d.add_argument("--lite", action="store_true")
    s = sub.add_parser("stockfish")
    s.add_argument("--platform", required=True, choices=("macos-arm64", "macos-x64", "linux-x64", "windows-x64"))
    s.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    if a.what == "data":
        fetch_data(a.dest, lite=a.lite)
    else:
        fetch_stockfish(a.platform, a.dest)


if __name__ == "__main__":
    main()
