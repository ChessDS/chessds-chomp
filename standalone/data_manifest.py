#!/usr/bin/env python3
# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin the engine's data folder: every file's path, size and SHA-256.

    python standalone/data_manifest.py --data-dir /abs/data --out standalone/data_manifest.json \
        [--sources-out <private file outside the package> --backup-receipt <receipt.json> ...]

``--out`` is the public manifest, which ships inside every download: only ``path``, ``bytes`` and
``sha256`` per file. build.py accepts a data folder only when it matches it exactly, and
fetch_inputs.py downloads exactly these files. ``--sources-out`` is a separate private record that
never ships: the source folder and, per file, the storage key from write-once backup receipts
(matched by SHA-256), with the files that still lack a backup; the CI secret is made from it.
Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

CHUNK = 1024 * 1024
PUBLIC_FILE_KEYS = ("path", "bytes", "sha256")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def scan(data_dir: Path) -> list[dict]:
    files = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_symlink():
            raise SystemExit(f"symlinks are not allowed in the data folder: {path}")
        if path.is_file():
            if path.name.startswith(".") or path.name == "__pycache__":
                raise SystemExit(f"unexpected hidden file in the data folder: {path}")
            files.append(
                {
                    "path": path.relative_to(data_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    return files


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2)
        out.write("\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="public manifest (ships)")
    p.add_argument("--sources-out", type=Path, help="private sources record (never ships)")
    p.add_argument("--backup-receipt", type=Path, action="append", default=[])
    a = p.parse_args()
    data_dir = a.data_dir.resolve()
    files = scan(data_dir)
    manifest = {
        "schema_version": 2,
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
    }
    write_new(a.out, manifest)
    print(f"{len(files)} files, {manifest['total_bytes']:,} bytes -> {a.out}")
    if a.sources_out:
        keys = {}
        for receipt in a.backup_receipt:
            for record in json.loads(receipt.read_text())["objects"]:
                if record.get("verified") and record.get("sha256") and record.get("key"):
                    keys.setdefault(record["sha256"], record["key"])
        sources = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10
            "public_manifest_sha256": sha256(a.out),
            "source_dir": str(data_dir),
            "files": [{"path": f["path"], "sha256": f["sha256"], "s3_key": keys.get(f["sha256"])} for f in files],
        }
        sources["missing_backup"] = [f["path"] for f in sources["files"] if not f["s3_key"]]
        write_new(a.sources_out, sources)
        print(f"sources -> {a.sources_out}; without a backup key: {len(sources['missing_backup'])}")


if __name__ == "__main__":
    main()
