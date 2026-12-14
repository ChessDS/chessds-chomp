# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The published weights, and downloading them into a local cache.

Files are downloaded from ``<base>/<repo>/resolve/<revision>/<file name>``, the layout of a
Hugging Face repository. The base is ``https://huggingface.co/ChessDS`` unless the
``CHESSDS_BT4_BASE_URL`` environment variable or the ``base_url`` argument names a mirror with
the same paths; ``CHESSDS_BT4_URL_TEMPLATE`` can change the layout (placeholders ``{base}``,
``{id}``, ``{repo}``, ``{revision}``, ``{file}``). Every file is checked against the SHA-256
recorded here before it is used, and cached under ``$CHESSDS_BT4_CACHE`` (default
``~/.cache/chessds-chomp``).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .hashing import sha256_file

ENV_BASE_URL = "CHESSDS_BT4_BASE_URL"
ENV_CACHE = "CHESSDS_BT4_CACHE"
ENV_URL_TEMPLATE = "CHESSDS_BT4_URL_TEMPLATE"
DEFAULT_BASE_URL = "https://huggingface.co/ChessDS"
DEFAULT_URL_TEMPLATE = "{base}/{repo}/resolve/{revision}/{file}"
TIMEOUT = 60  # seconds without data before a download is abandoned


@dataclass(frozen=True)
class ModelEntry:
    id: str
    aliases: tuple[str, ...]
    parameters: int
    weights: str  # file name; carries the artifact version
    config: str
    weights_sha256: str
    config_sha256: str
    description: str
    repo: str  # Hugging Face repository name
    revision: str = "v1"  # the repository tag the files are fetched from

    @property
    def files(self) -> tuple[tuple[str, str], ...]:
        return ((self.weights, self.weights_sha256), (self.config, self.config_sha256))


# The hashes are those of the files published on Hugging Face.
MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        id="BT4_FT_ChessDS_Dec_26",
        aliases=(),
        parameters=183_911_296,
        weights="BT4_FT_ChessDS_Dec_26.safetensors",
        config="BT4_FT_ChessDS_Dec_26.json",
        weights_sha256="f4e480550a0b56bc8aa435e01e28980133a251b5ced9197bc84735c9dfb5e636",
        config_sha256="9c6dd1a868ba8d4e28b422a6ea5392b017c2e3659c87d2e46c57f4b821e675bf",
        description="Leela BT4, fine-tuned by ChessDS: BT4-it332 fine-tuned on over-the-board "
        "human games, with both players' ratings",
        repo="BT4_FT_ChessDS_Dec_26",
    ),
)


def resolve(name: str) -> ModelEntry:
    """The registry entry for a model id or alias (case-insensitive)."""
    key = name.strip().lower()
    for entry in MODELS:
        if key == entry.id.lower() or key in (a.lower() for a in entry.aliases):
            return entry
    known = ", ".join(e.id for e in MODELS)
    raise KeyError(f"unknown model {name!r}; known models: {known}")


def _cache_root(override: str | Path | None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get(ENV_CACHE)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "chessds-chomp"


def file_url(entry: ModelEntry, name: str, base_url: str | None = None) -> str:
    """The download URL of one of the entry's files."""
    base = (base_url or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")
    template = os.environ.get(ENV_URL_TEMPLATE) or DEFAULT_URL_TEMPLATE
    return template.format(
        base=base, id=entry.id, repo=entry.repo, revision=entry.revision, file=name
    )


def _download(url: str, dest: Path, expected_sha256: str) -> None:
    """Download into a temporary file next to `dest` and move it into place only when its hash
    matches, so the cache never holds a partial or wrong file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=TIMEOUT) as response:
            shutil.copyfileobj(response, out, length=1 << 20)
        actual = sha256_file(tmp)
        if actual != expected_sha256:
            raise ValueError(f"{url} has sha256 {actual}, expected {expected_sha256}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def fetch(
    entry: ModelEntry,
    *,
    cache_dir: str | Path | None = None,
    base_url: str | None = None,
    local_files_only: bool = False,
) -> tuple[Path, Path]:
    """Make sure the entry's files are in the cache and return ``(weights_path, config_path)``.

    A cached file whose hash does not match the registry is downloaded again, or rejected with
    ``local_files_only``.
    """
    directory = _cache_root(cache_dir) / entry.id
    paths = []
    for name, sha in entry.files:
        dest = directory / name
        if not (dest.exists() and sha256_file(dest) == sha):
            if local_files_only:
                raise FileNotFoundError(f"{dest} is missing or corrupt and local_files_only is set")
            url = file_url(entry, name, base_url)
            print(f"downloading {url}", file=sys.stderr, flush=True)
            try:
                _download(url, dest, sha)
            except OSError as exc:  # includes URLError and timeouts
                raise RuntimeError(f"could not download {url}: {exc}") from exc
        paths.append(dest)
    return paths[0], paths[1]
