# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading the weights file: safetensors with the model's identity and the base network's notice
in its header.

The header metadata (``__metadata__``) carries ``format``, ``model_id``, ``encoding_version``,
``licence``, the base network's file name, source URL and SHA-256, and a short notice, so the
credit travels with every copy of the file. Loading never unpickles.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .hashing import sha256_file
from .network import HumanPolicyNet

FORMAT = "chessds-bt4-ft-v1"
ENCODING_VERSION = "lc0-classical-112-v1"
REQUIRED = ("format", "model_id", "encoding_version")


def read_metadata(weights_path: str | Path) -> dict:
    """The header metadata of a weights file; ``ValueError`` if it is not in this format."""
    with safe_open(str(weights_path), framework="pt") as f:
        meta = f.metadata() or {}
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"{weights_path} is not a {FORMAT} file: its metadata lacks {missing}")
    if meta["format"] != FORMAT:
        raise ValueError(f"unsupported weights format {meta['format']!r}; expected {FORMAT}")
    if meta["encoding_version"] != ENCODING_VERSION:
        raise ValueError(f"unsupported encoding version {meta['encoding_version']!r}")
    return meta


def load_network(
    weights_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    expected_sha256: str | None = None,
) -> tuple[HumanPolicyNet, dict]:
    """Build the network from a weights file and return it in eval mode with its metadata.

    With ``expected_sha256`` the file is checked first; a mismatch raises ``ValueError``."""
    weights_path = Path(weights_path)
    if expected_sha256:
        actual = sha256_file(weights_path)
        if actual != expected_sha256:
            raise ValueError(
                f"{weights_path} is corrupt or not the expected file: "
                f"sha256 {actual} != {expected_sha256}"
            )
    meta = read_metadata(weights_path)
    with torch.device("meta"):  # no memory for weights that the file replaces at once
        net = HumanPolicyNet()
    net.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True, assign=True)
    net.to(device)
    net.eval()
    if next(net.parameters()).dtype == torch.float16:
        from .packed import lite_leela

        net = lite_leela(net)
    return net, meta
