# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Leela BT4, fine-tuned by ChessDS: the Leela Chess Zero network BT4-it332, fine-tuned by ChessDS
to predict the move a human player will make, with both players' ratings as inputs. Its weights
are ``BT4_FT_ChessDS_Dec_26`` (https://huggingface.co/ChessDS/BT4_FT_ChessDS_Dec_26).

Quick start::

    from chessds_chomp.bt4 import FineTunedBT4

    model = FineTunedBT4.load()             # downloads, verifies and caches the weights
    pred = model.predict("e2e4 c7c5 g1f3 d7d6", white_elo=2700, black_elo=2650)
    print(pred.best, list(pred.moves.items())[:3])   # d2d4, then the three most probable moves

This subpackage also gives CHOMP Leela's input planes for stock BT4-it332 (:mod:`.encoding`).
Inference only. The Leela Chess Zero project did not make, review or endorse this fine-tune.
"""

from __future__ import annotations

import importlib

from .constants import DEFAULT_ELO
from .registry import MODELS, ModelEntry, resolve

# torch (and for the encoder, numpy and python-chess) are imported only when one of these names is
# first used.
_LAZY = {
    "FineTunedBT4": ".predictor",
    "Prediction": ".predictor",
    "LeelaHistory": ".encoding",
    "HumanPolicyNet": ".network",
    "planes_from_masks": ".network",
    "rating_features": ".network",
    "load_network": ".checkpoint",
}


def __getattr__(name: str):
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "DEFAULT_ELO",
    "FineTunedBT4",
    "MODELS",
    "HumanPolicyNet",
    "LeelaHistory",
    "ModelEntry",
    "Prediction",
    "load_network",
    "planes_from_masks",
    "rating_features",
    "resolve",
]
