# From chessds-dsc 1 (https://github.com/ChessDS/chessds-dsc); docstring and comments adapted.
# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""ChessDS DSC inference code, as CHOMP runs it: the DSC network, its weights format, its input
encoding and its predictor.

These modules are those of the chessds-dsc package, version 1 (GPL-3.0-or-later,
https://github.com/ChessDS/chessds-dsc), so that installing CHOMP needs no other ChessDS package.
Each one is unchanged but for its first line; chessds-dsc's UCI front end, command-line tools and
move sampling are not included. CHOMP loads DSC-315M with :func:`load_model` and runs it through
:class:`DSC` and :class:`PositionInput` (see ``chessds_chomp.networks``)::

    import chess
    from chessds_chomp.dsc import DSC

    model = DSC.load("dsc-315m")             # downloads and caches the weights
    board = chess.Board()
    board.push_san("e4"); board.push_san("c5")
    pred = model.predict(board, white_elo=2650, black_elo=2600)
    print(pred.moves)                           # {"g1f3": 0.62, "b1c3": 0.14, ...}
"""

from __future__ import annotations

import importlib

from .constants import DEFAULT_ELO
from .registry import MODELS, ModelEntry, resolve

__version__ = "1"  # the chessds-dsc release these modules come from

# torch is imported only when one of these names is first used.
_LAZY = {
    "load_model": ".checkpoint",
    "save_model": ".checkpoint",
    "DSCConfig": ".model",
    "DSCModel": ".model",
    "DSC": ".predictor",
    "WDL": ".predictor",
    "PositionInput": ".predictor",
    "Prediction": ".predictor",
    "ResolvedInputs": ".predictor",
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
    "DSC",
    "DSCConfig",
    "DSCModel",
    "MODELS",
    "ModelEntry",
    "PositionInput",
    "Prediction",
    "ResolvedInputs",
    "WDL",
    "__version__",
    "load_model",
    "resolve",
    "save_model",
]
