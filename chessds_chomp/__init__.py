# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""ChessDS CHOMP (Chess Human Outcome and Move Prediction): the release move model and the release result model behind
one UCI engine.

The contract between the modules, which every part follows:

Positions and games
    A game is a starting FEN (normally the standard start) plus the UCI moves played so far
    (python-chess spelling, castling as e1g1). Ply 0 is the starting position. The current
    position is the one after the last move; the model predicts its next move and its result.

``stockfish.py``: one position's search at the training settings
    ``search(board) -> dict`` returns exactly the per-position record that ChessDS's training
    worker stored (depths 1, 2 and 3; depth 10 on every legal move; depth 12 with five lines and
    3,000,000 nodes; one deep line at depth 20, 24 or 28 with 10,000,000 nodes):
    keys ``eval_cp_d1..3``, ``pv_d1..3``, ``legal_evals_d10`` (JSON, the release depth-10 rule
    ``sf18-d10-flat-mate-missing-no-reply-v1``), ``eval_cp_1..5`` / ``eval_mate_1..5``,
    ``pv_1..5``, ``eval_spread``, ``eval_cp_deep`` / ``eval_mate_deep``, ``pv_deep``,
    ``eval_depth_deep``; scores from the side to move, as stored. Stockfish 18, Threads 1,
    Hash 256 MB, ``ucinewgame`` once per game, positions searched in game order with the hash
    kept (``GameAnalysis`` in ``analysis.py``).

``networks.py``: the four networks, one call per position
    DSC-315M (history, real ratings), the tuned network (Leela BT4, fine-tuned by ChessDS),
    stock Leela BT4-it332 and the v12 policy network. Each returns its raw outputs for the
    position (move probabilities keyed by UCI move, value or WDL heads); the input builders apply
    training's rounding.

``move_inputs.py``: ``build_move_inputs(...) -> pandas.DataFrame``
    One row per legal move of the current position, columns in the release move model's
    (``models/release122a``) ``config.json`` order, float32, NaN where training had NaN.

``result_inputs.py``: ``build_result_inputs(...) -> pandas.DataFrame``
    One row, columns in the release result model's (R3, ``models/r3``) ``config.json`` order.

``models.py``: scoring
    Move model: stage-1 raw + stage-2 raw score per legal move, softmax over the legal moves.
    Result model: LightGBM multiclass, order [black, draw, white].

``pipeline.py``: one prediction
    The searches, the network outputs, both models' inputs and both models for the position
    after a game's moves, with the current game's searches and network outputs kept by ply.

``uci.py``: the UCI front end.
"""

__version__ = "1.1"

# Used by the UCI handshake before importing any model libraries.
GAME_SPEEDS = ("classical", "rapid", "blitz")
DEFAULT_GAME_SPEED = "classical"


def lite_data(data_dir) -> bool:
    """Identify a Lite download before importing the neural networks."""
    from pathlib import Path

    if not data_dir:
        return False
    folder = Path(data_dir) / "networks"
    lite = (folder / "dsc-23m-v1.safetensors").is_file()
    if lite and (folder / "dsc-315m-v1.safetensors").exists():
        raise ValueError("mixed CHOMP and CHOMP Lite data. Extract each into its own folder")
    return lite


def check_game_speed(value: str) -> None:
    if value not in GAME_SPEEDS:
        raise ValueError(f"game_speed must be one of {GAME_SPEEDS}, got {value!r}")
