# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move probabilities for a position, from its game record or from a FEN.

    from chessds_chomp.bt4 import FineTunedBT4

    model = FineTunedBT4.load()            # downloads, verifies and caches the weights
    pred = model.predict("e2e4 c7c5 g1f3 d7d6", white_elo=2700, black_elo=2650)
    pred.best                              # "d2d4"
    list(pred.moves.items())[:2]           # [("d2d4", 0.78...), ("f1b5", 0.16...)]

Give the moves played so far when you have them (``moves``: UCI, a list or a space-separated
string, from ``fen`` or the standard start): the network then sees up to 7 previous positions, as
in training. A FEN alone (``fen`` without ``moves``) gives it none and is less accurate. A
python-chess ``Board`` can be passed as ``board``; its move stack supplies the moves. An omitted
rating is 2578.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np
import torch

from .checkpoint import load_network
from .constants import DEFAULT_ELO
from .encoding import LeelaHistory
from .network import planes_from_masks, rating_features
from .registry import fetch, resolve

MAX_HISTORY = 7  # previous positions the network reads


@dataclass
class Prediction:
    """Legal moves (UCI) with their probabilities, most probable first."""

    moves: dict[str, float] = field(default_factory=dict)
    fen: str = ""
    history_positions: int = 0  # previous positions the network saw (0 to 7)

    @property
    def best(self) -> str | None:
        return next(iter(self.moves), None)


def _rating(elo: float | None) -> float:
    if elo is None:
        return DEFAULT_ELO
    value = float(elo)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"a rating must be a positive number or None, not {elo!r}")
    return value


def _prepare(
    moves: str | Sequence[str | chess.Move] | None = None,
    fen: str | None = None,
    board: chess.Board | None = None,
    white_elo: float | None = None,
    black_elo: float | None = None,
) -> tuple[LeelaHistory, tuple[float, float]]:
    """The position's history and the (mover, opponent) ratings, from :meth:`FineTunedBT4.predict`'s
    arguments."""
    if board is not None:
        if moves is not None or fen is not None:
            raise ValueError("pass board alone, or moves and/or fen")
        if board.uci_variant != "chess" or board.chess960:
            raise ValueError("only standard chess is supported")
        # en_passant="fen" keeps the starting FEN's en passant square as written, as fen= does
        moves, fen = board.move_stack, board.root().fen(en_passant="fen")
    if moves is None:
        moves = ()
    elif isinstance(moves, str):
        moves = moves.split()
    history = LeelaHistory.from_moves(moves, chess.STARTING_FEN if fen is None else fen)
    white, black = _rating(white_elo), _rating(black_elo)
    ratings = (white, black) if history.board.turn == chess.WHITE else (black, white)
    return history, ratings


class FineTunedBT4:
    """The network with its input encoder; :meth:`predict` gives move probabilities.

    ``metadata`` is the weights file's header (identity, licence and the base network's notice);
    ``config`` is the published configuration next to it, when there is one."""

    def __init__(
        self, net: torch.nn.Module, metadata: dict, device: torch.device, config: dict | None = None
    ) -> None:
        self.net = net
        self.metadata = metadata
        self.config = config or {}
        self.device = device

    @classmethod
    def load(
        cls,
        name_or_path: str | Path = "BT4_FT_ChessDS_Dec_26",
        *,
        device: str | torch.device = "cpu",
        cache_dir: str | Path | None = None,
        base_url: str | None = None,
        local_files_only: bool = False,
    ) -> FineTunedBT4:
        """Load a published model by id or alias, downloading it into the cache the first time,
        or a local weights file."""
        path = Path(name_or_path)
        if path.is_file() or path.suffix == ".safetensors":
            if not path.is_file():
                raise FileNotFoundError(path)
            weights, config = path, path.with_suffix(".json")
        else:
            weights, config = fetch(
                resolve(str(name_or_path)),
                cache_dir=cache_dir,
                base_url=base_url,
                local_files_only=local_files_only,
            )
        device = torch.device(device)
        net, metadata = load_network(weights, device)
        config_dict = json.loads(config.read_text()) if config.is_file() else None
        return cls(net, metadata, device, config_dict)

    @property
    def model_id(self) -> str:
        return self.metadata.get("model_id", "")

    def predict(
        self,
        moves: str | Sequence[str | chess.Move] | None = None,
        *,
        fen: str | None = None,
        board: chess.Board | None = None,
        white_elo: float | None = None,
        black_elo: float | None = None,
    ) -> Prediction:
        """The probability of every legal move in one position.

        ``moves``: the moves played so far, from ``fen`` or the standard start. ``fen`` alone: a
        position with no earlier moves known. ``board``: a python-chess board, in place of both.
        ``white_elo``, ``black_elo``: the players' ratings; ``None`` means 2578.
        """
        return self.predict_batch(
            [dict(moves=moves, fen=fen, board=board, white_elo=white_elo, black_elo=black_elo)]
        )[0]

    def predict_batch(self, items: Sequence[dict]) -> list[Prediction]:
        """:meth:`predict` for several positions in one forward pass; each item is a dictionary
        of its keyword arguments."""
        prepared = [_prepare(**item) for item in items]
        if not prepared:
            return []
        masks, vals, legal, out = [], [], [], []
        for history, _ in prepared:
            moves, indices = history.legal()
            if not moves:
                raise ValueError(f"no legal move in {history.board.fen()}")
            m, v = history.planes()
            masks.append(m)
            vals.append(v)
            legal.append((moves, indices))
            history_positions = min(len(history) - 1, MAX_HISTORY)
            out.append(Prediction(fen=history.board.fen(), history_positions=history_positions))
        ratings = np.asarray([r for _, r in prepared], dtype=np.float32)
        x = torch.from_numpy(planes_from_masks(np.stack(masks), np.stack(vals))).to(self.device)
        r = torch.from_numpy(rating_features(ratings[:, 0], ratings[:, 1])).to(self.device)
        with torch.inference_mode():
            logits = self.net(x, r).float().cpu().numpy()
        for pred, row, (moves, indices) in zip(out, logits, legal, strict=True):
            z = row[indices].astype(np.float64)
            p = np.exp(z - z.max())
            p /= p.sum()
            order = np.argsort(-p, kind="stable")
            pred.moves = {moves[i].uci(): float(p[i]) for i in order}
        return out
