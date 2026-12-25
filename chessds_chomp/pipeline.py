# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""One prediction: the Stockfish searches, the four networks, both models' inputs and both
models, for the position after a game's moves.

``Pipeline(data_dir).predict(start_fen, moves, white_elo, black_elo, mode=..., game_speed=...)`` returns the move
model's probability for every legal move and the result model's forecast. The searches and the
network outputs of the current game are kept by ply, so following a game move by move costs one
new position per move (in ``exact`` mode the first call searches every earlier position in order,
as training did; in ``fast`` mode only the positions the two models read).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess

from . import DEFAULT_GAME_SPEED, check_game_speed
from .analysis import GameAnalysis
from .models import BlitzCorrections, MoveModel, ResultModel
from .move_inputs import PositionNets, build_move_inputs, load_opening_index
from .networks import Game, NetworkSet
from .result_inputs import ResultNetworks, ResultTables, build_result_inputs
from .stockfish import Stockfish

ENV_DATA_DIR = "CHESSDS_ENGINE_DATA"
LAGS = 5  # the result model reads the depth-12 first line of up to five earlier positions


def default_data_dir() -> Path:
    env = os.environ.get(ENV_DATA_DIR)
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


def finished_result(board: chess.Board) -> tuple[float, float, float] | None:
    """The result of a finished game as (white win, draw, black win), or None while it goes on.
    Checkmate, and the draws that end a game without a claim: stalemate, insufficient material,
    the 75-move rule and fivefold repetition (read from the board's move stack)."""
    if board.is_checkmate():
        return (0.0, 0.0, 1.0) if board.turn == chess.WHITE else (1.0, 0.0, 0.0)
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_seventyfive_moves()
        or board.is_fivefold_repetition()
    ):
        return (0.0, 1.0, 0.0)
    return None


@dataclass
class Prediction:
    move_probs: dict[str, float]  # every legal move, most probable first
    wdl_white: tuple[float, float, float]  # (white win, draw, black win)
    wdl_mover: tuple[float, float, float]  # (win, draw, loss) of the side to move
    seconds: dict[str, float] = field(default_factory=dict)
    blitz_specialist: bool = False


class Pipeline:
    def __init__(
        self, data_dir: str | Path | None = None, stockfish_path: str | None = None
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.nets = NetworkSet(self.data_dir)
        self.move_model = MoveModel.load(self.data_dir / "models" / "release122a")
        self.result_model = ResultModel.load(self.data_dir / "models" / "r3")
        self._blitz: BlitzCorrections | None = None
        self.book = load_opening_index(self.data_dir / "tables" / "opening_index")
        self.tables = ResultTables.load(self.data_dir / "tables")
        self.stockfish = Stockfish(stockfish_path)
        self.analysis: GameAnalysis | None = None
        self._net_cache: dict[tuple, object] = {}  # includes ratings and speed where applicable

    def new_game(self) -> None:
        self.analysis = None
        self._net_cache.clear()

    def close(self) -> None:
        self.stockfish.close()

    # -- one game's state -----------------------------------------------------------------------
    def _game_analysis(self, start_fen: str, moves: list[str], mode: str) -> GameAnalysis:
        a = self.analysis
        start = chess.Board(start_fen).fen()
        same_game = (
            a is not None
            and a.mode == mode
            and a.start_fen == start
            and tuple(moves[: len(a.moves)]) == a.moves[: len(moves)]
        )
        if same_game:
            a.update(moves, search=False)
        else:
            self._net_cache.clear()
            a = GameAnalysis(
                moves,
                start_fen,
                mode=mode,
                stockfish=self.stockfish,
                search=False,
                fast_hash="window",
            )
            self.analysis = a
        a.analyse()
        return a

    def _net(self, name: str, game: Game, *args: float | str):
        key = (game.start_fen, game.moves, name, args)
        if key not in self._net_cache:
            self._net_cache[key] = getattr(self.nets, name)(game, *args)
        return self._net_cache[key]

    # -- prediction -----------------------------------------------------------------------------
    def predict(
        self,
        start_fen: str,
        moves: list[str],
        white_elo: float,
        black_elo: float,
        *,
        mode: str = "fast",
        game_speed: str = DEFAULT_GAME_SPEED,
    ) -> Prediction:
        check_game_speed(game_speed)
        corrections = None
        if game_speed == "blitz":
            folder = self.data_dir / "models" / "blitz"
            if self._blitz is None and folder.exists():
                self._blitz = BlitzCorrections.load(folder, self.move_model, self.result_model)
            corrections = self._blitz
        t = {"start": time.perf_counter()}
        analysis = self._game_analysis(start_fen, list(moves), mode)
        t["stockfish"] = time.perf_counter()
        n = len(moves)
        game = Game(tuple(moves), start_fen)
        prev = Game(tuple(moves[:-1]), start_fen) if n else None
        w, b = float(white_elo), float(black_elo)

        board = game.board()
        has_moves = any(True for _ in board.legal_moves)
        dsc = self._net("dsc315", game, w, b, game_speed) if has_moves else None
        move_nets = {}
        if has_moves:
            move_nets[n] = PositionNets(dsc315=dsc, tuned=self._net("tuned", game, w, b))
        if prev is not None:
            move_nets[n - 1] = PositionNets(
                dsc315=self._net("dsc315", prev, w, b, game_speed),
                tuned=self._net("tuned", prev, w, b),
            )
        result_nets = ResultNetworks(
            dsc=dsc,
            leela=self._net("stock_leela", game) if has_moves else None,
            leela_prev=self._net("stock_leela", prev) if prev is not None else None,
            policy=self._net("v12_policy", game),
            policy_prev=self._net("v12_policy", prev) if prev is not None else None,
        )
        t["networks"] = time.perf_counter()

        searches = {p: analysis.full(p) for p in (n, n - 1) if p >= 0 and analysis.has_full(p)}
        for p in range(max(0, n - LAGS), n - 1):
            searches.setdefault(p, analysis.full(p) if analysis.has_full(p) else analysis.d12(p))

        move_probs: dict[str, float] = {}
        if has_moves:
            frame = build_move_inputs(game, searches, move_nets, w, b, self.book)
            probs = self.move_model.probabilities(
                frame, correction=corrections.move if corrections else None
            )
            move_probs = dict(sorted(probs.items(), key=lambda kv: -kv[1]))
        result = self.result_model.score(
            build_result_inputs(game, searches, result_nets, w, b, self.tables, game_speed=game_speed),
            correction=corrections.result if corrections else None,
        ).iloc[0]
        t["models"] = time.perf_counter()

        wdl_white = (float(result["p_white"]), float(result["p_draw"]), float(result["p_black"]))
        # A finished game has a known result, as chessds.com reports it.
        known = finished_result(board)
        if known is not None:
            wdl_white = known
        if board.turn == chess.WHITE:
            wdl_mover = wdl_white
        else:
            wdl_mover = (wdl_white[2], wdl_white[1], wdl_white[0])
        seconds = {
            "stockfish": t["stockfish"] - t["start"],
            "networks": t["networks"] - t["stockfish"],
            "models": t["models"] - t["networks"],
        }
        return Prediction(move_probs, wdl_white, wdl_mover, seconds, blitz_specialist=corrections is not None)
