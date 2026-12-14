# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Leela's classical 112-plane network input and 1858-move policy index.

Written for this package and checked against the planes and policy indices that lc0 v0.32.1
writes itself (see the tests). The chess rules come from python-chess.

    history = LeelaHistory()                 # a game from the standard start
    history.push(chess.Move.from_uci("e2e4"))
    masks, vals = history.planes()           # uint64[112], float32[112]; stack several positions
                                             # for network.planes_from_masks ([B, 112])
    moves, indices = history.legal()         # legal moves and their rows in the 1858-move policy

    history = LeelaHistory(fen)              # a position on its own: no earlier moves known

Input layout (every board as the side to move sees it, its own back rank at the bottom):
  13 planes for each of the last eight positions, newest first: the mover's P N B R Q K, the
  opponent's P N B R Q K, then a plane of ones if that position had occurred before;
  104-107 the mover's queenside and kingside castling rights, then the opponent's;
  108 ones if Black is to move; 109 the fifty-move counter; 110 zeros; 111 ones.
When fewer than eight positions are known and the oldest is not the starting position, the
oldest board is repeated, with a pawn that has just advanced two squares put back.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import chess
import numpy as np

PLANES = 112
FULL = (1 << 64) - 1  # a plane of ones
_PROMOTION = {chess.QUEEN: "q", chess.ROOK: "r", chess.BISHOP: "b"}  # a knight uses the plain move


def _policy_moves() -> list[str]:
    """The 1858 moves of the policy, from the mover's side: every queen-line or knight move
    by origin then destination square, then the 66 queen, rook and bishop promotions."""
    moves = []
    for origin in range(64):
        for target in range(64):
            df = abs(chess.square_file(target) - chess.square_file(origin))
            dr = abs(chess.square_rank(target) - chess.square_rank(origin))
            if target != origin and (df == 0 or dr == 0 or df == dr or {df, dr} == {1, 2}):
                moves.append(chess.SQUARE_NAMES[origin] + chess.SQUARE_NAMES[target])
    for origin in range(8):
        for target in (origin - 1, origin, origin + 1):
            if 0 <= target < 8:
                for piece in "qrb":
                    moves.append(f"{chess.FILE_NAMES[origin]}7{chess.FILE_NAMES[target]}8{piece}")
    assert len(moves) == 1858
    return moves


POLICY_MOVES = _policy_moves()
POLICY_INDEX = {move: i for i, move in enumerate(POLICY_MOVES)}


def policy_index(board: chess.Board, move: chess.Move) -> int:
    """Row of `move` in the 1858-move policy for the side to move on `board`."""
    origin, target = move.from_square, move.to_square
    if board.is_castling(move):  # the policy writes castling as the king moving onto its rook
        rook_file = 7 if chess.square_file(target) > chess.square_file(origin) else 0
        target = chess.square(rook_file, chess.square_rank(origin))
    if board.turn == chess.BLACK:  # the policy is seen from the mover's side
        origin, target = chess.square_mirror(origin), chess.square_mirror(target)
    name = chess.SQUARE_NAMES[origin] + chess.SQUARE_NAMES[target]
    return POLICY_INDEX[name + _PROMOTION.get(move.promotion, "")]


def _pieces(board: chess.Board) -> tuple[int, ...]:
    """White's, then Black's, pawns, knights, bishops, rooks, queens and king, as bitboards."""
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    return tuple(k & white for k in kinds) + tuple(k & black for k in kinds)


_START_PIECES = _pieces(chess.Board())


@dataclass(frozen=True, slots=True)
class _Position:
    """What the input keeps of one position of the game."""

    pieces: tuple[int, ...]
    turn: chess.Color
    castling: tuple[bool, bool, bool, bool]  # White O-O, White O-O-O, Black O-O, Black O-O-O
    ep_file: int | None  # file of a pawn that has just advanced two squares, as Leela marks it
    rule50: int
    repetitions: int  # earlier occurrences, counted as Leela counts them

    @property
    def key(self) -> tuple:
        return self.pieces, self.turn, self.castling, self.ep_file

    @property
    def is_start(self) -> bool:
        return (
            self.turn == chess.WHITE
            and self.ep_file is None
            and all(self.castling)
            and self.pieces == _START_PIECES
        )


class LeelaHistory:
    """The positions of one game, from the standard start or from a FEN, with Leela's view of
    repetitions. ``board`` is the current position; change it only through :meth:`push`."""

    def __init__(self, fen: str = chess.STARTING_FEN):
        self.board = chess.Board(fen)
        # python-chess accepts any FEN; reject positions that cannot occur, such as castling
        # rights without the king and rook in place or an en passant square without its pawn.
        if not self.board.is_valid():
            raise ValueError(f"invalid position {fen!r}")
        ep = self.board.ep_square  # the FEN's en passant field, as written
        self._positions: list[_Position] = []
        self._positions.append(self._capture(None if ep is None else chess.square_file(ep)))

    @classmethod
    def from_moves(
        cls, moves: Iterable[str | chess.Move], fen: str = chess.STARTING_FEN
    ) -> LeelaHistory:
        """The game from `fen` (default: the standard start) after `moves`, UCI strings or
        python-chess moves."""
        history = cls(fen)
        for move in moves:
            history.push(chess.Move.from_uci(move) if isinstance(move, str) else move)
        return history

    def __len__(self) -> int:
        """The number of positions known: one more than the number of moves."""
        return len(self._positions)

    def _capture(self, ep_file: int | None) -> _Position:
        board = self.board
        pieces = _pieces(board)
        castling = (
            board.has_kingside_castling_rights(chess.WHITE),
            board.has_queenside_castling_rights(chess.WHITE),
            board.has_kingside_castling_rights(chess.BLACK),
            board.has_queenside_castling_rights(chess.BLACK),
        )
        key = (pieces, board.turn, castling, ep_file)
        # Earlier occurrences, counted the way Leela does: positions with the same side to move
        # (two, four, ... plies back), no further back than the last capture or pawn move.
        repetitions = 0
        if board.halfmove_clock >= 4:
            for i in range(len(self._positions) - 2, -1, -2):
                earlier = self._positions[i]
                if earlier.key == key:
                    repetitions = 1 + earlier.repetitions
                    break
                if earlier.rule50 < 2:
                    break
        return _Position(pieces, board.turn, castling, ep_file, board.halfmove_clock, repetitions)

    def push(self, move: chess.Move) -> None:
        """Play a legal move; an illegal one raises ``ValueError``."""
        board = self.board
        if not board.is_legal(move):
            raise ValueError(f"illegal move {move.uci()} in {board.fen()}")
        double = (
            board.piece_type_at(move.from_square) == chess.PAWN
            and abs(move.to_square - move.from_square) == 16
        )
        board.push(move)
        # Leela marks a two-square pawn advance only when an enemy pawn stands beside it.
        ep_file = (
            chess.square_file(move.to_square)
            if double and board.has_pseudo_legal_en_passant()
            else None
        )
        self._positions.append(self._capture(ep_file))

    def planes(self) -> tuple[np.ndarray, np.ndarray]:
        """The network input as ``(masks uint64[112], vals float32[112])``: each plane is the bits
        of its mask times its value (see :func:`chessds_chomp.bt4.network.planes_from_masks`)."""
        current = self._positions[-1]
        black = current.turn == chess.BLACK
        masks = [0] * PLANES
        vals = np.ones(PLANES, dtype=np.float32)
        at = len(self._positions) - 1
        for step in range(8):
            pos = self._positions[max(at, 0)]
            if at < 0 and pos.is_start:
                break
            base = 13 * step
            white, dark = pos.pieces[:6], pos.pieces[6:]
            ours, theirs = (dark, white) if black else (white, dark)
            for j in range(6):
                masks[base + j] = chess.flip_vertical(ours[j]) if black else ours[j]
                masks[base + 6 + j] = chess.flip_vertical(theirs[j]) if black else theirs[j]
            if pos.repetitions >= 1:
                masks[base + 12] = FULL
            if at < 0 and pos.ep_file is not None:  # put the two-square pawn back
                f = pos.ep_file  # the pawn belongs to the side that was not to move at `pos`
                if pos.turn == current.turn:  # the opponent's pawn: back from its fourth rank
                    masks[base + 6] += (1 << (48 + f)) - (1 << (32 + f))
                else:  # the mover's own pawn
                    masks[base] += (1 << (8 + f)) - (1 << (24 + f))
            at -= 1
        wk, wq, bk, bq = current.castling
        rights = (bq, bk, wq, wk) if black else (wq, wk, bq, bk)
        for j, right in enumerate(rights):
            if right:
                masks[104 + j] = FULL
        if black:
            masks[108] = FULL
        masks[109] = FULL
        vals[109] = current.rule50
        masks[111] = FULL
        return np.asarray(masks, dtype=np.uint64), vals

    def legal(self) -> tuple[list[chess.Move], np.ndarray]:
        """The legal moves and their rows in the 1858-move policy."""
        moves = list(self.board.legal_moves)
        return moves, np.asarray([policy_index(self.board, m) for m in moves], dtype=np.int64)
