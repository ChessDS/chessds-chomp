# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stockfish analysis of one game, cached by ply.

A game is a starting FEN plus the UCI moves played; ply 0 is the starting position and the
current position is ply ``len(moves)``. Two modes:

``exact``
    As training searched: ``ucinewgame``, then every position from ply 0 in game order on one
    engine whose hash is kept (``stockfish.Stockfish.search``). A position's record depends on the
    searches before it, so this is the mode whose records equal training's. It needs an engine of
    its own. When the game is extended, only the new positions are searched. When the moves
    change before the last searched position (a takeback, a different line), the engine's hash
    holds searches of positions no longer in the game: the analysis starts a new game on the
    engine and searches again from ply 0 (positions that did not change are searched again only to
    rebuild the hash; their records must come out unchanged, and :attr:`replay_mismatches` counts
    any that did not).

``fast``
    Only what the input builders read for the current position: the current and the previous
    position in full, and the depth-12 five-line search alone on the four positions before those.
    ``fast_hash`` says how:

    ``"cold"`` (default) -- each search after its own ``ucinewgame``, so a record depends only on
    its position and is kept when the game moves on.

    ``"window"`` -- the same searches, after one ``ucinewgame``, in game order on one hash. When
    the game then moves on by 1 to ``fast_extend_max`` plies (default :data:`FAST_EXTEND_MAX`,
    12), every new position is searched in full, in game order, on that hash, with no
    ``ucinewgame``: a game followed from its start, one ply or a few plies at a time (a GUI that
    asks only on the engine's own moves), is searched exactly as exact mode searches it. The
    window restarts only when the game changes (a takeback, a different game) or the jump is
    larger. Same cost as cold, closer to training.

    Neither equals training, which searched each position with everything the game's earlier
    searches left in the engine (hash and search statistics). Measured on an 80-position training
    game, absolute differences from training in centipawns, median / 90th percentile: depth-12
    best line 12.5 / 35.8 cold and 6.0 / 18.9 window; deep search 7 / 32 cold and 7 / 19 window;
    depth-10 move scores 16 / 50 cold and 14 / 47 window. Only exact mode reproduces training
    (every value, three games).

``full(ply)`` returns a position's full record (every training key, see ``stockfish``);
``d12(ply)`` its depth-12 part (``stockfish.D12_KEYS``), from the full record where there is one.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

import chess

from .stockfish import D12_KEYS, Stockfish

STANDARD_START = chess.STARTING_FEN
MODES = ("exact", "fast")
FAST_HASH = ("cold", "window")
FAST_EXTEND_MAX = 12  # window mode: a forward jump of up to this many plies extends the window
FAST_FULL = 2  # the current and the previous position in full
FAST_D12 = 4  # then the depth-12 search on the four positions before those


def _moves_tuple(moves: Iterable[str | chess.Move]) -> tuple[str, ...]:
    return tuple(m.uci() if isinstance(m, chess.Move) else str(m) for m in moves)


class GameAnalysis:
    """Stockfish records of one game's positions, keyed by ply."""

    def __init__(
        self,
        moves: Iterable[str | chess.Move] = (),
        start_fen: str = STANDARD_START,
        *,
        mode: str = "exact",
        fast_hash: str = "cold",
        fast_extend_max: int = FAST_EXTEND_MAX,
        stockfish: Stockfish | None = None,
        path: str | os.PathLike | None = None,
        search: bool = True,
    ) -> None:
        """``stockfish``: an engine to use (the caller owns it; in exact mode and in fast mode with
        ``fast_hash="window"`` nothing else may search on it while this game is analysed).
        Otherwise one is started from ``path`` (see ``stockfish.stockfish_path``) and stopped by
        :meth:`close`. With ``search`` the positions the mode needs are searched at once."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if fast_hash not in FAST_HASH:
            raise ValueError(f"fast_hash must be one of {FAST_HASH}, got {fast_hash!r}")
        if int(fast_extend_max) < 1:
            raise ValueError("fast_extend_max must be at least 1")
        self.mode = mode
        self.fast_hash = fast_hash
        self.fast_extend_max = int(fast_extend_max)
        self.start_fen = chess.Board(start_fen).fen()
        self._owns_engine = stockfish is None
        self.engine = stockfish if stockfish is not None else Stockfish(path)
        self._moves: tuple[str, ...] = ()
        self._boards: list[chess.Board] = [chess.Board(self.start_fen)]
        self._full: dict[int, dict[str, Any]] = {}
        self._d12: dict[int, dict[str, Any]] = {}
        # exact mode: plies searched on the engine since its last ucinewgame, in order
        self._sequence: list[int] = []
        self._stale_hash = True  # the engine's hash is not this game's (no ucinewgame yet)
        self.replay_mismatches = 0
        self.seconds: dict[int, dict[str, float]] = {}  # per ply, the last search's phase times
        self.update(moves, search=search)

    # ── the game ────────────────────────────────────────────────────────────

    @property
    def moves(self) -> tuple[str, ...]:
        return self._moves

    @property
    def ply(self) -> int:
        """The current position's ply."""
        return len(self._moves)

    def board(self, ply: int | None = None) -> chess.Board:
        """A copy of the board at ``ply`` (default: the current position) with its move stack."""
        return self._boards[self.ply if ply is None else ply].copy()

    def fen(self, ply: int | None = None) -> str:
        return self._boards[self.ply if ply is None else ply].fen()

    def update(self, moves: Iterable[str | chess.Move], *, search: bool = True) -> int:
        """Set the game's moves. Records of the positions that did not change are kept. Returns the
        number of positions searched (0 with ``search=False``)."""
        new = _moves_tuple(moves)
        common = 0
        for a, b in zip(self._moves, new, strict=False):
            if a != b:
                break
            common += 1
        # positions 0..common are unchanged; rebuild the boards past them
        boards = self._boards[: common + 1]
        board = boards[-1].copy()
        for uci in new[common:]:
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                raise ValueError(f"illegal move {uci} in {board.fen()}")
            board.push(move)
            boards.append(board.copy())
        self._boards = boards
        self._moves = new
        for cache in (self._full, self._d12, self.seconds):
            for p in [p for p in cache if p > common]:
                del cache[p]
        if any(p > common for p in self._sequence):
            self._stale_hash = True  # searches of positions that left the game
        return self.analyse() if search else 0

    def push(self, move: str | chess.Move, *, search: bool = True) -> int:
        """Extend the game by one move."""
        return self.update(self._moves + _moves_tuple([move]), search=search)

    # ── searching ───────────────────────────────────────────────────────────

    def needed(self) -> tuple[list[int], list[int]]:
        """(plies needing a full record, plies needing the depth-12 search) for the current
        position in this mode."""
        n = self.ply
        if self.mode == "exact":
            return list(range(n + 1)), []
        full = [p for p in range(n - FAST_FULL + 1, n + 1) if p >= 0]
        d12 = [p for p in range(n - FAST_FULL - FAST_D12 + 1, n - FAST_FULL + 1) if p >= 0]
        return full, d12

    def analyse(self) -> int:
        """Search what the current position needs; returns the number of positions searched."""
        return self._analyse_exact() if self.mode == "exact" else self._analyse_fast()

    def _search_full(self, ply: int) -> dict[str, Any]:
        record = self.engine.search(self._boards[ply])
        self.seconds[ply] = dict(self.engine.last_seconds)
        return record

    def _analyse_exact(self) -> int:
        n = self.ply
        missing = [p for p in range(n + 1) if p not in self._full]
        if not missing:
            return 0  # e.g. a takeback: every record is already held
        searched = 0
        if self._stale_hash or self._sequence != list(range(missing[0])):
            # the hash must be exactly the one left by plies 0..k-1 searched in order
            self.engine.new_game()
            self._sequence = []
            self._stale_hash = False
        for ply in range(len(self._sequence), n + 1):
            record = self._search_full(ply)
            searched += 1
            self._sequence.append(ply)
            old = self._full.get(ply)
            if old is not None and _differs(old, record):
                self.replay_mismatches += 1
            self._full[ply] = record
        return searched

    def _analyse_fast(self) -> int:
        if self.fast_hash == "window":
            return self._analyse_window()
        full, d12 = self.needed()
        searched = 0
        for ply in sorted(set(full) | set(d12)):
            if ply in full and ply not in self._full:
                self.engine.new_game()
                self._full[ply] = self._search_full(ply)
                searched += 1
            elif ply in d12 and ply not in self._full and ply not in self._d12:
                self.engine.new_game()
                self._d12[ply] = self.engine.search_d12(self._boards[ply])
                self.seconds[ply] = dict(self.engine.last_seconds)
                searched += 1
        # the engine's hash now holds fast searches, never an exact sequence
        self._stale_hash = True
        self._sequence = []
        return searched

    def _analyse_window(self) -> int:
        n = self.ply
        full, d12 = self.needed()
        missing = [p for p in full if p not in self._full] + [
            p for p in d12 if p not in self._full and p not in self._d12
        ]
        if not missing:
            return 0
        last = self._sequence[-1] if self._sequence else None
        if not self._stale_hash and last is not None and 1 <= n - last <= self.fast_extend_max:
            # The game moved on by up to fast_extend_max plies: search every new position in full,
            # in game order, on the window's hash, as training continued (no ucinewgame). The
            # window and its extensions are contiguous, so every earlier ply needed has a record.
            for p in range(last + 1, n + 1):
                self._full[p] = self._search_full(p)
                self._sequence.append(p)
            return n - last
        self.engine.new_game()
        self._sequence = []
        self._stale_hash = False
        for p in d12:
            self._full.pop(p, None)  # its depth-12 part now comes from this window's search
            self._d12[p] = self.engine.search_d12(self._boards[p])
            self.seconds[p] = dict(self.engine.last_seconds)
            self._sequence.append(p)
        for p in full:
            self._full[p] = self._search_full(p)
            self._sequence.append(p)
        return len(d12) + len(full)

    # ── results ─────────────────────────────────────────────────────────────

    def full(self, ply: int | None = None) -> dict[str, Any]:
        """The full record of ``ply`` (default: the current position); KeyError if the mode did
        not search it in full."""
        return self._full[self.ply if ply is None else ply]

    def d12(self, ply: int) -> dict[str, Any]:
        """The depth-12 part of ``ply``'s analysis: from its full record when it has one, else from
        its own depth-12 search; KeyError if neither was run."""
        if ply in self._full:
            record = self._full[ply]
            return {k: record[k] for k in D12_KEYS}
        return self._d12[ply]

    def records(self) -> dict[int, dict[str, Any]]:
        """Every full record held, by ply."""
        return dict(sorted(self._full.items()))

    def has_full(self, ply: int) -> bool:
        return ply in self._full

    # ── lifetime ────────────────────────────────────────────────────────────

    def close(self) -> None:
        if self._owns_engine:
            self.engine.close()

    def __enter__(self) -> GameAnalysis:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _differs(a: dict[str, Any], b: dict[str, Any]) -> bool:
    from .stockfish import records_equal

    return bool(records_equal(a, b))


def analyse_game(
    moves: Sequence[str], start_fen: str = STANDARD_START, *, mode: str = "exact",
    path: str | os.PathLike | None = None,
) -> GameAnalysis:
    """Convenience: a :class:`GameAnalysis` with its searches done (close it when finished)."""
    return GameAnalysis(moves, start_fen, mode=mode, path=path)
