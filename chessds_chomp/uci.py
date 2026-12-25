# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The UCI front end.

``go`` reports, for the current position, the release move model's probability for the most
probable moves and the release result model's forecast. Nothing searches for the best move: the
engine plays the move it finds most probable for a human player of the given ratings.

Output for ``MultiPV`` = k (default 5)::

    info string d2d4 (P: 30.20%)
    ...
    info string e2e4 (P: 41.23%)
    info depth 1 multipv 1 score cp 412 wdl 512 301 187 pv e2e4
    ...
    info string ChessDS move e2e4 probability 0.4123
    ...
    info string ChessDS result white 0.512 draw 0.301 black 0.187
    info string ChessDS time 1.84s mode fast
    bestmove e2e4

The ``(P: ...)`` lines come first, least probable first, in Lc0's verbose move-statistics form:
GUIs that read it (Nibbler, with the engine's name among its Leela-style engine names) show each
move's probability. ``score cp`` on each MultiPV line is the move's probability in permille, so
that a GUI orders the lines as the model does; it is not an evaluation. ``wdl`` is the result model's forecast for the
current position from the side to move, the same on every line, in permille rounded so that the
three sum to 1000 (the ``result`` line is rounded the same way). With ``go searchmoves`` only the
allowed moves are shown, with their unrestricted probabilities, and ``bestmove`` is the most
probable of them. Options: ``WhiteElo`` and
``BlackElo`` (default 2700, the ratings the models know best; training saw only 2400+),
``GameSpeed`` (the game's time control, independent of the search budget),
``AnalysisMode`` (``exact``: search the game from its first move in order, as in training;
``fast``: only the positions the models read), ``MultiPV`` and ``DataDir``.

The engine answers ``uci`` and ``isready`` at once and loads torch, LightGBM and the networks in
the background (about 5 seconds), so that GUIs which wait only a few seconds accept it; ``go``
waits for the loading to finish. Commands are read while a position is being analysed: ``stop``
is answered at once, with the answer if it is ready and ``bestmove 0000`` if not (the engine has
no partial answer). ``go infinite`` and ``go ponder`` hold ``bestmove`` until ``stop`` (or
``ponderhit``), as the protocol asks. ``quit`` waits for the answers of searches that were not
held.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

from . import DEFAULT_GAME_SPEED, GAME_SPEEDS, __version__, check_game_speed, lite_data

ENGINE_NAME = "ChessDS CHOMP"  # Chess Human Outcome and Move Prediction
AUTHOR = "Albert W. Hamood (ChessDS)"
DEFAULT_ELO = 2700.0
MAX_MULTIPV = 64
STANDARD_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
GO_KEYWORDS = {
    "searchmoves",
    "ponder",
    "wtime",
    "btime",
    "winc",
    "binc",
    "movestogo",
    "depth",
    "nodes",
    "mate",
    "movetime",
    "infinite",
}


def stdin_lines():
    """The lines of standard input, read so that no thread waits inside a blocking read on Windows.

    On Windows, while one thread waits in a blocking read of a pipe, other threads can stall on
    calls that touch the same handle (loading libraries, starting Stockfish), until a line
    arrives. Chess GUIs keep standard input open and silent while the engine works, so the first
    analysis would hang. There the engine asks the pipe how many bytes are waiting
    (PeekNamedPipe) and reads only those; at a console it waits for a key before reading a line.
    Elsewhere it reads standard input as usual."""
    if sys.platform != "win32":
        yield from sys.stdin
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fd = sys.stdin.fileno()
    handle = msvcrt.get_osfhandle(fd)
    file_type = kernel32.GetFileType(wintypes.HANDLE(handle))
    if file_type == 2:  # FILE_TYPE_CHAR: a console
        while True:
            if msvcrt.kbhit():
                line = sys.stdin.readline()
                if not line:
                    return
                yield line
            else:
                time.sleep(0.01)
    if file_type != 3:  # not a pipe (a file): ordinary reads finish at once
        yield from sys.stdin
        return
    available = wintypes.DWORD()
    pending = b""
    while True:
        if not kernel32.PeekNamedPipe(
            wintypes.HANDLE(handle), None, 0, None, ctypes.byref(available), None
        ):
            break  # the writer closed the pipe
        if not available.value:
            time.sleep(0.005)
            continue
        pending += os.read(fd, available.value)
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            yield line.decode("utf-8", errors="replace") + "\n"
    if pending:
        yield pending.decode("utf-8", errors="replace")


def percent(p: float) -> str:
    """A probability as a percentage string: two decimals, or two significant digits below
    0.01% so that a small probability never reads as zero."""
    value = 100.0 * float(p)
    if value >= 0.01:
        return f"{value:.2f}"
    import numpy as np

    return np.format_float_positional(value, precision=2, fractional=False, trim="-")


def permille(values) -> tuple[int, ...]:
    """Probabilities -> integers summing to 1000 (largest remainders rounded up)."""
    scaled = [max(0.0, float(v)) * 1000 for v in values]
    ints = [int(v) for v in scaled]
    remainder = 1000 - sum(ints)
    order = sorted(range(len(scaled)), key=lambda i: scaled[i] - ints[i], reverse=True)
    for i in order[: max(0, remainder)]:
        ints[i] += 1
    return tuple(ints)


def searchmoves(tokens: list[str]) -> frozenset[str] | None:
    """The moves allowed by ``go searchmoves`` (None without a restriction). python-chess
    encodes an empty restriction as ``0000``."""
    if "searchmoves" not in tokens:
        return None
    allowed = set()
    i = tokens.index("searchmoves") + 1
    while i < len(tokens) and tokens[i] not in GO_KEYWORDS:
        if tokens[i] != "0000":
            allowed.add(tokens[i])
        i += 1
    return frozenset(allowed)


@dataclass
class _Search:
    """One ``go``: the settings it was given and how far its answer has got."""

    fen: str
    moves: tuple[str, ...]
    white_elo: float
    black_elo: float
    mode: str
    game_speed: str
    multipv: int
    hold: bool  # `go infinite` / `go ponder`: bestmove waits for `stop` or `ponderhit`
    allowed: frozenset[str] | None = None  # `go searchmoves`: the moves shown and played
    computed: bool = False
    cancelled: bool = False  # stopped before its answer was ready: its lines are never sent
    answered: bool = False  # its bestmove has been sent
    best: str = "0000"


class UCIEngine:
    """The engine reads commands on one thread and computes on another, so that ``stop`` and
    ``isready`` are answered at once while a position is being analysed. Searches are answered
    in the order they were started."""

    def __init__(self, data_dir: str | None = None, out=sys.stdout, *,
                 game_speed: str = DEFAULT_GAME_SPEED) -> None:
        check_game_speed(game_speed)
        self.out = out
        self.data_dir = data_dir
        self.white_elo = DEFAULT_ELO
        self.black_elo = DEFAULT_ELO
        self.mode = "fast"
        self.initial_game_speed = self.game_speed = game_speed
        self.multipv = 5
        self.start_fen = STANDARD_START
        self.moves: list[str] = []
        self._pipeline = None
        self._loader: threading.Thread | None = None
        self._load_error: BaseException | None = None
        self._lock = threading.RLock()  # guards the searches and the output
        self._changed = threading.Condition(self._lock)
        self._open: list[_Search] = []  # searches whose bestmove has not been sent, oldest first
        self._jobs: queue.Queue = queue.Queue()  # searches and new games, for the worker
        self._worker: threading.Thread | None = None

    # -- output ---------------------------------------------------------------------------------
    def send(self, line: str) -> None:
        with self._lock:
            self.out.write(line + "\n")
            self.out.flush()

    # -- state ----------------------------------------------------------------------------------
    def _start_loading(self) -> None:
        """Load the pipeline in the background (heavy imports never delay ``uciok``)."""
        if self._loader is not None:
            return

        def load() -> None:
            try:
                from .pipeline import Pipeline

                self._pipeline = Pipeline(self.data_dir)
            except Exception as exc:  # reported on the next `go`
                self._load_error = exc

        self._loader = threading.Thread(target=load, name="chessds-load", daemon=True)
        self._loader.start()

    @property
    def pipeline(self):
        self._start_loading()
        self._loader.join()
        if self._load_error is not None:
            raise RuntimeError(f"the engine could not load: {self._load_error}")
        return self._pipeline

    def _reset_pipeline(self) -> None:
        self._jobs.join()  # the worker is idle
        if self._loader is not None:
            self._loader.join()
        if self._pipeline is not None:
            self._pipeline.close()
        self._pipeline, self._loader, self._load_error = None, None, None

    # -- the worker -----------------------------------------------------------------------------
    def _submit(self, job) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._work, name="chessds-search", daemon=True)
            self._worker.start()
        self._jobs.put(job)

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                if isinstance(job, str):  # "ucinewgame"
                    if self._pipeline is not None:
                        self._pipeline.new_game()
                    continue
                with self._lock:
                    skip = job.cancelled
                lines, best = ([], "0000") if skip else self._compute(job)
                with self._lock:
                    job.best, job.computed = best, True
                    if not job.cancelled:
                        for line in lines:
                            self.send(line)
                    self._answer_ready()
            finally:
                self._jobs.task_done()

    def _answer_ready(self) -> None:
        """Send every bestmove that is due, oldest search first (call with the lock held)."""
        while self._open:
            search = self._open[0]
            if search.cancelled:
                self.send("bestmove 0000")
            elif search.computed and not search.hold:
                self.send(f"bestmove {search.best}")
            else:
                break
            search.answered = True
            self._open.pop(0)
        self._changed.notify_all()

    def _compute(self, s: _Search) -> tuple[list[str], str]:
        """The ``info`` lines of one search and its best move (``0000`` for none)."""
        t0 = time.perf_counter()
        try:
            result = self.pipeline.predict(
                s.fen, list(s.moves), s.white_elo, s.black_elo, mode=s.mode, game_speed=s.game_speed
            )
        except Exception as exc:  # noqa: BLE001 - reported, and the engine keeps answering
            # an illegal move, a bad position, or data that would not load
            return [f"info string ChessDS error {exc}"], "0000"
        ranked = sorted(result.move_probs.items(), key=lambda kv: -kv[1])
        white, draw, black = permille(result.wdl_white)
        result_line = (
            f"info string ChessDS result white {white / 1000:.3f} draw {draw / 1000:.3f} "
            f"black {black / 1000:.3f}"
        )
        if not ranked:  # the game is over: report the result, no move
            return [result_line], "0000"
        if s.allowed is not None:
            # `go searchmoves`: only the allowed moves, with their unrestricted probabilities
            ranked = [(move, p) for move, p in ranked if move in s.allowed]
            if not ranked:  # no allowed legal move: no lines and no move, as in the DSC engine
                return [], "0000"
        win, drawn, loss = permille(result.wdl_mover)  # side to move
        wdl = f"wdl {win} {drawn} {loss}"
        shown = ranked[: s.multipv]
        # Lc0's verbose move statistics, least probable first: GUIs that read them (Nibbler) rank
        # the moves by arrival, the last one best.
        lines = [f"info string {move} (P: {percent(p)}%)" for move, p in reversed(shown)]
        lines += [
            f"info depth 1 multipv {rank} score cp {round(1000 * p)} {wdl} pv {move}"
            for rank, (move, p) in enumerate(shown, start=1)
        ]
        lines += [f"info string ChessDS move {move} probability {p:.4f}" for move, p in shown]
        lines.append(result_line)
        if s.game_speed == "blitz":
            models = "specialized" if result.blitz_specialist else "standard"
            lines.append(f"info string ChessDS GameSpeed blitz models {models}")
        lines.append(f"info string ChessDS time {time.perf_counter() - t0:.2f}s mode {s.mode}")
        return lines, ranked[0][0]

    # -- commands -------------------------------------------------------------------------------
    def cmd_uci(self) -> None:
        edition = " Lite" if lite_data(self.data_dir or os.getenv("CHESSDS_ENGINE_DATA")) else ""
        self.send(f"id name {ENGINE_NAME}{edition} {__version__}")
        self.send(f"id author {AUTHOR}")
        self.send(f"option name WhiteElo type spin default {int(DEFAULT_ELO)} min 1 max 4000")
        self.send(f"option name BlackElo type spin default {int(DEFAULT_ELO)} min 1 max 4000")
        choices = " ".join(f"var {speed}" for speed in GAME_SPEEDS)
        self.send(f"option name GameSpeed type combo default {self.initial_game_speed} {choices}")
        self.send("option name AnalysisMode type combo default fast var fast var exact")
        self.send(f"option name MultiPV type spin default 5 min 1 max {MAX_MULTIPV}")
        self.send("option name DataDir type string default <default>")
        self.send("uciok")

    def cmd_setoption(self, line: str) -> None:
        words = line.split()
        try:
            name = " ".join(words[words.index("name") + 1 : words.index("value")])
            value = " ".join(words[words.index("value") + 1 :])
        except ValueError:
            return
        key = name.lower()
        try:
            if key == "whiteelo":
                self.white_elo = min(4000.0, max(1.0, float(value)))
            elif key == "blackelo":
                self.black_elo = min(4000.0, max(1.0, float(value)))
            elif key == "multipv":
                self.multipv = max(1, min(MAX_MULTIPV, int(value)))
        except ValueError:
            self.send(f"info string ChessDS ignored option {name} value {value!r}")
            return
        if key == "gamespeed":
            if value.lower() in GAME_SPEEDS:
                self.game_speed = value.lower()
            else:
                self.send(f"info string ChessDS ignored option {name} value {value!r}")
        elif key == "analysismode" and value.lower() in ("fast", "exact"):
            self.mode = value.lower()
        elif key == "datadir" and value and value != "<default>" and value != self.data_dir:
            self._reset_pipeline()
            self.data_dir = value

    def cmd_position(self, line: str) -> None:
        words = line.split()[1:]
        if not words:
            return
        if words[0] == "startpos":
            fen, rest = STANDARD_START, words[1:]
        elif words[0] == "fen":
            end = words.index("moves") if "moves" in words else len(words)
            fen, rest = " ".join(words[1:end]), words[end:]
        else:
            return
        moves = rest[1:] if rest and rest[0] == "moves" else []
        self.start_fen, self.moves = fen, moves

    def cmd_go(self, line: str = "go") -> None:
        tokens = line.split()[1:]
        search = _Search(
            fen=self.start_fen,
            moves=tuple(self.moves),
            white_elo=self.white_elo,
            black_elo=self.black_elo,
            mode=self.mode,
            game_speed=self.game_speed,
            multipv=self.multipv,
            hold="infinite" in tokens or "ponder" in tokens,
            allowed=searchmoves(tokens),
        )
        with self._lock:
            # A new `go` without `stop` ends a held search (a GUI should have sent `stop`).
            for earlier in self._open:
                if earlier.hold:
                    earlier.hold = False
                    earlier.cancelled = earlier.cancelled or not earlier.computed
            self._answer_ready()
            self._open.append(search)
        self._submit(search)

    def cmd_stop(self) -> None:
        """End the current search now: its answer if it is ready, otherwise ``bestmove 0000``
        (the engine has no partial answer; GUIs discard a stopped search's move)."""
        with self._lock:
            if not self._open:
                return
            search = self._open[-1]
            if search.computed:
                search.hold = False
            else:
                search.cancelled = True
            self._answer_ready()

    def cmd_ponderhit(self) -> None:
        with self._lock:
            if self._open:
                self._open[-1].hold = False
                self._answer_ready()

    def _finish_open_searches(self) -> None:
        """Before quitting: wait for the answers of searches that were not held."""
        with self._changed:
            self._changed.wait_for(lambda: all(s.hold for s in self._open))

    def loop(self, stream=None) -> None:
        for raw in stdin_lines() if stream is None else stream:
            line = raw.strip()
            if not line:
                continue
            head = line.split()[0]
            if head == "uci":
                self.cmd_uci()
                self._start_loading()
            elif head == "isready":
                self._start_loading()
                self.send("readyok")
            elif head == "setoption":
                self.cmd_setoption(line)
            elif head == "ucinewgame":
                self.start_fen, self.moves = STANDARD_START, []
                self._submit("ucinewgame")
            elif head == "position":
                self.cmd_position(line)
            elif head == "go":
                self.cmd_go(line)
            elif head == "stop":
                self.cmd_stop()
            elif head == "ponderhit":
                self.cmd_ponderhit()
            elif head == "quit":
                break
        self._finish_open_searches()


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="ChessDS CHOMP (Chess Human Outcome and Move Prediction), a UCI engine"
    )
    parser.add_argument("--data-dir", help="folder with the networks, models and tables")
    parser.add_argument("--game-speed", choices=GAME_SPEEDS, default=DEFAULT_GAME_SPEED,
                        help="initial GameSpeed for GUIs that accept engine arguments")
    args = parser.parse_args(argv)
    UCIEngine(args.data_dir, game_speed=args.game_speed).loop()


if __name__ == "__main__":
    main()
