# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""One position's Stockfish search at the training settings.

The models were trained on Stockfish records written by ChessDS's training worker. This module is
that worker's UCI driver, command for command and parse for parse, so that a position searched
here after the same earlier searches gives the record training stored:

* Stockfish 18, ``Hash`` 256 MB, ``Threads`` 1, set once per engine process; ``ucinewgame`` once
  per game (:meth:`Stockfish.new_game`); the positions of a game searched in game order with the
  hash kept (``analysis.GameAnalysis`` does this).
* Per position, in this order (the order matters: the shallow searches must run before the
  deeper ones fill the hash):

  1. depth 1, 2 and 3, one line each, no node limit: ``eval_cp_d1..3``, ``pv_d1..3``;
  2. depth 10 on every legal move, in python-chess generation order, each child sent as its own
     FEN, no node limit: ``legal_evals_d10``;
  3. depth 12, five lines, 3,000,000 nodes: ``eval_cp_1..5`` / ``eval_mate_1..5``, ``pv_1..5``,
     ``eval_spread``;
  4. one line at depth 20, 24 or 28 by material (28 under 10 points, 24 under 20, else 20;
     P=1, N=B=3, R=5, Q=9, both sides, kings not counted), 10,000,000 nodes:
     ``eval_cp_deep`` / ``eval_mate_deep``, ``pv_deep``, ``eval_depth_deep``.

* Scores are from the side to move, as Stockfish prints them and as training stored them. A PV
  is the first four moves of the line, space-separated. The last ``info`` line of each search
  that carries a ``pv`` is the one kept (per line number in the five-line search, where a line
  whose score turned from centipawns to mate keeps both keys, as training's did).

Depth-10 rule ``sf18-d10-flat-mate-missing-no-reply-v1`` (the ``d10_convention`` recorded in the
release move model's ``config.json``): a mate score is stored as a flat +-10000 from the parent's
side to move, and a move after which the opponent has no legal move (checkmate or stalemate) has
no score: Stockfish answers such a position with ``info depth 0 score mate 0`` (or ``cp 0``) and
no PV, which the driver skips, so the move's ``cp`` is JSON ``null``. These are exactly the
values training stored; the rule names them. :func:`d10_scores` reads the JSON into floats with
NaN for ``null``.

The record holds every key of the training table (its 27 columns after ``game_id`` and ``ply``,
:data:`RECORD_KEYS`): numbers as floats with NaN where training had none (a key the search did
not produce), ``eval_depth_deep`` as an int, PVs and ``legal_evals_d10`` as strings.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import chess

STOCKFISH_ENV = "CHESSDS_STOCKFISH"  # the Stockfish 18 binary to run
ENGINE_NAME = "Stockfish 18"

HASH_MB = 256
THREADS = 1
SHALLOW_DEPTHS = (1, 2, 3)
D10_DEPTH = 10
DEPTH_MPV = 12
MAX_NODES_MPV = 3_000_000
MPV_COUNT = 5
DEPTH_DEEP_DEFAULT = 20
MAX_NODES_DEEP = 10_000_000
MATE_SCORE = 10000
D10_CONVENTION = "sf18-d10-flat-mate-missing-no-reply-v1"

# The training table's columns after game_id and ply, in its order.
RECORD_KEYS = (
    "eval_cp_d1", "pv_d1", "eval_cp_d2", "pv_d2", "eval_cp_d3", "pv_d3",
    "legal_evals_d10",
    "eval_cp_1", "eval_cp_2", "eval_cp_3", "eval_cp_4", "eval_cp_5",
    "eval_cp_deep", "eval_spread",
    "pv_1", "pv_2", "pv_3", "pv_4", "pv_5", "pv_deep",
    "eval_depth_deep",
    "eval_mate_3", "eval_mate_4", "eval_mate_5", "eval_mate_deep", "eval_mate_2", "eval_mate_1",
)  # fmt: skip
STRING_KEYS = frozenset(
    ["pv_d1", "pv_d2", "pv_d3", "legal_evals_d10", "pv_1", "pv_2", "pv_3", "pv_4", "pv_5",
     "pv_deep"]
)  # fmt: skip
# The depth-12 search's part of a record (what ``Stockfish.search_d12`` returns).
D12_KEYS = tuple(
    [f"eval_cp_{i}" for i in range(1, MPV_COUNT + 1)]
    + [f"eval_mate_{i}" for i in range(1, MPV_COUNT + 1)]
    + [f"pv_{i}" for i in range(1, MPV_COUNT + 1)]
    + ["eval_spread"]
)
NAN = float("nan")

_PIECE_POINTS = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "p": 1, "n": 3, "b": 3, "r": 5, "q": 9}


class StockfishError(RuntimeError):
    """The engine is missing, is not Stockfish 18, or stopped answering."""


def material(fen: str) -> int:
    """Material of both sides from the FEN's board field, as the training worker counted it."""
    return sum(_PIECE_POINTS.get(c, 0) for c in fen.split()[0])


def deep_depth(fen: str, default: int = DEPTH_DEEP_DEFAULT) -> int:
    """The deep search's depth: 28 under 10 points of material, 24 under 20, else ``default``."""
    m = material(fen)
    if m < 10:
        return 28
    if m < 20:
        return 24
    return default


def d10_scores(record_or_json: dict[str, Any] | str) -> dict[str, float]:
    """``{uci: score}`` from a record's ``legal_evals_d10`` (or the JSON itself), scores from the
    side to move as floats, NaN for a move that ends the game (``null`` in the JSON)."""
    raw = record_or_json["legal_evals_d10"] if isinstance(record_or_json, dict) else record_or_json
    return {e["m"]: (NAN if e["cp"] is None else float(e["cp"])) for e in json.loads(raw)}


def stockfish_path(path: str | os.PathLike | None = None) -> Path:
    """The binary to run: ``path``, else ``$CHESSDS_STOCKFISH``, else ``stockfish`` on the PATH.
    It must be Stockfish 18 (checked when the engine starts)."""
    if path is None:
        path = os.environ.get(STOCKFISH_ENV) or shutil.which("stockfish")
    if not path:
        raise FileNotFoundError(
            f"Stockfish 18 not found: pass its path, set {STOCKFISH_ENV}, or put it on the PATH"
        )
    return Path(path)


class Stockfish:
    """One Stockfish process driven exactly as the training worker drove it."""

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        *,
        hash_mb: int = HASH_MB,
        threads: int = THREADS,
        require_name: str | None = ENGINE_NAME,
    ) -> None:
        exe = stockfish_path(path)
        if not exe.is_file():
            raise StockfishError(f"Stockfish not found at {exe} (set {STOCKFISH_ENV} or pass path)")
        self.path = exe
        self.hash_mb = int(hash_mb)
        self.threads = int(threads)
        self._p = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.name = ""
        self.searches = 0  # positions searched by this process (any kind)
        self.last_seconds: dict[str, float] = {}
        try:
            self._send("uci")
            while True:
                ln = self._readline()
                if ln.startswith("id name "):
                    self.name = ln[len("id name ") :].strip()
                if "uciok" in ln:
                    break
            if require_name and not self.name.startswith(require_name):
                raise StockfishError(f"{exe} is {self.name!r}, not {require_name}")
            self._send(f"setoption name Hash value {self.hash_mb}")
            self._send(f"setoption name Threads value {self.threads}")
            self._ready()
        except BaseException:
            self.close()
            raise

    # ── protocol ────────────────────────────────────────────────────────────

    def _send(self, cmd: str) -> None:
        if self._p.poll() is not None:
            raise StockfishError(f"Stockfish exited with code {self._p.returncode}")
        assert self._p.stdin is not None
        self._p.stdin.write(cmd + "\n")
        self._p.stdin.flush()

    def _readline(self) -> str:
        assert self._p.stdout is not None
        ln = self._p.stdout.readline()
        if ln == "":
            raise StockfishError("Stockfish closed its output")
        return ln.strip()

    def _wait(self, token: str) -> None:
        while token not in self._readline():
            pass

    def _ready(self) -> None:
        self._send("isready")
        self._wait("readyok")

    def _multipv(self, n: int) -> None:
        self._send(f"setoption name MultiPV value {n}")
        self._ready()

    def new_game(self) -> None:
        """``ucinewgame``: an empty hash and fresh search history, as at the start of each game."""
        self._send("ucinewgame")
        self._ready()

    # ── the four searches, as training ran them ─────────────────────────────

    def _single_line(self, fen: str, go: str) -> tuple[int | None, str]:
        """The training worker's one-line search (each shallow search, and each move of the
        depth-10 pass) after the MultiPV setting: the last ``info depth`` line with a PV gives
        the score (a mate as +-10000) and the PV's first four moves."""
        self._send(f"position fen {fen}")
        self._send(go)
        cp: int | None = None
        pv = ""
        while True:
            ln = self._readline()
            if ln.startswith("bestmove"):
                break
            if "info depth" in ln and " pv " in ln:
                p = ln.split()
                try:
                    if "cp" in p:
                        cp = int(p[p.index("cp") + 1])
                    elif "mate" in p:
                        cp = MATE_SCORE * (1 if int(p[p.index("mate") + 1]) > 0 else -1)
                    pi = p.index("pv") + 1
                    pv = " ".join(p[pi : pi + 4])
                except (ValueError, IndexError):
                    pass
        return cp, pv

    def _shallow(self, fen: str, depth: int) -> tuple[int | None, str]:
        self._multipv(1)
        return self._single_line(fen, f"go depth {depth}")

    def _legal_d10(self, fen: str, depth: int = D10_DEPTH) -> str:
        """The training worker's depth-10 pass: every legal move pushed, its child searched from
        its own FEN, the score negated back to the parent's side to move; the JSON as stored."""
        board = chess.Board(fen)
        results = []
        self._multipv(1)
        for move in list(board.legal_moves):
            board.push(move)
            cp, pv = self._single_line(board.fen(), f"go depth {depth}")
            if cp is not None:
                cp = -cp
            results.append({"m": move.uci(), "cp": cp, "pv": pv})
            board.pop()
        return json.dumps(results)

    def _multi(self, fen: str, depth: int, nodes: int, mpv: int) -> tuple[dict, dict]:
        """The training worker's multi-line search: per line number the last score
        (``eval_cp_<n>`` or ``eval_mate_<n>``) and the PV's first four moves."""
        self._multipv(mpv)
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth} nodes {nodes}")
        ev: dict[str, int] = {}
        pvs: dict[int, str] = {}
        while True:
            ln = self._readline()
            if ln.startswith("bestmove"):
                break
            if "info depth" in ln and "multipv" in ln and " pv " in ln:
                p = ln.split()
                try:
                    pn = int(p[p.index("multipv") + 1])
                    if "cp" in p:
                        ev[f"eval_cp_{pn}"] = int(p[p.index("cp") + 1])
                    elif "mate" in p:
                        ev[f"eval_mate_{pn}"] = int(p[p.index("mate") + 1])
                    pi = p.index("pv") + 1
                    pvs[pn] = " ".join(p[pi : pi + 4])
                except (ValueError, IndexError):
                    pass
        return ev, pvs

    @staticmethod
    def _mpv_fields(mc: dict, pvc: dict) -> dict[str, Any]:
        r: dict[str, Any] = dict(mc)
        if "eval_cp_1" in mc and f"eval_cp_{MPV_COUNT}" in mc:
            r["eval_spread"] = abs(mc["eval_cp_1"] - mc[f"eval_cp_{MPV_COUNT}"])
        for i in range(1, MPV_COUNT + 1):
            r[f"pv_{i}"] = pvc.get(i, "")
        return r

    def search(self, board: chess.Board | str) -> dict[str, Any]:
        """The full record of one position, the four searches in training's order. The hash is
        whatever earlier searches on this process left; call :meth:`new_game` first for a game's
        first position."""
        fen = _fen(board)
        t0 = time.perf_counter()
        r: dict[str, Any] = {}
        for d in SHALLOW_DEPTHS:
            cp, pv = self._shallow(fen, d)
            r[f"eval_cp_d{d}"] = cp
            r[f"pv_d{d}"] = pv
        t1 = time.perf_counter()
        r["legal_evals_d10"] = self._legal_d10(fen, D10_DEPTH)
        t2 = time.perf_counter()
        mc, pvc = self._multi(fen, DEPTH_MPV, MAX_NODES_MPV, MPV_COUNT)
        t3 = time.perf_counter()
        dd = deep_depth(fen, DEPTH_DEEP_DEFAULT)
        m1, pvd = self._multi(fen, dd, MAX_NODES_DEEP, 1)
        t4 = time.perf_counter()
        r.update(self._mpv_fields(mc, pvc))
        if "eval_cp_1" in m1:
            r["eval_cp_deep"] = m1["eval_cp_1"]
        if "eval_mate_1" in m1:
            r["eval_mate_deep"] = m1["eval_mate_1"]
        r["pv_deep"] = pvd.get(1, "")
        r["eval_depth_deep"] = dd
        self.searches += 1
        self.last_seconds = {
            "d1_d3": t1 - t0, "d10_every_move": t2 - t1, "d12_mpv5": t3 - t2, "deep": t4 - t3,
            "total": t4 - t0,
        }  # fmt: skip
        return to_record(r)

    def search_d12(self, board: chess.Board | str) -> dict[str, Any]:
        """Only the depth-12 five-line search (3,000,000 nodes) of a position: the
        :data:`D12_KEYS` part of a record. Used for the earlier positions in fast analysis."""
        fen = _fen(board)
        t0 = time.perf_counter()
        mc, pvc = self._multi(fen, DEPTH_MPV, MAX_NODES_MPV, MPV_COUNT)
        self.searches += 1
        self.last_seconds = {"d12_mpv5": time.perf_counter() - t0}
        r = self._mpv_fields(mc, pvc)
        return {k: _value(k, r.get(k)) for k in D12_KEYS}

    # ── lifetime ────────────────────────────────────────────────────────────

    def close(self) -> None:
        p = getattr(self, "_p", None)
        if p is None or p.poll() is not None:
            return
        try:
            self._send("quit")
            p.wait(timeout=5)
        except Exception:
            p.kill()
            p.wait()

    def __enter__(self) -> Stockfish:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


def _fen(board: chess.Board | str) -> str:
    """The FEN sent to the engine: python-chess's default, which writes an en passant square only
    when the capture is legal, as the training positions were written."""
    b = chess.Board(board) if isinstance(board, str) else board
    if b.chess960 or type(b).uci_variant != "chess":
        raise ValueError("only standard chess is supported")
    return b.fen()


def _value(key: str, v: Any) -> Any:
    if key in STRING_KEYS:
        return "" if v is None else v
    if key == "eval_depth_deep":
        return int(v)
    return NAN if v is None else float(v)


def to_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Every training key, in the table's order, with the table's types (see module docstring)."""
    return {k: _value(k, raw.get(k)) for k in RECORD_KEYS}


def search(board: chess.Board | str, *, stockfish: Stockfish | None = None,
           path: str | os.PathLike | None = None) -> dict[str, Any]:
    """One position searched on its own: ``ucinewgame``, then the full record. With
    ``stockfish`` that process is used (and its hash reset); otherwise one is started and
    stopped."""
    if stockfish is not None:
        stockfish.new_game()
        return stockfish.search(board)
    with Stockfish(path) as sf:
        sf.new_game()
        return sf.search(board)


def records_equal(a: dict[str, Any], b: dict[str, Any], keys=RECORD_KEYS) -> list[str]:
    """Keys whose values differ (NaN equals NaN); an empty list when the records agree."""
    out = []
    for k in keys:
        x, y = a.get(k), b.get(k)
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            out.append(k)
    return out
