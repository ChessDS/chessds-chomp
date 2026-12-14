# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The four networks: pinned files, output shape and conventions, and values this code gave on
2026-12-11 (Apple M1 Max, torch 2.10, CPU) when its outputs were checked against the training
tables.

The network tests need the engine's data folder (``CHESSDS_ENGINE_DATA``; by default
``data/cache/engine_2026_12/data`` two folders above this package, where the maintainer keeps it);
they are skipped without it. DSC-315M runs through ``chessds_chomp.dsc``, and the two Leela networks
read ``chessds_chomp.bt4``'s input planes (both subpackages are part of this package). Loading the
three large networks takes about 3 GB.
"""

import math
import os
from pathlib import Path

import chess
import numpy as np
import pytest
from chessds_chomp.networks import (
    FILES,
    SHA256,
    Game,
    NetworkSet,
    _v12_move_index,
    legal_softmax,
    softmax64,
)

DATA = Path(
    os.environ.get(
        "CHESSDS_ENGINE_DATA",
        Path(__file__).resolve().parents[3] / "data/cache/engine_2026_12/data",
    )
)
SICILIAN = ("e2e4", "c7c5")
MATED = ("f2f3", "e7e5", "g2g4", "d8h4")  # White is checkmated


def _available(name: str) -> bool:
    return (DATA / "networks" / FILES[name]).is_file()


def _loaded(name: str):
    if not _available(name):
        pytest.skip(f"{FILES[name]} not in {DATA / 'networks'}")
    return NetworkSet(DATA, networks=(name,))


@pytest.fixture(scope="module")
def v12():
    return _loaded("v12_policy")


@pytest.fixture(scope="module")
def dsc():
    return _loaded("dsc315")


@pytest.fixture(scope="module")
def tuned():
    return _loaded("tuned")


@pytest.fixture(scope="module")
def stock():
    return _loaded("stock_leela")


def _legal(game: Game) -> list[str]:
    return [m.uci() for m in game.board().legal_moves]


def _sums_to_one(probs: dict) -> bool:
    return abs(sum(probs.values()) - 1.0) < 1e-5


# ── without data ────────────────────────────────────────────────────────────────


def test_game_board_checks_moves():
    assert Game(SICILIAN).board().fen() == (
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    with pytest.raises(ValueError):
        Game(("e2e5",)).board()


def test_v12_move_index():
    w, b = chess.WHITE, chess.BLACK
    assert _v12_move_index(chess.Move.from_uci("e2e4"), w) == 12 * 73 + 1
    assert _v12_move_index(chess.Move.from_uci("e7e5"), b) == 12 * 73 + 1  # mirrored
    assert _v12_move_index(chess.Move.from_uci("g1f3"), w) == 6 * 73 + 57
    assert _v12_move_index(chess.Move.from_uci("e7e8q"), w) == 52 * 73 + 0
    assert _v12_move_index(chess.Move.from_uci("e7e8n"), w) == 52 * 73 + 67


def test_legal_softmax_is_float32():
    p = legal_softmax([0.0, 1.0, 2.0])
    assert p.dtype.name == "float32" and abs(float(p.sum()) - 1.0) < 1e-6


def test_softmax64_reads_float32_logits_in_float64():
    p = softmax64(np.asarray([0.1, 1.3, -2.0], dtype=np.float32))
    z = np.asarray([0.1, 1.3, -2.0], dtype=np.float32).astype(np.float64)
    want = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert p.dtype.name == "float64" and np.array_equal(p, want)


# ── v12 policy ──────────────────────────────────────────────────────────────────


def test_v12_policy(v12):
    assert v12.identity["v12_policy"]["sha256"] == SHA256["v12_policy"]
    assert v12.identity["v12_policy"]["num_blocks"] == 10
    game = Game(SICILIAN)
    out = v12.v12_policy(game)
    assert list(out.probs) == _legal(game) and _sums_to_one(out.probs)
    assert out.probs["g1f3"] == pytest.approx(0.8667146563529968, abs=1e-6)
    assert v12.v12_policy(Game(MATED)).probs == {}


# ── DSC-315M ────────────────────────────────────────────────────────────────────


def test_dsc315(dsc):
    game = Game(SICILIAN)
    out = dsc.dsc315(game, 2750.0, 2700.0)
    assert list(out.probs) == _legal(game) and _sums_to_one(out.probs)
    assert abs(sum(out.wdl) - 1.0) < 1e-5 and all(0 < x < 1 for x in out.wdl)
    # float64 softmaxes of the float32 logits, never cast back to float32 (training's scorer)
    assert abs(sum(out.probs.values()) - 1.0) < 1e-12 and abs(sum(out.wdl) - 1.0) < 1e-12
    assert any(float(np.float32(p)) != p for p in out.probs.values())
    assert max(out.probs, key=out.probs.get) == "g1f3"
    # ratings are inputs: swapping them changes the forecast
    swapped = dsc.dsc315(game, 2700.0, 2750.0)
    assert swapped.wdl != out.wdl
    end = dsc.dsc315(Game(MATED), 2750.0, 2700.0)
    assert end.probs == {} and all(math.isnan(x) for x in end.wdl)


# ── the tuned network ───────────────────────────────────────────────────────────


def test_tuned(tuned):
    game = Game(SICILIAN)
    out = tuned.tuned(game, 2750.0, 2700.0)
    assert list(out.probs) == _legal(game) and _sums_to_one(out.probs)
    assert max(out.probs, key=out.probs.get) == "g1f3"
    assert tuned.tuned(Game(MATED), 2750.0, 2700.0).probs == {}


# ── stock Leela ─────────────────────────────────────────────────────────────────


def test_stock_leela(stock):
    game = Game(SICILIAN)
    out = stock.stock_leela(game)
    assert list(out.probs) == _legal(game) and _sums_to_one(out.probs)
    assert -1.0 <= out.q <= 1.0 and 0.0 <= out.d <= 1.0 and out.m > 0
    win, loss = (1 + out.q - out.d) / 2, (1 - out.q - out.d) / 2
    assert win >= -1e-6 and loss >= -1e-6
    end = stock.stock_leela(Game(MATED))
    assert end.probs == {} and math.isnan(end.q) and math.isnan(end.d) and math.isnan(end.m)
