"""The encoder against planes and legal-move indices written by lc0 v0.32.1 itself."""

from __future__ import annotations

import chess
import numpy as np
import pytest
from chessds_chomp.bt4.encoding import POLICY_MOVES, LeelaHistory


def _history(panel, pos):
    g = panel["games"][pos["game"]]
    moves = g["moves_uci"][: pos["ply"]]
    replayed = LeelaHistory.from_moves(moves, g["start_fen"])
    if pos["mode"] == "pgn":
        return replayed
    return LeelaHistory(replayed.board.fen())  # a detached position: no earlier moves


def test_planes_equal_lc0(panel):
    for i, pos in enumerate(panel["positions"]):
        masks, vals = _history(panel, pos).planes()
        assert np.array_equal(masks, panel["masks"][i]), (pos, "masks")
        nz = masks != 0
        assert np.array_equal(vals[nz], panel["vals"][i][nz]), (pos, "values")


def test_legal_moves_and_policy_rows_equal_lc0(panel):
    for i, pos in enumerate(panel["positions"]):
        moves, idx = _history(panel, pos).legal()
        ours = sorted(zip((m.uci() for m in moves), idx.tolist(), strict=True))
        theirs = sorted(zip(pos["moves"], panel["index"][i].tolist(), strict=True))
        assert ours == theirs, pos


def test_policy_table_and_coverage(panel):
    assert len(POLICY_MOVES) == 1858 and len(set(POLICY_MOVES)) == 1858
    modes = {p["mode"] for p in panel["positions"]}
    assert modes == {"pgn", "fen"}
    assert any(len(m) == 5 for p in panel["positions"] for m in p["moves"]), "no promotion covered"


def test_illegal_moves_and_invalid_positions_are_rejected():
    with pytest.raises(ValueError, match="illegal move"):
        LeelaHistory.from_moves(["e2e4", "e7e5", "e1g1"])
    with pytest.raises(ValueError, match="illegal move"):
        LeelaHistory.from_moves([chess.Move.null()])
    with pytest.raises(ValueError, match="invalid position"):
        LeelaHistory("4k3/8/8/8/8/8/8/4K3 w KQ - 0 1")  # castling rights without rooks
    with pytest.raises(ValueError, match="invalid position"):
        LeelaHistory("4k3/8/8/8/8/8/8/4K3 b - e3 0 1")  # en passant square without its pawn
    assert len(LeelaHistory.from_moves(["e2e4", "e7e5", "g1f3"])) == 4
