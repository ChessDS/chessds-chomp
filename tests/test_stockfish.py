# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stockfish driver against training's stored record and the release depth-10 rule.

Needs Stockfish 18 (``CHESSDS_STOCKFISH`` or the default path); skipped without it. About a
minute on an Apple M1 Max.
"""

import json
import math

import chess
import pytest

from chessds_chomp import stockfish as sfmod
from chessds_chomp.analysis import GameAnalysis
from chessds_chomp.stockfish import (
    D12_KEYS,
    RECORD_KEYS,
    Stockfish,
    d10_scores,
    deep_depth,
    material,
    records_equal,
    to_record,
)

# Training's stored record of the starting position (from the training data's first evaluation
# chunk, ply 0: every game's first record is this one, searched on an empty hash).
TRAINING_START = {
    "eval_cp_d1": -1.0, "pv_d1": "e2e4", "eval_cp_d2": 27.0, "pv_d2": "e2e4", "eval_cp_d3": 45.0,
    "pv_d3": "e2e4",
    "legal_evals_d10": (
        '[{"m": "g1h3", "cp": -59, "pv": "d7d5 d2d4 c8h3 g2h3"}, {"m": "g1f3", "cp": 32, "pv": '
        '"g8f6 c2c4 c7c5 g2g3"}, {"m": "b1c3", "cp": 2, "pv": "d7d5 e2e4 d5e4 c3e4"}, {"m": '
        '"b1a3", "cp": -78, "pv": "e7e5 g2g3 g8f6 f1g2"}, {"m": "h2h3", "cp": -31, "pv": "e7e5 '
        'c2c3 d7d5 d2d4"}, {"m": "g2g3", "cp": 0, "pv": "e7e5 c2c4 c7c6 b1c3"}, {"m": "f2f3", '
        '"cp": -80, "pv": "e7e5 b1c3"}, {"m": "e2e3", "cp": 18, "pv": "e7e5 d2d4 e5d4 e3d4"}, '
        '{"m": "d2d3", "cp": -23, "pv": "e7e5 e2e4 f8c5 g1f3"}, {"m": "c2c3", "cp": 3, "pv": '
        '"e7e5 d2d4 e5e4 c3c4"}, {"m": "b2b3", "cp": -35, "pv": "e7e5 c1b2 b8c6 e2e3"}, {"m": '
        '"a2a3", "cp": -15, "pv": "e7e5 c2c4 g8f6 e2e3"}, {"m": "h2h4", "cp": -42, "pv": "e7e5 '
        'e2e4 b8c6 g1f3"}, {"m": "g2g4", "cp": -139, "pv": "d7d5 g4g5 e7e5 h2h4"}, {"m": '
        '"f2f4", "cp": -36, "pv": "d7d5 e2e3 c7c5 f1b5"}, {"m": "e2e4", "cp": 46, "pv": "e7e5 '
        'g1f3 b8c6 b1c3"}, {"m": "d2d4", "cp": 39, "pv": "d7d5 c2c4 e7e6 b1c3"}, {"m": "c2c4", '
        '"cp": -1, "pv": "e7e5 b1c3 g8f6 g1f3"}, {"m": "b2b4", "cp": -29, "pv": "e7e5 c1b2 '
        'f8b4 b2e5"}, {"m": "a2a4", "cp": -49, "pv": "e7e5 c2c3 d7d5 d2d4"}]'
    ),
    "eval_cp_1": 42.0, "eval_cp_2": 35.0, "eval_cp_3": 34.0, "eval_cp_4": 27.0, "eval_cp_5": 10.0,
    "eval_cp_deep": 35.0, "eval_spread": 32.0,
    "pv_1": "e2e4 e7e5 g1f3 b8c6", "pv_2": "d2d4 g8f6 c2c4 e7e6", "pv_3": "g1f3 e7e6 g2g3 d7d5",
    "pv_4": "e2e3 g8f6 g1f3 e7e6", "pv_5": "c2c4 e7e5 b1c3 g8f6", "pv_deep": "e2e4 e7e5 g1f3 b8c6",
    "eval_depth_deep": 20,
}  # fmt: skip

FOOLS_MATE_TO_PLAY = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"  # Qh4#
STALEMATE_TO_PLAY = "k7/8/1K6/2Q5/8/8/8/8 w - - 0 1"  # Qc7, Qd6, Qe5 and Kc7 stalemate


def _have_stockfish() -> bool:
    try:
        with Stockfish():
            return True
    except Exception:
        return False


needs_engine = pytest.mark.skipif(not _have_stockfish(), reason="Stockfish 18 not available")


def test_material_and_deep_depth():
    assert material(chess.STARTING_FEN) == 78
    assert deep_depth(chess.STARTING_FEN) == 20
    assert deep_depth("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1") == 28  # 1 point
    assert deep_depth("8/5k2/8/8/8/8/1N3K2/1n6 w - - 0 1") == 28  # 6 points
    assert deep_depth("8/5k2/8/8/8/8/1R3K2/1r6 w - - 0 1") == 24  # 10 points: not under 10
    assert deep_depth("q7/5k2/8/8/8/8/1R3K2/1r6 w - - 0 1") == 24  # 19 points
    assert deep_depth("q7/5k2/8/8/8/8/1R3KP1/1r6 w - - 0 1") == 20  # 20 points


def test_record_shape_from_raw():
    rec = to_record({"eval_cp_d1": 5, "pv_d1": "e2e4", "eval_depth_deep": 20})
    assert tuple(rec) == RECORD_KEYS
    assert rec["eval_cp_d1"] == 5.0 and math.isnan(rec["eval_cp_1"]) and rec["pv_2"] == ""
    assert isinstance(rec["eval_depth_deep"], int)


@needs_engine
def test_start_position_equals_training_record():
    rec = sfmod.search(chess.Board())
    assert records_equal(rec, to_record(TRAINING_START)) == []
    assert rec["legal_evals_d10"] == TRAINING_START["legal_evals_d10"]  # byte for byte


@needs_engine
def test_depth10_rule_flat_mates_and_missing_no_reply():
    with Stockfish() as sf:
        sf.new_game()
        rec = sf.search(chess.Board(FOOLS_MATE_TO_PLAY))
        scores = d10_scores(rec)
        assert math.isnan(scores["d8h4"])  # the mating move: no reply, no score
        assert json.loads(rec["legal_evals_d10"])[
            [e["m"] for e in json.loads(rec["legal_evals_d10"])].index("d8h4")]["cp"] is None
        assert rec["eval_mate_1"] == 1.0 and math.isnan(rec["eval_cp_1"])
        assert rec["eval_cp_d1"] == 10000.0  # a shallow mate is a flat 10000 too
        sf.new_game()
        scores = d10_scores(sf.search(chess.Board(STALEMATE_TO_PLAY)))
        for stalemating in ("c5c7", "c5d6", "c5e5", "b6c7"):
            assert math.isnan(scores[stalemating])
        for mating in ("c5c8", "c5f8"):
            assert math.isnan(scores[mating])
        flat = [v for v in scores.values() if not math.isnan(v)]
        assert flat and all(v == 10000.0 for v in flat)  # every other move mates later: flat


@needs_engine
def test_position_without_moves_has_training_blanks():
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    rec = sfmod.search(mated)
    assert rec["legal_evals_d10"] == "[]"
    assert all(math.isnan(rec[k]) for k in ("eval_cp_d1", "eval_cp_1", "eval_cp_deep"))
    assert rec["pv_1"] == "" and rec["pv_deep"] == ""


@needs_engine
def test_exact_mode_cache_extension_and_replay():
    moves = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]
    with GameAnalysis(moves[:4], mode="exact") as ga:
        first = {p: dict(r) for p, r in ga.records().items()}
        assert sorted(first) == [0, 1, 2, 3, 4]
        assert ga.push(moves[4]) == 1  # only the new position
        assert records_equal(ga.full(0), to_record(TRAINING_START)) == []
        # a different fourth move: the hash is rebuilt from ply 0 and old records must recur
        assert ga.update(moves[:3] + ["b8c6"]) == 5
        assert ga.replay_mismatches == 0
        for p in range(4):
            assert records_equal(ga.full(p), first[p]) == []


@needs_engine
def test_fast_mode_searches_only_what_is_read():
    moves = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]
    with GameAnalysis(moves, mode="fast") as ga:
        full, d12 = ga.needed()
        assert full == [9, 10] and d12 == [5, 6, 7, 8]
        assert sorted(ga.records()) == [9, 10]
        assert set(ga.d12(5)) == set(D12_KEYS)
        with pytest.raises(KeyError):
            ga.full(8)
        assert ga.push("c1e3") == 1  # ply 9's full record serves its depth-12 part
        assert sorted(ga.records()) == [9, 10, 11]
    # each fast search follows its own ucinewgame: the start position equals training's
    with GameAnalysis([], mode="fast") as start:
        assert records_equal(start.full(0), to_record(TRAINING_START)) == []


@needs_engine
def test_fast_window_is_one_hash_in_game_order():
    moves = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]
    boards = [chess.Board()]
    for m in moves + ["c1e3"]:
        boards.append(boards[-1].copy())
        boards[-1].push_uci(m)
    with GameAnalysis(moves, mode="fast", fast_hash="window") as ga, Stockfish() as sf:
        sf.new_game()  # the window by hand: depth 12 on plies 5-8, then 9 and 10 in full
        for p in range(5, 9):
            assert records_equal(sf.search_d12(boards[p]), ga.d12(p), D12_KEYS) == []
        assert records_equal(sf.search(boards[9]), ga.full(9)) == []
        assert records_equal(sf.search(boards[10]), ga.full(10)) == []
        assert ga.push("c1e3") == 1  # the game moves on: one search, on the window's hash
        assert records_equal(sf.search(boards[11]), ga.full(11)) == []


NAJDORF = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6",
           "c1e3", "e7e5", "d4b3"]  # fmt: skip


@needs_engine
def test_fast_window_two_ply_steps_equal_exact_mode():
    """A GUI that asks only on the engine's own moves: from the start, two plies at a time, the
    window extends on its hash (no ucinewgame) and every record equals exact mode's."""
    moves = NAJDORF[:10]
    with GameAnalysis([], mode="fast", fast_hash="window") as win:
        for k in range(2, len(moves) + 1, 2):
            assert win.update(moves[:k]) == 2  # both new positions, in full, in game order
        with GameAnalysis(moves, mode="exact") as exact:
            for p in range(len(moves) + 1):
                assert records_equal(win.full(p), exact.full(p)) == []


@needs_engine
def test_fast_window_large_jump_restarts():
    boards = [chess.Board()]
    for m in NAJDORF:
        boards.append(boards[-1].copy())
        boards[-1].push_uci(m)
    with GameAnalysis([], mode="fast", fast_hash="window", fast_extend_max=12) as win:
        # 13 plies ahead, more than 12: ucinewgame, depth 12 on plies 8-11, then 12 and 13 in full
        assert win.update(NAJDORF) == 6
        with Stockfish() as sf:
            sf.new_game()
            for p in range(8, 12):
                assert records_equal(sf.search_d12(boards[p]), win.d12(p), D12_KEYS) == []
            assert records_equal(sf.search(boards[12]), win.full(12)) == []
            assert records_equal(sf.search(boards[13]), win.full(13)) == []
        # a different last move changes the game: the window restarts too
        assert win.update(NAJDORF[:12] + ["d4f5"]) == 6
