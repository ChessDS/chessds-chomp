# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the release result model's input builder (``chessds_chomp.result_inputs``).

The synthetic tests need no data. ``test_private_replay`` rebuilds two held-out games from the
training tables and is skipped unless those private files are on this machine."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import chess
import numpy as np
import pytest
from chessds_chomp import result_inputs as RI
from chessds_chomp.networks import DSCOut, Game, LeelaOut, PolicyOut

# sha256 of the 120 names joined by newlines, in R3's config.json order
INPUT_LIST_SHA256 = "4cf682ecfe8ca59ebe68b47a47fc6fcef60266d9a63473558fc6c0fb97c5f7b7"
# The checks against training's rows read unpublished files from the maintainer's checkout (two
# folders above this package); they are skipped where those files are absent.
REPO = Path(__file__).resolve().parents[3]
R3_CONFIG = REPO / "data/cache/engine_2026_12/data/models/r3/config.json"
REPLAY_SCRIPT = REPO / "docs/dsc_release/validation/engine_2026_12/r3_replay_check.py"
START_KEY = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


def tables(opening=None) -> RI.ResultTables:
    return RI.ResultTables(opening=opening if opening is not None else {START_KEY: (0.4, 0.35, 0.25, 1000.0)},
                           draw_rate={p: 0.2 + p / 1000 for p in range(501)})


def record(board: chess.Board, cp=20, mate=None, deep_cp=24, deep_mate=None, pv="", pvd="") -> dict:
    """A stored search record (side-to-move scores) with depth-10 values for every legal move."""
    legal = [{"m": m.uci(), "cp": cp - 3 * i, "pv": ""} for i, m in enumerate(board.legal_moves)]
    r = {"legal_evals_d10": json.dumps(legal), "eval_cp_deep": deep_cp, "eval_mate_deep": deep_mate,
         "pv_deep": pvd, "eval_spread": 999}
    for k in range(1, 6):
        r[f"eval_cp_{k}"] = cp - 4 * (k - 1)
        r[f"eval_mate_{k}"] = mate if k == 1 else None
        r[f"pv_{k}"] = pv if k == 1 else ""
    return r


def row(game: Game, searches=None, nets=None, opening=None):
    boards = RI.replay(game)
    if searches is None:
        searches = {i: record(b) for i, b in enumerate(boards)}
    df = RI.build_result_inputs(game, searches, nets, 2650, 2600, tables(opening))
    return df.iloc[0]


def test_input_list_is_r3s():
    assert len(RI.RESULT_INPUTS) == 120 and len(set(RI.RESULT_INPUTS)) == 120
    digest = hashlib.sha256("\n".join(RI.RESULT_INPUTS).encode()).hexdigest()
    if R3_CONFIG.exists():
        assert list(RI.RESULT_INPUTS) == json.loads(R3_CONFIG.read_text())["features"]
    assert digest == INPUT_LIST_SHA256


def test_groups_partition_the_inputs():
    names = [c for g in RI.INPUT_GROUPS.values() for c in g]
    assert sorted(names) == sorted(RI.RESULT_INPUTS)


def test_policy_index_round_trip_and_training_keys():
    promo = "r3k2r/1P6/8/8/8/8/6p1/R3K2R"
    for fen in (chess.STARTING_FEN, f"{promo} b KQkq - 0 1", f"{promo} w KQkq - 0 1"):
        b = chess.Board(fen)
        white = b.turn == chess.WHITE
        idx = [RI.uci_to_index(m.uci(), white) for m in b.legal_moves]
        assert len(set(idx)) == len(idx) and all(0 <= i < 4672 for i in idx)
        for m, i in zip(b.legal_moves, idx, strict=True):
            back = RI.index_to_uci(i, white)
            assert back == (m.uci()[:4] if m.promotion == chess.QUEEN else m.uci())
    kept = RI.normalize_policy_probs({"b7b8q": 0.6, "b7b8n": 0.3999995, "a1a2": 5e-7}, True)
    assert kept == {"b7b8": 0.6, "b7b8n": 0.4}
    assert RI.normalize_policy_probs(kept, True) == kept


def test_start_position():
    r = row(Game())
    assert r.dtype == np.float32
    assert r["ply"] == 0 and r["side_to_move"] == 1 and r["material_total"] == 78
    assert r["white_legal_move_count"] == 20 and r["black_legal_move_count"] == 20
    for c in RI.INPUT_GROUPS["previous_position"] + RI.INPUT_GROUPS["lags_2_5"] + RI.INPUT_GROUPS["captures"]:
        assert math.isnan(r[c]), c
    assert r["rep_seen_before"] == 0 and r["rep_threefold"] == 0
    assert r["opening_n_games"] == 1000 and r["opening_ply_since_hit"] == 0
    assert (r["tc_classical"], r["is_online"], r["elo_diff"]) == (1, 0, 50)
    for c in RI.INPUT_GROUPS["dsc315"] + RI.INPUT_GROUPS["leela"]:
        assert math.isnan(r[c]), c  # no network outputs given
    assert r["draw_rate_by_ply"] == np.float32(0.2)


@pytest.mark.parametrize("speed", ["classical", "rapid", "blitz"])
def test_game_speed_context(speed):
    x = RI.build_result_inputs(
        Game(), {0: record(chess.Board())}, None, 2650, 2700, tables(), game_speed=speed
    ).iloc[0]
    for name in ("bullet", "classical", "rapid", "blitz"):
        assert x[f"tc_{name}"] == float(name == speed)
    assert x["is_online"] == 0
    with pytest.raises(ValueError, match="game_speed"):
        RI.build_result_inputs(Game(), {}, None, 2650, 2700, tables(), game_speed="unknown")


def test_mate_correction_and_white_relative_values():
    b = RI.replay(Game(moves=("e2e4",)))
    s = {0: record(b[0]), 1: record(b[1], cp=500, mate=3, deep_cp=-80, pv="d7d5 e4d5", pvd="d7d5 e4d5")}
    r = row(Game(moves=("e2e4",)), s)
    assert math.isnan(r["eval_cp_1"]) and r["eval_mate_1"] == -3  # black to move: white-relative
    assert r["eval_cp_2"] == -496 and r["eval_cp_deep"] == 80 and r["is_mate"] == 1
    assert math.isnan(r["eval_spread"]) and math.isnan(r["eval_spread_5"]) and math.isnan(r["eval_deep_delta"])
    assert r["top_moves_match"] == 1
    assert r["eval_cp1_lag_1"] == 20 and r["eval_deep_lag_1"] == 24 and r["eval_delta"] == 80 - 24
    s[1]["eval_mate_1"] = None
    r = row(Game(moves=("e2e4",)), s)
    assert r["eval_cp_1"] == -500 and r["eval_spread"] == 16 and r["eval_spread_5"] == -16


def test_repetition_flags():
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    assert row(Game(moves=cycle))["rep_seen_before"] == 1
    assert row(Game(moves=cycle))["rep_threefold"] == 0
    assert row(Game(moves=cycle * 2))["rep_threefold"] == 1
    assert row(Game(moves=cycle[:3]))["rep_seen_before"] == 0


def test_captures():
    moves = ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5")
    r = row(Game(moves=moves))
    assert (r["recent_capture_1_ply_ago"], r["recent_capture_1_value"]) == (2, 1)
    assert (r["recent_capture_2_ply_ago"], r["recent_capture_2_value"]) == (3, 1)
    assert math.isnan(r["recent_capture_3_ply_ago"])


def test_opening_carries_the_last_hit():
    b = RI.replay(Game(moves=("e2e4", "e7e5")))
    key1 = " ".join(b[1].fen().split()[:4])
    r = row(Game(moves=("e2e4", "e7e5")), opening={key1: (0.5, 0.3, 0.2, 500.0)})
    assert r["opening_n_games"] == 500 and r["opening_ply_since_hit"] == 1
    assert r["opening_white_wr"] == np.float32(0.5)
    r = row(Game(moves=("e2e4", "e7e5")), opening={})
    assert all(math.isnan(r[c]) for c in RI.INPUT_GROUPS["opening"])


def test_bare_fen_takes_the_start_of_game_values():
    fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R2QKB1R w KQ - 2 9"
    r = row(Game(start_fen=fen))
    assert r["ply"] == 16 and r["can_castle_kingside_white"] == 1
    for c in RI.INPUT_GROUPS["previous_position"] + RI.INPUT_GROUPS["lags_2_5"] + RI.INPUT_GROUPS["captures"]:
        assert math.isnan(r[c]), c
    assert math.isnan(r["lc0_prev_played_prob"]) and r["rep_seen_before"] == 0
    assert all(math.isnan(r[c]) for c in RI.INPUT_GROUPS["opening"])
    key = " ".join(chess.Board(fen).fen().split()[:4])
    assert row(Game(start_fen=fen), opening={key: (0.3, 0.4, 0.3, 120.0)})["opening_ply_since_hit"] == 0


def test_networks_orientation_and_no_legal_move():
    game = Game(moves=("e2e4",))  # black to move
    probs = {m.uci(): 1 / 20 for m in RI.replay(game)[-1].legal_moves}
    nets = RI.ResultNetworks(
        dsc=DSCOut(probs=probs, wdl=(0.2, 0.5, 0.3)),
        leela=LeelaOut(probs=probs, q=0.1, d=0.6, m=120.0),
        leela_prev=LeelaOut(probs={"e2e4": 0.5, "d2d4": 0.5}, q=0.0, d=0.6, m=120.0),
    )
    r = row(game, nets=nets)
    assert (r["hr315_dsc_aux_p_black_win"], r["hr315_dsc_aux_p_white_win"]) == (np.float32(0.3), np.float32(0.2))
    assert r["lc0_q_white"] == np.float32(-0.1) and r["lc0_d"] == np.float32(0.6)
    assert r["lc0_prev_played_prob"] == np.float32(0.5) and r["lc0_prev_played_rank"] == 1
    assert r["hr315_dsc_top_prob"] == np.float32(0.05) and r["hr315_dsc_eval_coverage"] == 1
    mate = Game(moves=("f2f3", "e7e5", "g2g4", "d8h4"))  # white is mated
    nets = RI.ResultNetworks(dsc=DSCOut(probs=probs, wdl=(1, 0, 0)), leela=LeelaOut(probs=probs, q=-1, d=0, m=0),
                             leela_prev=LeelaOut(probs={"d8h4": 0.9, "d8g5": 0.1}), policy=PolicyOut(probs={}))
    boards = RI.replay(mate)
    s = {i: record(b) for i, b in enumerate(boards)}
    s[4] = {k: None for k in s[3]} | {"legal_evals_d10": "[]"}
    r = RI.build_result_inputs(mate, s, nets, 2650, 2600, tables()).iloc[0]
    assert all(math.isnan(r[c]) for c in RI.INPUT_GROUPS["dsc315"]) and math.isnan(r["lc0_q_white"])
    assert r["lc0_prev_played_prob"] == np.float32(0.9) and r["is_mate"] == 0 and r["white_legal_move_count"] == 0
    assert math.isnan(r["policy_entropy"]) and math.isnan(r["legal_eval_std"])


def test_played_move_inputs_follow_the_training_dictionary():
    game = Game(moves=("e2e4",))
    b0 = RI.replay(game)[0]
    legal = [m.uci() for m in b0.legal_moves]
    probs = {u: (0.5 if u == "e2e4" else 0.5 / (len(legal) - 1)) for u in legal}
    s = {0: record(b0), 1: record(RI.replay(game)[1])}
    nets = RI.ResultNetworks(policy_prev=PolicyOut(probs=probs), policy=PolicyOut(probs=probs))
    r = row(game, s, nets)
    assert r["played_move_policy_prob"] == np.float32(0.5) and r["played_move_policy_rank_pct"] == 1
    cps = {e["m"]: e["cp"] for e in json.loads(s[0]["legal_evals_d10"])}
    assert r["played_move_d10_eval"] == cps["e2e4"]
    weighted = sum(round(probs[u], 6) * cps[u] for u in legal) / sum(round(probs[u], 6) for u in legal)
    assert abs(r["played_move_eval_vs_expected"] - (cps["e2e4"] - weighted)) < 1e-3
    assert abs(r["draw_steering"] - (abs(cps["e2e4"]) - abs(weighted))) < 1e-3
    assert r["move_was_best"] == 0 and r["move_was_top_three"] == 0  # the record's lines are empty


def test_ratings_are_required():
    with pytest.raises(ValueError):
        RI.build_result_inputs(Game(), {0: record(chess.Board())}, None, None, 2600, tables())
    with pytest.raises(ValueError):
        RI.build_result_inputs(Game(moves=("e2e5",)), {0: {}}, None, 2600, 2600, tables())


def _replay_module():
    import sys

    spec = importlib.util.spec_from_file_location("r3_replay_check", REPLAY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ beside the receipts
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = keep
    return mod


PRIVATE_TABLES = REPO / "data/cache/engine_2026_12/result/src/twic1643p/c3"


@pytest.mark.skipif(not (REPLAY_SCRIPT.exists() and PRIVATE_TABLES.exists()),
                    reason="private training tables not on this machine")
def test_private_replay():
    """Two held-out games rebuilt from stored searches and network outputs equal training's rows,
    except policy_eval_correlation (its tie order depends on the machine) and the final-position
    Leela values (only summaries were stored)."""
    m = _replay_module()
    games = m.pick_games(20)[:2]
    train = m.training_rows(games)
    mine, _ = m.engine_rows(train, "stored", set(), RI.ResultTables.load(m.DATA / "data/tables"))
    a = mine[list(RI.RESULT_INPUTS)].to_numpy(np.float32)
    b = train[list(RI.RESULT_INPUTS)].to_numpy(np.float32)
    skip = np.zeros_like(a, dtype=bool)
    skip[:, RI.RESULT_INPUTS.index("policy_eval_correlation")] = True
    last_legal = (train.is_last & ~train.no_legal_move).to_numpy()
    for c in RI.INPUT_GROUPS["leela"][:7]:
        skip[last_legal, RI.RESULT_INPUTS.index(c)] = True
    same = (a == b) | (np.isnan(a) & np.isnan(b)) | skip
    assert same.all(), [RI.RESULT_INPUTS[j] for j in np.flatnonzero(~same.all(axis=0))]


def test_material_rule():
    import pandas as pd
    from chessds_chomp.models import material_rule

    pieces = [f"{c}_{k}" for c in ("white", "black") for k in ("pawns", "knights", "bishops", "rooks", "queens")]
    frame = pd.DataFrame([[0, 0, 0, 0, 0, 1, 0, 0, 1, 0],   # white bare king v K+P+R: white cannot win
                          [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],   # K+B v K: draw
                          [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]],  # pawns each: unchanged
                         columns=pieces)
    p = material_rule(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.4, 0.3]]), frame)
    assert np.allclose(p[0], [0.5 * 1.25, 0.3 * 1.25, 0.0]) and np.allclose(p[1], [0, 1, 0])
    assert np.allclose(p[2], [0.3, 0.4, 0.3])


R3_DIR = REPO / "data/cache/engine_2026_12/data/models/r3"
TRAINING_ROWS = REPO / "data/cache/engine_2026_12/result/replay/rows_training_stored.parquet"
PREDICTIONS = REPO / "data/cache/engine_2026_12/result/src/r3/eval_predictions.parquet"


@pytest.mark.skipif(not (R3_DIR.exists() and TRAINING_ROWS.exists() and PREDICTIONS.exists()),
                    reason="R3 and its private held-out rows not on this machine")
def test_score_result_reproduces_r3s_held_out_predictions():
    import pandas as pd
    import pyarrow.dataset as pads
    from chessds_chomp.models import load_result_model, score_result

    load_result_model(R3_DIR)
    rows = pd.read_parquet(TRAINING_ROWS)
    keys = rows[["key_game_id", "key_ply"]].rename(columns={"key_game_id": "game_id", "key_ply": "ply"})
    games = sorted(keys.game_id.unique())
    stored = pads.dataset(str(PREDICTIONS)).to_table(filter=pads.field("game_id").isin(games)).to_pandas()
    stored = keys.merge(stored, on=["game_id", "ply"], how="left")
    out = score_result(rows)
    cols = ["raw_p_black", "raw_p_draw", "raw_p_white", "p_black", "p_draw", "p_white"]
    assert np.abs(out[cols].to_numpy() - stored[cols].to_numpy(np.float64)).max() < 1e-6
