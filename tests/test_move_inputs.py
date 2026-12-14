# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``chessds_chomp.move_inputs`` (release122a's 122 inputs).

The unit tests use hand-made positions and records, one per convention. The replay test rebuilds
held-out rows of the release tables from the stored searches and stored network outputs they
were made from, and compares them cell by cell. It reads unpublished files:
``move/fixture_*.parquet`` in the engine's data cache (``$CHESSDS_ENGINE_CACHE``; by default
``data/cache/engine_2026_12`` two folders above this package, where the maintainer keeps it) and
the cache's ``data/`` folder (opening index, models), and is skipped without them. The full
replay, with scoring, writes its receipt:

    python tests/test_move_inputs.py --receipt <new receipt>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from chessds_chomp import move_inputs as mi  # noqa: E402
from chessds_chomp.networks import DSCOut, Game, PolicyOut  # noqa: E402

CACHE = Path(
    os.environ.get("CHESSDS_ENGINE_CACHE", PACKAGE.parents[1] / "data/cache/engine_2026_12")
)
FIXTURE = CACHE / "move"
INDEX = CACHE / "data/tables/opening_index"
MODELS = CACHE / "data/models/release122a"
LOG_FLOOR32 = float(np.float32(math.log(1e-10)))

# ---------------------------------------------------------------------------------------------
# Hand-made positions
# ---------------------------------------------------------------------------------------------


def legal(board: chess.Board) -> list[str]:
    return [m.uci() for m in board.legal_moves]


def record(board: chess.Board, scores: dict | None = None, **pvs: str) -> dict:
    """A search record in training's form: side-to-move depth-10 scores, four-move PVs."""
    moves = legal(board)
    scores = scores if scores is not None else {u: 30 - 5 * i for i, u in enumerate(moves)}
    rec = {"legal_evals_d10": json.dumps([{"m": u, "cp": scores.get(u), "pv": ""} for u in moves])}
    for key in mi.PV_KEYS:  # default lines: one move each, five different first moves
        line = int(key[3]) - 1 if key[:3] == "pv_" and key[3].isdigit() else 0
        rec[key] = pvs.get(key, moves[min(line, len(moves) - 1)] if line < len(moves) else "")
    return rec


def nets(board: chess.Board, special: dict | None = None, wdl=(0.2, 0.5, 0.3)) -> mi.PositionNets:
    """Both networks with the same policy: ``special`` probabilities, the rest shared equally."""
    moves = legal(board)
    special = special or {}
    rest = [u for u in moves if u not in special]
    share = (1.0 - sum(special.values())) / len(rest) if rest else 0.0
    probs = {u: special.get(u, share) for u in moves}
    return mi.PositionNets(dsc315=DSCOut(probs=dict(probs), wdl=wdl), tuned=PolicyOut(probs=probs))


def book(counts: dict[str, int]) -> mi.BookIndex:
    """An opening index holding ``counts`` (FEN -> games), plus one unrelated entry."""
    counts = {"8/8/8/8/8/8/8/8 w - - 0 1": 1, **counts}
    fens = list(counts)
    keys = mi.fen_keys(fens)
    order = np.argsort(keys)
    return mi.BookIndex(keys[order], np.asarray([counts[f] for f in fens], np.int64)[order])


def boards_of(game: Game) -> list[chess.Board]:
    board = chess.Board(game.start_fen)
    out = [board.copy()]
    for uci in game.moves:
        board.push_uci(uci)
        out.append(board.copy())
    return out


def build(game: Game, *, counts=None, specials=None, scores=None, pvs=None, elos=(2600, 2550)):
    boards = boards_of(game)
    searches = {i: record(b, (scores or {}).get(i), **(pvs or {}).get(i, {})) for i, b in enumerate(boards)}
    outs = {i: nets(b, (specials or {}).get(i)) for i, b in enumerate(boards)}
    index = book(counts if counts is not None else {boards[0].fen(): 3})
    return mi.build_move_inputs(game, searches, outs, *elos, index)


def test_vendored_names_follow_the_release_order():
    assert len(mi.FEATURES) == 122 and len(set(mi.FEATURES)) == 122
    assert mi.NETWORK_NAMES == mi.FEATURES[79:117]
    assert mi.REPETITION_NAMES == mi.FEATURES[118:]
    assert mi.BASE_FEATURES[-1] == "ply"


def test_start_position_has_training_ply0_values():
    df = build(Game())
    assert df.shape == (20, 122) and (df.dtypes == np.float32).all()
    assert list(df.index) == legal(chess.Board()) and list(df.columns) == list(mi.FEATURES)
    for col in ("prev_piece_type", "prev_d10_loss", "h315_prev_policy_prob",
                "r3_prev_log_policy_prob", "h315_wdl_ev_prev", "h315_wdl_pd_change",
                "sf_prev_reply_d12"):  # fmt: skip
        assert df[col].isna().all(), col
    for col in ("eval_delta", "prev_was_capture", "n_newly_attacked", "is_recapture",
                "responds_to_attack", "rep_seen_before", "cand_repeats_position", "ply",
                "book_out_plies"):  # fmt: skip
        assert (df[col] == 0).all(), col
    assert (df.stm_elo == 2600).all() and (df.opp_elo == 2550).all()
    assert df.book_log_count.iloc[0] == np.float32(math.log1p(3))


def test_missing_ratings_are_2700_in_the_tree_inputs():
    df = build(Game(), elos=(None, None))
    assert (df.stm_elo == 2700).all() and (df.elo_diff_stm == 0).all()


def test_policy_rounding_floor_and_tie_order():
    board = chess.Board()
    special = {"g1h3": 4e-7, "e2e4": 0.3000004, "d2d4": 0.2999996}
    df = build(Game(), specials={0: special})
    for tag in ("h315", "r3"):
        p, rank = df[f"{tag}_policy_prob"], df[f"{tag}_policy_rank"]
        assert p["g1h3"] == 0 and df.loc["g1h3", f"{tag}_log_policy_prob"] == LOG_FLOOR32
        assert p["e2e4"] == p["d2d4"] == np.float32(0.3)
        # equal rounded values rank in ascending 4,672-index order: d2 comes before e2
        assert mi.uci_to_index("d2d4", True) < mi.uci_to_index("e2e4", True)
        assert rank["d2d4"] == 1 and rank["e2e4"] == 2
        assert rank["g1h3"] == len(legal(board))  # 19 kept, the dropped move one past them
        assert df.loc["g1h3", f"{tag}_policy_rank_pct"] < 0
        p64 = p.to_numpy(np.float64)
        assert np.allclose(np.round(p64, 6), p64, rtol=0, atol=1e-7)  # whole millionths


def test_queen_promotion_keeps_its_probability():
    fen = "8/4P3/8/8/8/8/k7/4K3 w - - 0 1"
    df = build(Game(start_fen=fen), specials={0: {"e7e8q": 0.9}}, counts={})
    assert df.loc["e7e8q", "h315_policy_prob"] == np.float32(0.9)
    assert df.loc["e7e8q", "r3_policy_rank"] == 1 and df.loc["e7e8n", "r3_policy_prob"] > 0


def test_a_mating_move_has_no_depth10_score():
    fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
    board = chess.Board(fen)
    scores = {u: 10000 if u == "a1a8" else 0 for u in legal(board)}  # the rule removes the mate
    df = build(Game(start_fen=fen), scores={0: scores}, counts={})
    n_scored = len(legal(board)) - 1
    row = df.loc["a1a8"]
    assert np.isnan(row.d10_eval_cp) and np.isnan(row.d10_eval_vs_best)
    assert row.d10_eval_rank == n_scored and row.d10_eval_rank_pct == 0
    assert (df.n_legal_moves == n_scored).all()


def test_every_move_ends_the_game():
    fen = "b7/7p/7P/8/3Q4/4K3/3q4/3k4 w - - 0 1"  # the only legal move, Qxd2, mates
    df = build(Game(start_fen=fen), scores={0: {"d4d2": None}}, counts={})
    assert list(df.index) == ["d4d2"]
    search_fields = [f"{t}_{f}" for t in ("h315", "r3") for f in mi.POLICY_FIELDS[8:]]
    for col in (*mi.MISSING_WITHOUT_D10, *search_fields):
        assert df[col].isna().all(), col
    assert (df.n_legal_moves == 0).all() and (df.eval_delta == 0).all()
    assert (df.h315_policy_prob == 1).all() and (df.r3_policy_rank == 1).all()


def test_mate_scores_are_flat():
    board = chess.Board()
    entries = [{"m": u, "cp": 9993 if u == "e2e4" else 0, "pv": ""} for u in legal(board)]
    fixed = mi.release_d10_entries(board, {"legal_evals_d10": json.dumps(entries)})
    assert next(e["cp"] for e in fixed if e["m"] == "e2e4") == 10000


def test_previous_depth12_reply():
    game = Game(moves=("e2e4",))
    empty = {"pv_3": "", "pv_4": "", "pv_5": ""}
    lines = {**empty, "pv_1": "e2e4 c7c5 g1f3 d7d6", "pv_2": "d2d4 g8f6 c2c4 e7e6", "pv_3": "g1f3 d7d5"}
    df = build(game, pvs={0: lines})
    assert df.loc["c7c5", "sf_prev_reply_d12"] == 1 and df.sf_prev_reply_d12.sum() == 1
    df = build(game, pvs={0: {**empty, "pv_1": "d2d4 g8f6", "pv_2": "g1f3 d7d5"}})
    assert (df.sf_prev_reply_d12 == 0).all()  # the played move is not a first move
    df = build(game, pvs={0: {**empty, "pv_1": "e2e4", "pv_2": "d2d4 g8f6"}})
    assert df.sf_prev_reply_d12.isna().all()  # the played line has one move


def test_previous_position_inputs():
    game = Game(moves=("e2e4", "d7d5", "e4d5"))
    df = build(game, specials={2: {"e4d5": 0.6}})
    assert (df.prev_piece_type == chess.PAWN).all() and (df.prev_was_capture == 1).all()
    assert df.loc["d8d5", "is_recapture"] == 1 and df.loc["d8d5", "captures_moved_piece"] == 1
    assert (df.h315_prev_policy_prob == np.float32(0.6)).all()
    assert not df.prev_d10_loss.isna().any() and not df.h315_wdl_ev_prev.isna().any()
    # the WDL lags read the previous triple from the previous mover's view
    assert np.allclose(df.h315_wdl_ev_prev, 1 - (0.3 + 0.5 * 0.5), atol=1e-6)


def test_repetition_counts():
    game = Game(moves=("g1f3", "g8f6", "f3g1", "f6g8"))
    df = build(game)
    assert (df.rep_seen_before == 1).all() and (df.rep_threefold == 0).all()
    assert df.loc["g1f3", "cand_repeats_position"] == 1 and df.loc["e2e4", "cand_repeats_position"] == 0


def test_opening_index_counts_and_out_plies():
    b = boards_of(Game(moves=("e2e4", "e7e5")))
    counts = {b[0].fen(): 9, b[2].fen(): 4}  # the position after 1.e4 is not in the index
    df = build(Game(moves=("e2e4", "e7e5")), counts=counts)
    assert df.book_log_count.iloc[0] == np.float32(math.log1p(4))
    assert (df.book_out_plies == 2).all()  # left the index at ply 1, counted as 1


def test_index_key_uses_legal_en_passant_only():
    after = boards_of(Game(moves=("e2e4",)))[1]
    fen_with_ep = after.fen(en_passant="fen")
    assert " e3 " in fen_with_ep and " e3 " not in after.fen()
    df = build(Game(start_fen=fen_with_ep), counts={after.fen(): 7})
    assert df.book_log_count.iloc[0] == np.float32(math.log1p(7))


def test_bare_fen_takes_ply0_values():
    fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/P3BPPP/R2QKB1R b KQ - 2 9"
    df = build(Game(start_fen=fen), counts={})
    assert (df.ply == 17).all()  # move 9, Black to move
    assert df.prev_piece_type.isna().all() and df.sf_prev_reply_d12.isna().all()
    assert (df.eval_delta == 0).all() and (df.rep_seen_before == 0).all()
    assert (df.book_out_plies == 1).all()  # the starting position is not in this index


# ---------------------------------------------------------------------------------------------
# Replay of held-out release rows
# ---------------------------------------------------------------------------------------------

#: Columns compared with a tolerance of 1e-6; every other column must be equal.
FLOAT_COLUMNS = {
    "d10_eval_rank_pct", "eval_std", "book_log_count", "centralization_delta",
    *(f"{t}_{f}" for t in ("h315", "r3") for f in (
        "policy_prob", "log_policy_prob", "policy_rank_pct", "policy_entropy", "prev_policy_prob",
        "prev_log_policy_prob", "prev_policy_rank_pct", "pmass_good50", "pmass_good100",
        "pmass_bad200", "p_engine_best", "offer_mass_save_alt")),
    *(f"h315_{f}" for f in mi.WDL_FIELDS),
}  # fmt: skip
GROUPS = {
    "stockfish": [
        *(f for f in mi.FEATURES if f.startswith(("d10_", "is_pv"))),
        "best_eval", "eval_spread", "n_legal_moves", "n_good_moves", "eval_std", "n_within100",
        "is_only_reasonable", "offer_n_save_alt", "eval_delta", "prev_d10_loss", "sf_prev_reply_d12",
    ],
    "previous_move": ["is_recapture", "captures_moved_piece", "responds_to_attack",
                      "prev_piece_type", "prev_was_capture", "n_newly_attacked"],
    "opening_index": ["book_log_count", "book_out_plies"],
    "ratings": ["stm_elo", "opp_elo", "elo_diff_stm"],
    "ply": ["ply"],
    "dsc315": [f for f in mi.FEATURES if f.startswith("h315_")],
    "tuned": [f for f in mi.FEATURES if f.startswith("r3_")],
    "repetition": list(mi.REPETITION_NAMES),
}  # fmt: skip
GROUPS["board_see"] = [f for f in mi.FEATURES if not any(f in g for g in GROUPS.values())]


def _fixture_games(directory: Path) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    games = json.loads((directory / "games.json").read_text())
    frames = {
        name: pd.read_parquet(directory / f"fixture_{name}.parquet")
        for name in ("tables", "scores", "searches", "positions", "dsc", "leela")
    }
    return games, frames


def replay(directory: Path = FIXTURE, *, limit: int | None = None, models: Path | None = None,
           index: Path = INDEX) -> dict:  # fmt: skip
    """Rebuild every position of the fixture games and compare with the release tables; with
    ``models``, also score both and compare with the stored held-out scores."""
    start = time.monotonic()
    games, f = _fixture_games(directory)
    games = games[:limit] if limit else games
    opening = mi.load_opening_index(index, verify=True)
    cols = list(mi.FEATURES)
    tol = np.array([1e-6 if c in FLOAT_COLUMNS else 0.0 for c in cols])
    cells = np.zeros(len(cols), np.int64)
    bad = np.zeros(len(cols), np.int64)
    worst = np.zeros(len(cols))
    classes: dict[tuple[str, str], dict] = {}
    fen_checks = {"equal": 0, "fen_en_passant_form": 0, "different": 0}
    built_all, stored_all = [], []
    positions = 0
    for g in games:
        table = f["tables"][f["tables"].game_id == g["game_id"]]
        plies = sorted(table.ply.unique())
        played = [table[(table.ply == p) & (table.target == 1)].move_uci.item() for p in plies]
        sf = f["searches"][f["searches"].game_id == g["sf_game_id"]].set_index("ply")
        fens = f["positions"][f["positions"].game_id == g["sf_game_id"]].set_index("ply").fen
        dsc = f["dsc"][f["dsc"].game_id == g["game_id"]].set_index("ply")
        leela = f["leela"][f["leela"].fingerprint == g["fingerprint"]].set_index("ply")
        searches = {int(p): {k: (None if isinstance(v, float) and math.isnan(v) else v)
                             for k, v in sf.loc[p].items()} for p in sf.index}  # fmt: skip
        board = chess.Board()
        outs = {}
        for p in plies:
            d = dsc.loc[p]
            black, draw, white = (float(d[k]) for k in ("dsc_p_black_win", "dsc_p_draw", "dsc_p_white_win"))
            mover = (black, draw, white) if board.turn else (white, draw, black)
            r = leela.loc[p]
            if r.played_uci != played[p]:
                raise AssertionError(f"{g['game_id']} ply {p}: Leela unit has another move")
            outs[int(p)] = mi.PositionNets(
                dsc315=DSCOut(probs=json.loads(d.dsc_probs), wdl=mover),
                tuned=PolicyOut(probs=dict(zip(r.moves, (float(x) for x in r.probs), strict=True))),
            )
            stored_fen = fens.loc[p]
            key = ("equal" if stored_fen == board.fen()
                   else "fen_en_passant_form" if stored_fen == board.fen(en_passant="fen")
                   else "different")  # fmt: skip
            fen_checks[key] += 1
            board.push_uci(played[p])
        for p in plies:
            game = Game(moves=tuple(played[:p]))
            built = mi.build_move_inputs(game, searches, outs, g["white_elo"], g["black_elo"], opening)
            stored = table[table.ply == p]
            if list(built.index) != list(stored.move_uci):
                raise AssertionError(f"{g['game_id']} ply {p}: legal move order differs")
            a = built[cols].to_numpy(np.float64)
            b = stored[cols].to_numpy(np.float32).astype(np.float64)
            nan_a, nan_b = np.isnan(a), np.isnan(b)
            diff = np.where(~nan_a & ~nan_b, np.abs(a - b), 0.0)
            miss = (nan_a != nan_b) | (diff > tol)
            cells += len(a)
            bad += miss.sum(axis=0)
            worst = np.maximum(worst, diff.max(axis=0))
            for i, j in zip(*np.nonzero(miss), strict=True):
                kind = "missing on one side" if nan_a[i, j] != nan_b[i, j] else "value"
                c = classes.setdefault((cols[j], kind), {"cells": 0, "examples": []})
                c["cells"] += 1
                if len(c["examples"]) < 3:
                    c["examples"].append({"game_id": g["game_id"], "ply": int(p),
                                          "move": stored.move_uci.iloc[i],
                                          "built": None if nan_a[i, j] else float(a[i, j]),
                                          "table": None if nan_b[i, j] else float(b[i, j])})  # fmt: skip
            built_all.append(built.assign(game_id=g["game_id"], ply_key=int(p)))
            stored_all.append(stored)
            positions += 1
    by_column = {c: {"cells": int(cells[j]), "mismatches": int(bad[j]), "max_abs_diff": float(worst[j])}
                 for j, c in enumerate(cols)}  # fmt: skip
    groups = {}
    for name, members in GROUPS.items():
        n = sum(by_column[c]["cells"] for c in members)
        m = sum(by_column[c]["mismatches"] for c in members)
        groups[name] = {"inputs": len(members), "cells": n, "mismatches": m, "match_rate": 1 - m / n}
    out = {
        "games": len(games), "positions": positions, "moves": int(cells[0]),
        "groups": groups,
        "mismatch_classes": [{"input": k[0], "kind": k[1], **v} for k, v in sorted(classes.items())],
        "stored_fen_form": fen_checks,
        "tolerance": "equal; 1e-6 absolute for the FLOAT_COLUMNS; same missing pattern",
        "columns": by_column,
    }
    if models is not None:
        out["scoring"] = score(pd.concat(built_all), pd.concat(stored_all), f["scores"], models)
    out["seconds"] = round(time.monotonic() - start, 1)
    return out


def score(built: pd.DataFrame, stored: pd.DataFrame, scores: pd.DataFrame, models: Path) -> dict:
    """Score the rebuilt rows and the table rows with release122a; compare with stored scores."""
    from chessds_chomp.models import MoveModel

    model = MoveModel.load(models, threads=4)
    keys = ["game_id", "ply", "move_uci"]
    ref = stored[keys + ["target"]].merge(scores[keys + ["score", "prob"]], on=keys, how="left",
                                          validate="one_to_one")  # fmt: skip
    if ref.prob.isna().any():
        raise AssertionError("a table row has no stored score")
    z_built, z_table = model.scores(built), model.scores(stored)
    group = (ref.game_id + "/" + ref.ply.astype(str)).to_numpy()
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    sizes = np.diff(np.r_[starts, len(group)])

    def softmax(z: np.ndarray) -> np.ndarray:
        m = np.maximum.reduceat(z, starts)
        e = np.exp(z - np.repeat(m, sizes))
        return e / np.repeat(np.add.reduceat(e, starts), sizes)

    def first(z: np.ndarray) -> np.ndarray:
        """The rows holding their position's highest score (all of them when tied)."""
        top = np.maximum.reduceat(z, starts)
        return np.repeat(top, sizes) == z

    p_built, p_table, p_ref = softmax(z_built), softmax(z_table), ref.prob.to_numpy(np.float64)
    played = ref.target.to_numpy() == 1
    z_ref = ref.score.to_numpy(np.float64)
    same_first = [
        bool(np.array_equal(a, b))
        for a, b in zip(np.split(first(z_built), starts[1:]), np.split(first(z_ref), starts[1:]),
                        strict=True)
    ]  # fmt: skip
    return {
        "positions": int(len(starts)),
        "max_abs_probability_diff_rebuilt_vs_stored": float(np.abs(p_built - p_ref).max()),
        "max_abs_probability_diff_table_rows_vs_stored": float(np.abs(p_table - p_ref).max()),
        "max_abs_score_diff_rebuilt_vs_stored": float(np.abs(z_built - z_ref).max()),
        "max_abs_score_diff_table_rows_vs_stored": float(np.abs(z_table - ref.score.to_numpy()).max()),
        "first_choice_agreement_rebuilt_vs_stored": float(np.mean(same_first)),
        "log_loss_played_rebuilt": float(-np.log(p_built[played]).mean()),
        "log_loss_played_stored": float(-np.log(p_ref[played]).mean()),
    }


@pytest.mark.skipif(
    not (FIXTURE / "fixture_tables.parquet").exists() or not (INDEX / "keys.npy").exists(),
    reason="private replay fixture or opening index not present",
)
def test_replay_matches_release_tables():
    result = replay(limit=3)
    assert result["positions"] > 100
    assert result["mismatch_classes"] == [], result["mismatch_classes"][:5]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay the fixture games and write a receipt.")
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-scoring", action="store_true")
    a = ap.parse_args()
    result = replay(limit=a.limit, models=None if a.no_scoring else MODELS)
    module = PACKAGE / "chessds_chomp/move_inputs.py"
    result = {
        "check": "release122a held-out rows (holdout_final) rebuilt from their stored searches "
                 "and stored network outputs by chessds_chomp.move_inputs",
        "move_inputs_sha256": _sha256(module),
        "models_sha256": _sha256(PACKAGE / "chessds_chomp/models.py"),
        "fixture_receipt_sha256": _sha256(FIXTURE / "fixture_receipt.json"),
        **result,
    }  # fmt: skip
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "columns"}, indent=1))


if __name__ == "__main__":
    main()
