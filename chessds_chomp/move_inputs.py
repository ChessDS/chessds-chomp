# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: B905, F841, UP037  (only the verbatim vendored sections trip these; kept verbatim)
"""The release move model's inputs (release122a): 122 per legal move of the current position.

``build_move_inputs(game, searches, nets, white_elo, black_elo, book)`` returns a DataFrame with
one row per legal move of the position after ``game.moves`` (python-chess generation order, index
= UCI move), the 122 columns of release122a's ``config.json`` in order (:data:`FEATURES`),
float32, NaN exactly where the training tables had NaN.

Arguments
    ``game``      ``networks.Game``: the starting FEN and the UCI moves played. The keys of
                  ``searches`` and ``nets`` count moves from ``game.start_fen`` (0 = the start,
                  ``len(game.moves)`` = the current position).
    ``searches``  ply -> Stockfish record with training's keys and side-to-move scores
                  (``stockfish.Stockfish.search``, or a row of a stored training chunk). The
                  current ply is required. The previous ply supplies ``eval_delta``,
                  ``prev_d10_loss`` (its ``legal_evals_d10``) and ``sf_prev_reply_d12`` (its
                  ``pv_1..pv_5``); a depth-12-only record is enough for the reply.
    ``nets``      ply -> :class:`PositionNets` (DSC-315M output and tuned-network output) for
                  the current ply and, for the six ``prev_*`` policy inputs and the four WDL
                  lags, the previous ply.
    ``white_elo``, ``black_elo``  ratings for ``stm_elo``, ``opp_elo``, ``elo_diff_stm``. ``None``
                  becomes 2700, as ChessDS's site code does; training rows always had real
                  ratings, all 2400 or more. The networks take ratings separately (their own
                  defaults: DSC 2578, tuned network 2578 plus a missing flag).
    ``book``      :class:`OpeningIndex` on the release's cleaned opening index
                  (``tables/opening_index``: keys.npy, counts.npy, manifest sha256 9bed1b5a...).

How training built the rows, and what this module reproduces
    ChessDS's training pipeline built the release tables from the stored searches and stored
    network outputs:

    * 79 inputs (board, SEE, the depth-1/2/3, 10, 12 and deep search flags and aggregates, the
      previous move, ratings, ``ply`` and the two opening-index inputs) by the feature extractor
      of ChessDS's site code, ``assemble_move_predictor_features``, as of 22 November 2026.
      Vendored below from that version (its ``feature_extractor``, ``move_context``, ``see``,
      ``policy_index`` and ``book_index`` modules were unchanged from 16 October 2026 to then),
      called exactly as the table builder called it: an empty policy (the extractor's own policy
      inputs are not release inputs), the previous position's FEN, move, depth-10 scores and
      white-relative best score.
    * 38 network inputs (``h315_*``, ``r3_*``, ``h315_wdl_*``) by the table builder's network
      step; vendored from the site code's ``move_network_inputs`` module (tested value for value
      against the builder's output), which keeps the queen-promotion spelling.
    * ``sf_prev_reply_d12``: training's reply helper (``public_d12_reply.py``).
    * The four repetition inputs: training's repetition helper (``public_repetition.py``).
    * The opening index lookup: the site code's ``book_index`` module.

    ``VENDORED`` lists each source file's sha256. Code that feeds no release input was left out;
    ``move_history_features`` is cut down to ``eval_delta``, its only release input, and
    ``RepetitionHistory`` accepts a starting FEN (see below). The code is otherwise verbatim,
    apart from three renamed module constants (``_SEE_VALUES``, ``_CONTEXT_VALUES``,
    ``NETWORK_NAMES``/``REPETITION_NAMES``/``repetition_flags``) so the sources can share one
    module; comments that cited private source files were reworded.

Conventions the tables follow (each one is applied here)
    * Policies (both networks): a raw probability under 1e-6 is dropped (probability 0); the
      rest are rounded to six decimals, never renormalised, kept in ascending 4,672-index order.
      ``log_policy_prob`` is ``ln(max(p, 1e-10))`` (-23.0259 for a dropped move). The rank counts
      down the rounded values, ties in 4,672-index order; a dropped move ranks one past the kept
      moves and its rank share is negative. Entropy is computed on the raw legal distribution
      (term floor -100). The policy-times-search fields sum float32 values in float64.
    * Queen promotions keep the legal spelling ``e7e8q`` in both current policies and in the
      predecessor (``queen_convention``); the vendored ``normalize_policy_probs`` drops the
      ``q`` and :func:`stored_policy` puts it back.
    * The stored network values (training's DSC-315M side tables, the "sidecars", and
      training's Leela scoring of the tuned network): DSC-315M's probabilities are the float64
      softmax of its float32 legal-move logits, written with nine significant digits; its WDL
      triple is a float32 softmax; the tuned network's probabilities are float32.
      :func:`dsc_policy`, :func:`tuned_policy` and :func:`white_wdl` apply the same forms to
      live outputs. DSC probabilities computed in float32 instead
      differ from training's by up to about 3e-8, enough to move about 0.16% of the DSC policy
      values by one millionth (measured on the replay games: model probabilities moved by at
      most 0.0034, first choice unchanged).
    * Depth 10 (``sf18-d10-flat-mate-missing-no-reply-v1``): mates are a flat +-10000; a move
      after which the opponent has no legal move (it mates or stalemates) has no score, so its
      five ``d10_*`` inputs are NaN, it ranks with the number of scored moves, has rank share 0
      and is not counted in ``n_legal_moves``. Ranks of equal scores keep python-chess order. If
      no move has a score (every move ends the game), every depth-10 input is NaN,
      ``n_legal_moves`` is 0 and ``eval_delta`` is 0.
    * Opening index: key = ``pandas.util.hash_array`` of FEN fields 1-4 as python-chess writes
      them (en passant square only when an en passant capture is legal); ``book_log_count`` =
      ``log1p(count)`` with the raw count (training subtracted one only on fitting rows);
      ``book_out_plies`` = plies since the first position of the game with count 0, counting
      that position as 1, 0 while every position so far is in the index.
    * Reply (``previous-played-d12-multipv5-full-uci-v1``): 1 for the candidate that is the
      second move of the previous position's depth-12 line whose first move was played, else 0;
      all NaN at the first position, when no line has a second move or the played line has
      only one move; all 0 when the played move is not among the five first moves.
    * Repetition (``standard-game-causal-repetitions-v1``): counts of earlier occurrences of the
      position (python-chess transposition key) and of each candidate's resulting position.

Starting from a bare FEN, or without the previous position's records (accuracy not measured)
    Every input that reads an earlier position takes the value a training row had at ply 0, the
    only place training saw those values: ``prev_piece_type``, ``prev_d10_loss``,
    the six network ``prev_*`` inputs, the four WDL lags and ``sf_prev_reply_d12`` are NaN;
    ``eval_delta``, ``prev_was_capture``, ``n_newly_attacked``, ``is_recapture``,
    ``captures_moved_piece`` and ``responds_to_attack`` are 0; the repetition inputs count only
    the positions known (0 at the starting position); ``book_out_plies`` counts only the
    positions known (1 or 0 at the starting position). ``ply`` is the game ply from the FEN's
    move number and side to move, as training's ply counted from the game's first move. In
    training these values came with the starting position only; mid-game they are combinations
    the model never saw, and the networks read an empty history. The previous position's board
    and move, when known, still give the six previous-move board inputs; only the inputs from
    a missing search or network output take their ply-0 values. A game from a non-standard
    starting FEN counts repetitions from that FEN (training's repetition helper marks such games
    unknown, NaN, which the trees treat as 0 here because no training row had NaN there).
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: release122a's 122 inputs, in its ``config.json`` order (features sha256 1536a9e1...).
FEATURES: tuple[str, ...] = (
    "d10_eval_cp", "d10_eval_rank", "d10_eval_rank_pct", "d10_eval_vs_best", "d10_eval_vs_worst",
    "is_pv_d1", "is_pv_d2", "is_pv_d3", "piece_type", "is_capture", "capture_value", "is_check",
    "is_promotion", "is_castling", "is_en_passant", "delta_dist_to_opp_king",
    "distance_to_opp_king", "distance_to_own_king", "see_value", "material_offered", "best_eval",
    "eval_spread", "n_legal_moves", "n_good_moves", "eval_std", "material_total",
    "material_diff_stm", "stm_pawns", "stm_knights", "stm_bishops", "stm_rooks", "stm_queens",
    "opp_pawns", "opp_knights", "opp_bishops", "opp_rooks", "opp_queens", "stm_pawn_islands",
    "opp_pawn_islands", "stm_doubled_pawns", "opp_doubled_pawns", "stm_isolated_pawns",
    "opp_isolated_pawns", "stm_passed_pawns", "opp_passed_pawns", "opposite_color_bishops",
    "eval_delta", "stm_elo", "opp_elo", "elo_diff_stm", "is_pv1_d12", "is_pv2_d12", "is_pv3_d12",
    "is_pv4_d12", "is_pv5_d12", "is_pv1_deep", "offer_hang", "offer_sac", "offer_sac1",
    "offer_n_save_alt", "prev_d10_loss", "book_log_count", "book_out_plies", "is_recapture",
    "captures_moved_piece", "responds_to_attack", "n_new_threats", "n_attacked_by_moved",
    "n_opp_attacked_after", "centralization_delta", "to_sq_pawn_defended", "leaves_back_rank",
    "in_check", "prev_piece_type", "prev_was_capture", "n_newly_attacked", "n_within100",
    "is_only_reasonable", "ply",
    "h315_policy_prob", "h315_log_policy_prob", "h315_policy_rank", "h315_policy_rank_pct",
    "h315_policy_entropy", "h315_prev_policy_prob", "h315_prev_log_policy_prob",
    "h315_prev_policy_rank_pct", "h315_eval_policy_rank_gap", "h315_pmass_good50",
    "h315_pmass_good100", "h315_pmass_bad200", "h315_p_engine_best",
    "h315_policy_top_is_engine_top", "h315_offer_mass_save_alt",
    "r3_policy_prob", "r3_log_policy_prob", "r3_policy_rank", "r3_policy_rank_pct",
    "r3_policy_entropy", "r3_prev_policy_prob", "r3_prev_log_policy_prob",
    "r3_prev_policy_rank_pct", "r3_eval_policy_rank_gap", "r3_pmass_good50", "r3_pmass_good100",
    "r3_pmass_bad200", "r3_p_engine_best", "r3_policy_top_is_engine_top",
    "r3_offer_mass_save_alt",
    "h315_wdl_pw", "h315_wdl_pd", "h315_wdl_pl", "h315_wdl_ev", "h315_wdl_ev_prev",
    "h315_wdl_ev_change", "h315_wdl_pd_prev", "h315_wdl_pd_change",
    "sf_prev_reply_d12",
    "rep_seen_before", "rep_threefold", "cand_repeats_position", "cand_makes_threefold",
)  # fmt: skip
BASE_FEATURES = FEATURES[:79]  # the vendored extractor's inputs, ``ply`` last
#: The conventions release122a's config.json records; :func:`check_model_config` compares them.
CONVENTIONS = {
    "d10_convention": "sf18-d10-flat-mate-missing-no-reply-v1",
    "queen_convention": "legal UCI suffix q, both current policies and predecessor",
    "reply_version": "previous-played-d12-multipv5-full-uci-v1",
    "repetition_version": "standard-game-causal-repetitions-v1",
}
#: sha256 of each vendored source file (ChessDS's site code and training code).
VENDORED = {
    "site code engine/policy_index.py": "d989920cc5f76549353268cff83d66ddc0648ff5315a471e1158bad82c8c7ec2",
    "site code engine/see.py": "139a99b4bb4b86eec7b4b1a327cb3772d6b931118315627ddc980a644573f805",
    "site code engine/move_context.py": "c7c2db35995a5ddf6c67e175e1783ecb25035696010476554969609fa8d44682",
    "site code engine/feature_extractor.py": "0fc8c266feee80422b2e93c67e39e229b449e0762d60f4feeeac7f4d336c90b2",
    "site code engine/serving/move_network_inputs.py": "4a90a40b9a76e472a86c5d399a23def754704bbd15951384227da0309f2252e8",
    "training code public_d12_reply.py": "57b6440293bf8305281a05f4c94707d365ad46d99638e7d64986a81223d23ff0",
    "training code public_repetition.py": "4d26882b54466a613144c3c6217aa6df96884381268e437e75794b522c9bba76",
    "site code engine/book_index.py": "f22bf190e845ac682667978b82ea98c5584457a00baaf6a057a2de92a90e45a9",
}  # fmt: skip

PV_KEYS = ("pv_d1", "pv_d2", "pv_d3", "pv_1", "pv_2", "pv_3", "pv_4", "pv_5", "pv_deep")
MATE_SCORE = 10000
#: A stored |score| in [9900, 10000) is a mate written with its distance, as records written by
#: ChessDS's site store mates (training's records store a flat +-10000).
ARCHIVE_MATE_FLOOR = 9900
#: DSC-315M probabilities in training's sidecars: nine significant digits of a float64 softmax.
DSC_POLICY_DIGITS = 9
#: The extractor inputs that training blanked when no move had a depth-10 score.
MISSING_WITHOUT_D10 = (
    "d10_eval_cp",
    "d10_eval_rank",
    "d10_eval_rank_pct",
    "d10_eval_vs_best",
    "d10_eval_vs_worst",
    "best_eval",
    "eval_spread",
    "n_good_moves",
    "eval_std",
    "offer_n_save_alt",
    "n_within100",
    "is_only_reasonable",
)


def check_model_config(config: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless ``config`` (release122a's config.json) names exactly these
    inputs in this order and records the conventions this module applies."""
    if list(config.get("features", ())) != list(FEATURES):
        raise ValueError("the model's inputs are not release122a's 122 inputs in order")
    for key, value in CONVENTIONS.items():
        if config.get(key) != value:
            raise ValueError(f"model {key} is {config.get(key)!r}, this module applies {value!r}")


# ---------------------------------------------------------------------------------------------
# Supporting pieces for the vendored extractor: the one history field and the one history input
# release122a reads.
# ---------------------------------------------------------------------------------------------


@dataclass
class PositionHistory:
    """The site code's ``PositionHistory`` cut down to the field the move inputs read: the
    white-relative best depth-10 score of each earlier ply (None where unknown)."""

    d10_best_white: list[float | None] = field(default_factory=list)


def move_history_features(
    series: list[float | None], ply: int, *, white_to_move: bool | None = None
) -> dict[str, float]:
    """``eval_delta`` of the site code's ``move_history_features`` (its other six outputs are not
    release inputs): the change of the white-relative depth-10 best score from the previous ply
    to this one, from the mover's view; 0 when either value is missing (pandas ``diff`` filled
    with 0, as training computed it)."""

    def valid(v: float | None) -> bool:
        return v is not None and not math.isnan(v)

    now = series[ply] if ply < len(series) else None
    before = series[ply - 1] if 0 < ply <= len(series) else None
    white_stm = (ply % 2 == 0) if white_to_move is None else white_to_move
    sign = 1.0 if white_stm else -1.0
    delta = now - before if valid(now) and valid(before) else math.nan  # type: ignore[operator]
    d_now = delta if valid(delta) else 0.0
    return {"eval_delta": d_now * sign}


# =============================================================================================
# Vendored sources (inference only). Each section starts with its source file; VENDORED holds
# the sha256 of each file.
# =============================================================================================

# ---- policy_index (policy_index.py) ------------------------------------------


# Training-cache dictionary rule (see module docstring).
POLICY_PROB_FLOOR = 1e-6


POLICY_PROB_DECIMALS = 6


# Queen-type move directions (dr, df) from side-to-move perspective.
# N=forward (towards opponent), E=right (towards h-file).
QUEEN_DIRS = [
    (1, 0),    # 0: N
    (1, 1),    # 1: NE
    (0, 1),    # 2: E
    (-1, 1),   # 3: SE
    (-1, 0),   # 4: S
    (-1, -1),  # 5: SW
    (0, -1),   # 6: W
    (1, -1),   # 7: NW
]


# Knight move offsets (dr, df).
KNIGHT_MOVES = [
    (2, 1), (2, -1), (1, 2), (1, -2),
    (-2, 1), (-2, -1), (-1, 2), (-1, -2),
]


_KNIGHT_LOOKUP: dict[tuple[int, int], int] = {
    (dr, df): i for i, (dr, df) in enumerate(KNIGHT_MOVES)
}


def _delta_to_channel(dr: int, df: int, promotion: int | None) -> int:
    """Convert move delta to policy channel (0-72).

    Args:
        dr: Rank delta (oriented from side-to-move perspective).
        df: File delta.
        promotion: chess.KNIGHT/BISHOP/ROOK/QUEEN or None.
    """
    # Underpromotion (not queen)
    if promotion is not None and promotion != chess.QUEEN:
        dir_idx = df + 1  # -1 -> 0, 0 -> 1, 1 -> 2
        piece_idx = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[promotion]
        return 64 + dir_idx * 3 + piece_idx

    # Knight move
    key = (dr, df)
    if key in _KNIGHT_LOOKUP:
        return 56 + _KNIGHT_LOOKUP[key]

    # Queen-type move (includes pawn moves and queen promotions)
    if dr == 0:
        direction = 2 if df > 0 else 6
    elif df == 0:
        direction = 0 if dr > 0 else 4
    elif dr > 0:
        direction = 1 if df > 0 else 7
    else:
        direction = 3 if df > 0 else 5

    distance = max(abs(dr), abs(df))
    return direction * 7 + (distance - 1)


def uci_to_index(uci: str, is_white_turn: bool) -> int:
    """Convert UCI move string to policy index (0-4671).

    Args:
        uci: UCI move string (e.g., "e2e4", "e7e8q").
        is_white_turn: True if white to move.
    """
    from_file = ord(uci[0]) - ord("a")
    from_rank = int(uci[1]) - 1
    to_file = ord(uci[2]) - ord("a")
    to_rank = int(uci[3]) - 1

    promotion = None
    if len(uci) > 4:
        promotion = {
            "n": chess.KNIGHT, "b": chess.BISHOP,
            "r": chess.ROOK, "q": chess.QUEEN,
        }[uci[4].lower()]

    if not is_white_turn:
        from_rank = 7 - from_rank
        to_rank = 7 - to_rank

    dr = to_rank - from_rank
    df = to_file - from_file
    channel = _delta_to_channel(dr, df, promotion)
    from_sq = from_rank * 8 + from_file
    return from_sq * 73 + channel


def index_to_uci(index: int, is_white_turn: bool) -> str:
    """Convert policy index back to UCI string.

    Note: Queen promotions are returned without the 'q' suffix since
    we can't distinguish them from regular moves without board context.
    """
    from_sq = index // 73
    channel = index % 73
    from_rank = from_sq // 8
    from_file = from_sq % 8

    promotion_str = ""

    if channel < 56:
        # Queen-type move
        direction = channel // 7
        distance = channel % 7 + 1
        dr, df = QUEEN_DIRS[direction]
        to_rank = from_rank + dr * distance
        to_file = from_file + df * distance
    elif channel < 64:
        # Knight move
        knight_idx = channel - 56
        dr, df = KNIGHT_MOVES[knight_idx]
        to_rank = from_rank + dr
        to_file = from_file + df
    else:
        # Underpromotion
        promo_idx = channel - 64
        dir_idx = promo_idx // 3
        piece_idx = promo_idx % 3
        df = dir_idx - 1
        to_rank = from_rank + 1
        to_file = from_file + df
        promotion_str = "nbr"[piece_idx]

    # Convert back from oriented to real squares
    if not is_white_turn:
        from_rank = 7 - from_rank
        to_rank = 7 - to_rank

    return (
        f"{chr(ord('a') + from_file)}{from_rank + 1}"
        f"{chr(ord('a') + to_file)}{to_rank + 1}"
        f"{promotion_str}"
    )


def normalize_policy_probs(probs: dict[str, float], is_white_turn: bool) -> dict[str, float]:
    """Training-cache form of one position's policy dictionary.

    Keeps the moves whose probability is at least ``POLICY_PROB_FLOOR``, rounded to
    ``POLICY_PROB_DECIMALS`` decimals, keyed by ``index_to_uci`` and inserted in
    ascending policy-index order, so that a stable sort by probability breaks ties
    exactly as the caches did. Idempotent on an already normalized dictionary.
    """
    kept: list[tuple[int, str, float]] = []
    for uci, p in probs.items():
        if p is None or p < POLICY_PROB_FLOOR:
            continue
        idx = uci_to_index(uci, is_white_turn)
        kept.append((idx, index_to_uci(idx, is_white_turn), round(float(p), POLICY_PROB_DECIMALS)))
    kept.sort(key=lambda t: t[0])
    return {uci: p for _, uci, p in kept}


# ---- see (see.py) ------------------------------------------------------------


# Piece values for SEE (standard centipawn-ish scale)
_SEE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,  # king can capture but can't be "won"
}


def _least_valuable_attacker(
    board: chess.Board, square: chess.Square, color: chess.Color,
) -> chess.Square | None:
    """Find the least valuable piece of `color` attacking `square`."""
    best_sq = None
    best_val = 999
    for attacker_sq in board.attackers(color, square):
        piece = board.piece_at(attacker_sq)
        if piece is None:
            continue
        val = _SEE_VALUES.get(piece.piece_type, 0)
        if val < best_val:
            best_val = val
            best_sq = attacker_sq
    return best_sq


def see_capture(board: chess.Board, move: chess.Move) -> int:
    """Static Exchange Evaluation for a capture move.

    Returns the material gain for the side making the move.
    Positive = the capture sequence is profitable for the attacker.

    Uses the standard SEE algorithm: alternating captures with least
    valuable attacker, using negamax with stand-pat (can choose not
    to recapture).
    """
    target_square = move.to_square
    target_piece = board.piece_at(target_square)
    is_ep = board.is_en_passant(move)
    if target_piece is None and not is_ep:
        return 0  # not a capture

    # Build the gain list: gain[i] = material value captured at depth i
    gain = []
    if is_ep:
        gain.append(1)  # pawn value — captured pawn sits beside the target square
    else:
        gain.append(_SEE_VALUES.get(target_piece.piece_type, 0))

    # Make a copy to simulate captures
    b = board.copy()
    attacker_piece = b.piece_at(move.from_square)
    if attacker_piece is None:
        return 0

    # Track the piece currently sitting on the target square
    current_piece_value = _SEE_VALUES.get(attacker_piece.piece_type, 0)

    # Simulate the first capture
    b.set_piece_at(target_square, attacker_piece)
    b.set_piece_at(move.from_square, None)

    # En passant: remove the captured pawn (same file as target, rank of the mover)
    if is_ep:
        ep_square = chess.square(move.to_square % 8, move.from_square // 8)
        b.set_piece_at(ep_square, None)

    side = not attacker_piece.color  # opponent's turn to recapture
    depth = 1

    while True:
        attacker_sq = _least_valuable_attacker(b, target_square, side)
        if attacker_sq is None:
            break  # no more attackers

        new_attacker = b.piece_at(attacker_sq)
        if new_attacker is None:
            break

        # Don't capture with king if the square is still attacked — check
        # BEFORE recording the gain, so a disallowed king recapture doesn't
        # get counted in the propagation.
        if new_attacker.piece_type == chess.KING:
            if b.attackers(not side, target_square) - {attacker_sq}:
                break  # king can't capture into check

        # The gain at this depth = value of piece on target - our losses so far
        gain.append(current_piece_value)
        current_piece_value = _SEE_VALUES.get(new_attacker.piece_type, 0)

        b.set_piece_at(target_square, new_attacker)
        b.set_piece_at(attacker_sq, None)
        side = not side
        depth += 1

        if depth > 32:  # safety
            break

    # Propagate back: at each level, the side to move can choose
    # max(0, gain[i] - gain[i+1]) — i.e., stand pat or continue
    while len(gain) > 1:
        gain[-2] -= max(0, gain[-1])
        gain.pop()

    return gain[0] if gain else 0


def max_opponent_see(board: chess.Board) -> int:
    """Find the most profitable capture the side-to-move can make.

    Returns the maximum SEE value across all legal captures.
    Positive = side to move can win material. 0 = no profitable captures.
    """
    best = 0
    for move in board.legal_moves:
        if board.is_capture(move):
            val = see_capture(board, move)
            if val > best:
                best = val
    return best


def max_see_for_color(board: chess.Board, color: chess.Color) -> int:
    """Find the most profitable capture for a specific color.

    Unlike max_opponent_see, this works regardless of whose turn it is.
    Iterates over all enemy pieces, finds attackers of the given color,
    and runs SEE on each potential capture. Uses pseudo-legal captures
    (consistent with SEE's pseudo-legal recapture chains).
    """
    enemy = not color
    best = 0
    for sq in chess.SQUARES:
        target = board.piece_at(sq)
        if target is None or target.color != enemy:
            continue
        # Find all attackers of this color on this square
        for attacker_sq in board.attackers(color, sq):
            attacker = board.piece_at(attacker_sq)
            if attacker is None:
                continue
            move = chess.Move(attacker_sq, sq)
            val = see_capture(board, move)
            if val > best:
                best = val
    return best


def king_destination(board: chess.Board, move: chess.Move) -> chess.Square:
    """The square the moving piece ends on: ``move.to_square`` except for castling,
    where it is the king's g- or c-file square on its rank. python-chess encodes
    castling on a chess960 board as king-to-rook-square (the rook may even stand on
    the king's destination); standard encodings already name the destination, so
    standard games are unchanged."""
    if board.is_castling(move):
        file = 6 if board.is_kingside_castling(move) else 2
        return chess.square(file, chess.square_rank(move.from_square))
    return move.to_square


def captured_value(board_before: chess.Board, move: chess.Move | None) -> int:
    """Value of the piece captured by `move`: 0 for non-captures and for castling,
    whose chess960 encoding names the friendly rook's square."""
    if move is None or board_before.is_castling(move):
        return 0
    captured_piece = board_before.piece_at(move.to_square)
    if captured_piece is not None:
        return _SEE_VALUES.get(captured_piece.piece_type, 0)
    if board_before.is_en_passant(move):
        return 1  # pawn
    return 0


# ---- move_context (move_context.py) ------------------------------------------


_CONTEXT_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


DEVELOPING_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def center_dist(sq: int) -> float:
    return max(abs(chess.square_file(sq) - 3.5), abs(chess.square_rank(sq) - 3.5))


def _popcount(x: int) -> int:
    return bin(x).count("1")


class PositionContext:
    """Per-position state shared by all candidate moves of one position."""

    def __init__(
        self,
        board: chess.Board,
        prev_board: chess.Board | None = None,
        prev_move: chess.Move | None = None,
    ) -> None:
        self.board = board
        self.us = board.turn
        self.opp = not board.turn
        self.in_check = board.is_check()
        self.back_rank = 0 if self.us == chess.WHITE else 7
        if prev_board is not None and prev_move is not None:
            self.prev_piece_type: int | None = prev_board.piece_type_at(prev_move.from_square)
            self.prev_was_capture = prev_board.is_capture(prev_move)
            # The square the piece ended on. Castling on a chess960 board is encoded
            # king-to-rook-square (see.king_destination); the only deviation from the
            # training module, which never saw chess960, and identical to it on
            # standard boards, where the encoding already names the destination.
            self.prev_to: int | None = king_destination(prev_board, prev_move)
        else:
            self.prev_piece_type = None
            self.prev_was_capture = False
            self.prev_to = None

        our_pieces = board.occupied_co[self.us] & ~board.kings
        attacked_now = {
            sq for sq in chess.SquareSet(our_pieces) if board.is_attacked_by(self.opp, sq)
        }
        if prev_board is not None:
            self.newly_attacked = {
                sq
                for sq in attacked_now
                if not (
                    prev_board.color_at(sq) == self.us and prev_board.is_attacked_by(self.opp, sq)
                )
            }
        else:
            self.newly_attacked = set()
        self.defended_before = {sq: board.is_attacked_by(self.us, sq) for sq in self.newly_attacked}
        self.n_newly_attacked = len(self.newly_attacked)

        opp_pieces = board.occupied_co[self.opp] & ~board.kings
        self.opp_attacked_before = {
            sq for sq in chess.SquareSet(opp_pieces) if board.is_attacked_by(self.us, sq)
        }

    def position_features(self) -> dict[str, float]:
        return {
            "in_check": float(self.in_check),
            "prev_piece_type": float("nan")
            if self.prev_piece_type is None
            else float(self.prev_piece_type),
            "prev_was_capture": float(self.prev_was_capture),
            "n_newly_attacked": float(self.n_newly_attacked),
        }

    def candidate(self, mv: chess.Move) -> dict[str, float]:
        b = self.board
        us, opp = self.us, self.opp
        # to_sq is where the piece ends (chess960 castling: the king's g/c square).
        from_sq, to_sq = mv.from_square, king_destination(b, mv)
        is_cap = b.is_capture(mv)
        piece = b.piece_type_at(from_sq)
        captures_moved = is_cap and self.prev_to == to_sq
        is_recapture = captures_moved and self.prev_was_capture
        cdelta = center_dist(from_sq) - center_dist(to_sq)
        leaves_back = piece in DEVELOPING_PIECES and chess.square_rank(from_sq) == self.back_rank

        b.push(mv)
        try:
            pawn_def = bool(b.attackers_mask(us, to_sq) & b.pawns & b.occupied_co[us])
            opp_pieces = b.occupied_co[opp] & ~b.kings
            n_moved = _popcount(b.attacks_mask(to_sq) & opp_pieces)
            n_att = 0
            n_new = 0
            for sq in chess.SquareSet(opp_pieces):
                att = b.attackers_mask(us, sq)
                if not att:
                    continue
                n_att += 1
                if sq in self.opp_attacked_before:
                    continue
                victim = _CONTEXT_VALUES[b.piece_type_at(sq)]
                min_att = min(_CONTEXT_VALUES[b.piece_type_at(a)] for a in chess.SquareSet(att))
                if min_att < victim or not b.is_attacked_by(opp, sq):
                    n_new += 1
            responds = 0
            if self.newly_attacked:
                if from_sq in self.newly_attacked:
                    responds = 1
                else:
                    for s in self.newly_attacked:
                        if not b.is_attacked_by(opp, s):
                            responds = 1
                            break
                        if not self.defended_before[s] and b.is_attacked_by(us, s):
                            responds = 1
                            break
        finally:
            b.pop()
        return {
            "is_recapture": float(is_recapture),
            "captures_moved_piece": float(captures_moved),
            "responds_to_attack": float(responds),
            "n_new_threats": float(n_new),
            "n_attacked_by_moved": float(n_moved),
            "n_opp_attacked_after": float(n_att),
            "centralization_delta": float(cdelta),
            "to_sq_pawn_defended": float(pawn_def),
            "leaves_back_rank": float(leaves_back),
        }


# ---- feature_extractor (feature_extractor.py) --------------------------------


PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


# v13 offer inputs (as training's cache builder defined them): a saving alternative is
# another legal move that leaves nothing hanging and costs less than
# OFFER_COSTLY_DISPLAY_UNITS of expected score, with the d10 centipawn-to-expected
# score logistic scale fitted on a screening sample.
OFFER_EV_SCALE_CP = 131.3467


OFFER_COSTLY_DISPLAY_UNITS = 5.0


# prev_d10_loss is the opponent's d10 loss on the move just played, capped here.
PREV_D10_LOSS_CAP = 2000.0


POLICY_LOG_FLOOR = 1e-10


def first_uci(pv: Any) -> str | None:
    """First move of a stored principal variation (space-separated UCI), else None."""
    if not isinstance(pv, str) or not pv:
        return None
    return pv.split()[0]


def assemble_move_predictor_features(
    board: chess.Board,
    ply: int,
    history: PositionHistory,
    legal_evals_stm: dict[str, float],   # {uci: cp}, STM-relative
    policy_probs: dict[str, float],       # {uci: prob}
    policy_entropy: float,
    pv_d1_uci: str | None,
    pv_d2_uci: str | None,
    pv_d3_uci: str | None,
    *,
    pv_1_uci: str | None = None,   # d12 mpv5 first moves
    pv_2_uci: str | None = None,
    pv_3_uci: str | None = None,
    pv_4_uci: str | None = None,
    pv_5_uci: str | None = None,
    pv_deep_uci: str | None = None,  # adaptive-depth single-PV; deep tier only
    white_elo: int | None = None,
    black_elo: int | None = None,
    tc_bullet: bool = False,
    tc_blitz: bool = False,
    tc_rapid: bool = False,
    tc_classical: bool = True,
    is_online: bool = False,
    # v13 inputs. Previous position: its FEN, the move that produced this
    # position, its d10 evals and its raw policy dictionary.
    prev_fen: str | None = None,
    move_to_here_uci: str | None = None,
    prev_legal_evals_stm: dict[str, float] | None = None,
    prev_policy_probs: dict[str, float] | None = None,
    # Rating-unaware WDL ({white, draw, black}, material overrides applied) of this
    # position and of the previous one, at the real level and at the shadow level.
    wdl: dict[str, float] | None = None,
    wdl_prev: dict[str, float] | None = None,
    wdl_shadow: dict[str, float] | None = None,
    wdl_prev_shadow: dict[str, float] | None = None,
    # Opening familiarity (book_index.book_features).
    book_log_count: float = float("nan"),
    book_out_plies: float = float("nan"),
    # No deep PV (the site's fast tier, or a pass before the deep search): is_pv1_deep
    # takes the d12 PV-1 flag.
    substitute_deep_pv: bool = False,
) -> list[dict[str, float]]:
    """Build one feature dict per legal move for the move predictor.

    Returns one row per board-legal move, in ``board.legal_moves`` order as the
    training cache iterated them. A legal move without a d10 eval (the engine
    returned no score; 0.03% of training positions) gets the
    training row: NaN for the five eval inputs, an eval rank equal to the number of
    evaluated moves, rank percentile 0, everything else computed normally. With no
    d10 evals at all the training cache had no rows for the position, so this
    returns [] and the caller stores nothing (the ply stays pending). Each row
    carries the model's inputs, their shadow WDL twins under ``wdl_*_s`` (swapped in
    by the site's rating-neutral prediction) and ``_move_uci``.
    """
    if not legal_evals_stm:
        return []

    board_moves = list(board.legal_moves)
    # Evaluated moves in stored order: the position-level aggregates, the eval ranks
    # and the policy-mass sums are defined over these, as in training.
    moves_list = [m for m in legal_evals_stm if legal_evals_stm[m] is not None]
    if not moves_list:
        return []
    evals = [float(legal_evals_stm[m]) for m in moves_list]
    # The training caches stored the policy dictionary in normalized form
    # (policy_index.normalize_policy_probs): moves below the floor dropped, six
    # decimals, policy-index order, queen promotions keyed without their suffix.
    # Every policy input below is derived from that form; the entropy argument is
    # the caller's full-distribution value.
    policy_kept = normalize_policy_probs(policy_probs, board.turn == chess.WHITE)
    probs = [policy_kept.get(m, 0.0) for m in moves_list]
    # The cache stored the probabilities as float32 and summed those for the
    # policy-mass aggregates; use the same operands there.
    probs32 = [float(np.float32(p)) for p in probs]

    best_eval = max(evals)
    worst_eval = min(evals)
    eval_spread = best_eval - worst_eval
    eval_mean = sum(evals) / len(evals)
    # Training computed this on a float32 array; float64 differs in the fourth
    # decimal at thousands of centipawns.
    eval_std = float(np.array(evals, dtype=np.float32).std()) if len(evals) > 1 else 0.0
    n_good = sum(1 for e in evals if abs(e - best_eval) <= 50)

    # Ranks by eval (1 = best); a stable sort in stored order breaks ties. A legal
    # move without an eval ranks with the number of evaluated moves.
    eval_ranked = sorted(range(len(evals)), key=lambda i: -evals[i])
    eval_rank_map: dict[int, int] = {idx: rank + 1 for rank, idx in enumerate(eval_ranked)}
    eval_rank_by_uci: dict[str, int] = {
        moves_list[idx]: rank + 1 for rank, idx in enumerate(eval_ranked)
    }
    n_evaluated = len(moves_list)

    # Ranks by policy over the kept dictionary (1 = highest; a stable sort in
    # dictionary order breaks ties). A legal move absent from it ranks
    # len(kept) + 1 and its rank_pct goes below 0, as in the training cache.
    kept_sorted = sorted(policy_kept.items(), key=lambda kv: -kv[1])
    policy_rank_by_uci: dict[str, int] = {u: r + 1 for r, (u, _) in enumerate(kept_sorted)}
    n_policy = max(len(policy_kept), 1)
    policy_rank_denom = max(n_policy - 1, 1)

    # STM material diff (positive = STM side has more material)
    stm = board.turn
    opp = not stm
    stm_mat = sum(PIECE_VALUES.get(pt, 0) * len(board.pieces(pt, stm)) for pt in PIECE_VALUES)
    opp_mat = sum(PIECE_VALUES.get(pt, 0) * len(board.pieces(pt, opp)) for pt in PIECE_VALUES)

    # STM piece counts
    def _pc(pt: int, color: chess.Color) -> float:
        return float(len(board.pieces(pt, color)))

    stm_pawn_islands, stm_doubled, stm_isolated, stm_passed = _pawn_structure_stm(board, stm)
    opp_pawn_islands, opp_doubled, opp_isolated, opp_passed = _pawn_structure_stm(board, opp)

    # Opposite color bishops
    wb = board.pieces(chess.BISHOP, chess.WHITE)
    bb_ = board.pieces(chess.BISHOP, chess.BLACK)
    opp_color_bishops = 0.0
    if len(wb) == 1 and len(bb_) == 1:
        ws = next(iter(wb))
        bs = next(iter(bb_))
        wl = (chess.square_file(ws) + chess.square_rank(ws)) % 2
        bl = (chess.square_file(bs) + chess.square_rank(bs)) % 2
        opp_color_bishops = float(wl != bl)

    # History (training's definitions): the white-relative d10 best-eval series
    # over plies 0..ply, this position included, with pandas' NaN semantics (see
    # move_history_features).
    best_eval_white = float(best_eval) if stm == chess.WHITE else -float(best_eval)
    hist = move_history_features(
        list(history.d10_best_white[:ply]) + [best_eval_white],
        ply,
        white_to_move=(stm == chess.WHITE),
    )

    # Elo context (STM-relative). Default 2700 when unavailable (per project convention).
    stm_elo_val = float(white_elo if stm == chess.WHITE else black_elo) if (
        (white_elo if stm == chess.WHITE else black_elo) is not None
    ) else 2700.0
    opp_elo_val = float(black_elo if stm == chess.WHITE else white_elo) if (
        (black_elo if stm == chess.WHITE else white_elo) is not None
    ) else 2700.0

    # Context shared across all rows
    context: dict[str, float] = {
        "best_eval": float(best_eval),
        "eval_spread": float(eval_spread),
        "n_legal_moves": float(len(moves_list)),
        "n_good_moves": float(n_good),
        "eval_std": eval_std,
        "policy_entropy": policy_entropy,
        "ply": float(ply),
        "material_total": float(stm_mat + opp_mat),
        "material_diff_stm": float(stm_mat - opp_mat),
        "stm_pawns": _pc(chess.PAWN, stm),
        "stm_knights": _pc(chess.KNIGHT, stm),
        "stm_bishops": _pc(chess.BISHOP, stm),
        "stm_rooks": _pc(chess.ROOK, stm),
        "stm_queens": _pc(chess.QUEEN, stm),
        "opp_pawns": _pc(chess.PAWN, opp),
        "opp_knights": _pc(chess.KNIGHT, opp),
        "opp_bishops": _pc(chess.BISHOP, opp),
        "opp_rooks": _pc(chess.ROOK, opp),
        "opp_queens": _pc(chess.QUEEN, opp),
        "stm_pawn_islands": float(stm_pawn_islands),
        "opp_pawn_islands": float(opp_pawn_islands),
        "stm_doubled_pawns": float(stm_doubled),
        "opp_doubled_pawns": float(opp_doubled),
        "stm_isolated_pawns": float(stm_isolated),
        "opp_isolated_pawns": float(opp_isolated),
        "stm_passed_pawns": float(stm_passed),
        "opp_passed_pawns": float(opp_passed),
        "opposite_color_bishops": opp_color_bishops,
        **hist,
        "stm_elo": stm_elo_val,
        "opp_elo": opp_elo_val,
        "elo_diff_stm": stm_elo_val - opp_elo_val,
        "tc_bullet": float(tc_bullet),
        "tc_blitz": float(tc_blitz),
        "tc_rapid": float(tc_rapid),
        "tc_classical": float(tc_classical),
        "is_online": float(is_online),
    }

    # ── v13 position-level inputs ─────────────────────────────────────────
    n_legal_board = len(board_moves)
    forced = board.is_check() or n_legal_board == 1
    before_see = max_see_for_color(board, opp)  # opponent's best capture before any move
    prev_board: chess.Board | None = None
    prev_move: chess.Move | None = None
    if prev_fen and move_to_here_uci:
        try:
            cand_board = chess.Board(prev_fen, chess960=board.chess960)
            cand_move = chess.Move.from_uci(move_to_here_uci)
            check = cand_board.copy(stack=False)
            check.push(cand_move)
            if check.board_fen() == board.board_fen() and check.turn == board.turn:
                prev_board, prev_move = cand_board, cand_move
            else:
                logger.warning(
                    "ply %d: previous position and move %s do not reproduce the board",
                    ply, move_to_here_uci,
                )
        except ValueError:
            logger.warning("ply %d: unusable previous position or move %s", ply, move_to_here_uci)
    ctx = PositionContext(board, prev_board, prev_move)
    position_level: dict[str, float] = dict(ctx.position_features())
    position_level.update(_prev_move_surprise(
        move_to_here_uci if ply > 0 else None,
        prev_policy_probs,
        prev_legal_evals_stm,
        prev_white_to_move=(stm == chess.BLACK),
    ))
    position_level.update(_wdl_inputs(wdl, wdl_prev, stm == chess.WHITE))
    position_level.update({
        k + "_s": v
        for k, v in _wdl_inputs(wdl_shadow, wdl_prev_shadow, stm == chess.WHITE).items()
    })
    position_level["book_log_count"] = float(book_log_count)
    position_level["book_out_plies"] = float(book_out_plies)
    # Choice-set aggregates over the d10 evals and the normalized policy.
    vs_best = [e - best_eval for e in evals]
    within100 = [v >= -100 for v in vs_best]
    n_within100 = sum(within100)
    # p_engine_best is the largest float32 policy probability among the rows whose
    # eval rank is 1 (training: np.maximum.reduceat(pol * (er == 1))). A move
    # without an eval ranks with the number of evaluated moves, so with exactly one
    # evaluated move every legal move ties at rank 1 and counts here.
    rank1_prob = max(
        (
            float(np.float32(policy_kept.get(m.uci(), 0.0)))
            for m in board_moves
            if eval_rank_by_uci.get(m.uci(), n_evaluated) == 1
        ),
        default=0.0,
    )
    position_level.update({
        "n_within100": float(n_within100),
        "is_only_reasonable": float(n_within100 == 1),
        "pmass_good50": float(sum(p for p, v in zip(probs32, vs_best) if v >= -50)),
        "pmass_good100": float(sum(p for p, w in zip(probs32, within100) if w)),
        "pmass_bad200": float(sum(p for p, v in zip(probs32, vs_best) if v <= -200)),
        "p_engine_best": float(max(rank1_prob, 0.0)),
        "policy_top_is_engine_top": float(any(
            policy_rank_by_uci.get(m, len(policy_kept) + 1) == 1 and v >= 0
            for m, v in zip(moves_list, vs_best)
        )),
    })

    # ── Per-move features ────────────────────────────────────────────────
    # One row per board-legal move in board order, as in the training cache; the
    # offer aggregates run over these rows, a move without an eval costing 0.
    nan = float("nan")
    result = []
    hangs: list[int] = []
    row_evals: list[float] = []
    row_probs32: list[float] = []
    for move in board_moves:
        uci = move.uci()
        board_after = board.copy()
        board_after.push(move)

        ev = legal_evals_stm.get(uci)
        has_eval = ev is not None
        e_rank = eval_rank_by_uci.get(uci, n_evaluated)
        p_prob = policy_kept.get(uci, 0.0)
        p_rank = policy_rank_by_uci.get(uci, len(policy_kept) + 1)

        piece = board.piece_at(move.from_square)
        piece_type = piece.piece_type if piece else 0

        is_capture = board.is_capture(move)
        capture_val = 0
        if is_capture:
            captured = board.piece_at(move.to_square)
            if captured:
                capture_val = PIECE_VALUES.get(captured.piece_type, 0)
            elif board.is_en_passant(move):
                capture_val = 1

        is_check = board_after.is_check()
        is_promotion = bool(move.promotion)
        is_castling = board.is_castling(move)
        is_en_passant = board.is_en_passant(move)

        # King distance features, from the square the piece ends on (castling on a
        # chess960 board is encoded king-to-rook-square; see.king_destination).
        opp_king = board.king(opp)
        own_king = board.king(stm)
        to_sq = king_destination(board, move)
        if opp_king is not None and own_king is not None:
            from_sq = move.from_square
            dist_before = chess.square_distance(from_sq, opp_king)
            dist_after = chess.square_distance(to_sq, opp_king)
            delta_dist = dist_before - dist_after
            dist_to_opp = dist_after
            dist_to_own = chess.square_distance(to_sq, own_king)
        else:
            delta_dist = 0.0
            dist_to_opp = 0.0
            dist_to_own = 0.0

        log_p = math.log(max(p_prob, POLICY_LOG_FLOOR))

        # SEE: capture-only (0 for non-captures); offers from the opponent's best
        # capture after the move against the one before it (fixed SEE, see.py).
        see_val = see_capture(board, move) if is_capture else 0
        cap_see = captured_value(board, move)
        after_see = max_opponent_see(board_after)
        hang = after_see - cap_see
        mat_offered = 0 if n_legal_board == 1 else max(0, after_see - before_see - cap_see)
        hangs.append(hang)
        row_evals.append(float(ev) if has_eval else nan)
        row_probs32.append(float(np.float32(p_prob)))

        if substitute_deep_pv:
            is_pv1_deep = float(pv_1_uci is not None and uci == pv_1_uci)
        else:
            is_pv1_deep = float(pv_deep_uci is not None and uci == pv_deep_uci)

        row: dict[str, float] = {
            "d10_eval_cp": float(ev) if has_eval else nan,
            "d10_eval_rank": float(e_rank),
            "d10_eval_rank_pct": (
                1.0 - (e_rank - 1) / max(1, n_evaluated - 1) if n_evaluated > 1 else 1.0
            ),
            "d10_eval_vs_best": float(ev - best_eval) if has_eval else nan,
            "d10_eval_vs_worst": float(ev - worst_eval) if has_eval else nan,
            "policy_prob": float(p_prob),
            "log_policy_prob": log_p,
            "policy_rank": float(p_rank),
            "policy_rank_pct": (1.0 - (p_rank - 1) / policy_rank_denom) if n_policy > 1 else 1.0,
            "is_pv_d1": float(uci == pv_d1_uci),
            "is_pv_d2": float(uci == pv_d2_uci),
            "is_pv_d3": float(uci == pv_d3_uci),
            "is_pv1_d12": float(pv_1_uci is not None and uci == pv_1_uci),
            "is_pv2_d12": float(pv_2_uci is not None and uci == pv_2_uci),
            "is_pv3_d12": float(pv_3_uci is not None and uci == pv_3_uci),
            "is_pv4_d12": float(pv_4_uci is not None and uci == pv_4_uci),
            "is_pv5_d12": float(pv_5_uci is not None and uci == pv_5_uci),
            "is_pv1_deep": is_pv1_deep,
            "piece_type": float(piece_type),
            "is_capture": float(is_capture),
            "capture_value": float(capture_val),
            "is_check": float(is_check),
            "is_promotion": float(is_promotion),
            "is_castling": float(is_castling),
            "is_en_passant": float(is_en_passant),
            "delta_dist_to_opp_king": float(delta_dist),
            "distance_to_opp_king": float(dist_to_opp),
            "distance_to_own_king": float(dist_to_own),
            "see_value": float(see_val),
            "material_offered": float(mat_offered),
            "eval_policy_rank_gap": float(e_rank - p_rank),
        }
        row.update(ctx.candidate(move))
        row.update(context)
        row.update(position_level)
        row["_move_uci"] = uci  # internal, stripped before model input
        result.append(row)

    _add_offer_features(result, hangs, row_evals, row_probs32, best_eval, forced)
    return result


def _prev_move_surprise(
    move_uci: str | None,
    prev_policy_probs: dict[str, float] | None,
    prev_legal_evals_stm: dict[str, float] | None,
    *,
    prev_white_to_move: bool,
) -> dict[str, float]:
    """The opponent's just-played move at the previous position: its normalized
    policy probability, log probability and rank percentile there, and its d10
    loss (best minus played, capped). NaN at ply 0 or when the previous position
    has no d10 evals (no training row existed); an absent policy dictionary gives
    probability 0 and rank 1 of 1, as the caches did."""
    nan = float("nan")
    keys = ("prev_policy_prob", "prev_log_policy_prob", "prev_policy_rank_pct", "prev_d10_loss")
    if not move_uci or not prev_legal_evals_stm:
        return dict.fromkeys(keys, nan)
    kept = normalize_policy_probs(prev_policy_probs or {}, prev_white_to_move)
    p = kept.get(move_uci, 0.0)
    kept_sorted = sorted(kept.items(), key=lambda kv: -kv[1])
    rank = next((r + 1 for r, (u, _) in enumerate(kept_sorted) if u == move_uci), len(kept) + 1)
    n_policy = max(len(kept), 1)
    pct = (1.0 - (rank - 1) / max(n_policy - 1, 1)) if n_policy > 1 else 1.0
    if move_uci in prev_legal_evals_stm:
        best_prev = max(prev_legal_evals_stm.values())
        loss = min(max(best_prev - prev_legal_evals_stm[move_uci], 0.0), PREV_D10_LOSS_CAP)
    else:
        loss = nan
    return {
        "prev_policy_prob": float(p),
        "prev_log_policy_prob": math.log(max(p, POLICY_LOG_FLOOR)),
        "prev_policy_rank_pct": float(pct),
        "prev_d10_loss": float(loss),
    }


def _wdl_inputs(
    wdl: dict[str, float] | None, wdl_prev: dict[str, float] | None, stm_white: bool,
) -> dict[str, float]:
    """Mover's-view WDL of this position (pw, pd, pl, ev) and its one-ply lags:
    the previous position's expected score seen from the current mover
    (1 - previous mover's ev), the change, the previous draw probability and its
    change. NaN where a triple is missing (ply 0 has no previous position)."""
    nan = float("nan")
    if wdl:
        pw = float(wdl["white"] if stm_white else wdl["black"])
        pl = float(wdl["black"] if stm_white else wdl["white"])
        pd = float(wdl["draw"])
        ev = pw + 0.5 * pd
    else:
        pw = pl = pd = ev = nan
    if wdl_prev:
        # the previous mover is the current opponent
        pw_prev = float(wdl_prev["black"] if stm_white else wdl_prev["white"])
        pd_prev = float(wdl_prev["draw"])
        ev_prev = 1.0 - (pw_prev + 0.5 * pd_prev)
        ev_change = ev - ev_prev
        pd_change = pd - pd_prev
    else:
        ev_prev = ev_change = pd_prev = pd_change = nan
    return {
        "wdl_pw": pw, "wdl_pd": pd, "wdl_pl": pl, "wdl_ev": ev,
        "wdl_ev_prev": ev_prev, "wdl_ev_change": ev_change,
        "wdl_pd_prev": pd_prev, "wdl_pd_change": pd_change,
    }


def _offer_ev(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-3000.0, min(3000.0, cp)) / OFFER_EV_SCALE_CP))


def _add_offer_features(
    rows: list[dict[str, float]],
    hangs: list[int],
    evals: list[float],
    probs: list[float],
    best_eval: float,
    forced: bool,
) -> None:
    """OfferScan offers per legal move, as training's cache builder computed them.

    One entry per row: ``hangs`` is what the opponent can win after the move net of
    what the move captured, ``evals`` the move's d10 eval (NaN without one, which
    costs 0 as in the cache's nan_to_num) and ``probs`` its float32 policy
    probability. ``offer_hang`` is the hang; ``offer_sac`` (``offer_sac1``) is that
    amount when it is at least two (one) pawns and some other move hangs less than
    that, capped at one for promotions; the saving-alternative count and policy mass
    exclude the move itself and are NaN in forced positions (check or a single legal
    move), where the sacrifice flags are 0.
    """
    n = len(rows)
    nan = float("nan")
    sac = [0] * n
    sac1 = [0] * n
    if not forced and n:
        order = sorted(hangs)
        lo1 = order[0]
        lo2 = order[1] if len(order) > 1 else 99
        for i, h in enumerate(hangs):
            min_alt = lo2 if h == lo1 else lo1
            sac[i] = h if (h >= 2 and min_alt < 2) else 0
            sac1[i] = h if (h >= 1 and min_alt < 1) else 0
        sac1 = [a if a >= 2 else b for a, b in zip(sac, sac1)]
        for i, row in enumerate(rows):
            if len(row["_move_uci"]) == 5:
                sac[i] = min(sac[i], 1)
                sac1[i] = min(sac1[i], 1)
    ev_best = _offer_ev(best_eval)
    saving = [
        h < 1
        and (
            math.isnan(e)
            or 100.0 * max(0.0, ev_best - _offer_ev(e)) < OFFER_COSTLY_DISPLAY_UNITS
        )
        for h, e in zip(hangs, evals)
    ]
    n_saving = sum(saving)
    mass_saving = sum(p for p, s in zip(probs, saving) if s)
    for i, row in enumerate(rows):
        row["offer_hang"] = float(hangs[i])
        row["offer_sac"] = float(sac[i])
        row["offer_sac1"] = float(sac1[i])
        if forced:
            row["offer_n_save_alt"] = nan
            row["offer_mass_save_alt"] = nan
        else:
            row["offer_n_save_alt"] = float(n_saving - saving[i])
            row["offer_mass_save_alt"] = float(mass_saving - (probs[i] if saving[i] else 0.0))


def _pawn_structure_stm(board: chess.Board, color: chess.Color) -> tuple[int, int, int, int]:
    """Returns (islands, doubled, isolated, passed) for given color."""
    pawns = board.pieces(chess.PAWN, color)
    opp_pawns = board.pieces(chess.PAWN, not color)
    if not pawns:
        return 0, 0, 0, 0
    file_counts: dict[int, int] = {}
    for sq in pawns:
        f = chess.square_file(sq)
        file_counts[f] = file_counts.get(f, 0) + 1
    files = set(file_counts)
    # Training's definitions: the number of files holding more than one pawn, and
    # the number of files whose pawns have no friendly pawn on a neighbouring file.
    doubled = sum(1 for c in file_counts.values() if c > 1)
    isolated = sum(1 for f in files if (f - 1) not in files and (f + 1) not in files)
    direction = 1 if color == chess.WHITE else -1
    passed = sum(
        1 for sq in pawns
        if not any(
            abs(chess.square_file(oq) - chess.square_file(sq)) <= 1
            and (direction == 1 and chess.square_rank(oq) > chess.square_rank(sq)
                 or direction == -1 and chess.square_rank(oq) < chess.square_rank(sq))
            for oq in opp_pawns
        )
    )
    sorted_files = sorted(files)
    islands = 1 + sum(1 for i in range(1, len(sorted_files)) if sorted_files[i] > sorted_files[i-1] + 1)
    return islands, doubled, isolated, passed


# ---- move_network_inputs (move_network_inputs.py) ----------------------------


POLICY_FIELDS = (
    "policy_prob",
    "log_policy_prob",
    "policy_rank",
    "policy_rank_pct",
    "policy_entropy",
    "prev_policy_prob",
    "prev_log_policy_prob",
    "prev_policy_rank_pct",
    "eval_policy_rank_gap",
    "pmass_good50",
    "pmass_good100",
    "pmass_bad200",
    "p_engine_best",
    "policy_top_is_engine_top",
    "offer_mass_save_alt",
)


WDL_FIELDS = (
    "wdl_pw", "wdl_pd", "wdl_pl", "wdl_ev",
    "wdl_ev_prev", "wdl_ev_change", "wdl_pd_prev", "wdl_pd_change",
)  # fmt: skip


POLICIES = ("h315", "r3")  # column order: 315H's policy, then the tuned Leela policy


NETWORK_NAMES = tuple(f"{p}_{f}" for p in POLICIES for f in POLICY_FIELDS) + tuple(
    f"h315_{f}" for f in WDL_FIELDS
)


PREDECESSOR_FIELDS = ("policy_prob", "log_policy_prob", "policy_rank_pct")


LOG_FLOOR = 1e-10


MASS_TOLERANCE = 2e-5


EV_SCALE_CP = 131.3467  # the table builder's constant


COSTLY = 5.0


Normalizer = Callable[[Mapping[str, float], bool], dict[str, float]]


def stored_policy(raw: Mapping[str, float], white_to_move: bool) -> dict[str, float]:
    """A position's policy as the release tables stored it: the kept moves and their rounded
    probabilities in policy-index order, queen promotions under their legal spelling."""
    kept = normalize_policy_probs(dict(raw), white_to_move)
    queens = {uci[:-1]: uci for uci in raw if uci.endswith("q")}
    if queens.keys() & raw.keys():
        raise ValueError("ambiguous legal UCI for a queen promotion")
    return {queens.get(uci, uci): prob for uci, prob in kept.items()}


def _policy(
    moves: Sequence[str], raw: Mapping[str, float], white: bool, normalizer: Normalizer
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if set(moves) != raw.keys() or not all(math.isfinite(x) and 0 <= x <= 1 for x in raw.values()):
        raise ValueError("invalid or incomplete all-legal policy")
    if abs(math.fsum(raw.values()) - 1) > MASS_TOLERANCE:
        raise ValueError("policy mass differs from one")
    entropy = -math.fsum(p * max(-100.0, math.log(p)) for p in raw.values() if p)
    kept = normalizer(raw, white)
    ranks = {u: i + 1 for i, u in enumerate(sorted(kept, key=kept.get, reverse=True))}
    rank = np.asarray([ranks.get(u, len(kept) + 1) for u in moves])
    prob = np.array([kept.get(u, 0.0) for u in moves])
    pct = 1 - (rank - 1) / (len(kept) - 1) if len(kept) > 1 else np.ones(len(moves))
    return prob, np.log(np.maximum(prob, LOG_FLOOR)), rank, pct, entropy


def search_context(
    moves: Sequence[str],
    d10_cp: Sequence[float],
    d10_rank: Sequence[float],
    hang: Sequence[float],
    forced: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """The depth-10 ranks and the masks the probability sums read, for either policy.
    ``d10_rank`` is the move rows' own rank (``d10_eval_rank``), ``hang`` their ``offer_hang``;
    ``forced`` is "the mover is in check or has one legal move"."""
    n = len(moves)
    if n == 0 or n != len(set(moves)) or not all(len(x) == n for x in (d10_cp, d10_rank, hang)):
        raise ValueError("misaligned move and search vectors")
    cp = np.asarray(d10_cp, dtype=np.float64)
    rank = np.asarray(d10_rank)
    valid = np.isfinite(cp)
    if not np.any(valid) or np.any(np.isinf(cp)):
        raise ValueError("no scored candidate, or an invalid search value")
    valid_ranks = rank[valid]
    if sorted(valid_ranks.tolist()) != list(range(1, len(valid_ranks) + 1)) or np.any(
        rank[~valid] != sum(valid)
    ):
        raise ValueError("the ranks do not identify exactly the evaluated moves")
    if np.any(np.diff(cp[valid][np.argsort(valid_ranks)]) > 0):
        raise ValueError("search rank and mover-relative score disagree")
    best = np.max(cp[valid])
    delta = cp - best
    ev = 1 / (1 + np.exp(-np.clip(cp, -3000, 3000) / EV_SCALE_CP))
    best_ev = np.max(ev[valid])
    cost = np.nan_to_num(100 * np.maximum(0.0, best_ev - ev), nan=0.0)
    saving = (np.asarray(hang) < 1) & (cost < COSTLY)
    return rank, delta, saving, forced


def policy_columns(
    moves: Sequence[str],
    raw: Mapping[str, float],
    white: bool,
    prior: Sequence[float],
    search: tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None,
    *,
    normalizer: Normalizer = stored_policy,
) -> list[np.ndarray]:
    """One policy's fifteen fields, each of the position's length. ``search`` is None for a
    position without any depth-10 score: its seven search fields are empty."""
    p, logp, pr, pct, entropy = _policy(moves, raw, white, normalizer)
    vals: list[Any] = [p, logp, pr, pct, entropy, *prior]
    if search is None:
        vals.extend([np.nan] * 7)
    else:
        rank, delta, saving, forced = search
        p32 = p.astype(np.float32).astype(np.float64)
        save_mass = np.sum(p32[saving]) - p32 * saving
        vals.extend(
            (
                rank - pr,
                p32[delta >= -50].sum(),
                p32[delta >= -100].sum(),
                p32[delta <= -200].sum(),
                np.max(p32[rank == 1]),
                np.any((pr == 1) & (delta >= 0)),
                np.nan if forced else save_mass,
            )
        )
    return [np.broadcast_to(v, (len(moves),)) for v in vals]


def mover_wdl_inputs(
    current: Sequence[float], prior: Sequence[float] | None, white_to_move: bool
) -> tuple[float | None, ...]:
    """The eight outcome-head fields. Both triples are raw [black win, draw, white win];
    ``prior`` is the previous position's, None at the game's first position."""
    black, draw, white = current
    win, loss = (white, black) if white_to_move else (black, white)
    ev = win + 0.5 * draw
    if prior is None:
        return (win, draw, loss, ev, None, None, None, None)
    previous_mover_win = prior[0] if white_to_move else prior[2]
    prev_draw = prior[1]
    prev_ev = 1.0 - (previous_mover_win + 0.5 * prev_draw)
    return (win, draw, loss, ev, prev_ev, ev - prev_ev, prev_draw, draw - prev_draw)


def _check_triple(wdl: Sequence[float]) -> None:
    if len(wdl) != 3 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in wdl):
        raise ValueError("invalid black/draw/white triple")
    if abs(math.fsum(wdl) - 1) > MASS_TOLERANCE:
        raise ValueError("outcome mass differs from one")


def network_inputs(
    moves: Sequence[str],
    *,
    d10_cp: Sequence[float] | None,
    d10_rank: Sequence[float] | None,
    hang: Sequence[float] | None,
    forced: bool,
    white_to_move: bool,
    h315: Mapping[str, float],
    r3: Mapping[str, float],
    wdl: Sequence[float],
    previous: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """The (moves, 38) float32 matrix in ``NETWORK_NAMES`` order. ``h315`` and ``r3`` are the two raw
    policies over every legal move; ``wdl`` is 315H's raw white-relative outcome triple;
    ``previous`` is ``predecessor`` of the previous position, None at the game's first.
    ``d10_cp`` None means the position has no depth-10 score at all (``search_context`` is
    skipped and the search fields are empty)."""
    moves = list(moves)
    search = None
    if d10_cp is not None:
        if d10_rank is None or hang is None:
            raise ValueError("depth-10 scores without their ranks or offer_hang")
        search = search_context(moves, d10_cp, d10_rank, hang, forced)
    _check_triple(wdl)
    last = previous or {}
    columns: list[np.ndarray] = []
    for tag, raw in zip(POLICIES, (h315, r3), strict=True):
        columns.extend(policy_columns(moves, raw, white_to_move, last.get(tag, (np.nan,) * 3),
                                      search))
    values = mover_wdl_inputs(wdl, last.get("wdl"), white_to_move)
    columns.extend(np.full(len(moves), np.nan if v is None else v) for v in values)
    return np.column_stack(columns).astype(np.float32)


def predecessor(
    matrix: np.ndarray, moves: Sequence[str], observed_move: str, wdl: Sequence[float]
) -> dict[str, Any]:
    """What the next position reads of this one, once the move played from it is known: each
    policy's stored probability, log probability and rank share of that move (the float32
    matrix values), and the raw outcome triple."""
    moves = list(moves)
    if matrix.shape != (len(moves), len(NETWORK_NAMES)) or observed_move not in moves:
        raise ValueError("invalid previous board or observed move")
    i = moves.index(observed_move)
    return {
        **{
            tag: tuple(matrix[i, NETWORK_NAMES.index(f"{tag}_{f}")] for f in PREDECESSOR_FIELDS)
            for tag in POLICIES
        },
        "wdl": tuple(wdl),
    }


# ---- public_d12_reply (public_d12_reply.py) ----------------------------------


def previous_reply(lines, played, legal):
    """Read the five previous depth-12 PVs as sequences of full UCI strings."""
    roots = {}
    for line in lines:
        if not line:
            continue
        if line[0] in roots:
            raise ValueError("Duplicate root move in depth-12 MultiPV")
        roots[line[0]] = line[1] if len(line) >= 2 else None
    if played is None or not any(roots.values()) or (played in roots and roots[played] is None):
        return dict.fromkeys(legal, math.nan)
    reply = roots.get(played)
    if reply is not None and reply not in legal:
        raise ValueError("Depth-12 reply is illegal after the played move")
    return {move: float(move == reply) for move in legal}


# ---- public_repetition (public_repetition.py) --------------------------------


REPETITION_NAMES = ("rep_seen_before", "rep_threefold", "cand_repeats_position", "cand_makes_threefold")


class RepetitionHistory:
    """Incremental counts, including the current board. Construct once per live game."""

    def __init__(self, fen=None):
        # Engine change: an optional starting FEN; None (or the standard start) is the helper's.
        self.board = chess.Board(fen) if fen else chess.Board()
        self.counts = Counter()
        self.occupancies = defaultdict(set)
        self._record()

    def _record(self):
        board = self.board
        key = board._transposition_key()
        self.prior = self.counts[key]
        self.counts[key] += 1
        self.occupancies[board.turn, board.occupied_co[board.turn]].add(
            board.occupied_co[not board.turn]
        )

    def push(self, uci):
        if not uci:
            raise ValueError("missing move")
        move = self.board.parse_uci(uci)
        if not move:
            raise ValueError("null move")
        self.board.push(move)
        self._record()

    def current(self):
        board = self.board
        hits = {}
        if board.halfmove_clock >= 3:
            # A reversible move leaves every enemy piece in place and moves one
            # friendly piece to an empty square. Historical occupancies identify
            # possible UCIs. Prove each one using legality and the full resulting
            # transposition key, including castling rights and legal en passant.
            ours = board.occupied_co[board.turn]
            enemy = board.occupied_co[not board.turn]
            for then in self.occupancies.get((not board.turn, enemy), ()):
                origin, dest = ours & ~then, then & ~ours
                if origin.bit_count() != 1 or dest.bit_count() != 1:
                    continue
                move = chess.Move(origin.bit_length() - 1, dest.bit_length() - 1)
                if not board.is_legal(move) or board.is_irreversible(move):
                    continue
                board.push(move)
                try:
                    count = self.counts.get(board._transposition_key(), 0)
                finally:
                    board.pop()
                if count:
                    hits[move.uci()] = count
        return self.prior, hits


def repetition_flags(position, moves):
    prior, hits = position
    if prior is None:
        return [dict.fromkeys(REPETITION_NAMES, float("nan")) for _ in moves]
    result = []
    for move in moves:
        child = hits.get(move, 0)
        result.append(
            {
                "rep_seen_before": float(prior >= 1),
                "rep_threefold": float(prior >= 2),
                "cand_repeats_position": float(child >= 1),
                "cand_makes_threefold": float(child >= 2),
            }
        )
    return result


# ---- book_index (book_index.py) ----------------------------------------------


KEYS_FILE = "keys.npy"


COUNTS_FILE = "counts.npy"


MANIFEST_FILE = "manifest.json"


def fen_keys(fens: list[str]) -> np.ndarray:
    heads = np.array([f.rsplit(" ", 2)[0] for f in fens], dtype=object)
    return pd.util.hash_array(heads).astype(np.uint64)


class BookIndex:
    """Sorted-key lookup table, memory-mapped from ``keys.npy`` / ``counts.npy``."""

    def __init__(self, keys: np.ndarray, counts: np.ndarray, source: str = "") -> None:
        if keys.ndim != 1 or counts.shape != keys.shape:
            raise ValueError("book index keys/counts shape mismatch")
        self.keys = keys
        self.counts = counts
        self.source = source

    @classmethod
    def load(cls, directory: Path) -> "BookIndex":
        keys = np.load(directory / KEYS_FILE, mmap_mode="r")
        counts = np.load(directory / COUNTS_FILE, mmap_mode="r")
        manifest = directory / MANIFEST_FILE
        source = json.loads(manifest.read_text()).get("source", "") if manifest.exists() else ""
        logger.info(
            "Loaded book index from %s (%s keys, memory-mapped)", directory, f"{len(keys):,}"
        )
        return cls(keys, counts, source)

    def __len__(self) -> int:
        return int(len(self.keys))

    def counts_for(self, fens: list[str]) -> np.ndarray:
        """Training-game count for each FEN (0 when the position is not in the table)."""
        if not fens:
            return np.zeros(0, dtype=np.int64)
        k = fen_keys(fens)
        i = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        hit = self.keys[i] == k
        return np.where(hit, self.counts[i], 0).astype(np.int64)

    def count(self, fen: str) -> int:
        return int(self.counts_for([fen])[0])


# ---------------------------------------------------------------------------------------------
# The release's forms of the stored inputs.
# ---------------------------------------------------------------------------------------------

if NETWORK_NAMES != FEATURES[79:117] or REPETITION_NAMES != FEATURES[118:]:
    raise ImportError("vendored column names differ from release122a's input order")

#: The release's cleaned opening index is read exactly as ChessDS's site code reads its index.
OpeningIndex = BookIndex


def load_opening_index(directory: str | Path, *, verify: bool = False) -> BookIndex:
    """The opening index in ``directory`` (keys.npy, counts.npy, manifest.json), memory-mapped.
    With ``verify`` the two arrays are checked against the manifest's sha256 values."""
    directory = Path(directory)
    if verify:
        import hashlib

        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        for name, expected in manifest["sha256"].items():
            digest = hashlib.sha256()
            with (directory / name).open("rb") as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"{name} in {directory} is not the release's opening index")
    return BookIndex.load(directory)


@dataclass(frozen=True)
class PositionNets:
    """One position's outputs of the two networks the move inputs read. ``dsc315``: DSC-315M
    (``networks.DSCOut``: ``probs`` over every legal move keyed by UCI, ``wdl`` = (loss, draw,
    win) of the side to move). ``tuned``: the tuned network (``networks.PolicyOut``)."""

    dsc315: Any
    tuned: Any


def dsc_policy(probs: Mapping[str, float]) -> dict[str, float]:
    """DSC-315M probabilities in the form training's sidecars stored: nine significant digits
    of the float64 softmax of the legal-move logits. Pass that softmax for an exact match;
    float32 probabilities are accepted but differ slightly (module docstring)."""
    return {u: float(f"{float(p):.{DSC_POLICY_DIGITS}g}") for u, p in probs.items()}


def tuned_policy(probs: Mapping[str, float]) -> dict[str, float]:
    """The tuned network's probabilities in the form training's Leela scoring stored: float32."""
    return {u: float(np.float32(p)) for u, p in probs.items()}


def white_wdl(mover_wdl: Sequence[float], white_to_move: bool) -> tuple[float, float, float]:
    """DSC-315M's (loss, draw, win) of the side to move as training's sidecars stored it:
    float32, [black win, draw, white win]."""
    loss, draw, win = (float(np.float32(x)) for x in mover_wdl)
    return (loss, draw, win) if white_to_move else (win, draw, loss)


def release_d10_entries(board: chess.Board, record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A record's ``legal_evals_d10`` under ``sf18-d10-flat-mate-missing-no-reply-v1``: no score
    for a move after which the opponent has no legal move, mates (also one written with its
    distance, 9900 <= |score| < 10000, as records written by ChessDS's site do) a flat +-10000.
    On training's own records this changes nothing (checked: no held-out row changed)."""
    raw = record.get("legal_evals_d10")
    entries = json.loads(raw) if isinstance(raw, str) else list(raw or ())
    legal = {m.uci() for m in board.legal_moves}
    seen: set[str] = set()
    out = []
    for item in entries:
        uci = item["m"]
        if uci in seen or uci not in legal:
            raise ValueError(f"depth-10 entry {uci!r} is repeated or not legal in {board.fen()}")
        seen.add(uci)
        value = item.get("cp")
        if isinstance(value, float) and math.isnan(value):
            value = None
        board.push(chess.Move.from_uci(uci))
        try:
            if not any(board.generate_legal_moves()):
                value = None
            elif value is not None and ARCHIVE_MATE_FLOOR <= abs(value) < MATE_SCORE:
                value = MATE_SCORE if value > 0 else -MATE_SCORE
        finally:
            board.pop()
        out.append({**item, "cp": value})
    return out


def _scores(entries: list[dict[str, Any]]) -> dict[str, float]:
    return {e["m"]: e["cp"] for e in entries if e.get("cp") is not None}


def _pv_moves(value: Any) -> list[str]:
    return value.split() if isinstance(value, str) else []


def _has_d10(record: Mapping[str, Any] | None) -> bool:
    return record is not None and isinstance(record.get("legal_evals_d10"), str)


def _game_boards(game: Any) -> list[chess.Board]:
    """The boards of plies 0..len(moves), each without a move stack."""
    board = chess.Board(game.start_fen)
    boards = [board.copy(stack=False)]
    for uci in game.moves:
        board.push(board.parse_uci(uci))
        boards.append(board.copy(stack=False))
    return boards


def _first_ply(board: chess.Board) -> int:
    """The game ply of a FEN: 0 for White's first move, from its move number and side to move."""
    return max(0, 2 * (board.fullmove_number - 1) + (0 if board.turn == chess.WHITE else 1))


def _base_rows(
    board: chess.Board,
    ply: int,
    scores: dict[str, float],
    pv: list[str | None],
    white_elo: float | None,
    black_elo: float | None,
    previous: dict[str, Any] | None,
    log_count: float,
    out_plies: float,
    substitute_deep_pv: bool,
) -> list[dict[str, float]]:
    """The vendored extractor, called as training's table builder called it."""
    prior = previous or {}
    hist = PositionHistory()
    if "best_white" in prior:
        hist.d10_best_white = [None] * (ply - 1) + [prior["best_white"]]
    return assemble_move_predictor_features(
        board,
        ply,
        hist,
        scores,
        {},
        math.nan,
        *pv[:3],
        **{f"pv_{i}_uci": pv[i + 2] for i in range(1, 6)},
        pv_deep_uci=pv[8],
        white_elo=white_elo,
        black_elo=black_elo,
        prev_fen=prior.get("fen"),
        move_to_here_uci=prior.get("played"),
        prev_legal_evals_stm=prior.get("scores"),
        book_log_count=log_count,
        book_out_plies=out_plies,
        substitute_deep_pv=substitute_deep_pv,
    )


def carried_network_values(board: chess.Board, nets: Any, played: str) -> dict[str, Any]:
    """What the next position reads of this one (``predecessor``): each policy's stored
    probability, log probability and rank share of the move played, as float32, and the WDL
    triple. Only policy-only columns are read, so the full matrix is not needed."""
    moves = [m.uci() for m in board.legal_moves]
    i = moves.index(played)
    out: dict[str, Any] = {}
    for tag, raw in (("h315", dsc_policy(nets.dsc315.probs)), ("r3", tuned_policy(nets.tuned.probs))):
        p, logp, _rank, pct, _entropy = _policy(moves, raw, board.turn, stored_policy)
        out[tag] = tuple(np.float32(v[i]) for v in (p, logp, pct))
    out["wdl"] = white_wdl(nets.dsc315.wdl, board.turn)
    return out


def _require_terminal_only(board: chess.Board) -> None:
    for move in board.legal_moves:
        board.push(move)
        try:
            if any(board.generate_legal_moves()):
                raise ValueError(
                    f"no depth-10 score in {board.fen()} although a move leaves the opponent a move"
                )
        finally:
            board.pop()


def build_move_inputs(
    game: Any,
    searches: Mapping[int, Mapping[str, Any]],
    nets: Mapping[int, PositionNets],
    white_elo: float | None,
    black_elo: float | None,
    book: BookIndex,
    *,
    substitute_deep_pv: bool = False,
) -> pd.DataFrame:
    """release122a's 122 inputs for every legal move of the position after ``game.moves``.

    See the module docstring for the arguments and conventions. ``substitute_deep_pv`` takes
    the depth-12 first line's move for ``is_pv1_deep`` when there is no deep search (the
    site's fast-tier substitution; release122a was trained with the deep search)."""
    boards = _game_boards(game)
    n = len(game.moves)
    board = boards[n]
    moves = [m.uci() for m in board.legal_moves]
    if not moves:
        raise ValueError("the position has no legal move")
    if n not in searches:
        raise KeyError(f"no Stockfish record for ply {n}")
    if n not in nets:
        raise KeyError(f"no network outputs for ply {n}")
    ply = _first_ply(boards[0]) + n
    record = searches[n]
    cp = _scores(release_d10_entries(board, record))
    pv = [first_uci(record.get(k)) for k in PV_KEYS]

    previous: dict[str, Any] | None = None
    carried: dict[str, Any] | None = None
    reply: dict[str, float] = dict.fromkeys(moves, math.nan)
    if n:
        prev_board, played = boards[n - 1], game.moves[-1]
        previous = {"fen": prev_board.fen(), "played": played}
        prev_record = searches.get(n - 1)
        if _has_d10(prev_record):
            prev_cp = _scores(release_d10_entries(prev_board, prev_record))
            best = max(prev_cp.values(), default=math.nan)
            previous.update(scores=prev_cp, best_white=best * (1 if prev_board.turn else -1))
        if prev_record is not None:
            lines = tuple(tuple(_pv_moves(prev_record.get(f"pv_{i}"))[:2]) for i in range(1, 6))
            reply = previous_reply(lines, played, moves)
        if nets.get(n - 1) is not None:
            carried = carried_network_values(prev_board, nets[n - 1], played)

    counts = np.asarray(book.counts_for([b.fen() for b in boards]))
    unseen = np.flatnonzero(counts == 0)
    first = int(unseen[0]) if unseen.size else len(counts)
    log_count, out_plies = math.log1p(int(counts[n])), float(max(0, n - first + 1))

    if cp:
        site = _base_rows(board, ply, cp, pv, white_elo, black_elo, previous, log_count,
                          out_plies, substitute_deep_pv)  # fmt: skip
        d10_cp = [r["d10_eval_cp"] for r in site]
        d10_rank = [r["d10_eval_rank"] for r in site]
        hang = [r["offer_hang"] for r in site]
    else:  # every move ends the game: the rows training built for such positions
        _require_terminal_only(board)
        site = _base_rows(board, ply, {u: math.nan for u in moves}, pv, white_elo, black_elo,
                          previous, log_count, out_plies, substitute_deep_pv)  # fmt: skip
        for row in site:
            row.update(dict.fromkeys(MISSING_WITHOUT_D10, math.nan))
            row["n_legal_moves"] = 0.0
            row["eval_delta"] = 0.0
        d10_cp = d10_rank = hang = None
    if [r["_move_uci"] for r in site] != moves:
        raise RuntimeError("the extractor's rows are not the legal moves in order")

    current = nets[n]
    net = network_inputs(
        moves,
        d10_cp=d10_cp,
        d10_rank=d10_rank,
        hang=hang,
        forced=board.is_check() or len(moves) == 1,
        white_to_move=board.turn,
        h315=dsc_policy(current.dsc315.probs),
        r3=tuned_policy(current.tuned.probs),
        wdl=white_wdl(current.dsc315.wdl, board.turn),
        previous=carried,
    )

    history = RepetitionHistory(game.start_fen)
    for uci in game.moves:
        history.push(uci)
    repetition = repetition_flags(history.current(), moves)

    base = np.array([[row[k] for k in BASE_FEATURES] for row in site], dtype=np.float32)
    tail = np.array(
        [
            [reply[m], *(r[k] for k in REPETITION_NAMES)]
            for m, r in zip(moves, repetition, strict=True)
        ],
        dtype=np.float32,
    )
    matrix = np.concatenate([base, net, tail], axis=1)
    return pd.DataFrame(matrix, columns=list(FEATURES), index=pd.Index(moves, name="move_uci"))
