# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The release result model's (R3) 120 inputs for one position.

``build_result_inputs(game, searches, nets, white_elo, black_elo, tables)`` returns one row, the
inputs in R3's ``config.json`` order, float32, NaN exactly where the training tables held NaN.

Where each definition comes from
--------------------------------
ChessDS's training code built the training rows from the raw search records after a mate
correction (see Conventions), joined them with side tables of network outputs ("sidecars") and
loaded them for the final fit under fixed rules for empty inputs. This module follows:

* board, evaluation, history, policy and context inputs: the port of training's definitions in
  ChessDS's site code (its feature extractor, position history and played-move record, and the
  v12 policy dictionary rule), restricted to R3's inputs and freed from the site's database:
  everything is computed from the game's moves and the searches handed in;
* the 16 DSC-315M inputs: the site code's DSC-315M summaries, which equal training's (13
  summaries of its policy, alone and against Stockfish's lines and depth-10 scores, and the
  outcome head as black win, draw, white win);
* the nine stock-Leela inputs: the site code's Leela inputs, which equal training's Leela sidecar;
* the final fit's empty-input rules: at a position whose side to move has no legal move the 16
  DSC inputs and Leela's seven position values are empty; the repetition flags and Leela's two
  previous-move values stay.

Conventions
-----------
* ``game`` is a ``networks.Game``: a starting FEN plus the UCI moves played. Game index 0 is the
  starting position; the current position is index ``len(game.moves)``.
* ``searches`` maps a game index to that position's search record exactly as the training worker
  stored it (``stockfish.Stockfish.search``; keys ``eval_cp_1..5``, ``eval_mate_1..5``,
  ``eval_cp_deep``, ``eval_mate_deep``, ``pv_1..5``, ``pv_deep``, ``legal_evals_d10`` as JSON or
  a list of ``{"m", "cp"}``; scores from the side to move; mates in ``legal_evals_d10`` as
  +-10000). It must hold the current position; R3 also reads the previous
  position's full record and the depth-12 first line (``eval_cp_1``/``eval_mate_1``) two to five
  positions back. A missing earlier record gives the empty values training had before a game's
  first positions. The mate correction is applied here: a line that reports mate has no
  centipawn value (rule 1); ``eval_spread`` is recomputed as |line 1 - line 5| (rule 2).
* ``nets`` holds the network outputs (``ResultNetworks``, or a mapping with the same keys): DSC-315M
  at the players' real ratings on the current position, stock BT4-it332 on the current and the
  previous position, the v12 policy network on the current and the previous position.
  ``run_result_networks`` produces it from a ``networks.NetworkSet``. Training's rounding is
  applied here: the v12 policy dictionary keeps moves of probability >= 1e-6 rounded to six
  decimals and keyed as training keyed them (a queen promotion without its "q"); DSC-315M's
  probabilities are written with nine significant digits, as training's DSC sidecar stored them.
  ``policy_eval_correlation`` ranks ties with numpy's default (unstable) argsort, as training
  did; the tie order depends on the machine and numpy build (training's tables were built on
  x86 Linux), so this one input is not reproducible everywhere. The v12 ``policy_entropy`` was
  computed in training from the network's float32 log-softmax over all 4,672 outputs; an output
  object that carries ``entropy`` (see ``PolicyWithEntropy``) supplies that value, otherwise it
  is computed from ``probs`` in float64, which differs from training by float32 rounding only.
* Side to move is read from the board. For games from the standard start this equals the
  training cache's ply parity.
* ``ply`` is the game ply implied by the starting FEN's move counter plus the moves played
  (python-chess ``Board.ply()``); for the standard start it is the training ply.
* Ratings are required; R3 never saw a missing or a sub-2400 rating in training (every training
  game had both players at 2400 or above, classical over the board). The time-control inputs
  are constant in training: classical, over the board.

Bare FEN (no earlier moves): accuracy not measured
--------------------------------------------------
Given a starting FEN and no moves, every history input takes the value training gave a game's
first position: the previous-position inputs (``eval_delta``, ``eval_deep_lag_1``,
``eval_cp1_lag_1..5``, ``move_was_best``, ``move_was_top_three``, the four played-move policy
inputs, ``draw_steering``, ``lc0_prev_played_prob``, ``lc0_prev_played_rank``) and the eight
recent-capture inputs are empty; the repetition flags are 0; the opening inputs are the table's
entry for the position itself with ``opening_ply_since_hit`` 0, or empty when the position is not
in the table. The networks see no previous positions (``NetworkSet``'s business). Training only
saw these values together with the first positions of real games, so how R3 behaves with them
in the middle of a game has NOT been measured. The same rule covers the positions before a
non-standard starting FEN when moves follow it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd

from . import DEFAULT_GAME_SPEED, GAME_SPEEDS, check_game_speed
from .networks import DSCOut, Game, LeelaOut, PolicyOut

NAN = float("nan")

# R3's inputs, in its config.json order (models/r3/config.json "features"; sha256 of model.lgb
# f30e92929a8b438a6e05a7733656018e7f46d2cd8fadd52eed3f81264b4aa4ab).
RESULT_INPUTS: tuple[str, ...] = (
    "eval_cp_1", "eval_cp_2", "eval_cp_3", "eval_cp_deep", "eval_spread", "eval_deep_delta",
    "is_mate", "eval_mate_deep", "eval_mate_1", "eval_mate_2", "eval_mate_3", "top_moves_match",
    "material_white", "material_black", "material_diff", "material_total", "white_pawns", "white_knights",
    "white_bishops", "white_rooks", "white_queens", "black_pawns", "black_knights", "black_bishops",
    "black_rooks", "black_queens", "side_to_move", "white_legal_move_count", "black_legal_move_count",
    "pawn_islands_white", "pawn_islands_black", "doubled_pawns_white", "doubled_pawns_black",
    "isolated_pawns_white", "isolated_pawns_black", "passed_pawns_white", "passed_pawns_black",
    "can_castle_kingside_white", "can_castle_queenside_white", "can_castle_kingside_black",
    "can_castle_queenside_black", "opposite_color_bishops",
    "ply", "draw_rate_by_ply", "eval_delta", "eval_deep_lag_1", "eval_cp1_lag_1", "eval_cp1_lag_2",
    "eval_cp1_lag_3", "eval_cp1_lag_4", "eval_cp1_lag_5", "recent_capture_1_ply_ago", "recent_capture_1_value",
    "recent_capture_2_ply_ago", "recent_capture_2_value", "recent_capture_3_ply_ago", "recent_capture_3_value",
    "recent_capture_4_ply_ago", "recent_capture_4_value", "tc_bullet",
    "tc_blitz", "tc_rapid", "tc_classical", "is_online", "white_elo", "black_elo",
    "elo_diff", "opening_white_wr", "opening_draw_rate", "opening_black_wr", "opening_n_games", "opening_ply_since_hit",
    "eval_cp_4", "eval_cp_5", "eval_mate_4", "eval_mate_5", "eval_spread_5", "move_was_best",
    "move_was_top_three", "policy_entropy", "pv_deep_policy_prob", "policy_weighted_eval_full", "policy_eval_gap_full",
    "played_move_policy_prob", "played_move_policy_rank_pct", "top_policy_move_eval", "played_move_d10_eval",
    "played_move_eval_vs_expected", "policy_eval_correlation", "legal_eval_std",
    "best_move_zscore", "n_good_moves", "draw_steering", "hr315_dsc_entropy", "hr315_dsc_top_prob",
    "hr315_dsc_pv1_prob",
    "hr315_dsc_deep_prob", "hr315_dsc_weighted_eval_white", "hr315_dsc_expected_loss_cp", "hr315_dsc_top_eval_white",
    "hr315_dsc_pmass_good50", "hr315_dsc_pmass_good100",
    "hr315_dsc_pmass_bad200", "hr315_dsc_p_engine_best", "hr315_dsc_eval_sd", "hr315_dsc_eval_coverage",
    "rep_seen_before", "rep_threefold",
    "hr315_dsc_aux_p_black_win", "hr315_dsc_aux_p_draw", "hr315_dsc_aux_p_white_win", "lc0_q_white", "lc0_w_white",
    "lc0_l_white", "lc0_d", "lc0_m", "lc0_entropy", "lc0_top1", "lc0_prev_played_prob", "lc0_prev_played_rank",
)  # fmt: skip

# Input groups, for reports and tests (every input in exactly one group).
INPUT_GROUPS: dict[str, tuple[str, ...]] = {
    "board": RESULT_INPUTS[12:42],
    "ply": ("ply", "draw_rate_by_ply"),
    "context": ("tc_bullet", "tc_blitz", "tc_rapid", "tc_classical", "is_online"),
    "ratings": ("white_elo", "black_elo", "elo_diff"),
    "opening": (
        "opening_white_wr", "opening_draw_rate", "opening_black_wr", "opening_n_games", "opening_ply_since_hit",
    ),
    "stockfish_current": (
        "eval_cp_1", "eval_cp_2", "eval_cp_3", "eval_cp_4", "eval_cp_5", "eval_mate_1", "eval_mate_2", "eval_mate_3",
        "eval_mate_4", "eval_mate_5", "eval_spread", "eval_spread_5", "eval_cp_deep", "eval_mate_deep",
        "eval_deep_delta", "is_mate", "top_moves_match", "legal_eval_std", "best_move_zscore", "n_good_moves",
    ),
    "v12_policy_current": (
        "policy_entropy", "pv_deep_policy_prob", "policy_weighted_eval_full", "policy_eval_gap_full",
        "top_policy_move_eval", "policy_eval_correlation",
    ),
    "previous_position": (
        "eval_delta", "eval_deep_lag_1", "eval_cp1_lag_1", "move_was_best", "move_was_top_three",
        "played_move_policy_prob", "played_move_policy_rank_pct", "played_move_d10_eval",
        "played_move_eval_vs_expected", "draw_steering",
    ),
    "lags_2_5": ("eval_cp1_lag_2", "eval_cp1_lag_3", "eval_cp1_lag_4", "eval_cp1_lag_5"),
    "captures": tuple(f"recent_capture_{k}_{s}" for k in range(1, 5) for s in ("ply_ago", "value")),
    "repetition": ("rep_seen_before", "rep_threefold"),
    "dsc315": tuple(c for c in RESULT_INPUTS if c.startswith("hr315_")),
    "leela": tuple(c for c in RESULT_INPUTS if c.startswith("lc0_")),
}

# The lookup tables R3's rows were built with (engine data folder ``tables/``).
OPENING_TABLE_FILE = "opening_stats.parquet"  # as-of table, minimum 100 games, TWIC 1-1642, serving form
OPENING_TABLE_MD5 = "82dd18b8eece40fcf01de662ee5bc61b"
OPENING_TABLE_BOARDS = 52063
DRAW_RATE_FILE = "draw_rate_by_ply.json"
DRAW_RATE_MD5 = "212b32dc6b49b30a78d25ab268c8a18c"
DRAW_RATE_ENTRIES = 501

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
LINES = ("1", "2", "3", "4", "5", "deep")
POLICY_PROB_FLOOR = 1e-6  # the v12 policy dictionary rule, as training applied it
POLICY_PROB_DECIMALS = 6
DSC_SIGNIFICANT_DIGITS = 9  # training's DSC sidecar stored nine significant digits


# ── inputs from outside: tables and network outputs ─────────────────────────────────────────────


@dataclass(frozen=True)
class ResultTables:
    """The two lookup tables: the as-of opening table (board key = FEN fields 1-4 ->
    (white rate, draw rate, black rate, games)) and the draw rate by ply."""

    opening: Mapping[str, tuple[float, float, float, float]]
    draw_rate: Mapping[int, float]

    @classmethod
    def load(cls, tables_dir: str | Path, *, check_pins: bool = True) -> ResultTables:
        d = Path(tables_dir)
        op, dr = d / OPENING_TABLE_FILE, d / DRAW_RATE_FILE
        if check_pins:
            for path, md5 in ((op, OPENING_TABLE_MD5), (dr, DRAW_RATE_MD5)):
                got = hashlib.md5(path.read_bytes()).hexdigest()
                if got != md5:
                    raise ValueError(f"{path}: md5 {got}, expected {md5} (the table R3 was built with)")
        cols = ["fen_key", "n_games", "white_wins", "draws", "black_wins"]
        t = pd.read_parquet(op, columns=cols)
        opening: dict[str, tuple[float, float, float, float]] = {}
        for key, n, w, dd, b in zip(*(t[c].tolist() for c in cols), strict=True):
            n = int(n)
            if n:
                opening[str(key)] = (float(w) / n, float(dd) / n, float(b) / n, float(n))
        draw_rate = {int(k): float(v) for k, v in json.loads(dr.read_text()).items()}
        if check_pins and (len(opening) != OPENING_TABLE_BOARDS or len(draw_rate) != DRAW_RATE_ENTRIES):
            raise ValueError(f"tables loaded {len(opening)} boards / {len(draw_rate)} plies, expected "
                             f"{OPENING_TABLE_BOARDS} / {DRAW_RATE_ENTRIES}")
        return cls(opening=opening, draw_rate=draw_rate)


@dataclass
class PolicyWithEntropy(PolicyOut):
    """A v12 policy output that also carries training's ``policy_entropy``: -sum p * max(log p,
    -100) over the float32 log-softmax of all 4,672 outputs, as training's policy scoring
    computed it."""

    entropy: float | None = None


@dataclass
class ResultNetworks:
    """The network outputs R3 reads for one position."""

    dsc: DSCOut | None = None  # DSC-315M at the players' real ratings, current position
    leela: LeelaOut | None = None  # stock BT4-it332, current position
    leela_prev: LeelaOut | None = None  # stock BT4-it332, previous position
    policy: PolicyOut | None = None  # v12 policy network, current position
    policy_prev: PolicyOut | None = None  # v12 policy network, previous position
    extra: dict[str, Any] = field(default_factory=dict)


def replay(game: Game) -> list[chess.Board]:
    """The game's boards, index 0 = the starting position; each a copy carrying its move stack.
    Raises ``ValueError`` on an illegal move."""
    board = chess.Board(game.start_fen)
    boards = [board.copy()]
    for uci in game.moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal move {uci} at game index {len(boards) - 1} ({board.fen()})")
        board.push(move)
        boards.append(board.copy())
    return boards


def run_result_networks(netset: Any, game: Game, white_elo: float, black_elo: float) -> ResultNetworks:
    """Run the forwards R3 needs through a ``networks.NetworkSet``: DSC-315M and stock Leela on the
    current position, stock Leela and the v12 policy on the previous one, the v12 policy on the
    current one. A position without a legal move gets no DSC or Leela forward and an empty v12
    policy, as in training."""
    board = replay(game)[-1]
    has_legal = any(True for _ in board.legal_moves)
    prev = Game(moves=tuple(game.moves[:-1]), start_fen=game.start_fen) if game.moves else None
    return ResultNetworks(
        dsc=netset.dsc315(game, white_elo, black_elo) if has_legal else None,
        leela=netset.stock_leela(game) if has_legal else None,
        leela_prev=netset.stock_leela(prev) if prev is not None else None,
        policy=netset.v12_policy(game) if has_legal else PolicyOut(probs={}),
        policy_prev=netset.v12_policy(prev) if prev is not None else None,
    )


# ── the v12 policy dictionary rule (training's form, as ChessDS's site code applies it) ─────────

_QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
_KNIGHT_MOVES = [(2, 1), (2, -1), (1, 2), (1, -2), (-2, 1), (-2, -1), (-1, 2), (-1, -2)]
_KNIGHT_LOOKUP = {d: i for i, d in enumerate(_KNIGHT_MOVES)}
_PROMO = {"n": chess.KNIGHT, "b": chess.BISHOP, "r": chess.ROOK, "q": chess.QUEEN}


def _channel(dr: int, df: int, promotion: int | None) -> int:
    if promotion is not None and promotion != chess.QUEEN:
        return 64 + (df + 1) * 3 + {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[promotion]
    if (dr, df) in _KNIGHT_LOOKUP:
        return 56 + _KNIGHT_LOOKUP[(dr, df)]
    if dr == 0:
        direction = 2 if df > 0 else 6
    elif df == 0:
        direction = 0 if dr > 0 else 4
    elif dr > 0:
        direction = 1 if df > 0 else 7
    else:
        direction = 3 if df > 0 else 5
    return direction * 7 + (max(abs(dr), abs(df)) - 1)


def uci_to_index(uci: str, white_to_move: bool) -> int:
    """The v12 policy index (0..4671) of a UCI move, oriented to the side to move."""
    ff, fr, tf, tr = ord(uci[0]) - 97, int(uci[1]) - 1, ord(uci[2]) - 97, int(uci[3]) - 1
    promotion = _PROMO[uci[4].lower()] if len(uci) > 4 else None
    if not white_to_move:
        fr, tr = 7 - fr, 7 - tr
    return (fr * 8 + ff) * 73 + _channel(tr - fr, tf - ff, promotion)


def index_to_uci(index: int, white_to_move: bool) -> str:
    """Training's key of a policy index: a queen promotion has no "q"."""
    fr, ff = divmod(index // 73, 8)
    ch = index % 73
    promo = ""
    if ch < 56:
        dr, df = _QUEEN_DIRS[ch // 7]
        dist = ch % 7 + 1
        tr, tf = fr + dr * dist, ff + df * dist
    elif ch < 64:
        dr, df = _KNIGHT_MOVES[ch - 56]
        tr, tf = fr + dr, ff + df
    else:
        dir_idx, piece_idx = divmod(ch - 64, 3)
        tr, tf = fr + 1, ff + dir_idx - 1
        promo = "nbr"[piece_idx]
    if not white_to_move:
        fr, tr = 7 - fr, 7 - tr
    return f"{chr(97 + ff)}{fr + 1}{chr(97 + tf)}{tr + 1}{promo}"


def normalize_policy_probs(probs: Mapping[str, float], white_to_move: bool) -> dict[str, float]:
    """The training form of a v12 policy dictionary: moves of probability >= 1e-6, rounded to six
    decimals, keyed by ``index_to_uci``, in ascending policy-index order. Idempotent."""
    kept = []
    for uci, p in probs.items():
        if p is None or p < POLICY_PROB_FLOOR:
            continue
        idx = uci_to_index(uci, white_to_move)
        kept.append((idx, index_to_uci(idx, white_to_move), round(float(p), POLICY_PROB_DECIMALS)))
    kept.sort(key=lambda t: t[0])
    return {u: p for _, u, p in kept}


# ── search records ──────────────────────────────────────────────────────────────────────────────


def _num(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _first(pv: Any) -> str | None:
    if not isinstance(pv, str):
        return None
    parts = pv.split()
    return parts[0] if parts else None


@dataclass(frozen=True)
class _Search:
    """One stored record after the mate correction; values from the side to move."""

    cp: dict[str, float | None]
    mate: dict[str, float | None]
    first: dict[str, str | None]
    legal: list[tuple[str, float | None]]  # depth-10 evaluations in stored order


def _search(rec: Mapping[str, Any] | None) -> _Search | None:
    if rec is None:
        return None
    cp, mate, first = {}, {}, {}
    for k in LINES:
        m = _num(rec.get(f"eval_mate_{k}"))
        mate[k] = m
        cp[k] = None if m is not None else _num(rec.get(f"eval_cp_{k}"))  # mate correction rule 1
        first[k] = _first(rec.get(f"pv_{k}"))
    raw = rec.get("legal_evals_d10")
    if isinstance(raw, str):
        raw = json.loads(raw) if raw else []
    legal = [(str(e["m"]), _num(e.get("cp"))) for e in (raw or [])]
    return _Search(cp=cp, mate=mate, first=first, legal=legal)


def _white(v: float | None, white_to_move: bool) -> float:
    if v is None:
        return NAN
    return v if white_to_move else -v


def _sub(a: float, b: float) -> float:
    return a - b if not (math.isnan(a) or math.isnan(b)) else NAN


# ── board ──────────────────────────────────────────────────────────────────────────────────────


def _board_inputs(board: chess.Board) -> dict[str, float]:
    """The board inputs, as ChessDS's site code extracts them (training's definitions)."""
    f: dict[str, float] = {}
    for name, color in (("white", chess.WHITE), ("black", chess.BLACK)):
        for piece, label in ((chess.PAWN, "pawns"), (chess.KNIGHT, "knights"), (chess.BISHOP, "bishops"),
                             (chess.ROOK, "rooks"), (chess.QUEEN, "queens")):
            f[f"{name}_{label}"] = float(len(board.pieces(piece, color)))
    wm = sum(v * len(board.pieces(p, chess.WHITE)) for p, v in PIECE_VALUES.items())
    bm = sum(v * len(board.pieces(p, chess.BLACK)) for p, v in PIECE_VALUES.items())
    f["material_white"], f["material_black"] = float(wm), float(bm)
    f["material_diff"], f["material_total"] = float(wm - bm), float(wm + bm)
    white = board.turn == chess.WHITE
    f["side_to_move"] = 1.0 if white else 0.0
    own = board.legal_moves.count()
    flipped = board.copy(stack=False)
    flipped.push(chess.Move.null())
    opp = flipped.legal_moves.count()
    f["white_legal_move_count"] = float(own if white else opp)
    f["black_legal_move_count"] = float(opp if white else own)
    f["can_castle_kingside_white"] = float(board.has_kingside_castling_rights(chess.WHITE))
    f["can_castle_queenside_white"] = float(board.has_queenside_castling_rights(chess.WHITE))
    f["can_castle_kingside_black"] = float(board.has_kingside_castling_rights(chess.BLACK))
    f["can_castle_queenside_black"] = float(board.has_queenside_castling_rights(chess.BLACK))
    for name, color in (("white", chess.WHITE), ("black", chess.BLACK)):
        pawns, opp_pawns = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
        if not pawns:
            for k in ("pawn_islands", "doubled_pawns", "isolated_pawns", "passed_pawns"):
                f[f"{k}_{name}"] = 0.0
            continue
        counts: dict[int, int] = {}
        for sq in pawns:
            counts[chess.square_file(sq)] = counts.get(chess.square_file(sq), 0) + 1
        files = sorted(counts)
        up = color == chess.WHITE
        passed = 0
        for sq in pawns:
            fl, rk = chess.square_file(sq), chess.square_rank(sq)
            if not any(abs(chess.square_file(o) - fl) <= 1
                       and (chess.square_rank(o) > rk if up else chess.square_rank(o) < rk) for o in opp_pawns):
                passed += 1
        f[f"pawn_islands_{name}"] = float(1 + sum(1 for i in range(1, len(files)) if files[i] > files[i - 1] + 1))
        f[f"doubled_pawns_{name}"] = float(sum(1 for c in counts.values() if c > 1))
        f[f"isolated_pawns_{name}"] = float(sum(1 for fl in files if fl - 1 not in counts and fl + 1 not in counts))
        f[f"passed_pawns_{name}"] = float(passed)
    colors = {c: {(chess.square_file(s) + chess.square_rank(s)) % 2 for s in board.pieces(chess.BISHOP, c)}
              for c in (chess.WHITE, chess.BLACK)}
    wb, bb = colors[chess.WHITE], colors[chess.BLACK]
    f["opposite_color_bishops"] = float(len(wb) == 1 and len(bb) == 1 and wb != bb)
    return f


def _material_total(board: chess.Board) -> int:
    return sum(v * (len(board.pieces(p, chess.WHITE)) + len(board.pieces(p, chess.BLACK)))
               for p, v in PIECE_VALUES.items())


# ── policy ──────────────────────────────────────────────────────────────────────────────────────


def _spearman_r(probs: Sequence[float], cps: Sequence[float]) -> float:
    """Training's Spearman correlation: ranks by argsort of argsort, NaN below three pairs. The
    sort is numpy's default (not stable): with tied values the result depends on the machine."""
    n = len(probs)
    if n < 3:
        return NAN
    rx = np.argsort(np.argsort(np.array(probs))).astype(np.float64)
    ry = np.argsort(np.argsort(np.array(cps))).astype(np.float64)
    d = rx - ry
    return float(1.0 - 6.0 * np.sum(d * d) / (n * (n * n - 1)))


def _weighted(kept: Mapping[str, float], legal: list[tuple[str, float | None]], white_to_move: bool,
              played: str | None = None) -> dict[str, Any]:
    """Training's policy-weighted depth-10 evaluation over one position's depth-10 list."""
    w_sum = p_sum = 0.0
    best_prob, best_cp = -1.0, NAN
    corr_p: list[float] = []
    corr_c: list[float] = []
    all_cps: list[float] = []
    played_d10 = NAN
    for uci, cp in legal:
        if cp is None or len(uci) < 4:
            continue
        cpw = cp if white_to_move else -cp
        all_cps.append(float(cpw))
        prob = kept.get(uci, 0.0)
        if prob < POLICY_PROB_FLOOR:
            continue
        w_sum += prob * cpw
        p_sum += prob
        if prob > best_prob:
            best_prob, best_cp = prob, float(cpw)
        corr_p.append(prob)
        corr_c.append(float(cpw))
        if played is not None and uci == played:
            played_d10 = float(cpw)
    return {"weighted": w_sum / p_sum if p_sum > 0 else NAN, "top_eval": best_cp if best_prob > 0 else NAN,
            "corr_p": corr_p, "corr_c": corr_c, "all_cps": all_cps, "played_d10": played_d10}


def _entropy(policy: PolicyOut) -> float:
    given = getattr(policy, "entropy", None)
    if given is not None:
        return float(given)
    p = np.array([v for v in policy.probs.values() if v is not None and v > 0], dtype=np.float64)
    return float(-np.sum(p * np.log(p))) if p.size else NAN


def _policy_inputs(
    policy: PolicyOut | None, search: _Search, white_to_move: bool, eval_cp_1: float
) -> dict[str, float]:
    names = ("policy_entropy", "pv_deep_policy_prob", "policy_weighted_eval_full", "policy_eval_gap_full",
             "top_policy_move_eval", "policy_eval_correlation", "legal_eval_std", "best_move_zscore", "n_good_moves")
    if policy is None:  # training: a position without a policy row had none of these
        return dict.fromkeys(names, NAN)
    kept = normalize_policy_probs(policy.probs or {}, white_to_move)
    w = _weighted(kept, search.legal, white_to_move)
    f = {"policy_entropy": _entropy(policy)}
    pvd = search.first["deep"]
    f["pv_deep_policy_prob"] = float(kept[pvd]) if pvd is not None and len(pvd) >= 4 and pvd in kept else NAN
    f["policy_weighted_eval_full"] = w["weighted"]
    f["policy_eval_gap_full"] = _sub(eval_cp_1, w["weighted"])
    f["top_policy_move_eval"] = w["top_eval"]
    f["policy_eval_correlation"] = _spearman_r(w["corr_p"], w["corr_c"]) if len(w["corr_p"]) >= 3 else NAN
    cps = w["all_cps"]
    if len(cps) >= 2:
        std, mean = float(np.std(cps)), float(np.mean(cps))
        f["legal_eval_std"] = std
        if white_to_move:
            best = max(cps)
            f["n_good_moves"] = float(sum(1 for c in cps if c >= best - 50))
            f["best_move_zscore"] = (best - mean) / std if std > 0 else NAN
        else:
            best = min(cps)
            f["n_good_moves"] = float(sum(1 for c in cps if c <= best + 50))
            f["best_move_zscore"] = (mean - best) / std if std > 0 else NAN
    else:
        f["legal_eval_std"] = f["n_good_moves"] = f["best_move_zscore"] = NAN
    return f


def _played_move_inputs(move: str | None, policy_prev: PolicyOut | None, prev: _Search | None,
                        prev_white: bool) -> dict[str, float]:
    """The move that led here, under the previous position's policy and depth-10 list
    (training's policy inputs, shifted one ply) and its lines (training's line inputs)."""
    f = dict.fromkeys(("played_move_policy_prob", "played_move_policy_rank_pct", "played_move_d10_eval",
                       "played_move_eval_vs_expected", "draw_steering", "move_was_best", "move_was_top_three"), NAN)
    if move is None:
        return f
    if prev is not None:
        # as in training: an empty line gives NaN for its first move, which never equals the move: 0
        f["move_was_best"] = float(move == prev.first["deep"])
        f["move_was_top_three"] = float(move in {prev.first[k] for k in ("1", "2", "3")} - {None})
    if policy_prev is None:
        return f
    kept = normalize_policy_probs(policy_prev.probs or {}, prev_white)
    if len(move) >= 4 and move in kept:
        p = kept[move]
        f["played_move_policy_prob"] = float(p)
        vals = list(kept.values())
        f["played_move_policy_rank_pct"] = sum(1 for v in vals if v <= p) / len(vals) if len(vals) > 1 else 1.0
    if prev is not None:
        w = _weighted(kept, prev.legal, prev_white, played=move)
        f["played_move_d10_eval"] = w["played_d10"]
        f["played_move_eval_vs_expected"] = _sub(w["played_d10"], w["weighted"])
        if not (math.isnan(w["played_d10"]) or math.isnan(w["weighted"])):
            f["draw_steering"] = abs(w["played_d10"]) - abs(w["weighted"])
    return f


# ── DSC-315M ───────────────────────────────────────────────────────────────────────────────────


def _dsc_training_form(probs: Mapping[str, float]) -> dict[str, float]:
    """The probabilities as training's DSC-315M sidecar stored them: nine significant digits of
    the value as given (the stored values are not float32 round trips; checked on 95,337)."""
    return {u: float(format(float(p), f".{DSC_SIGNIFICANT_DIGITS}g")) for u, p in probs.items()}


def _dsc_summaries(probs: Mapping[str, float], search: _Search, white_to_move: bool) -> list[float]:
    """Training's DSC-315M summaries (as ChessDS's site code computes them), side to move from
    the board instead of ply parity."""
    ps = np.asarray(list(probs.values()), dtype=float)
    if not (len(ps) and np.isfinite(ps).all() and (ps >= 0).all() and abs(ps.sum() - 1) < 1e-4):
        raise ValueError("DSC probabilities must be finite, non-negative and sum to 1")

    def pv_prob(key: str) -> float:
        mv = search.first[key]
        return probs.get(mv, 0.0) if mv else 0.0

    cp = {m: float(c) for m, c in search.legal if c is not None and m in probs}
    sign = 1 if white_to_move else -1
    mass = sum(probs[m] for m in cp)
    out = [float(-np.sum(ps * np.log(np.clip(ps, 1e-30, None)))), float(ps.max()), pv_prob("1"), pv_prob("deep")]
    if mass <= 0:
        return out + [NAN] * 8 + [0.0]
    weighted = sum(probs[m] * c for m, c in cp.items()) / mass
    best = max(cp.values())
    top = max(probs, key=probs.get)
    out += [
        sign * weighted,
        best - weighted,
        sign * cp.get(top, NAN),
        sum(probs[m] for m, c in cp.items() if best - c <= 50),
        sum(probs[m] for m, c in cp.items() if best - c <= 100),
        sum(probs[m] for m, c in cp.items() if best - c > 200),
        sum(probs[m] for m, c in cp.items() if c == best),
        float(np.sqrt(sum(probs[m] * (c - weighted) ** 2 for m, c in cp.items()) / mass)),
        mass,
    ]
    return out


_DSC13 = INPUT_GROUPS["dsc315"][:13]
_DSC_HEAD = ("hr315_dsc_aux_p_black_win", "hr315_dsc_aux_p_draw", "hr315_dsc_aux_p_white_win")


def _dsc_inputs(dsc: DSCOut | None, search: _Search, white_to_move: bool, has_legal: bool) -> dict[str, float]:
    if dsc is None or not has_legal or not dsc.probs:
        return dict.fromkeys(_DSC13 + _DSC_HEAD, NAN)
    vals = np.asarray(_dsc_summaries(_dsc_training_form(dsc.probs), search, white_to_move), dtype=np.float32)
    loss, draw, win = (np.float32(x) for x in dsc.wdl)
    head = (loss, draw, win) if white_to_move else (win, draw, loss)  # -> black win, draw, white win
    return {**{k: float(v) for k, v in zip(_DSC13, vals, strict=True)},
            **{k: float(v) for k, v in zip(_DSC_HEAD, head, strict=True)}}


# ── stock Leela ────────────────────────────────────────────────────────────────────────────────


def _leela_position(out: LeelaOut | None, white_to_move: bool, has_legal: bool) -> dict[str, float]:
    names = ("lc0_q_white", "lc0_w_white", "lc0_l_white", "lc0_d", "lc0_m", "lc0_entropy", "lc0_top1")
    if out is None or not has_legal or not out.probs:
        return dict.fromkeys(names, NAN)
    one, two = np.float32(1.0), np.float32(2.0)
    q = np.float32(out.q) * np.float32(1.0 if white_to_move else -1.0)
    d = np.float32(out.d)
    p = np.array([np.float32(v) for v in out.probs.values()], dtype=np.float32).astype(np.float64)
    entropy = -np.sum(np.where(p > 0, p * np.log(np.clip(p, 1e-300, None)), 0.0))
    vals = [q, (one + q - d) / two, (one - q - d) / two, d, np.float32(out.m), np.float32(entropy), np.float32(p.max())]
    return {k: float(v) for k, v in zip(names, vals, strict=True)}


def _leela_previous(prev: LeelaOut | None, move: str | None) -> dict[str, float]:
    if prev is None or move is None or move not in (prev.probs or {}):
        return {"lc0_prev_played_prob": NAN, "lc0_prev_played_rank": NAN}
    probs = np.array([np.float32(v) for v in prev.probs.values()], dtype=np.float32)
    p = np.float32(prev.probs[move])
    return {"lc0_prev_played_prob": float(p), "lc0_prev_played_rank": float(int((probs > p).sum()) + 1)}


# ── the row ────────────────────────────────────────────────────────────────────────────────────


def _nets(nets: ResultNetworks | Mapping[str, Any] | None) -> ResultNetworks:
    if nets is None:
        return ResultNetworks()
    if isinstance(nets, ResultNetworks):
        return nets
    return ResultNetworks(**{k: nets.get(k) for k in ("dsc", "leela", "leela_prev", "policy", "policy_prev")})


def _opening_key(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


def build_result_inputs(
    game: Game,
    searches: Mapping[int, Mapping[str, Any]],
    nets: ResultNetworks | Mapping[str, Any] | None,
    white_elo: float,
    black_elo: float,
    tables: ResultTables,
    *,
    boards: Sequence[chess.Board] | None = None,
    game_speed: str = DEFAULT_GAME_SPEED,
) -> pd.DataFrame:
    """R3's 120 inputs for the position after ``game.moves`` (see the module docstring).

    ``boards`` may pass ``replay(game)`` when the caller already has it."""
    check_game_speed(game_speed)
    for name, elo in (("white_elo", white_elo), ("black_elo", black_elo)):
        if elo is None or not np.isfinite(float(elo)) or float(elo) <= 0:
            raise ValueError(f"{name} must be a positive rating, got {elo!r}")
    boards = list(boards) if boards is not None else replay(game)
    n = len(boards) - 1
    board = boards[n]
    white = board.turn == chess.WHITE
    has_legal = any(True for _ in board.legal_moves)
    cur = _search(searches.get(n))
    if cur is None:
        raise ValueError(f"searches has no record for the current position (game index {n})")
    nets = _nets(nets)
    f: dict[str, float] = {}

    # board and context
    f.update(_board_inputs(board))
    ply = board.ply()
    f["ply"] = float(ply)
    max_ply = max(tables.draw_rate) if tables.draw_rate else 0
    f["draw_rate_by_ply"] = tables.draw_rate.get(min(ply, max_ply), NAN)
    f.update({"tc_bullet": 0.0, "is_online": 0.0})
    f.update({f"tc_{speed}": float(speed == game_speed) for speed in GAME_SPEEDS})
    f["white_elo"], f["black_elo"] = float(white_elo), float(black_elo)
    f["elo_diff"] = float(white_elo) - float(black_elo)

    # Stockfish, current position (white-relative after the mate correction)
    for k in ("1", "2", "3", "4", "5"):
        f[f"eval_cp_{k}"] = _white(cur.cp[k], white)
        f[f"eval_mate_{k}"] = _white(cur.mate[k], white)
    f["eval_cp_deep"] = _white(cur.cp["deep"], white)
    f["eval_mate_deep"] = _white(cur.mate["deep"], white)
    c1, c5 = cur.cp["1"], cur.cp["5"]
    f["eval_spread"] = abs(c1 - c5) if c1 is not None and c5 is not None else NAN  # mate correction rule 2
    f["eval_spread_5"] = _sub(f["eval_cp_1"], f["eval_cp_5"])
    f["eval_deep_delta"] = _sub(f["eval_cp_deep"], f["eval_cp_1"])
    f["is_mate"] = float(any(cur.mate[k] is not None for k in LINES))
    p1, pd_ = cur.first["1"], cur.first["deep"]
    f["top_moves_match"] = float(p1 is not None and pd_ is not None and p1 == pd_)

    # earlier positions' searches
    def search_at(i: int) -> _Search | None:
        return _search(searches.get(i)) if i >= 0 else None

    def white_at(i: int) -> bool:
        return boards[i].turn == chess.WHITE

    prev = search_at(n - 1)
    deep_prev = _white(prev.cp["deep"], white_at(n - 1)) if prev is not None else NAN
    f["eval_deep_lag_1"] = deep_prev
    f["eval_delta"] = _sub(f["eval_cp_deep"], deep_prev)
    for lag in range(1, 6):
        s = search_at(n - lag)
        f[f"eval_cp1_lag_{lag}"] = _white(s.cp["1"], white_at(n - lag)) if s is not None else NAN

    # the move that led here
    move = game.moves[n - 1] if n >= 1 else None
    f.update(_played_move_inputs(move, nets.policy_prev, prev, white_at(n - 1) if n >= 1 else True))

    # v12 policy, current position
    f.update(_policy_inputs(nets.policy, cur, white, f["eval_cp_1"]))

    # captures (as in training: a ply whose material total fell, worth the fall)
    totals = [_material_total(b) for b in boards]
    caps = [(totals[i - 1] - totals[i], i) for i in range(1, n + 1) if totals[i] < totals[i - 1]]
    recent = caps[-4:][::-1]
    for k in range(4):
        if k < len(recent):
            f[f"recent_capture_{k + 1}_ply_ago"] = float(n - recent[k][1])
            f[f"recent_capture_{k + 1}_value"] = float(recent[k][0])
        else:
            f[f"recent_capture_{k + 1}_ply_ago"] = f[f"recent_capture_{k + 1}_value"] = NAN

    # repetition: earlier occurrences of this position in the game (python-chess transposition key)
    keys = [b._transposition_key() for b in boards]
    prior = Counter(keys[:n])[keys[n]]
    f["rep_seen_before"], f["rep_threefold"] = float(prior >= 1), float(prior >= 2)

    # opening table: the position's own entry, else the last hit earlier in the game
    hit, hit_at = None, None
    for i in range(n, -1, -1):
        hit = tables.opening.get(_opening_key(boards[i]))
        if hit is not None:
            hit_at = i
            break
    if hit is None:
        for c in INPUT_GROUPS["opening"]:
            f[c] = NAN
    else:
        f["opening_white_wr"], f["opening_draw_rate"], f["opening_black_wr"], f["opening_n_games"] = hit
        f["opening_ply_since_hit"] = float(n - hit_at)

    # networks
    f.update(_dsc_inputs(nets.dsc, cur, white, has_legal))
    f.update(_leela_position(nets.leela, white, has_legal))
    f.update(_leela_previous(nets.leela_prev, move))

    missing = [c for c in RESULT_INPUTS if c not in f]
    if missing:
        raise AssertionError(f"inputs not built: {missing}")
    row = np.array([[f[c] for c in RESULT_INPUTS]], dtype=np.float64).astype(np.float32)
    return pd.DataFrame(row, columns=list(RESULT_INPUTS))
