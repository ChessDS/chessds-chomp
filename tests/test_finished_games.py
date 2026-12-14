"""A finished game has a known result: checkmate, and the draws that end a game without a claim
(stalemate, insufficient material, the 75-move rule and fivefold repetition)."""

import chess

from chessds_chomp.pipeline import finished_result

DRAW = (0.0, 1.0, 0.0)
SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]  # back to the starting position


def board(fen=chess.STARTING_FEN, moves=()):
    b = chess.Board(fen)
    for m in moves:
        b.push_uci(m)
    return b


def test_seventyfive_move_rule_is_a_draw():
    # White to move with queen and rook against a bare king: the model would forecast a win.
    b = board("4k3/8/8/8/8/8/3QK3/R7 w - - 150 200")
    assert any(b.legal_moves) and not b.is_insufficient_material()
    assert finished_result(b) == DRAW
    assert finished_result(board("4k3/8/8/8/8/8/3QK3/R7 w - - 149 200")) is None


def test_seventyfive_move_rule_reached_by_a_move():
    b = board("4k3/8/8/8/8/8/3QK3/R7 w - - 149 200", ["a1a2"])
    assert b.halfmove_clock == 150 and finished_result(b) == DRAW


def test_checkmate_takes_precedence_over_the_seventyfive_move_rule():
    b = board("k7/8/1QK5/8/8/8/8/8 w - - 149 200", ["b6b7"])
    assert b.is_checkmate() and b.halfmove_clock == 150
    assert finished_result(b) == (1.0, 0.0, 0.0)


def test_fivefold_repetition_is_a_draw():
    assert finished_result(board(moves=SHUFFLE * 4)) == DRAW  # the start position, fifth time
    assert finished_result(board(moves=SHUFFLE * 3)) is None  # fourth time: the game goes on
    assert finished_result(board(moves=SHUFFLE * 3 + SHUFFLE[:3])) is None


def test_the_other_finished_games_are_unchanged():
    assert finished_result(board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == DRAW  # stalemate
    assert finished_result(board("8/8/4k3/8/8/4K3/8/8 w - - 0 1")) == DRAW  # two kings
    assert finished_result(board(moves=["f2f3", "e7e5", "g2g4", "d8h4"])) == (0.0, 0.0, 1.0)
    assert finished_result(board()) is None
