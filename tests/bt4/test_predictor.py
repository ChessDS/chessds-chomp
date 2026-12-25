"""The predictor's arguments, and end to end with the released weights (those tests are skipped
without a local copy of the weights; see conftest.py)."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch
from chessds_chomp.bt4 import FineTunedBT4
from chessds_chomp.bt4.network import planes_from_masks, rating_features
from chessds_chomp.bt4.predictor import _prepare


def test_arguments_are_checked():
    with pytest.raises(TypeError):
        _prepare("e2e4", white_rating=2700)
    with pytest.raises(ValueError, match="rating"):
        _prepare("e2e4", white_elo=0)
    with pytest.raises(ValueError, match="rating"):
        _prepare("e2e4", black_elo=float("nan"))
    with pytest.raises(ValueError, match="board alone"):
        _prepare("e2e4", board=chess.Board())
    with pytest.raises(ValueError, match="illegal move"):
        _prepare("e2e5")


def test_board_and_moves_give_the_same_input():
    board = chess.Board()
    for san in ("e4", "c5", "Nf3", "d6", "d4"):
        board.push_san(san)
    a, ratings_a = _prepare(board=board, white_elo=2700, black_elo=2650)
    b, ratings_b = _prepare("e2e4 c7c5 g1f3 d7d6 d2d4", white_elo=2700, black_elo=2650)
    assert ratings_a == ratings_b == (2650.0, 2700.0)  # Black to move: (mover, opponent)
    for x, y in zip(a.planes(), b.planes(), strict=True):
        assert np.array_equal(x, y)
    detached, ratings = _prepare(fen=board.fen())
    assert len(detached) == 1 and ratings == (2578.0, 2578.0)
    # A starting FEN's en passant square is kept as written, whether it comes as fen= or board=.
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    for after in ([], ["g8f6"]):
        board = chess.Board(fen)
        for move in after:
            board.push_uci(move)
        a, _ = _prepare(board=board)
        b, _ = _prepare(after, fen=fen)
        for x, y in zip(a.planes(), b.planes(), strict=True):
            assert np.array_equal(x, y)


def test_other_variants_are_rejected():
    import chess.variant

    with pytest.raises(ValueError, match="standard chess"):
        _prepare(board=chess.variant.AtomicBoard())
    with pytest.raises(ValueError, match="standard chess"):
        _prepare(board=chess.Board(chess960=True))


def test_position_without_legal_moves_is_rejected():
    model = FineTunedBT4(net=None, metadata={}, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="no legal move"):
        model.predict("f2f3 e7e5 g2g4 d8h4")
    assert model.predict_batch([]) == []


def test_logits_match_training_side_scores(panel, weights_path):
    model = FineTunedBT4.load(weights_path)
    x = torch.from_numpy(planes_from_masks(panel["masks"], panel["vals"]))
    r = torch.from_numpy(rating_features(panel["elo"][:, 0], panel["elo"][:, 1]))
    with torch.inference_mode():
        logits = model.net(x, r).numpy()
    if model.metadata.get("experiment") == "CHOMP-lite FP16":
        # The stored training scores used unrounded weights. Test the packed implementation
        # independently against the entire FP16 file expanded to FP32, as in the Lite study.
        from chessds_chomp.bt4.network import HumanPolicyNet
        from safetensors.torch import load_file

        with torch.device("meta"):
            reference = HumanPolicyNet()
        reference.load_state_dict(load_file(str(weights_path)), strict=True, assign=True)
        reference.float().eval()
        with torch.inference_mode():
            expected = reference(x, r).numpy()
        np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-4)
        agree = [np.argmax(logits[i, indices]) == np.argmax(panel["logits"][i])
                 for i, indices in enumerate(panel["index"])]
        assert np.mean(agree) >= 0.99
        return
    for i in range(len(panel["positions"])):
        ours = logits[i, panel["index"][i]]
        theirs = panel["logits"][i]
        assert np.abs(ours - theirs).max() < 2e-3
        assert int(np.argmax(ours)) == int(np.argmax(theirs))


def test_predict_from_moves_and_fen(panel, weights_path):
    model = FineTunedBT4.load(weights_path)
    pos = next(p for p in panel["positions"] if p["mode"] == "pgn" and p["ply"] >= 8)
    i = panel["positions"].index(pos)
    g = panel["games"][pos["game"]]
    white_to_move = pos["ply"] % 2 == 0
    mover, opp = panel["elo"][i]
    white, black = (mover, opp) if white_to_move else (opp, mover)
    pred = model.predict(
        g["moves_uci"][: pos["ply"]], fen=g["start_fen"], white_elo=white, black_elo=black
    )
    assert abs(sum(pred.moves.values()) - 1.0) < 1e-6
    assert pred.history_positions == 7
    theirs = dict(zip(pos["moves"], panel["logits"][i], strict=True))
    assert pred.best == max(theirs, key=theirs.get)
    detached = model.predict(fen=pred.fen, white_elo=white, black_elo=black)
    assert detached.history_positions == 0 and set(detached.moves) == set(pred.moves)
