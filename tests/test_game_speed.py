"""Exercise the two heads and the previous-ply cache on a real engine when available."""

import os
from pathlib import Path

import chess
import pytest

from chessds_chomp.pipeline import Pipeline, default_data_dir


def test_changing_game_speed_on_an_unchanged_board():
    if not (default_data_dir() / "models/r3/model.lgb").is_file() or not Path(
        os.environ.get("CHESSDS_STOCKFISH", "")
    ).is_file():
        pytest.skip("requires engine data and CHESSDS_STOCKFISH")
    engine = Pipeline()
    moves = ["e2e4", "c7c5", "g1f3", "d7d6"]

    def predict(**kwargs):
        p = engine.predict(chess.STARTING_FEN, moves, 2680, 2650, **kwargs)
        has_models = (default_data_dir() / "models/blitz").is_dir()
        assert p.blitz_specialist == (kwargs.get("game_speed") == "blitz" and has_models)
        assert sum(p.move_probs.values()) == pytest.approx(1)
        assert sum(p.wdl_white) == pytest.approx(1)
        return p.move_probs, p.wdl_white

    try:
        default = predict()
        searched = engine.stockfish.searches
        rapid = predict(game_speed="rapid")
        blitz = predict(game_speed="blitz")
        assert len({default[1], rapid[1], blitz[1]}) == 3
        assert len({tuple(sorted(x[0].items())) for x in (default, rapid, blitz)}) == 3
        assert predict(game_speed="classical") == default
        assert predict(game_speed="rapid") == rapid
        assert engine.stockfish.searches == searched
        with pytest.raises(ValueError, match="game_speed"):
            predict(game_speed="unknown")
    finally:
        engine.close()


def test_optional_blitz_files_fail_closed(tmp_path):
    from types import SimpleNamespace

    from chessds_chomp.models import BlitzCorrections

    folder = tmp_path / "blitz"
    folder.mkdir()
    base = tmp_path / "release122a"
    base.mkdir()
    (base / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="release122a"):
        BlitzCorrections.load(folder, None, None)
    config = default_data_dir() / "models/release122a/config.json"
    if config.is_file():
        (base / "config.json").write_bytes(config.read_bytes())
        (folder / "move.lgb.gz").write_bytes(b"incorrect")
        with pytest.raises(ValueError, match="unexpected blitz weights"):
            BlitzCorrections.load(folder, SimpleNamespace(features=[]), None)
