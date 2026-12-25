# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scoring.

Move model (release122a, ``models/release122a``), :class:`MoveModel`
    Two LightGBM boosters read the same 122 inputs (``move_inputs.FEATURES``, cast to float32 in
    ``config.json`` order): stage 1 (LambdaRank, 1,890 trees) and stage 2 (a grouped softmax
    trained with stage 1's raw scores as its initial scores, 1,563 trees). Each file holds only
    its best-iteration trees. A move's score is stage 1's raw score plus stage 2's; its
    probability is the softmax of the scores over the position's legal moves, at temperature 1,
    with no calibration. This is training's scoring of its held-out positions, applied to one
    position.

Result model (R3), :class:`ResultModel` and :func:`score_result`
    One LightGBM multiclass booster (``models/r3/model.lgb``, sha256 f30e9292..., 3,885 trees =
    1,295 rounds x 3 classes, only the best iteration stored) reads the 120 inputs of
    ``result_inputs.RESULT_INPUTS`` as float32. Its output is the softmax of the three class
    scores in the order [black wins, draw, white wins] (``raw_p_*``). ``p_*`` then applies the
    material rule that training applied to its held-out predictions: a bare king cannot win (its
    win probability moves proportionally to the other two classes), and K v K, K+B v K and K+N v
    K are certain draws. Checkmate, stalemate and insufficient material are not covered by that
    rule; ``pipeline.Pipeline`` sets their known result afterwards, as chessds.com does.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MOVE_STAGE_FILES = ("lambdarank.lgb", "softmax.lgb")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class BlitzCorrections:
    """The two optional OTB blitz boosters. Both depend on the original model scores."""

    move: Any
    result: Any

    @classmethod
    def load(cls, directory: Path, move: MoveModel, result: ResultModel) -> BlitzCorrections:
        import lightgbm as lgb

        # R3 pins its base digest on load. Pin the two move stages through the
        # exact release configuration against which the extra trees were fitted.
        if _sha256(directory.parent / "release122a/config.json") != (
            "e85a7f1131620f1a082ccc87222ee6a57996a16b1672dd9916918eef7882aabb"
        ):
            raise ValueError("blitz trees require the original release122a boosters")

        def booster(file, digest, features, classes, rounds):
            path = directory / file
            packed = path.read_bytes()
            if hashlib.sha256(packed).hexdigest() != digest:
                raise ValueError(f"unexpected blitz weights in {path}")
            model = lgb.Booster(model_str=gzip.decompress(packed).decode("utf-8"))
            if (
                model.feature_name() != features
                or model.num_model_per_iteration() != classes
                or model.num_trees() != rounds * classes
            ):
                raise ValueError(f"incompatible blitz booster in {path}")
            return model

        return cls(
            booster(
                "move.lgb.gz", "ea09029fb735ce3d911ecd9b25458a4716e63230e4ed22aaa623f22fb7ae498b",
                move.features, 1, 212,
            ),
            booster(
                "result.lgb.gz", "01a47bf47460ac28460c57241185d0f9a34b39b377ed045df0828c506a7291b2",
                result.features, 3, 111,
            ),
        )


class MoveModel:
    """release122a: the two boosters and their input order."""

    def __init__(self, stage1: Any, stage2: Any, *, threads: int = 1) -> None:
        from .move_inputs import FEATURES

        for booster in (stage1, stage2):
            if booster.feature_name() != list(FEATURES):
                raise ValueError("a booster's inputs are not release122a's 122 inputs in order")
        self.stage1, self.stage2, self.threads = stage1, stage2, threads
        self.features = list(FEATURES)

    @classmethod
    def load(cls, directory: str | Path, *, threads: int = 1, verify: bool = True) -> MoveModel:
        """Load ``lambdarank.lgb`` and ``softmax.lgb`` from ``directory`` and check them against
        its ``config.json`` (inputs, conventions, tree counts; with ``verify`` also the files'
        sha256)."""
        import lightgbm as lgb

        from .move_inputs import check_model_config

        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        check_model_config(config)
        stages = {stage["file"]: stage for stage in config["stages"]}
        boosters = []
        for name in MOVE_STAGE_FILES:
            path = directory / name
            if verify and _sha256(path) != stages[name]["sha256"]:
                raise ValueError(f"{path} is not release122a's {name}")
            booster = lgb.Booster(model_file=str(path))
            if booster.num_trees() != stages[name]["trees"]:
                raise ValueError(f"{path} has {booster.num_trees()} trees, not {stages[name]['trees']}")
            boosters.append(booster)
        return cls(*boosters, threads=threads)

    def scores(self, inputs: pd.DataFrame) -> np.ndarray:
        """Stage-1 raw + stage-2 raw score per row (one position's legal moves, or several)."""
        x = inputs[self.features].to_numpy(dtype=np.float32)
        s1 = self.stage1.predict(x, raw_score=True, num_threads=self.threads)
        s2 = self.stage2.predict(x, raw_score=True, num_threads=self.threads)
        return np.asarray(s1, dtype=np.float64) + np.asarray(s2, dtype=np.float64)

    def probabilities(self, inputs: pd.DataFrame, *, correction=None) -> pd.Series:
        """Each legal move's probability: the softmax of the scores over the position's moves
        (``inputs`` holds one position, as ``move_inputs.build_move_inputs`` returns it)."""
        z = self.scores(inputs)
        if correction is not None:
            x = inputs[self.features].to_numpy(dtype=np.float32)
            z = z + correction.predict(x, raw_score=True, num_threads=self.threads)
        e = np.exp(z - z.max())
        return pd.Series(e / e.sum(), index=inputs.index, name="probability")


# ══ Result model (R3) ═══════════════════════════════════════════════════════════════════════

RESULT_MODEL_FILE = "model.lgb"
RESULT_MODEL_SHA256 = "f30e92929a8b438a6e05a7733656018e7f46d2cd8fadd52eed3f81264b4aa4ab"
RESULT_TREES = 3885
RESULT_CLASSES = ("black", "draw", "white")
_PIECES = ("pawns", "knights", "bishops", "rooks", "queens")


def material_rule(proba: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """The material rule training applied to its held-out predictions, on [black, draw, white]
    rows, reading the piece counts from the input frame."""
    p = np.array(proba, dtype=np.float64, copy=True)
    w = {k: frame[f"white_{k}"].to_numpy() for k in _PIECES}
    b = {k: frame[f"black_{k}"].to_numpy() for k in _PIECES}
    wt, bt = sum(w.values()), sum(b.values())
    rows = (wt == 0) & (bt > 0)  # white has a bare king: white cannot win
    if rows.any():
        rem = p[rows, 0] + p[rows, 1]
        scale = np.where(rem > 0, 1.0 + p[rows, 2] / rem, 1.0)
        p[rows, 0] *= scale
        p[rows, 1] *= scale
        p[rows, 2] = 0.0
    rows = (bt == 0) & (wt > 0)  # black has a bare king: black cannot win
    if rows.any():
        rem = p[rows, 1] + p[rows, 2]
        scale = np.where(rem > 0, 1.0 + p[rows, 0] / rem, 1.0)
        p[rows, 1] *= scale
        p[rows, 2] *= scale
        p[rows, 0] = 0.0
    dead = (((wt == 0) & (bt == 0))
            | ((wt == 1) & (w["bishops"] == 1) & (bt == 0)) | ((bt == 1) & (b["bishops"] == 1) & (wt == 0))
            | ((wt == 1) & (w["knights"] == 1) & (bt == 0)) | ((bt == 1) & (b["knights"] == 1) & (wt == 0)))
    if dead.any():
        p[dead] = [0.0, 1.0, 0.0]
    return p


class ResultModel:
    """The release result model (R3): one multiclass booster over ``result_inputs.RESULT_INPUTS``."""

    def __init__(self, booster: Any, *, threads: int = 1) -> None:
        from .result_inputs import RESULT_INPUTS

        if booster.feature_name() != list(RESULT_INPUTS):
            raise ValueError("the booster's inputs are not R3's 120 inputs in order")
        if booster.num_trees() != RESULT_TREES:
            raise ValueError(f"the booster has {booster.num_trees()} trees, not R3's {RESULT_TREES}")
        self.booster, self.threads, self.features = booster, threads, list(RESULT_INPUTS)

    @classmethod
    def load(cls, directory: str | Path, *, threads: int = 1, verify: bool = True) -> ResultModel:
        """Load ``model.lgb`` from ``directory`` (``models/r3`` of the engine data folder), checked
        against its ``config.json`` (inputs, class order; with ``verify`` the file's sha256)."""
        import lightgbm as lgb

        from .result_inputs import RESULT_INPUTS

        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config.get("features") != list(RESULT_INPUTS) or tuple(config.get("class_order", ())) != RESULT_CLASSES:
            raise ValueError(f"{directory}/config.json is not R3's (inputs or class order differ)")
        path = directory / RESULT_MODEL_FILE
        if verify and _sha256(path) != RESULT_MODEL_SHA256:
            raise ValueError(f"{path} is not R3's model.lgb")
        return cls(lgb.Booster(model_file=str(path)), threads=threads)

    def raw(self, frame: pd.DataFrame, *, correction=None) -> np.ndarray:
        """The booster's probabilities, one row per input row, columns [black, draw, white]."""
        x = frame[self.features].to_numpy(dtype=np.float32)
        if correction is not None:
            # LightGBM serializes only the new trees, omitting training's init_score.
            z = self.booster.predict(x, raw_score=True, num_threads=self.threads)
            z = z + correction.predict(x, raw_score=True, num_threads=self.threads)
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        return np.asarray(self.booster.predict(x, num_threads=self.threads), dtype=np.float64)

    def score(self, frame: pd.DataFrame, *, correction=None) -> pd.DataFrame:
        """``raw_p_*`` (the booster) and ``p_*`` (after the material rule), per input row."""
        raw = self.raw(frame, correction=correction)
        ruled = material_rule(raw, frame)
        out = {}
        for i, k in enumerate(RESULT_CLASSES):
            out[f"p_{k}"] = ruled[:, i]
            out[f"raw_p_{k}"] = raw[:, i]
        return pd.DataFrame(out, index=frame.index)


_RESULT_MODEL: ResultModel | None = None


def load_result_model(directory: str | Path, *, threads: int = 1, verify: bool = True) -> ResultModel:
    """Load R3 and make it the model :func:`score_result` uses by default."""
    global _RESULT_MODEL
    _RESULT_MODEL = ResultModel.load(directory, threads=threads, verify=verify)
    return _RESULT_MODEL


def score_result(frame: pd.DataFrame, model: ResultModel | str | Path | None = None) -> pd.DataFrame:
    """Win/draw/loss for the rows of ``frame`` (``result_inputs.build_result_inputs`` output):
    columns ``p_black, p_draw, p_white`` (after the material rule) and ``raw_p_*`` (the
    booster's softmax). ``model`` is a loaded :class:`ResultModel`, a directory to load it from,
    or None for the one :func:`load_result_model` loaded."""
    if model is None:
        if _RESULT_MODEL is None:
            raise RuntimeError("no result model loaded: call load_result_model(directory) or pass model=")
        model = _RESULT_MODEL
    elif not isinstance(model, ResultModel):
        model = ResultModel.load(model)
    return model.score(frame)
