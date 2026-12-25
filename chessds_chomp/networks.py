# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The four networks the two models read, one call per position.

Lite keeps the same inputs and uses DSC-23M with history in the DSC-315M slot. It stores
the two Leela networks in FP16 and expands one linear layer at a time to FP32 for inference.

Every method takes the game up to the position (``start_fen`` and the UCI moves played) so that
history-reading networks see the same previous positions as in training, and returns the raw
network outputs; rounding and derived inputs are the input builders' job. Probabilities are
float32 values (as Python floats), keyed by UCI move in python-chess's legal-move order. A
position without a legal move gets no forward: empty probabilities and NaN heads, as the
training tables had no values there.

``NetworkSet(data_dir)`` reads ``data_dir/networks/``:

==============================  ===========================================================
``dsc-315m-v1.safetensors``     DSC-315M with history (315H), through ``chessds_chomp.dsc``
                                (chessds-dsc 1's inference code): the game's last seven
                                positions and its repetition state, the players' real
                                ratings, classical / FIDE /
                                over-the-board conditioning, as the release tables were scored
                                (with weights bit-equal to this file). As training's scorer
                                took them: move probabilities are the float64 softmax of
                                the legal moves' float32 logits, and the auxiliary outcome head,
                                (loss, draw, win) of the side to move, the float64 softmax of its
                                three float32 logits; neither is cast back to float32.
``BT4_FT_ChessDS_Dec_26.safetensors``
                                The tuned network (Leela BT4, fine-tuned by ChessDS; the same
                                tensors training used), through ``chessds_chomp.bt4``: lc0's
                                112-plane input with up to seven previous positions, the
                                mover's and the opponent's ratings. Probabilities are the float32
                                softmax of the legal moves' logits, as training's scorer took it.
``bt4it332_torch.safetensors``  Stock Leela BT4-it332 converted for PyTorch (lc0 v0.32.1
                                ``leela2onnx``, then imported into PyTorch; sha256
                                ``35d4e445``). The network code below is the PyTorch port in
                                ChessDS's site code (vendored, inference only); the input planes
                                are ``chessds_chomp.bt4.encoding``'s (written for and checked
                                against lc0's own planes). Policy as for the tuned network;
                                the value head's (win, draw, loss) gives ``q = W - L`` and
                                ``d``, the moves-left head ``m``. Training read these from
                                lc0's own Python binding.
``v12_policy_fold0.safetensors``  The v12 policy network, fold 0, converted once from training's
                                ``policy_best.pt`` (:func:`convert_v12_policy`) so that nothing
                                is unpickled at run time. Reads the FEN only (18 planes, written
                                the way training's positions were: an en passant square only when
                                the capture is legal). Probabilities ``exp(log_softmax)`` over the
                                legal moves, as the result tables' policy columns were computed.
==============================  ===========================================================

The vendored network code (``_BT4`` and its parts, ``_PolicyNetwork``, ``_fen_to_tensor`` and
the v12 move index) is copied from ChessDS's site code (its PyTorch port of BT4, itself taken from
ChessDS's training code, and its v12 policy network and move index), inference parts only,
unchanged in arithmetic.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import numpy as np

from . import DEFAULT_GAME_SPEED, check_game_speed, lite_data

STANDARD_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
NAN = float("nan")

NETWORKS = ("dsc315", "tuned", "stock_leela", "v12_policy")
FILES = {
    "dsc315": "dsc-315m-v1.safetensors",
    "tuned": "BT4_FT_ChessDS_Dec_26.safetensors",
    "stock_leela": "bt4it332_torch.safetensors",
    "v12_policy": "v12_policy_fold0.safetensors",
}
SHA256 = {
    "dsc315": "78f1fe143b33bdcb4731908de7ec319a6732b202d8f143b3c4424894ba0e2f03",
    # The weights are read in place from the mapped file, and the CPU kernels' last bits depend on
    # their memory alignment: this file's header is padded so that its tensors keep the alignment
    # (modulo 16,384 bytes) of the file the release was validated with, whose outputs it gives bit
    # for bit.
    "tuned": "f4e480550a0b56bc8aa435e01e28980133a251b5ced9197bc84735c9dfb5e636",
    "stock_leela": "35d4e445ec102458815582a9c6faeab8f48aad3d10e87c355cea5baee6a8a26e",
    # convert_v12_policy's output (safetensors 0.8.0) of training's file, md5 V12_SOURCE_MD5
    "v12_policy": "8776429388b6198a5daab2b7dfbb6ced17a2b4d2e362b960b3ec81794eaa62b2",
}
PARAMETERS = {"dsc315": 314_624_966, "tuned": 183_911_296, "stock_leela": 185_254_052}
DSC_MODEL_ID = "dsc-315m-v1"
LITE_DSC_MODEL_ID = "dsc-23m-v1"
LITE_SHA256 = {
    "dsc315": "740d9393d041508b872643b0393569fdbb1662bb8a19e24159d980343d9f3189",
    "tuned": "576a4e887493b6d916c391b87967e22741a96451deb806522625cca3d21f1c07",
    "stock_leela": "b87ab848f1f04738e3846fcb3ff22523de481fa8de68f2db2b5dddacc06475a5",
    "v12_policy": SHA256["v12_policy"],
}
TUNED_MODEL_ID = "BT4_FT_ChessDS_Dec_26"
# The DSC conditioning the release tables were scored with.
DSC_TIME_CONTROL, DSC_RATING_SYSTEM, DSC_VENUE = DEFAULT_GAME_SPEED, "fide", "otb"
# md5 of training's policy_best.pt for v12 fold 0, the file ChessDS's site serves
V12_SOURCE_MD5 = "9d0ba84b372486d6def2206499da583e"
V12_FORMAT = "chessds-v12-policy-v1"


@dataclass(frozen=True)
class Game:
    """A game up to one position: the starting FEN and the moves played since (UCI)."""

    moves: tuple[str, ...] = ()
    start_fen: str = STANDARD_START

    def board(self) -> chess.Board:
        """The position, with the moves on its move stack (each checked to be legal)."""
        board = chess.Board(self.start_fen)
        for uci in self.moves:
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                raise ValueError(f"illegal move {uci} in {board.fen()}")
            board.push(move)
        return board


@dataclass
class PolicyOut:
    """Probabilities of the legal moves (UCI keys, python-chess spelling), summing to 1."""

    probs: dict[str, float] = field(default_factory=dict)


@dataclass
class DSCOut(PolicyOut):
    """DSC-315M (history model) at the given ratings: move probabilities and the auxiliary WDL
    head, (loss, draw, win) from the side to move."""

    wdl: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class LeelaOut(PolicyOut):
    """Stock BT4-it332: policy, and the value head from the side to move: q = W - L, d = draw
    probability, m = moves left."""

    q: float = 0.0
    d: float = 0.0
    m: float = 0.0


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def legal_softmax(logits: np.ndarray) -> np.ndarray:
    """float32 softmax of raw legal logits (training's Leela extractor and fold scorer)."""
    z = np.asarray(logits, dtype=np.float32)
    z = z - z.max()
    e = np.exp(z)
    return (e / e.sum()).astype(np.float32)


def softmax64(logits: np.ndarray) -> np.ndarray:
    """float64 softmax of float32 logits, as training's DSC-315M scorer computed it for the legal
    moves' logits and for the outcome head."""
    z = np.asarray(logits, dtype=np.float32).astype(np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class NetworkSet:
    """Loads the networks from ``data_dir/networks`` once; each method runs one forward pass.

    ``networks`` limits which are loaded (default: all four). With ``verify`` each file's
    SHA-256 is checked against its pin before it is read. ``devices`` places single networks on
    another device than ``device``: training's v12 policy table was computed on an Apple GPU in
    batches of 512, and ``devices={"v12_policy": "mps"}`` matches it there to one millionth
    (identical on 8,519 of 8,544 checked positions); on the CPU stored probabilities differ by at
    most 7 millionths."""

    def __init__(
        self,
        data_dir: str | Path,
        device: str = "cpu",
        *,
        networks: Iterable[str] = NETWORKS,
        verify: bool = True,
        devices: Mapping[str, str] | None = None,
    ) -> None:
        import torch

        self.data_dir = Path(data_dir)
        self.dir = self.data_dir / "networks"
        # Preserve the existing "dsc315" feature names and model input order in both editions.
        self.lite = lite_data(self.data_dir)
        files = dict(FILES, dsc315=LITE_DSC_MODEL_ID + ".safetensors") if self.lite else FILES
        digests = LITE_SHA256 if self.lite else SHA256
        self.device = torch.device(device)
        wanted = tuple(networks)
        unknown = (set(wanted) | set(devices or {})) - set(NETWORKS)
        if unknown:
            raise ValueError(f"unknown networks {sorted(unknown)}; choose from {NETWORKS}")
        self.devices = {n: torch.device((devices or {}).get(n, device)) for n in NETWORKS}
        self.identity: dict[str, dict[str, Any]] = {}
        self._dsc = self._tuned = self._stock = self._v12 = None
        for name in wanted:
            path = self.dir / files[name]
            if not path.is_file():
                raise FileNotFoundError(f"{name}: {path} not found")
            got = file_sha256(path) if verify else None
            if verify and got != digests[name]:
                raise ValueError(f"{name}: {path} sha256 {got} is not the pinned {digests[name]}")
            self.identity[name] = {"file": str(path), "sha256": got, "bytes": path.stat().st_size}
            getattr(self, f"_load_{name}")(path)

    # ── loading ─────────────────────────────────────────────────────────────

    def _load_dsc315(self, path: Path) -> None:
        from .dsc.checkpoint import load_model
        from .dsc.predictor import DSC

        dev = self.devices["dsc315"]
        model, config = load_model(path, device=dev, verify=False)  # hash checked above
        model_id = LITE_DSC_MODEL_ID if self.lite else DSC_MODEL_ID
        if config.get("model_id") != model_id or config.get("mode") != "history":
            raise ValueError(f"{path} is {config.get('model_id')} ({config.get('mode')})")
        n = sum(p.numel() for p in model.parameters())
        expected = 22_538_566 if self.lite else PARAMETERS["dsc315"]
        if n != expected:
            raise ValueError(f"{path}: {n} parameters, expected {expected}")
        self._dsc = DSC(model, config, dev)
        self.identity["dsc315"].update(model_id=config["model_id"], parameters=n)

    def _load_tuned(self, path: Path) -> None:
        from .bt4.checkpoint import load_network

        net, meta = load_network(path, self.devices["tuned"])
        if meta.get("model_id") != TUNED_MODEL_ID:
            raise ValueError(f"{path} is {meta.get('model_id')!r}, not {TUNED_MODEL_ID}")
        n = sum(p.numel() for p in net.parameters())
        if n != PARAMETERS["tuned"]:
            raise ValueError(f"{path}: {n} parameters, expected {PARAMETERS['tuned']}")
        self._tuned = net
        self.identity["tuned"].update(model_id=meta["model_id"], parameters=n)

    def _load_stock_leela(self, path: Path) -> None:
        import torch
        from safetensors.torch import load_file

        with torch.device("meta"):
            net = _BT4()
        net.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
        net = net.to(self.devices["stock_leela"]).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        n = sum(p.numel() for p in net.parameters())
        if n != PARAMETERS["stock_leela"]:
            raise ValueError(f"{path}: {n} parameters, expected {PARAMETERS['stock_leela']}")
        if self.lite:
            from .bt4.packed import lite_leela

            net = lite_leela(net)
        self._stock = net
        self.identity["stock_leela"].update(parameters=n)

    def _load_v12_policy(self, path: Path) -> None:
        self._v12 = load_v12_policy(path, self.devices["v12_policy"])
        self.identity["v12_policy"].update(
            parameters=sum(p.numel() for p in self._v12.parameters()),
            num_blocks=self._v12.num_blocks, num_filters=self._v12.num_filters)

    def _need(self, net: Any, name: str) -> Any:
        if net is None:
            raise RuntimeError(f"{name} was not loaded (NetworkSet(networks=...))")
        return net

    # ── the four forwards ───────────────────────────────────────────────────

    def dsc315(
        self, game: Game, white_elo: float, black_elo: float, game_speed: str = DSC_TIME_CONTROL
    ) -> DSCOut:
        """The edition's DSC model with OTB FIDE ratings. The release tables used classical games."""
        import torch
        from .dsc.predictor import PositionInput

        check_game_speed(game_speed)
        dsc = self._need(self._dsc, "dsc315")
        board = game.board()
        legal = [m.uci() for m in board.legal_moves]
        if not legal:
            return DSCOut(probs={}, wdl=(NAN, NAN, NAN))
        # The public predictor's own encoding (DSC._encode, the same call DSC.predict makes) and its
        # forward; the probabilities are then taken as training's scorer took them.
        e = dsc._encode(PositionInput(
            board,
            white_elo=float(white_elo),
            black_elo=float(black_elo),
            time_control=game_speed,
            rating_system=DSC_RATING_SYSTEM,
            venue=DSC_VENUE,
        ))
        if [u for u, _ in e["legal_pairs"]] != legal:
            raise RuntimeError(f"dsc315: moves differ from the legal moves of {board.fen()}")
        dev = self.devices["dsc315"]
        kw = {
            "elo_mover": torch.tensor([e["elo_mover"]], dtype=torch.float32),
            "elo_opp": torch.tensor([e["elo_opp"]], dtype=torch.float32),
            "tc": torch.tensor([e["tc"]], dtype=torch.int64),
            "rsys": torch.tensor([e["rsys"]], dtype=torch.int64),
            "venue": torch.tensor([e["venue"]], dtype=torch.int64),
            "hist_count": torch.tensor([e["hist_count"]], dtype=torch.int64),
        }
        with torch.inference_mode():
            policy, wdl_logits = dsc.model(
                torch.from_numpy(e["tokens"][None]).to(dev),
                legal=torch.from_numpy(e["legal"][None]).to(dev),
                **{k: v.to(dev) for k, v in kw.items()},
            )
        logits = policy.float().cpu().numpy()[0]
        idx = np.asarray([i for _, i in e["legal_pairs"]], dtype=np.int64)
        probs = softmax64(logits[idx])
        loss, draw, win = (float(x) for x in softmax64(wdl_logits.float().cpu().numpy()[0]))
        return DSCOut(probs={u: float(p) for u, p in zip(legal, probs, strict=True)},
                      wdl=(loss, draw, win))

    def tuned(self, game: Game, white_elo: float, black_elo: float) -> PolicyOut:
        """The tuned network (Leela BT4, fine-tuned by ChessDS) at the players' ratings."""
        import torch
        from .bt4.encoding import LeelaHistory
        from .bt4.network import planes_from_masks, rating_features

        net = self._need(self._tuned, "tuned")
        history = LeelaHistory.from_moves(game.moves, game.start_fen)
        moves, rows = history.legal()
        if not moves:
            return PolicyOut(probs={})
        white = history.board.turn == chess.WHITE
        mover, opponent = (white_elo, black_elo) if white else (black_elo, white_elo)
        masks, vals = history.planes()
        dev = self.devices["tuned"]
        x = torch.from_numpy(planes_from_masks(masks[None, :], vals[None, :])).to(dev)
        r = torch.from_numpy(rating_features([float(mover)], [float(opponent)])).to(dev)
        with torch.inference_mode():
            logits = net(x, r).float().cpu().numpy()[0]
        probs = legal_softmax(logits[rows])
        return PolicyOut(probs={m.uci(): float(p) for m, p in zip(moves, probs, strict=True)})

    def stock_leela(self, game: Game) -> LeelaOut:
        """Stock BT4-it332 (converted weights 35d4e445), policy and value, lc0's 8-position
        history."""
        import torch
        from .bt4.encoding import LeelaHistory
        from .bt4.network import planes_from_masks

        net = self._need(self._stock, "stock_leela")
        history = LeelaHistory.from_moves(game.moves, game.start_fen)
        moves, rows = history.legal()
        if not moves:
            return LeelaOut(probs={}, q=NAN, d=NAN, m=NAN)
        masks, vals = history.planes()
        x = torch.from_numpy(planes_from_masks(masks[None, :], vals[None, :]))
        with torch.inference_mode():
            pol, wdl, mlh = net(x.to(self.devices["stock_leela"]))
        logits = pol.float().cpu().numpy()[0]
        win, draw, loss = (float(v) for v in wdl.float().cpu().numpy()[0])
        probs = legal_softmax(logits[rows])
        return LeelaOut(
            probs={m.uci(): float(p) for m, p in zip(moves, probs, strict=True)},
            q=float(np.float32(win) - np.float32(loss)),
            d=draw,
            m=float(mlh.float().cpu().numpy().reshape(-1)[0]),
        )

    def v12_policy(self, game: Game) -> PolicyOut:
        """The v12 policy network (fold 0), read by the result model."""
        import torch

        net = self._need(self._v12, "v12_policy")
        board = game.board()
        legal = list(board.legal_moves)
        if not legal:
            return PolicyOut(probs={})
        turn = board.turn
        idx = [_v12_move_index(m, turn) for m in legal]
        mask = np.zeros(_V12_POLICY_DIM, dtype=np.bool_)
        mask[idx] = True
        dev = self.devices["v12_policy"]
        x = torch.from_numpy(_fen_to_tensor(board.fen())[None]).to(dev)
        with torch.inference_mode():
            log_probs = net(x, torch.from_numpy(mask[None]).to(dev))
            probs = torch.exp(log_probs).float().cpu().numpy()[0]
        return PolicyOut(probs={m.uci(): float(probs[i]) for m, i in zip(legal, idx, strict=True)})


# ══ v12 policy network: conversion and loading ═════════════════════════════════════════════


def convert_v12_policy(src: str | Path, dst: str | Path) -> dict[str, Any]:
    """One-time conversion of training's ``policy_best.pt`` (fold 0) to safetensors: the same
    tensors under the same names, the architecture in the header. Returns a receipt. The source
    is read with ``torch.load(weights_only=True)``; the engine itself never unpickles."""
    import torch
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    if md5 != V12_SOURCE_MD5:
        raise ValueError(f"{src} md5 {md5} is not training's fold-0 file {V12_SOURCE_MD5}")
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    state = {k: v.detach().cpu().contiguous() for k, v in ckpt["model_state_dict"].items()}
    meta = {
        "format": V12_FORMAT,
        "model": "v12_policy_fold0",
        "in_channels": str(int(ckpt["in_channels"])),
        "num_blocks": str(int(ckpt["num_blocks"])),
        "num_filters": str(int(ckpt["num_filters"])),
        "source": "ChessDS v12 policy network, fold 0 (policy_best.pt)",
        "source_md5": md5,
        "source_sha256": file_sha256(src),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(dst), metadata=meta)
    return {"destination": str(dst), "sha256": file_sha256(dst), "tensors": len(state), **meta}


def load_v12_policy(path: str | Path, device: Any = "cpu") -> _PolicyNetwork:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != V12_FORMAT:
        raise ValueError(f"{path} is not a {V12_FORMAT} file")
    net = _PolicyNetwork(int(meta["in_channels"]), int(meta["num_blocks"]),
                         int(meta["num_filters"]))
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    net = net.to(torch.device(device)).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# ══ Vendored from ChessDS's site code: the v12 policy network and its move index ═══════════
# Inference parts only, unchanged in arithmetic.

_V12_POLICY_DIM = 8 * 8 * 73  # 4672
_KNIGHT_MOVES = [(2, 1), (2, -1), (1, 2), (1, -2), (-2, 1), (-2, -1), (-1, 2), (-1, -2)]
_KNIGHT_LOOKUP = {(dr, df): i for i, (dr, df) in enumerate(_KNIGHT_MOVES)}
_PIECE_IDX = {"P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
              "p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}  # fmt: skip


def _delta_to_channel(dr: int, df: int, promotion: int | None) -> int:
    if promotion is not None and promotion != chess.QUEEN:  # underpromotion
        dir_idx = df + 1
        piece_idx = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[promotion]
        return 64 + dir_idx * 3 + piece_idx
    key = (dr, df)
    if key in _KNIGHT_LOOKUP:
        return 56 + _KNIGHT_LOOKUP[key]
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


def _v12_move_index(move: chess.Move, turn: chess.Color) -> int:
    """Policy index (0..4671) of ``move`` for the side to move (site code: ``move_to_index``)."""
    from_rank, from_file = chess.square_rank(move.from_square), chess.square_file(move.from_square)
    to_rank, to_file = chess.square_rank(move.to_square), chess.square_file(move.to_square)
    if turn == chess.BLACK:
        from_rank, to_rank = 7 - from_rank, 7 - to_rank
    channel = _delta_to_channel(to_rank - from_rank, to_file - from_file, move.promotion)
    return (from_rank * 8 + from_file) * 73 + channel


def _fen_to_tensor(fen: str) -> np.ndarray:
    """18 x 8 x 8 planes from the side to move's point of view (site code: ``fen_to_tensor``)."""
    parts = fen.split()
    board_str = parts[0]
    is_white = parts[1] == "w"
    castling = parts[2] if len(parts) > 2 else "-"
    ep = parts[3] if len(parts) > 3 else "-"
    tensor = np.zeros((18, 8, 8), dtype=np.float32)
    rank, file = 7, 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            r = rank if is_white else 7 - rank
            is_own = ch.isupper() == is_white
            tensor[_PIECE_IDX[ch] + (0 if is_own else 6), r, file] = 1.0
            file += 1
    tensor[12] = 1.0
    own_k, own_q, opp_k, opp_q = ("K", "Q", "k", "q") if is_white else ("k", "q", "K", "Q")
    for plane, flag in zip((13, 14, 15, 16), (own_k, own_q, opp_k, opp_q), strict=True):
        if flag in castling:
            tensor[plane] = 1.0
    if ep != "-":
        ep_file = ord(ep[0]) - ord("a")
        ep_rank = int(ep[1]) - 1
        if not is_white:
            ep_rank = 7 - ep_rank
        tensor[17, ep_rank, ep_file] = 1.0
    return tensor


# The network classes need torch at import time; the loaders and forwards above import it
# lazily only for symmetry with the packages they call.
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class _PolicyNetwork(nn.Module):
    """ResNet policy: 18 planes in, log-probabilities over the 4672 lc0-style moves out."""

    def __init__(self, in_channels: int = 18, num_blocks: int = 6, num_filters: int = 128):
        super().__init__()
        self.in_channels, self.num_blocks, self.num_filters = in_channels, num_blocks, num_filters
        self.input_conv = nn.Conv2d(in_channels, num_filters, 3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(num_filters)
        self.blocks = nn.ModuleList([_ResBlock(num_filters) for _ in range(num_blocks)])
        self.policy_conv = nn.Conv2d(num_filters, 73, 1)

    def forward(self, x, legal_mask=None):
        out = F.relu(self.input_bn(self.input_conv(x)))
        for block in self.blocks:
            out = block(out)
        policy = self.policy_conv(out).permute(0, 2, 3, 1).reshape(-1, _V12_POLICY_DIM)
        if legal_mask is not None:
            policy = policy.masked_fill(~legal_mask, float("-inf"))
        return F.log_softmax(policy, dim=1)


# ══ Vendored from ChessDS's site code: the BT4 network ═════════════════════════════════════
# The site code's PyTorch port, itself taken from ChessDS's training code. Inference parts only,
# unchanged in arithmetic: the forward mirrors the ONNX graph lc0 v0.32.1 writes for BT4-it332
# (policy head vanilla, value head winner).

_EPS = 1e-3
_PLANES = 112
_POLICY = 1858


class _Smolgen(nn.Module):
    def __init__(self, d: int, heads: int, compress: int = 32, hidden: int = 256, gen: int = 256):
        super().__init__()
        self.heads, self.gen = heads, gen
        self.compress = nn.Linear(d, compress, bias=False)
        self.dense1 = nn.Linear(64 * compress, hidden)
        self.ln1 = nn.LayerNorm(hidden, eps=_EPS)
        self.dense2 = nn.Linear(hidden, heads * gen)
        self.ln2 = nn.LayerNorm(heads * gen, eps=_EPS)

    def forward(self, x, gen_w):
        b = x.shape[0]
        h = self.compress(x).reshape(b, -1)
        h = self.ln1(F.silu(self.dense1(h)))
        h = self.ln2(F.silu(self.dense2(h)))
        return gen_w(h.reshape(b, self.heads, self.gen)).reshape(b, self.heads, 64, 64)


class _EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, dff: int, alpha: float):
        super().__init__()
        self.d, self.heads, self.alpha = d, heads, alpha
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.smolgen = _Smolgen(d, heads)
        self.ln1 = nn.LayerNorm(d, eps=_EPS)
        self.ffn1 = nn.Linear(d, dff)
        self.ffn2 = nn.Linear(dff, d)
        self.ln2 = nn.LayerNorm(d, eps=_EPS)

    def forward(self, x, gen_w):
        b = x.shape[0]
        split = (b, 64, self.heads, self.d // self.heads)
        q = self.q(x).view(split).transpose(1, 2)
        k = self.k(x).view(split).transpose(1, 2)
        v = self.v(x).view(split).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.smolgen(x, gen_w))
        a = a.transpose(1, 2).reshape(b, 64, self.d)
        x = self.ln1(x + self.alpha * self.out(a))
        return self.ln2(x + self.alpha * self.ffn2(F.mish(self.ffn1(x))))


class _Embedding(nn.Module):
    def __init__(self, d: int, dff: int, alpha: float, pos_dim: int = 512):
        super().__init__()
        self.alpha, self.pos_dim = alpha, pos_dim
        self.preproc = nn.Linear(64 * 12, 64 * pos_dim)
        self.dense = nn.Linear(_PLANES + pos_dim, d)
        self.ln = nn.LayerNorm(d, eps=_EPS)
        self.mul_gate = nn.Parameter(torch.ones(64, d))
        self.add_gate = nn.Parameter(torch.zeros(64, d))
        self.ffn1 = nn.Linear(d, dff)
        self.ffn2 = nn.Linear(dff, d)
        self.ln2 = nn.LayerNorm(d, eps=_EPS)

    def forward(self, planes):
        b = planes.shape[0]
        x = planes.permute(0, 2, 3, 1).reshape(b, 64, _PLANES)
        pos = self.preproc(x[:, :, :12].reshape(b, 64 * 12)).reshape(b, 64, self.pos_dim)
        x = self.ln(F.mish(self.dense(torch.cat([x, pos], dim=2))))
        x = x * self.mul_gate + self.add_gate
        return self.ln2(x + self.alpha * self.ffn2(F.mish(self.ffn1(x))))


class _AttentionPolicyHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.scale = d**-0.5
        self.embed = nn.Linear(d, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.promo = nn.Linear(d, 4, bias=False)
        self.register_buffer("mapping", torch.zeros(_POLICY, dtype=torch.long))

    def forward(self, x):
        h = F.mish(self.embed(x))
        b = h.shape[0]
        q, k = self.q(h), self.k(h)
        logits = torch.matmul(q, k.transpose(1, 2)) * self.scale
        offs = self.promo(k[:, 56:64, :]).transpose(1, 2)
        offs = (offs[:, :3, :] + offs[:, 3:4, :]).transpose(1, 2).reshape(b, 1, 24)
        base = logits[:, 48:56, 56:64].reshape(b, 64, 1)
        base = torch.cat([base, base, base], dim=2).reshape(b, 8, 24)
        promo = (base + offs).reshape(b, 3, 64)
        return torch.cat([logits, promo], dim=1).reshape(b, 67 * 64)[:, self.mapping]


class _ValueHead(nn.Module):
    def __init__(self, d: int, channels: int, hidden: int, out: int):
        super().__init__()
        self.embed = nn.Linear(d, channels)
        self.dense1 = nn.Linear(64 * channels, hidden)
        self.dense2 = nn.Linear(hidden, out)

    def forward(self, x):
        h = F.mish(self.embed(x)).reshape(x.shape[0], -1)
        return self.dense2(F.mish(self.dense1(h)))


class _BT4(nn.Module):
    """BT4: policy logits [B, 1858], WDL probabilities [B, 3] (win, draw, loss of the side to
    move) and moves left [B, 1] from planes [B, 112, 8, 8]."""

    def __init__(self, d: int = 1024, layers: int = 15, heads: int = 32, dff: int = 1536):
        super().__init__()
        alpha = (2.0 * layers) ** -0.25
        self.embedding = _Embedding(d, dff, alpha)
        self.smolgen_gen = nn.Linear(256, 64 * 64, bias=False)
        self.layers = nn.ModuleList(_EncoderLayer(d, heads, dff, alpha) for _ in range(layers))
        self.policy = _AttentionPolicyHead(d)
        self.value = _ValueHead(d, 128, 128, 3)
        self.mlh = _ValueHead(d, 32, 128, 1)

    def forward(self, planes):
        x = self.embedding(planes)
        for layer in self.layers:
            x = layer(x, self.smolgen_gen)
        return self.policy(x), torch.softmax(self.value(x), dim=1), torch.relu(self.mlh(x))


def games_of(start_fen: str, moves: Sequence[str]) -> list[Game]:
    """The game at every ply: ``Game(moves[:k], start_fen)`` for k = 0..len(moves)."""
    return [Game(tuple(moves[:k]), start_fen) for k in range(len(moves) + 1)]


__all__ = [
    "DSCOut", "FILES", "Game", "LeelaOut", "NETWORKS", "NetworkSet", "PolicyOut", "SHA256",
    "convert_v12_policy", "games_of", "legal_softmax", "load_v12_policy", "softmax64",
]  # fmt: skip
