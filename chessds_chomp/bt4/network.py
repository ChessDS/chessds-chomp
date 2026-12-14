# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The network: the BT4 attention body and policy head with a rating input, in PyTorch.

The body and head follow, operation for operation, the ONNX graph that lc0 v0.32.1 writes for
the Leela Chess Zero network BT4-it332 (``lc0 leela2onnx``); this module was written from that
graph, not from lc0's C++ or its training code. It adds a small rating network: the mover's and
the opponent's ratings (:func:`rating_features`) pass through Linear(4 -> 128) -> Mish ->
Linear(128 -> width), and the result is added to every square embedding in front of the policy
head. Leela's value and moves-left heads are not part of this network.

Input: planes ``[B, 112, 8, 8]`` (:func:`planes_from_masks` of :mod:`.encoding`'s masks and
values). Output: policy logits ``[B, 1858]`` in the 1858-move index order of :mod:`.encoding`.
Tensor names match the published weights file.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-3  # every LayerNormalization in the BT4 graph uses epsilon 0.001
PLANES = 112
POLICY = 1858

# The BT4-it332 shape: 1024 wide, 15 encoder layers, 32 heads, feed-forward 1536.
WIDTH, LAYERS, HEADS, DFF = 1024, 15, 32, 1536


class Smolgen(nn.Module):
    """Per-layer generator of an additive [heads, 64, 64] attention bias from the board state."""

    def __init__(self, d: int, heads: int, compress: int = 32, hidden: int = 256, gen: int = 256):
        super().__init__()
        self.heads, self.gen = heads, gen
        self.compress = nn.Linear(d, compress, bias=False)
        self.dense1 = nn.Linear(64 * compress, hidden)
        self.ln1 = nn.LayerNorm(hidden, eps=EPS)
        self.dense2 = nn.Linear(hidden, heads * gen)
        self.ln2 = nn.LayerNorm(heads * gen, eps=EPS)

    def forward(self, x: torch.Tensor, gen_w: nn.Linear) -> torch.Tensor:
        b = x.shape[0]
        h = self.compress(x).reshape(b, -1)
        h = self.ln1(F.silu(self.dense1(h)))
        h = self.ln2(F.silu(self.dense2(h)))
        return gen_w(h.reshape(b, self.heads, self.gen)).reshape(b, self.heads, 64, 64)


class EncoderLayer(nn.Module):
    """Self-attention with a smolgen bias, then a feed-forward block; each adds its output,
    scaled by `alpha`, to its input and normalises the sum."""

    def __init__(self, d: int, heads: int, dff: int, alpha: float):
        super().__init__()
        self.d, self.heads, self.alpha = d, heads, alpha
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.smolgen = Smolgen(d, heads)
        self.ln1 = nn.LayerNorm(d, eps=EPS)
        self.ffn1 = nn.Linear(d, dff)
        self.ffn2 = nn.Linear(dff, d)
        self.ln2 = nn.LayerNorm(d, eps=EPS)

    def forward(self, x: torch.Tensor, gen_w: nn.Linear) -> torch.Tensor:
        b = x.shape[0]
        split = (b, 64, self.heads, self.d // self.heads)
        q = self.q(x).view(split).transpose(1, 2)
        k = self.k(x).view(split).transpose(1, 2)
        v = self.v(x).view(split).transpose(1, 2)
        # softmax(q k^T / sqrt(depth) + smolgen bias) v (scale 1/sqrt(32))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.smolgen(x, gen_w))
        a = a.transpose(1, 2).reshape(b, 64, self.d)
        x = self.ln1(x + self.alpha * self.out(a))
        return self.ln2(x + self.alpha * self.ffn2(F.mish(self.ffn1(x))))


class Embedding(nn.Module):
    """Dense input embedding: the planes plus a dense function of the current piece planes."""

    def __init__(self, d: int, dff: int, alpha: float, pos_dim: int = 512):
        super().__init__()
        self.alpha, self.pos_dim = alpha, pos_dim
        self.preproc = nn.Linear(64 * 12, 64 * pos_dim)
        self.dense = nn.Linear(PLANES + pos_dim, d)
        self.ln = nn.LayerNorm(d, eps=EPS)
        self.mul_gate = nn.Parameter(torch.ones(64, d))
        self.add_gate = nn.Parameter(torch.zeros(64, d))
        self.ffn1 = nn.Linear(d, dff)
        self.ffn2 = nn.Linear(dff, d)
        self.ln2 = nn.LayerNorm(d, eps=EPS)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        b = planes.shape[0]
        x = planes.permute(0, 2, 3, 1).reshape(b, 64, PLANES)
        pos = self.preproc(x[:, :, :12].reshape(b, 64 * 12)).reshape(b, 64, self.pos_dim)
        x = self.ln(F.mish(self.dense(torch.cat([x, pos], dim=2))))
        x = x * self.mul_gate + self.add_gate
        return self.ln2(x + self.alpha * self.ffn2(F.mish(self.ffn1(x))))


class AttentionPolicyHead(nn.Module):
    """From-square / to-square attention policy. A pawn move to the last rank has the logit of
    the plain move, which stands for the knight promotion; the queen, rook and bishop promotions
    add a learned offset, with the knight's offset folded into each."""

    def __init__(self, d: int):
        super().__init__()
        self.scale = d**-0.5
        self.embed = nn.Linear(d, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.promo = nn.Linear(d, 4, bias=False)
        # Row of each of the 1858 policy moves in the 67 x 64 logit table; read from the weights.
        self.register_buffer("mapping", torch.zeros(POLICY, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.embed(x))
        b = h.shape[0]
        q, k = self.q(h), self.k(h)
        logits = torch.matmul(q, k.transpose(1, 2)) * self.scale  # [B, from, to]
        offs = self.promo(k[:, 56:64, :]).transpose(1, 2)  # [B, 4, 8]
        offs = (offs[:, :3, :] + offs[:, 3:4, :]).transpose(1, 2).reshape(b, 1, 24)
        base = logits[:, 48:56, 56:64].reshape(b, 64, 1)
        base = torch.cat([base, base, base], dim=2).reshape(b, 8, 24)
        promo = (base + offs).reshape(b, 3, 64)
        return torch.cat([logits, promo], dim=1).reshape(b, 67 * 64)[:, self.mapping]


class RatingAdapter(nn.Module):
    """The rating network: four rating inputs to one vector added to every square."""

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.inp = nn.Linear(4, hidden)
        self.out = nn.Linear(hidden, d)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.out(F.mish(self.inp(r)))


class HumanPolicyNet(nn.Module):
    """BT4 body and policy head with the rating network; inference only."""

    def __init__(self, d: int = WIDTH, layers: int = LAYERS, heads: int = HEADS, dff: int = DFF):
        super().__init__()
        alpha = (2.0 * layers) ** -0.25
        self.embedding = Embedding(d, dff, alpha)
        self.smolgen_gen = nn.Linear(256, 64 * 64, bias=False)  # shared by every layer
        self.layers = nn.ModuleList(EncoderLayer(d, heads, dff, alpha) for _ in range(layers))
        self.head = AttentionPolicyHead(d)
        self.rating = RatingAdapter(d)

    def forward(self, planes: torch.Tensor, rating: torch.Tensor) -> torch.Tensor:
        """``planes [B, 112, 8, 8]``, ``rating [B, 4]`` (:func:`rating_features`) -> logits
        ``[B, 1858]``."""
        x = self.embedding(planes)
        for layer in self.layers:
            x = layer(x, self.smolgen_gen)
        x = x + self.rating(rating)[:, None, :]
        return self.head(x)


def rating_features(mover_elo, opponent_elo) -> np.ndarray:
    """``[N, 4]`` float32: mover and opponent ``(elo - 2500) / 400``, then two zeros.

    The last two inputs are the rating network's missing-rating flags. Every fine-tuning game had
    both ratings, so the network never learned from them and they are always 0: ratings must be
    positive numbers (:class:`chessds_chomp.bt4.FineTunedBT4` passes an omitted rating as 2578)."""
    mover = np.atleast_1d(np.asarray(mover_elo, dtype=np.float32))
    opponent = np.atleast_1d(np.asarray(opponent_elo, dtype=np.float32))
    for elo in (mover, opponent):
        if not (np.isfinite(elo) & (elo > 0)).all():
            raise ValueError("ratings must be positive numbers")
    zeros = np.zeros_like(mover)
    # float32 arithmetic, as in training
    return np.stack([(mover - 2500.0) / 400.0, (opponent - 2500.0) / 400.0, zeros, zeros], axis=1)


def planes_from_masks(masks: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Expand input planes: masks uint64 ``[B, 112]``, values float32 ``[B, 112]`` ->
    ``[B, 112, 8, 8]``."""
    if masks.dtype.kind != "u" or masks.dtype.itemsize != 8:
        raise ValueError("expected uint64 masks")
    if masks.ndim != 2 or masks.shape[1] != PLANES or vals.shape != masks.shape:
        raise ValueError("expected masks and values of shape [B, 112]")
    little = np.ascontiguousarray(masks, dtype="<u8")  # bit i of a mask is square i
    bits = np.unpackbits(little.view(np.uint8).reshape(-1, PLANES, 8), axis=2, bitorder="little")
    return (bits.astype(np.float32) * vals.astype(np.float32)[:, :, None]).reshape(-1, PLANES, 8, 8)
