# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU inference over the two packed CHOMP Lite Leela networks."""

import torch
import torch.nn.functional as F
from torch import nn


class _LiteLinear(nn.Module):
    """Keep the mapped FP16 matrix. Only one linear operation at a time needs an FP32 copy."""

    def __init__(self, layer: nn.Linear):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias

    def forward(self, x):
        return F.linear(x, self.weight.float(), None if self.bias is None else self.bias.float())


def lite_leela(module: nn.Module) -> nn.Module:
    # Use the same FP32 kernels as the accuracy tests, including CPUs without native FP16.
    if isinstance(module, nn.Linear):
        return _LiteLinear(module).eval()
    for name, child in module.named_children():
        setattr(module, name, lite_leela(child))
    # Only layer normalization and the two small embedding gates remain here.
    for name, param in module.named_parameters(recurse=False):
        if param.dtype == torch.float16:
            setattr(module, name, nn.Parameter(param.detach().float(), requires_grad=False))
    return module
