from __future__ import annotations

import numpy as np
import pytest
import torch
from chessds_chomp.bt4.network import HumanPolicyNet, planes_from_masks, rating_features


def test_parameter_count_and_tensor_names():
    with torch.device("meta"):
        net = HumanPolicyNet()
    params = sum(p.numel() for p in net.parameters())
    assert params == 183_911_296
    names = set(net.state_dict())
    assert "head.mapping" in names and "rating.inp.weight" in names
    assert not any(n.startswith(("value.", "mlh.")) for n in names)
    assert len(names) == 402


def test_forward_shape_and_rating_effect():
    torch.manual_seed(0)
    net = HumanPolicyNet(d=64, layers=2, heads=4, dff=96).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(std=0.05)
        net.head.mapping.copy_(torch.arange(1858))
    planes = torch.rand(2, 112, 8, 8).round()
    r1 = torch.from_numpy(rating_features([2700, 2700], [2600, 2600]))
    r2 = torch.from_numpy(rating_features([1800, 1800], [2600, 2600]))
    with torch.no_grad():
        a, b = net(planes, r1), net(planes, r2)
    assert a.shape == (2, 1858) and torch.isfinite(a).all()
    assert not torch.allclose(a, b)


def test_rating_features_and_planes():
    f = rating_features([2900, 2300], [2500, 2700])
    assert f.dtype == np.float32
    assert np.allclose(f, [[1.0, 0.0, 0.0, 0.0], [-0.5, 0.5, 0.0, 0.0]])
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            rating_features([2700], [bad])
    masks = np.zeros((1, 112), dtype=np.uint64)
    masks[0, 0] = np.uint64(1)
    vals = np.ones((1, 112), dtype=np.float32)
    x = planes_from_masks(masks, vals)
    assert x.shape == (1, 112, 8, 8) and x[0, 0, 0, 0] == 1 and x.sum() == 1
    with pytest.raises(ValueError):
        planes_from_masks(masks.astype(np.int64), vals)
