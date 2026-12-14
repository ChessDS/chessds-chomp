from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def panel():
    """On 404 positions: the planes lc0 wrote, and the published weights' logits computed by
    the training-side code."""
    z = np.load(FIXTURES / "lc0_panel.npz")
    meta = json.loads((FIXTURES / "lc0_panel.json").read_text())
    count = z["legal_count"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(count)])
    return {
        "masks": z["masks"],
        "vals": z["vals"].astype(np.float32),
        "elo": z["elo"].astype(np.float32),
        "index": [
            z["legal_index"][starts[i] : starts[i + 1]].astype(np.int64) for i in range(len(count))
        ],
        "logits": [z["logits"][starts[i] : starts[i + 1]] for i in range(len(count))],
        "games": meta["games"],
        "positions": meta["positions"],
    }


@pytest.fixture(scope="session")
def weights_path():
    """The released weights file: ``CHESSDS_BT4_WEIGHTS`` when it is set, otherwise the copy in the
    engine's data folder (``CHESSDS_ENGINE_DATA``, by default as in tests/test_networks.py)."""
    from chessds_chomp.networks import FILES

    path = os.environ.get("CHESSDS_BT4_WEIGHTS")
    if not path:
        data = os.environ.get(
            "CHESSDS_ENGINE_DATA",
            Path(__file__).resolve().parents[4] / "data/cache/engine_2026_12/data",
        )
        path = Path(data) / "networks" / FILES["tuned"]
    if not Path(path).exists():
        pytest.skip("set CHESSDS_BT4_WEIGHTS to a local copy of the weights to run this test")
    return Path(path)
