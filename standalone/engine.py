# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline UCI entry point of the one-folder ChessDS CHOMP download.

The folder holds the executable, ``_internal/`` (Python and the libraries), ``data/`` (networks,
models, tables), ``stockfish/`` (the official Stockfish 18 binary) and ``bundle.json``. The launcher
finds them next to the executable, so a GUI can start it from any working directory with no
options. It points the engine at the bundled Stockfish (``CHESSDS_STOCKFISH``) and data
(``--data-dir``), then hands over to ``chessds_chomp.uci``, which answers ``uci`` before
importing torch, LightGBM or pandas. Only the standard library is imported before that.

``chessds-chomp --self-test`` instead imports every runtime library, runs torch and LightGBM
(both use OpenMP) in one process, reads a Parquet table and starts the bundled Stockfish through
the engine's own driver, then prints a JSON report. It needs no data and proves a frozen runtime.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from names import STOCKFISH_ENV


class BundleError(ValueError):
    """The download folder is incomplete or inconsistent."""


def bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    override = os.environ.get("CHESSDS_ENGINE_BUNDLE_ROOT")  # source runs of this launcher (tests)
    return Path(override).resolve() if override else Path(__file__).resolve().parent


def _inside(root: Path, relative: object, field: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise BundleError(f"bundle.json has an invalid {field}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise BundleError(f"bundle.json {field} points outside the engine folder")
    return path


def read_bundle(root: Path) -> dict:
    try:
        meta = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BundleError("missing bundle.json") from None
    except ValueError as exc:
        raise BundleError("bundle.json is not valid JSON") from exc
    if not isinstance(meta, dict):
        raise BundleError("bundle.json must contain a JSON object")
    stockfish = _inside(root, meta.get("stockfish"), "stockfish")
    if not stockfish.is_file():
        raise BundleError(f"missing file: {meta.get('stockfish')}")
    data = None
    if not meta.get("runtime_only"):
        data = _inside(root, meta.get("data"), "data")
        if not data.is_dir():
            raise BundleError(f"missing folder: {meta.get('data')}")
        if "edition" in meta:
            from chessds_chomp import lite_data

            if meta["edition"] != ("lite" if lite_data(data) else "standard"):
                raise BundleError("wrong network files for this edition")
            for file in ("move.lgb.gz", "result.lgb.gz"):
                if not (data / "models" / "blitz" / file).is_file():
                    raise BundleError(f"missing blitz predictor: {file}")
    return {"meta": meta, "stockfish": stockfish, "data": data}


def self_test(bundle: dict) -> int:
    started = time.perf_counter()
    report: dict = {"self_test": "chessds-chomp", "frozen": bool(getattr(sys, "frozen", False))}
    import importlib
    import io

    versions = {}
    for name in ("numpy", "pandas", "pyarrow", "scipy", "torch", "lightgbm", "chess", "safetensors",
                 "chessds_chomp"):
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", None)
    for name in ("pipeline", "networks", "models", "move_inputs", "result_inputs", "analysis", "uci",
                 "dsc.checkpoint", "dsc.predictor", "bt4.checkpoint", "bt4.encoding", "bt4.network"):
        importlib.import_module(f"chessds_chomp.{name}")
    report["versions"] = versions
    report["import_seconds"] = round(time.perf_counter() - started, 3)

    import lightgbm
    import numpy as np
    import pandas as pd
    import torch

    torch.manual_seed(0)
    x = torch.randn(512, 512)
    report["torch_threads"] = torch.get_num_threads()
    report["torch_matmul_finite"] = bool(torch.isfinite(x @ x).all())
    rng = np.random.default_rng(0)
    features = rng.normal(size=(400, 6))
    labels = (features[:, 0] + features[:, 1] > 0).astype(int)
    booster = lightgbm.train(
        {"objective": "binary", "verbose": -1, "num_threads": 2, "seed": 0},
        lightgbm.Dataset(features, labels),
        num_boost_round=5,
    )
    report["lightgbm_predict_ok"] = bool(np.isfinite(booster.predict(features[:8])).all())
    report["torch_after_lightgbm_finite"] = bool(torch.isfinite(x @ x).all())  # both OpenMP users
    buffer = io.BytesIO()
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(buffer)
    buffer.seek(0)
    report["parquet_roundtrip_ok"] = pd.read_parquet(buffer)["a"].tolist() == [1, 2, 3]

    from chessds_chomp.stockfish import Stockfish

    sf = Stockfish()  # the bundled binary, through CHESSDS_STOCKFISH, checked to be Stockfish 18
    report["stockfish"] = {"name": sf.name, "path": os.environ.get(STOCKFISH_ENV)}
    sf.close()
    report["seconds"] = round(time.perf_counter() - started, 3)
    report["pass"] = all(
        report[k]
        for k in ("torch_matmul_finite", "lightgbm_predict_ok", "torch_after_lightgbm_finite",
                  "parquet_roundtrip_ok")
    ) and report["stockfish"]["name"] == "Stockfish 18"
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        bundle = read_bundle(bundle_root())
        # Pinned last-word settings: the bundled Stockfish 18 and the bundled data.
        os.environ[STOCKFISH_ENV] = str(bundle["stockfish"])
        if argv[:1] == ["--self-test"]:
            return self_test(bundle)
        from chessds_chomp.uci import main as uci_main  # imports only sys and time

        # A runtime-only test folder has no data: the UCI handshake works, analysis does not.
        pinned = [] if bundle["data"] is None else ["--data-dir", str(bundle["data"])]
        uci_main([*argv, *pinned])
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - one clear line for the GUI's log, on stderr only
        detail = " ".join(str(exc).split()) or type(exc).__name__
        print(
            f"ChessDS CHOMP could not start or continue: {detail}. Keep the complete engine "
            "folder together; re-extract the downloaded archive if files are missing or damaged.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
