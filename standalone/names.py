# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The standalone download's names, kept in one constant.

``NAMES["uci"]`` must equal ``chessds_chomp.uci.ENGINE_NAME`` (the name the engine prints after
``id name``); build.py refuses to build when they differ. ``STOCKFISH_ENV`` must equal
``chessds_chomp.stockfish.STOCKFISH_ENV``: the launcher points it at the bundled Stockfish.
"""

NAMES = {"executable": "chessds-chomp", "uci": "ChessDS CHOMP"}
# Albert, 12 Dec, in the release session: the final name is ChessDS CHOMP (Chess Human Outcome and
# Move Prediction); repository, package and download names chessds-chomp. `id name` adds the version.
# A rename also changes uci.ENGINE_NAME and the `leelaish_names` line in README.md (In Nibbler).
FINAL = True
STOCKFISH_ENV = "CHESSDS_STOCKFISH"
