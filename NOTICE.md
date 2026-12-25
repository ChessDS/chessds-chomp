# NOTICE

**ChessDS CHOMP (Chess Human Outcome and Move Prediction):** human move and game-result prediction for elite classical, rapid and blitz chess.

Copyright 2026 Albert W. Hamood (ChessDS). Released under GPL-3.0-or-later; the full text is in [LICENSE](LICENSE).

CHOMP is the CHOMP move model and the CHOMP result model (LightGBM tree models) with the inputs they were trained on. Its downloads bundle the components below, each under its own licence.

## Original ChessDS components

GPL-3.0-or-later unless noted.

- The CHOMP code, the two tree models and their blitz trees, the v12 policy network, the opening index and opening table (counts derived from game records of The Week in Chess), and the draw-rate table.
- Within the CHOMP code: `chessds_chomp.dsc` is the DSC inference code, from chessds-dsc 1 (https://github.com/ChessDS/chessds-dsc, GPL-3.0-or-later), included so that CHOMP needs no other ChessDS package; `chessds_chomp.bt4` loads Leela BT4, fine-tuned by ChessDS (below), and builds Leela's input planes for it and for BT4-it332.
- DSC-315M (`dsc-315m-v1.safetensors`): CC BY 4.0, attribution Albert W. Hamood / ChessDS (https://creativecommons.org/licenses/by/4.0/). It is an original ChessDS network, included here unmodified, and it remains under CC BY 4.0 when taken out of this package. It is also available separately: https://huggingface.co/ChessDS/DSC-315M

## Fine-tuned from Leela Chess Zero's BT4 (GPL)

- The fine-tuned BT4 (`BT4_FT_ChessDS_Dec_26.safetensors`): a modified version of BT4-it332 (below), fine-tuned by ChessDS on over-the-board human games (completed 5 December 2026); GPL-3.0-or-later. See its NOTICE and model card: https://huggingface.co/ChessDS/BT4_FT_ChessDS_Dec_26

## Leela Chess Zero network

- BT4-it332 (`BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz`, SHA-256 `e6ada9d6c4a769bfab3aa0848d82caeb809aa45f83e6c605fc58a31d21bdd618`), from the Leela Chess Zero project: https://storage.lczero.org/files/networks-contrib/BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz
- Credit: the Leela Chess Zero project and its contributors (The LCZero Authors). BT4 was a community effort of the Leela Chess Zero contributors; its main network topology was designed by Daniel Monroe. The project treats BT4 as licensed under the GNU General Public License version 3, as part of Lc0.
- Included here converted to PyTorch (`bt4it332_torch.safetensors`: lc0 v0.32.1 leela2onnx, then imported into PyTorch); the weights are unchanged.
- BT4 was trained on the project's self-play games, published under the Open Database License 1.0 with individual contents under the Database Contents License (https://storage.lczero.org/files/training_data/LICENSE.txt).
- CHOMP runs the networks on the CPU with PyTorch. It does not include or link the lc0 program, NVIDIA CUDA or cuDNN.
- The Leela Chess Zero project did not make, review or endorse CHOMP.

## Stockfish 18

- The Stockfish chess engine, version 18, GPL-3.0 (https://stockfishchess.org/). Bundled as the official release binary for each platform; source: https://github.com/official-stockfish/Stockfish/tree/sf_18
- CHOMP runs it as a separate program over the UCI protocol.

## Python libraries

Licence texts are in `third_party_licenses/` in each download. The pyarrow wheel includes none, so the downloads carry Apache Arrow's LICENSE.txt and NOTICE.txt from its 23.0.0 release.

- python-chess (GPL-3.0-or-later), PyTorch (BSD-3-Clause), LightGBM (MIT), NumPy (BSD-3-Clause), pandas (BSD-3-Clause), pyarrow (Apache-2.0), safetensors (Apache-2.0), and their dependencies.

Please credit ChessDS, and for BT4 the Leela Chess Zero project and its contributors, when you share CHOMP.
