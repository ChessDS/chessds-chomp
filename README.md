# ChessDS CHOMP

**CHOMP: Chess Human Outcome and Move Prediction.**

A UCI chess engine that predicts what a strong human player will do: for the position on the board it gives the probability of every legal move and a forecast of the game's result (win, draw, loss), for the two players' ratings. CHOMP is two models used together, the CHOMP move model and the CHOMP result model: the public versions of the move and result models of [chessds.com](https://chessds.com/) (the site runs related models with further inputs), packaged with everything they read: Stockfish 18 analysis at the training settings and four neural networks (DSC-315M; Leela BT4, fine-tuned by ChessDS; Leela Chess Zero's BT4-it332; and ChessDS's v12 policy network). It needs no GPU.

It does not search for the best move. `bestmove` is the move it finds most probable for a human player of the given ratings.

**Version 1.1 adds the option `GameSpeed`:** the game's time control, `classical` (the default; version 1's output), `rapid` or `blitz`. See [Options](#options) and [Rapid and blitz](#rapid-and-blitz).

## Accuracy

### Result forecast

| Games | Model | Normalised entropy | Log loss | Calibration error |
|---|---|---:|---:|---:|
| 80,341 held-out games (6,537,913 positions) | **CHOMP result model** | **0.7066** | **0.7438** | **0.0023** |
| | DSC-315M alone | 0.7373 | 0.7760 | 0.0060 |
| | Leela BT4-it332 alone | 0.8120 | 0.8547 | 0.0712 |

The forecast of the game's result (win, draw, loss) at each position before a move. DSC-315M alone: its win/draw/loss head on the same positions, with each player's recorded rating and the game's previous positions. Leela BT4-it332 alone: the network's own win/draw/loss output, which has no rating input; on the 80,341 games it gives no forecast for 2 positions and is scored on the other 6,537,911. Normalised entropy: the log loss of the actual result divided by the entropy of the results themselves; log loss: the mean of −ln(probability given to the actual result); calibration error: for each of win, draw and loss, the gap between forecast probability and observed frequency in 10 equal-width forecast bins, weighted by the bins' sizes, averaged over the three; lower is better for all three. Positions: every position except each game's final one, positions with only one legal move included.

### Move prediction

| Games | Model | Top-1 | Top-3 | Log loss |
|---|---|---:|---:|---:|
| 58,402 held-out classical games, both players 2400+ (4,764,307 positions) | **CHOMP move model** | **67.78%** | **92.34%** | **0.8869** |
| | Fine-tuned BT4 alone | 66.26% | 91.49% | 0.9353 |
| | DSC-315M alone | 64.00% | 90.39% | 0.9992 |
| | Leela BT4-it332 alone | 58.85% | 86.63% | 1.2740 |

Every move of every game, each player's recorded rating. Top-1: how often the most probable move is the move played; top-3: how often the move played is among the three most probable; log loss: the mean of −ln(probability given to the move played), lower is better. Leela BT4-it332 alone: the network's raw policy (temperature 1, no search), which has no rating input.

The list of the 58,402 games is published in the [BT4_FT_ChessDS_Dec_26](https://huggingface.co/ChessDS/BT4_FT_ChessDS_Dec_26) repository (`final_holdout_games.csv`); the list of the 80,341 games is not published.

These are the CHOMP models' scores on the inputs training computed. CHOMP rebuilds those inputs itself. Given training's stored Stockfish searches and network outputs, it reproduces all 122 move-model inputs exactly on 22 held-out games, and 119 of the 120 result-model inputs on 20 held-out games played from July 2026 on (the 120th, a rank correlation whose tie order depends on the machine, differs). Run end to end in `exact` mode on 10 held-out games, with its own Stockfish searches and network passes, the engine matched the stored held-out predictions on 835 move-model and 845 result-model positions: every Stockfish search equal to training's, the same most probable move on every position, and largest observed probability differences of 0.00235 for moves and 0.00239 for results. On the same sample in the default `fast` mode, with each position requested without the analysis of the earlier moves (as when a GUI jumps into a game), the first choice matched on 95.9% of positions, and log loss rose by 0.009 for moves and by 0.013 for results.

### Rapid and blitz

| Games | Model | Top-1 | Top-3 | Move log loss | Result log loss |
|---|---|---:|---:|---:|---:|
| 204 blitz games, November and December 2026 (18,489 positions) | **CHOMP 1.1, `GameSpeed blitz`** | **65.20%** | **91.21%** | **0.9629** | **0.8616** |
| | CHOMP 1 | 63.52% | 90.05% | 1.0352 | 0.9901 |
| 557 earlier blitz games (51,822 positions) | **CHOMP 1.1, `GameSpeed blitz`** | **64.86%** | **90.90%** | **0.9711** | **0.8239** |
| | CHOMP 1 | 63.35% | 90.02% | 1.0330 | 0.9277 |
| 272 rapid games, November and December 2026 (26,036 positions) | **CHOMP 1.1, `GameSpeed rapid`** | **67.23%** | **92.07%** | **0.8991** | **0.7465** |
| | CHOMP 1 | 66.88% | 91.93% | 0.9051 | 0.7654 |
| 677 earlier rapid games (62,334 positions) | **CHOMP 1.1, `GameSpeed rapid`** | **67.04%** | **92.13%** | **0.9069** | **0.8231** |
| | CHOMP 1 | 66.80% | 92.05% | 0.9144 | 0.8546 |

Over-the-board games from The Week in Chess between players rated 2400 or more, played from July to December 2026, each player's recorded rating, positions with more than one legal move before the game ends. Result log loss: the mean of −ln(probability given to the actual result); lower is better. The scores for each included position are published in the dataset [comparison-scores-2026-12-rapid-blitz](https://huggingface.co/datasets/ChessDS/comparison-scores-2026-12-rapid-blitz).

`rapid` and `blitz` give the DSC-315M network the game's time control. `blitz` also adds trees to both models, 212 to the move model and 333 to the result model, fitted on over-the-board blitz games (3,625 for the move model, 16,119 for the result model). No game in the table was used to fit them; only the earlier blitz games were used to choose them. Trees for rapid were tested on the rapid games in the table and not adopted. A later review of time-control labels and results would exclude 3 and 139 of these games; none is in the table.

## Download and run

Ready-to-run downloads for Windows x64, Linux x64 and Mac (Apple silicon and Intel) are on [Hugging Face](https://huggingface.co/ChessDS/chessds-chomp): unzip the folder and select `chessds-chomp` in your chess GUI. Each download holds the engine, its runtime, Stockfish 18, the networks and the models (about 3 GB); no Python and no further downloads are needed.

**On a Mac.** The Mac downloads are ad-hoc signed and not notarized, so macOS blocks them until you clear the download quarantine. In Terminal: `cd ~/Downloads/chessds-chomp-1.1-macos-arm64 && xattr -dr com.apple.quarantine .` (on an Intel Mac the folder is `chessds-chomp-1.1-macos-x64`). The `README.txt` in the folder says the same.

**Requirements.** Windows 10 or later, Linux (x86-64, glibc 2.35 or later), or macOS: 26 or later on Apple silicon, 14 or later on Intel. The Windows, Linux and Intel Mac downloads need a CPU with AVX2. About 4.5 GB of free memory.

From source (Python 3.10+), with the `data` folder and the Stockfish 18 of a download (`stockfish/stockfish`; on Windows `stockfish\stockfish.exe`):

```bash
pip install "git+https://github.com/ChessDS/chessds-chomp.git@v1.1"
CHESSDS_STOCKFISH=<download folder>/stockfish/stockfish python -m chessds_chomp.uci --data-dir <download folder>/data
```

## What it reports

For `go`, the `MultiPV` most probable moves (default 5):

```
info string g8f6 (P: 3.12%)
...
info string a7a6 (P: 85.78%)
info depth 1 multipv 1 score cp 858 wdl 133 496 371 pv a7a6
...
info string ChessDS move a7a6 probability 0.8578
...
info string ChessDS result white 0.371 draw 0.496 black 0.133
info string ChessDS time 1.84s mode fast
bestmove a7a6
```

The `(P: ...)` lines come first, least probable first, in the form Leela Chess Zero uses for its move statistics, so that GUIs which read it show each move's probability (see [In Nibbler](#in-nibbler)). `score cp` on each `multipv` line is the move's probability in permille, so that a GUI orders the lines as the model does; it is not an evaluation. `wdl` is the result forecast for the current position from the side to move's view, the same on every line. The `info string` lines give the probabilities and the forecast exactly, then the seconds the answer took. In a finished game the forecast is the result (checkmate a win; stalemate and insufficient material a draw); when the side to move has no legal move, the engine prints only the result line and `bestmove 0000`. The engine keeps reading commands while it computes. After `go infinite` (how GUIs ask for analysis) it holds `bestmove` until `stop`, as the protocol asks. `stop` is answered at once: with the answer if it is ready, otherwise with `bestmove 0000`, because the engine has no partial answer.

**Reading the result forecast in a chess program.** Programs show it as three numbers after `wdl`: wins, draws and losses per thousand for the side to move, rounded so that they add to 1,000. `133 496 371` means the side to move wins 13.3% of the time, draws 49.6% and loses 37.1%. The forecast is for the position, not for a move, so every row shows the same three numbers; Leela's values differ from row to row because each belongs to one move.

### In Nibbler

[Nibbler](https://github.com/rooklift/nibbler) shows each move's probability once it treats the engine like Leela Chess Zero. With Nibbler closed, add the engine's name to the list of Leela-style engines in Nibbler's `config.json` (on a Mac, `~/Library/Application Support/Nibbler/config.json`):

```json
"leelaish_names": ["Lc0", "Leela", "Ceres", "CHOMP"],
```

Then choose the engine (*Engine › Choose engine…*) and press Go. Each row shows `P`, the probability that a player of the given ratings plays that move, and the WDL figures are the result forecast for the position from the side to move's view (wins, draws and losses per thousand), the same on every row. In *Display › Infobox stats*, keeping **P** and unticking the two **N - nodes** entries removes figures that mean nothing here; the leading `?` is Nibbler's evaluation column, which this engine does not fill. Without the `leelaish_names` entry Nibbler still shows the probabilities, but for three moves only.

## Options

| Option | Default | Meaning |
|---|---|---|
| `WhiteElo`, `BlackElo` | 2700 | The players' ratings. The models were trained on classical games between players rated 2400 and above; the blitz trees, on blitz games. |
| `GameSpeed` | `classical` | The game's time control: `classical`, `rapid` or `blitz` (see [Rapid and blitz](#rapid-and-blitz)). |
| `AnalysisMode` | `fast` | `exact`: Stockfish analyses the game from its first move, in order, as in training; the first call on a position deep in a game replays every earlier position (about 1 second each). `fast`: when the engine follows a game move by move it does the same, one new position at a time; when a position arrives without the earlier ones (a new game set up mid-way, or a jump), it analyses only the last six positions the models read, about 3 seconds, with slightly different Stockfish values. |
| `MultiPV` | 5 | How many moves are reported. |

**Setting the time control.** In a chess program, set `GameSpeed` in the engine's options; from a UCI client, send `setoption name GameSpeed value blitz` (or `rapid`, `classical`) before `go`. The setting stays until changed, also across games. Where a program cannot show engine options, start the engine with `--game-speed rapid` or `--game-speed blitz`. CHOMP does not read the time control from the clock times in `go`. `AnalysisMode` is a separate option and does not set the game's speed.

Give the game's moves (`position startpos moves ...`) whenever you have them: both models read the previous positions. A position given only as a FEN has no history; the engine then uses the values the models had at the start of a game, and its accuracy there has not been measured.

## Speed and memory

Measured on 12 and 13 December 2026 with `standalone/benchmark.py` (included) on five classical games from October and November 2026: 434 positions analysed in order, as when a GUI follows a game, then 15 positions sent as new games, as when a GUI jumps into the middle of a game. Default `fast` mode, `MultiPV` 5, CPU only.

| Machine | Cores | First answer | Following a game: median / mean / 90th percentile | Position sent as a new game: median / 90th percentile | Peak memory |
|---|---:|---:|---|---|---:|
| Apple M1 Max (MacBook Pro), the download | 10 | 5.1 s | 1.3 / 1.4 / 2.2 s | 3.1 / 4.4 s | 4.0 GB |
| AMD Ryzen 9 9950X3D (desktop), Windows 11, the download | 16 | 5.4 s | 0.9 / 1.0 / 1.5 s | 2.3 / 3.2 s | 3.8 GB |
| AMD EPYC 9R14 (AWS c7a.2xlarge), Linux, from source | 8 | 6.5 s | 1.3 / 1.4 / 2.3 s | 3.4 / 4.9 s | 4.4 GB |
| Intel Xeon Platinum 8488C (AWS c7i.2xlarge), Linux, from source | 8 | 7.8 s | 1.7 / 2.0 / 3.1 s | 4.7 / 6.7 s | 4.4 GB |
| Intel Xeon Platinum 8488C (AWS c7i.xlarge), Linux, from source | 4 | 7.5 s | 1.8 / 2.0 / 3.0 s | 4.6 / 6.5 s | 4.4 GB |
| Intel Xeon Platinum 8488C (AWS m7i.large), Linux, from source | 2 | 8.8 s | 2.4 / 2.7 / 3.8 s | 6.1 / 8.0 s | 4.3 GB |

- The engine answers `uci` and `isready` at once (0.02–0.1 s), so GUIs do not time out; the first answer includes loading the networks.
- On a Mac, the first launch after unzipping is slower while macOS checks the new files: on the M1 Max, `uciok` took 7 seconds and the first answer 33 seconds. Later launches are as in the table.
- Peak memory is the engine and its Stockfish together: allow about 4.5 GB of free memory. A machine with 4 GB of memory in all will not run it.
- More than four cores helps little: Stockfish searches on one thread and the networks score one position at a time.
- `exact` mode analyses every earlier position of the game in order, as in training, and is slower the deeper the position is in the game.
- Measured with version 1. Version 1.1 runs the same analysis, plus the blitz trees when `GameSpeed` is `blitz`.
- To measure your own machine: `python standalone/benchmark.py --out result.json -- <command that starts the engine>`.

## Thanks

ChessDS builds on the work of others: the Maia team, the Leela Chess Zero project, the Stockfish developers, Lichess and its players, Mark Crowther's The Week in Chess, and the open-source projects these models run on, among them LightGBM, PyTorch and python-chess. Thank you. None of them made, reviewed or endorsed this release.

## Licence

- **CHOMP:** the code and the fine-tuned BT4 (weights `BT4_FT_ChessDS_Dec_26`, a fine-tune of Leela Chess Zero's BT4-it332) are released under the GNU General Public License, version 3 or later (GPL-3.0-or-later); see [LICENSE](LICENSE). The code includes the DSC inference code (`chessds_chomp.dsc`, from [chessds-dsc](https://github.com/ChessDS/chessds-dsc)) and the fine-tuned BT4's loader (`chessds_chomp.bt4`). [NOTICE.md](NOTICE.md) lists every bundled component, says which parts are fine-tuned from BT4 and which are original ChessDS work, and gives each licence.
- **Inside the downloads:** DSC-315M, unmodified, stays under CC BY 4.0. BT4-it332 is GPL. Stockfish 18 is GPL-3.0; its source is at https://github.com/official-stockfish/Stockfish/tree/sf_18.
- **The standalone ChessDS DSC models** (DSC-315M and DSC-315M-FEN) are available separately under CC BY 4.0: [huggingface.co/ChessDS](https://huggingface.co/ChessDS).
- **Not part of the release:** the training code and the training data.

Credit: the Leela Chess Zero project and its contributors for BT4-it332; the Stockfish developers. The Leela Chess Zero project did not make, review or endorse CHOMP.
