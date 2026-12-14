# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Time ChessDS CHOMP the way a chess GUI or a program uses it.

    python benchmark.py --out result.json -- <command that starts the engine>

for example ``-- ./chessds-chomp`` (a download) or
``-- python -m chessds_chomp.uci --data-dir <data folder>`` (from source). Needs python-chess;
psutil, if installed, adds the memory of the engine and its Stockfish together.

It drives the engine over UCI, one command at a time, and records:

* start: seconds from launch to ``uciok`` and ``readyok`` (the networks load in the background);
* first answer: seconds from the first ``go`` to ``bestmove``, which includes loading;
* following games: every position of every game in order, as when a game is replayed move by
  move (the engine reuses the analysis of the earlier positions);
* cold positions: positions sent as a new game, as when a GUI jumps into the middle of a game;
* peak memory and the machine (processor, cores, memory, system).

The default games (``benchmark_games.pgn``, next to this file) are five classical games from The
Week in Chess, played in October and November 2026.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def machine() -> dict:
    info = {"system": platform.system(), "release": platform.release(), "architecture": platform.machine(),
            "logical_cores": os.cpu_count(), "python": platform.python_version()}
    cpu, memory = platform.processor() or None, None
    try:
        if sys.platform == "darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
        elif sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    memory = int(line.split()[1]) * 1024
        elif sys.platform == "win32":
            import ctypes
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                            ("avail_extended", ctypes.c_ulonglong)]

            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            memory = int(status.total_phys)
    except Exception:  # noqa: BLE001 - best effort
        pass
    info["processor"] = cpu
    info["memory_bytes"] = memory
    return info


def read_games(path: Path, limit: int) -> list[dict]:
    import chess.pgn

    games = []
    with path.open(encoding="utf-8") as f:
        while len(games) < limit:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            board = game.board()
            moves = []
            for move in game.mainline_moves():
                moves.append(move.uci())
                board.push(move)
            games.append({"white": game.headers.get("White"), "black": game.headers.get("Black"),
                          "white_elo": game.headers.get("WhiteElo"), "black_elo": game.headers.get("BlackElo"),
                          "fen": game.board().fen(), "moves": moves})
    return games


class Engine:
    def __init__(self, command: list[str]) -> None:
        self.t0 = time.monotonic()
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        self.lines: list[tuple[float, str]] = []
        self.cond = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        self.peak_tree_rss = 0
        self._stop = threading.Event()
        threading.Thread(target=self._sample_memory, daemon=True).start()

    def _read(self) -> None:
        for raw in self.proc.stdout:
            with self.cond:
                self.lines.append((time.monotonic(), raw.rstrip("\r\n")))
                self.cond.notify_all()

    def _sample_memory(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        try:
            parent = psutil.Process(self.proc.pid)
        except psutil.Error:
            return
        while not self._stop.is_set():
            try:
                rss = parent.memory_info().rss + sum(c.memory_info().rss for c in parent.children(recursive=True))
                self.peak_tree_rss = max(self.peak_tree_rss, rss)
            except psutil.Error:
                pass
            time.sleep(0.25)

    def send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def wait(self, prefix: str, start: int, timeout: float) -> tuple[float, str]:
        with self.cond:
            ok = self.cond.wait_for(lambda: any(t.startswith(prefix) for _, t in self.lines[start:]), timeout)
            if not ok:
                raise TimeoutError(f"no {prefix!r} within {timeout} s")
            return next((w, t) for w, t in self.lines[start:] if t.startswith(prefix))

    def go(self, position: str, timeout: float) -> tuple[float, str]:
        self.send(position)
        mark = len(self.lines)
        sent = time.monotonic()
        self.send("go")
        when, line = self.wait("bestmove", mark, timeout)
        return when - sent, line

    def close(self) -> int:
        self._stop.set()
        try:
            self.send("quit")
        except OSError:
            pass
        try:
            return self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return -9


def summary(times: list[float]) -> dict:
    if not times:
        return {"n": 0}
    ordered = sorted(times)
    return {"n": len(times), "mean_s": round(statistics.fmean(times), 3), "median_s": round(statistics.median(times), 3),
            "p90_s": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 3),
            "max_s": round(ordered[-1], 3), "total_s": round(sum(times), 1)}


def position_command(game: dict, ply: int) -> str:
    start = "startpos" if game["fen"].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq") else f"fen {game['fen']}"
    moves = game["moves"][:ply]
    return f"position {start}" + (" moves " + " ".join(moves) if moves else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pgn", type=Path, default=HERE / "benchmark_games.pgn")
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--cold-plies", default="20,40,60", help="plies of each game sent as a new game")
    ap.add_argument("--mode", choices=("fast", "exact"), default="fast")
    ap.add_argument("--max-plies", type=int, default=0, help="for a quick check: positions per game (0 = all)")
    ap.add_argument("--timeout", type=float, default=900, help="seconds allowed for any one answer")
    ap.add_argument("--label", default="", help="a name for this machine in the output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command that starts the engine")
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("give the engine command after --")
    games = read_games(a.pgn, a.games)
    cold_plies = [int(x) for x in a.cold_plies.split(",") if x]
    result: dict = {"started_utc": datetime.now(timezone.utc).isoformat(), "label": a.label,  # noqa: UP017
                    "machine": machine(), "command": command, "mode": a.mode, "pgn": a.pgn.name,
                    "games": [{k: g[k] for k in ("white", "black", "white_elo", "black_elo")} | {"plies": len(g["moves"])}
                              for g in games]}

    def write() -> None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n")

    engine = Engine(command)
    try:
        sent = time.monotonic()
        engine.send("uci")
        result["uciok_s"] = round(engine.wait("uciok", 0, a.timeout)[0] - sent, 3)
        engine.send(f"setoption name AnalysisMode value {a.mode}")
        engine.send("setoption name MultiPV value 5")
        sent = time.monotonic()
        engine.send("isready")
        result["readyok_s"] = round(engine.wait("readyok", 0, a.timeout)[0] - sent, 3)
        follow, first = [], None
        for gi, game in enumerate(games):
            for side, key in (("White", "white_elo"), ("Black", "black_elo")):
                if (game.get(key) or "").isdigit():
                    engine.send(f"setoption name {side}Elo value {game[key]}")
            engine.send("ucinewgame")
            for ply in range(min(len(game["moves"]), a.max_plies or len(game["moves"]))):
                seconds, _ = engine.go(position_command(game, ply), a.timeout)
                if first is None:
                    first = seconds
                    result["first_answer_s"] = round(seconds, 3)
                else:
                    follow.append(seconds)
            result["following_games"] = summary(follow)
            write()
        cold = []
        for game in games:
            for ply in cold_plies:
                if ply < len(game["moves"]):
                    engine.send("ucinewgame")
                    seconds, _ = engine.go(position_command(game, ply), a.timeout)
                    cold.append(seconds)
        result["cold_positions"] = summary(cold)
    except Exception as exc:  # noqa: BLE001 - recorded
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["returncode"] = engine.close()
        result["peak_rss_engine_and_stockfish_bytes"] = engine.peak_tree_rss or None
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()  # noqa: UP017
        write()
    f, c = result.get("following_games", {}), result.get("cold_positions", {})
    print(json.dumps({"label": a.label, "processor": result["machine"].get("processor"),
                      "cores": result["machine"].get("logical_cores"), "uciok_s": result.get("uciok_s"),
                      "first_answer_s": result.get("first_answer_s"), "following_median_s": f.get("median_s"),
                      "following_mean_s": f.get("mean_s"), "following_p90_s": f.get("p90_s"),
                      "cold_median_s": c.get("median_s"), "cold_p90_s": c.get("p90_s"),
                      "peak_gb": round(result["peak_rss_engine_and_stockfish_bytes"] / 1e9, 2)
                      if result.get("peak_rss_engine_and_stockfish_bytes") else None,
                      "error": result.get("error")}, indent=1))
    sys.exit(1 if result.get("error") else 0)


if __name__ == "__main__":
    main()
