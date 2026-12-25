#!/usr/bin/env python3
# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify a ChessDS CHOMP archive the way a player gets it: unpack, start, compare.

    python standalone/verify.py --archive <chessds-chomp-...zip|tar.gz> --work <scratch dir> \
        --receipt <new receipt.json> [--parity --source-python <python with the libraries>] \
        [--source-env DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib]

1. Unpacks the archive into a fresh folder whose name contains spaces (``ditto -x -k`` on macOS,
   ``tar`` for .tar.gz, ``zipfile`` otherwise) and checks bundle.json and the executable.
2. Cold start: the first launch of the fresh copy, with no arguments, from an unrelated working
   directory and a fresh home. A UCI session checks the handshake (``id name`` from
   standalone/names.py), readiness, MultiPV lines, move-probability and result lines, legal moves
   and a terminal position (``bestmove 0000``). Three checks from the December review:
   ``go searchmoves`` shows and plays only the allowed moves, at their unrestricted
   probabilities; every ``wdl`` triple sums to 1000 and every result line to 1.000; a 75-move
   and a fivefold-repetition draw are forecast as draws (``wdl 0 1000 0``). It records the seconds
   to ``uciok``, ``readyok`` and the first ``bestmove``, and the engine process's peak resident
   memory.
3. Warm start: the same session again on the same copy.
4. Stop: a live session as a GUI drives it. ``go infinite`` holds ``bestmove`` until ``stop``;
   ``stop`` is answered within 0.5 s (Nibbler's limit before it shows "Desync"), both when the
   answer is ready and while the position is still being computed; a stopped search sends none of
   its lines, and the next search answers normally.
5. ``--parity``: about ten fixed positions (history, repetition, en passant, promotion, FEN,
   terminal), MultiPV 64 so that every legal move is printed, through the frozen engine and through
   the source engine (``python -m chessds_chomp.uci`` from the package sources, the same data
   and the same bundled Stockfish). Every move-probability, MultiPV/WDL, result and bestmove line
   must be identical; only the ``time`` line may differ.

Writes a JSON receipt (never overwrites one); exit 0 means every check passed. The fresh copy is
deleted afterwards unless --keep. Needs python-chess for the legal-move checks.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

STANDALONE = Path(__file__).resolve().parent
PACKAGE_ROOT = STANDALONE.parent  # chessds-chomp: the source engine needs nothing else
sys.path.insert(0, str(STANDALONE))
from names import NAMES  # noqa: E402
ENGINE_VERSION = re.search(r'__version__ = "([^"]+)"',
                           (STANDALONE.parent / "chessds_chomp" / "__init__.py").read_text()).group(1)

AFTER_NF3 = "position startpos moves e2e4 e7e5 g1f3"
SEARCHMOVES = ("g8f6", "d7d6", "a7a6")  # leaves out Black's most probable reply, b8c6
STALEMATE = "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
# White a queen and a rook up, drawn by the 75-move rule (halfmove clock 150)
SEVENTYFIVE = "position fen 4k3/8/8/8/8/8/3QK3/R7 w - - 150 200"
# the starting position for the fifth time: drawn by fivefold repetition
FIVEFOLD = "position startpos moves " + " ".join(["g1f3 g8f6 f3g1 f6g8"] * 4)
PROTOCOL = (
    f"uci\nisready\nucinewgame\n{AFTER_NF3}\ngo\n"
    "setoption name MultiPV value 3\ngo\n"
    f"go searchmoves {' '.join(SEARCHMOVES)}\n"
    f"{STALEMATE}\ngo\n"
    f"{SEVENTYFIVE}\ngo\n"
    f"{FIVEFOLD}\ngo\nquit\n"
)
STOP_LIMIT_S = 0.5  # Nibbler shows "Desync" when bestmove comes later than this after `stop`
PARITY_POSITIONS = (
    ("start", "position startpos", 2700, 2700),
    ("king_pawn", "position startpos moves e2e4", 2700, 2700),
    ("najdorf_history", "position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6", 2650, 2600),
    ("qgd_history", "position startpos moves d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8", 2750, 2720),
    ("berlin_endgame", "position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 e4d6 b5c6 d7c6 d4e5 d6f5 d1d8 e8d8", 2700, 2700),
    ("repetition", "position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8", 2700, 2700),
    ("en_passant_fen", "position fen rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 2600, 2550),
    ("promotion_fen", "position fen 8/P5k1/8/8/8/8/5Kp1/8 w - - 0 1", 2500, 2500),
    ("middlegame_fen", "position fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2QKB1R b KQ - 3 8", 2700, 2650),
    ("stalemate", "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 2700, 2700),
)
MULTIPV = re.compile(
    r"^info depth 1 multipv (\d+) score cp (-?\d+) wdl (\d+) (\d+) (\d+) pv (\S+)$")
MOVE = re.compile(r"^info string ChessDS move (\S+) probability ([0-9.]+)$")
PMOVE = re.compile(r"^info string ([a-h][1-8][a-h][1-8][qrbn]?) \(P: ([0-9.]+)%\)$")
RESULT = re.compile(r"^info string ChessDS result white ([0-9.]+) draw ([0-9.]+) black ([0-9.]+)$")
TIME = re.compile(r"^info string ChessDS time [0-9.]+s mode \S+$")
OPTION = re.compile(r"^option name \S+ type ")


def parity_script() -> tuple[str, list[dict]]:
    lines, cases = ["uci", "setoption name MultiPV value 64", "isready"], []
    for name, position, white, black in PARITY_POSITIONS:
        lines += ["ucinewgame", f"setoption name WhiteElo value {white}",
                  f"setoption name BlackElo value {black}", position, "go"]
        cases.append({"name": name, "position": position, "white_elo": white, "black_elo": black})
    # Keep the search and position identical. Verify the GUI can really change both forecasts
    # without restarting the engine, including a switch back from the specialized Blitz pair.
    lines += ["ucinewgame", "setoption name WhiteElo value 2680", "setoption name BlackElo value 2650",
              "position startpos moves e2e4 c7c5 g1f3 d7d6"]
    for speed in ("default", "rapid", "blitz", "classical"):
        if speed != "default":
            lines.append(f"setoption name GameSpeed value {speed}")
        lines.append("go")
        cases.append({"name": f"speed_{speed}"})
    return "\n".join(lines + ["quit", ""]), cases


def speed_checks(blocks: list[list[str]]) -> bool:
    if len(blocks) != len(PARITY_POSITIONS) + 4:
        return False
    runs = blocks[-4:]
    moves = [tuple(s for s in run if MOVE.match(s)) for run in runs]
    results = [tuple(s for s in run if RESULT.match(s)) for run in runs]
    return (all(moves) and all(len(r) == 1 for r in results)
            and len(set(moves)) == len(set(results)) == 3 and runs[0] == runs[3]
            and [s for run in runs for s in run if s.startswith("info string ChessDS GameSpeed ")]
            == ["info string ChessDS GameSpeed blitz models specialized"]
            and "info string ChessDS GameSpeed blitz models specialized" in runs[2])


def peak_rss_windows(proc: subprocess.Popen) -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(counters), counters.cb)
        return int(counters.PeakWorkingSetSize) if ok else None
    except Exception:  # noqa: BLE001 - best effort
        return None


def run_session(command: list[str], stdin: str, cwd: Path, env: dict, timeout: float) -> dict:
    started = time.monotonic()
    marks: dict = {}
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            cwd=cwd, env=env)
    out: list[str] = []
    err: list[str] = []

    def read_stdout():
        for line in proc.stdout:
            now = round(time.monotonic() - started, 3)
            text = line.rstrip("\r\n")
            out.append(text)
            if text == "uciok":
                marks.setdefault("uciok_s", now)
            elif text == "readyok":
                marks.setdefault("readyok_s", now)
            elif text.startswith("bestmove"):
                marks.setdefault("first_bestmove_s", now)

    readers = [threading.Thread(target=read_stdout, daemon=True),
               threading.Thread(target=lambda: err.extend(proc.stderr.readlines()), daemon=True)]
    for reader in readers:
        reader.start()
    timed_out = threading.Event()

    def kill():
        timed_out.set()
        proc.kill()

    timer = threading.Timer(timeout, kill)
    timer.start()
    try:
        proc.stdin.write(stdin)
        proc.stdin.close()
    except OSError as exc:
        marks["stdin_error"] = str(exc)
    peak = None
    if hasattr(os, "wait4"):
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        scale = 1 if platform.system() == "Darwin" else 1024  # bytes on macOS, KiB on Linux
        peak = usage.ru_maxrss * scale
    else:
        proc.wait()
        peak = peak_rss_windows(proc)
    timer.cancel()
    for reader in readers:
        reader.join(timeout=10)
    marks.update(returncode=proc.returncode, timed_out=timed_out.is_set(),
                 session_s=round(time.monotonic() - started, 3),
                 peak_rss_bytes=peak, stdout=out, stderr_tail=[s.rstrip() for s in err[-20:]])
    return marks


def legal(position: str) -> set[str]:
    import chess

    words = position.split()
    if words[1] == "startpos":
        board = chess.Board()
        rest = words[2:]
    else:
        end = words.index("moves") if "moves" in words else len(words)
        board = chess.Board(" ".join(words[2:end]))
        rest = words[end:]
    for move in rest[1:] if rest and rest[0] == "moves" else []:
        board.push_uci(move)
    return {m.uci() for m in board.legal_moves}


def split_goes(lines: list[str]) -> list[list[str]]:
    blocks, current = [], []
    for line in lines:
        if MULTIPV.match(line) or MOVE.match(line) or PMOVE.match(line) or RESULT.match(line) \
                or TIME.match(line) or line.startswith("info string ChessDS GameSpeed ") \
                or line.startswith("info string ChessDS error"):
            current.append(line)
        elif line.startswith("bestmove"):
            blocks.append([*current, line])
            current = []
    return blocks


def wdl_sums_1000(lines: list[str]) -> bool:
    """Every ``wdl`` triple sums to 1000 and every result line to 1.000, exactly."""
    pv = [MULTIPV.match(s) for s in lines if MULTIPV.match(s)]
    results = [RESULT.match(s) for s in lines if RESULT.match(s)]
    return (all(int(m[3]) + int(m[4]) + int(m[5]) == 1000 for m in pv)
            and all(sum(round(float(x) * 1000) for x in m.groups()) == 1000 for m in results))


def protocol_checks(stdout: list[str], *, lite: bool = False) -> dict:
    lines = [s.strip() for s in stdout if s.strip()]
    unexpected = [s for s in lines if not (
        s in ("uciok", "readyok") or s.startswith(("id name ", "id author ", "bestmove "))
        or OPTION.match(s) or MULTIPV.match(s) or MOVE.match(s) or PMOVE.match(s) or RESULT.match(s)
        or TIME.match(s))]
    blocks = split_goes(lines)
    after_nf3 = legal(AFTER_NF3)
    expect = [  # (name, the moves that may be shown and played, lines expected)
        ("after_nf3", after_nf3, 5), ("after_nf3_multipv3", after_nf3, 3),
        ("searchmoves", after_nf3 & set(SEARCHMOVES), 3), ("stalemate", set(), 0),
        ("seventyfive_move_draw", legal(SEVENTYFIVE), 3), ("fivefold_draw", legal(FIVEFOLD), 3),
    ]
    goes = []
    for i, (name, moves, k) in enumerate(expect):
        block = blocks[i] if i < len(blocks) else []
        pv = [MULTIPV.match(s) for s in block if MULTIPV.match(s)]
        probs = [MOVE.match(s) for s in block if MOVE.match(s)]
        pmoves = [PMOVE.match(s) for s in block if PMOVE.match(s)]
        result = [RESULT.match(s) for s in block if RESULT.match(s)]
        best = block[-1].split()[1] if block and block[-1].startswith("bestmove ") else None
        ok = (
            len(pv) == k and len(probs) == k and len(result) == 1
            and wdl_sums_1000(block)
            and [int(m[1]) for m in pv] == list(range(1, k + 1))
            and all(m[6] in moves for m in pv) and all(m[1] in moves and 0 <= float(m[2]) <= 1 for m in probs)
            and (best in moves if k else best == "0000")
            and (not pv or best == pv[0][6])
            # Lc0-style lines: the same moves, least probable first, equal to the exact values
            and [m[1] for m in pmoves] == [m[1] for m in reversed(probs)]
            and all(abs(float(a[2]) / 100 - float(b[2])) <= 0.00011 for a, b in zip(pmoves, reversed(probs)))
        )
        go = {"name": name, "pass": bool(ok), "multipv_lines": len(pv), "bestmove": best,
              "wdl": [m.group(3, 4, 5) for m in pv[:1]], "result": [m.groups() for m in result]}
        if name == "searchmoves":
            # The restriction must bite (the unrestricted first choice is not allowed), and the
            # allowed moves keep their unrestricted probabilities: those also shown by the first
            # search print the same probability.
            first = blocks[0] if blocks else []
            unrestricted = {m[1]: m[2] for m in (MOVE.match(s) for s in first) if m}
            unrestricted_best = first[-1].split()[1] if first and first[-1].startswith("bestmove ") else None
            shared = [m[1] for m in probs if m[1] in unrestricted]
            go["unrestricted_bestmove"] = unrestricted_best
            go["probabilities_compared"] = shared
            go["pass"] = bool(ok and unrestricted_best is not None and unrestricted_best not in SEARCHMOVES
                              and shared and all(unrestricted[m[1]] == m[2] for m in probs if m[1] in shared))
        if name.endswith("_draw"):
            # a finished game: the forecast is a draw, as for stalemate and insufficient material
            go["pass"] = bool(ok and all(m.group(3, 4, 5) == ("0", "1000", "0") for m in pv)
                              and all(m.groups() == ("0.000", "1.000", "0.000") for m in result))
        goes.append(go)
    names = [s[len("id name "):] for s in lines if s.startswith("id name ")]
    model_name = NAMES["uci"] + (" Lite" if lite else "")
    handshake = (lines.count("uciok") == 1 and names == [f"{model_name} {ENGINE_VERSION}"] and "readyok" in lines
                 and "option name GameSpeed type combo default classical var classical var rapid var blitz" in lines
                 and lines.index("uciok") < lines.index("readyok")
                 and sum(1 for s in lines if OPTION.match(s)) >= 5)
    by_name = {g["name"]: g["pass"] for g in goes}
    checks = {"handshake": handshake, "goes": all(g["pass"] for g in goes) and len(blocks) == len(expect),
              "searchmoves": by_name["searchmoves"],
              "wdl_sums_1000": wdl_sums_1000(lines),
              "automatic_draws": by_name["seventyfive_move_draw"] and by_name["fivefold_draw"],
              "protocol_only_stdout": not unexpected}
    return {"pass": all(checks.values()), "checks": checks, "goes": goes, "unexpected_stdout": unexpected[:10]}


def stop_checks(command: list[str], cwd: Path, env: dict, timeout: float) -> dict:
    """A live session, as a GUI drives the engine: `go infinite` holds bestmove until `stop`; `stop`
    is answered within STOP_LIMIT_S, also while a position is still being computed; a stopped
    search sends none of its lines; the next search answers normally."""
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace", cwd=cwd, env=env)
    got: list[tuple[float, str]] = []
    cond = threading.Condition()

    def read() -> None:
        for raw in proc.stdout:
            with cond:
                got.append((time.monotonic(), raw.rstrip("\r\n")))
                cond.notify_all()

    threading.Thread(target=read, daemon=True).start()

    def send(line: str) -> None:
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def wait(pred, start: int, limit: float):
        with cond:
            cond.wait_for(lambda: any(pred(t) for _, t in got[start:]), timeout=limit)
            return next(((when, t) for when, t in got[start:] if pred(t)), (None, None))

    out: dict = {}
    try:
        send("uci")
        send("isready")
        wait(lambda t: t == "readyok", 0, timeout)
        # 1. held: the answer is ready, and no bestmove comes until `stop`
        send("ucinewgame")
        send("position startpos moves e2e4")
        mark = len(got)
        send("go infinite")
        when, _ = wait(lambda t: t.startswith("info depth 1 multipv 1 "), mark, timeout)
        time.sleep(1.0)
        with cond:
            early = [t for _, t in got[mark:] if t.startswith("bestmove")]
        pv1 = next((t.split()[-1] for _, t in got[mark:] if t.startswith("info depth 1 multipv 1 ")), None)
        sent = time.monotonic()
        send("stop")
        when, line = wait(lambda t: t.startswith("bestmove"), mark, 5)
        out["held"] = {"answer_ready": pv1 is not None, "bestmove_before_stop": early, "bestmove": line,
                       "stop_to_bestmove_s": round(when - sent, 3) if when else None}
        out["held"]["pass"] = bool(pv1 and not early and line == f"bestmove {pv1}"
                                   and when and when - sent < STOP_LIMIT_S)
        # 2. stopped while computing: answered at once, nothing of that search is sent afterwards
        send("position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5")
        mark = len(got)
        send("go infinite")
        sent = time.monotonic()
        send("stop")
        when, line = wait(lambda t: t.startswith("bestmove"), mark, 5)
        out["stopped_while_computing"] = {"bestmove": line, "stop_to_bestmove_s": round(when - sent, 3) if when else None}
        send("isready")
        wait(lambda t: t == "readyok", mark, 5)
        mark2 = len(got)
        send("go")
        when2, line2 = wait(lambda t: t.startswith("bestmove"), mark2, timeout)
        with cond:
            block = [t for _, t in got[mark2:]]
        out["stopped_while_computing"].update(
            next_search_bestmove=line2,
            next_search_first_lines=sum(1 for t in block if t.startswith("info depth 1 multipv 1 ")))
        out["stopped_while_computing"]["pass"] = bool(
            line and when - sent < STOP_LIMIT_S and line2 and line2 != "bestmove 0000"
            and out["stopped_while_computing"]["next_search_first_lines"] == 1)
        send("quit")
        out["returncode"] = proc.wait(timeout=30)
    except Exception as exc:  # noqa: BLE001 - recorded
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc.poll() is None:
            proc.kill()
    out["pass"] = bool(out.get("held", {}).get("pass") and out.get("stopped_while_computing", {}).get("pass")
                       and out.get("returncode") == 0)
    return out


def comparable(stdout: list[str]) -> list[list[str]]:
    return [[s for s in block if not TIME.match(s)] for block in split_goes([s.strip() for s in stdout])]


def extract(archive: Path, destination: Path) -> None:
    if platform.system() == "Darwin" and archive.suffix == ".zip":
        subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(destination)], check=True)
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as t:
            t.extractall(destination, filter="data")
    else:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (destination / name).resolve().is_relative_to(destination.resolve()):
                    raise ValueError("archive path leaves the extraction folder")
            z.extractall(destination)


def fresh_env(work: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in {"PYTHONPATH", "PYTHONHOME"} and not k.upper().startswith("CHESSDS_")
           and k.upper() != "DYLD_LIBRARY_PATH"}
    home = work / "fresh home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home / ".cache"))
    return env


def verify(a: argparse.Namespace) -> int:
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    destination = a.receipt.open("x")
    result: dict = {"verified_utc": datetime.now(timezone.utc).isoformat(), "pass": False,  # noqa: UP017
                    "machine": {"system": platform.system(), "release": platform.release(),
                                "architecture": platform.machine()},
                    "archive": str(a.archive), "archive_bytes": a.archive.stat().st_size}
    a.work.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="chessds chomp check ", dir=a.work))
    try:
        t0 = time.monotonic()
        extract(a.archive, target)
        result["extract_s"] = round(time.monotonic() - t0, 3)
        bundles = [p for p in target.iterdir() if p.is_dir()]
        if len(bundles) != 1:
            raise ValueError(f"expected one folder in the archive, found {len(bundles)}")
        bundle = bundles[0]
        meta = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
        lite = meta.get("edition") == "lite"
        stem = NAMES["executable"] + ("-lite" if lite else "")
        exe = bundle / (stem + (".exe" if platform.system() == "Windows" else ""))
        if meta.get("executable") != exe.name or meta.get("engine_version") != ENGINE_VERSION:
            raise ValueError("executable or version does not match bundle.json")
        result["bundle"] = {"folder": bundle.name, "contract": meta, "executable_exists": exe.is_file()}
        if meta.get("runtime_only"):
            raise ValueError("runtime-only folders are checked with build.py's self-test")
        cwd = Path(tempfile.mkdtemp(prefix="unrelated cwd ", dir=a.work))
        env = fresh_env(cwd)
        sessions = {}
        for label in ("cold", "warm"):
            s = run_session([str(exe)], PROTOCOL, cwd, env, a.timeout)
            s["protocol"] = protocol_checks(s["stdout"], lite=lite)
            sessions[label] = s
        result["sessions"] = sessions
        ok = all(s["returncode"] == 0 and not s["timed_out"] and s["protocol"]["pass"] for s in sessions.values())
        result["stop"] = stop_checks([str(exe)], cwd, env, a.timeout)
        ok = ok and result["stop"]["pass"]
        if a.parity:
            script, cases = parity_script()
            frozen = run_session([str(exe)], script, cwd, env, a.parity_timeout)
            source_env = fresh_env(cwd)
            source_env["PYTHONPATH"] = str(PACKAGE_ROOT)
            source_env["CHESSDS_STOCKFISH"] = str((bundle / meta["stockfish"]).resolve())
            source_env["PYTHONDONTWRITEBYTECODE"] = "1"
            for item in a.source_env:
                key, _, value = item.partition("=")
                source_env[key] = value
            source = run_session([a.source_python, "-B", "-m", "chessds_chomp.uci", "--data-dir",
                                  str(bundle / meta["data"])], script, cwd, source_env, a.parity_timeout)
            fb, sb = comparable(frozen["stdout"]), comparable(source["stdout"])
            differences = [{"case": cases[i] if i < len(cases) else None, "frozen": x, "source": y}
                           for i, (x, y) in enumerate(zip(fb, sb, strict=False)) if x != y]
            moves_compared = sum(1 for block in fb for s in block if MOVE.match(s))
            result["parity"] = {
                "game_speed": speed_checks(fb),
                "cases": cases, "frozen_session_s": frozen["session_s"], "source_session_s": source["session_s"],
                "frozen_peak_rss_bytes": frozen["peak_rss_bytes"], "source_peak_rss_bytes": source["peak_rss_bytes"],
                "frozen_returncode": frozen["returncode"], "source_returncode": source["returncode"],
                "blocks": [len(fb), len(sb)], "move_probability_lines_compared": moves_compared,
                "differences": differences[:5], "difference_count": len(differences),
                "wdl_sums_1000": wdl_sums_1000([s.strip() for s in frozen["stdout"]]),
                "frozen_stdout": frozen["stdout"], "source_stderr_tail": source["stderr_tail"],
                "pass": (frozen["returncode"] == source["returncode"] == 0 and len(fb) == len(sb) == len(cases)
                         and speed_checks(fb) and not differences and not frozen["timed_out"] and not source["timed_out"]
                         and wdl_sums_1000([s.strip() for s in frozen["stdout"]])),
            }
            ok = ok and result["parity"]["pass"]
        result["pass"] = ok
    except Exception as exc:  # noqa: BLE001 - recorded in the receipt
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if not a.keep:
            shutil.rmtree(target, ignore_errors=True)
        result["extraction_kept"] = str(target) if a.keep else None
        with destination:
            json.dump(result, destination, indent=2)
            destination.write("\n")
    print(f"{'PASS' if result['pass'] else 'FAIL'}: {a.archive.name}; receipt {a.receipt}")
    return 0 if result["pass"] else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=900, help="seconds per protocol session")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--source-python", default=sys.executable)
    p.add_argument("--source-env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--parity-timeout", type=float, default=3600)
    p.add_argument("--keep", action="store_true")
    raise SystemExit(verify(p.parse_args()))


if __name__ == "__main__":
    main()
