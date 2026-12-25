"""The UCI front end without the models: a stub pipeline stands in for the networks, and a gate
holds its computation open so that commands can arrive while a position is being analysed."""

import io
import threading
import time
from types import SimpleNamespace

from chessds_chomp import uci

PROBS = {"e2e4": 0.41234, "d2d4": 0.302, "g1f3": 0.2, "c2c4": 0.08, "h2h4": 0.00566}


def test_rapid_startup_option_and_lite_name(tmp_path):
    out = io.StringIO()
    (tmp_path / "networks").mkdir()
    (tmp_path / "networks/dsc-23m-v1.safetensors").touch()
    engine = uci.UCIEngine(str(tmp_path), out, game_speed="rapid")
    engine.cmd_uci()
    assert f"id name ChessDS CHOMP Lite {uci.__version__}" in out.getvalue()
    assert "option name GameSpeed type combo default rapid" in out.getvalue()
    assert engine.game_speed == "rapid"
    engine.cmd_setoption("setoption name GameSpeed value blitz")
    assert engine.game_speed == "blitz"


class StubPipeline:
    def __init__(self, gate: threading.Event | None = None, wdl=(0.5, 0.3, 0.2)):
        self.gate = gate
        self.wdl = wdl
        self.calls = []
        self.contexts = []
        self.new_games = 0

    def predict(self, start_fen, moves, white_elo, black_elo, mode="fast", game_speed=None):
        self.calls.append((start_fen, tuple(moves)))
        self.contexts.append((game_speed, mode))
        if self.gate is not None:
            assert self.gate.wait(10)
        if moves == ["bad"]:
            raise ValueError("illegal move bad")
        return SimpleNamespace(
            move_probs=PROBS, wdl_white=self.wdl, wdl_mover=self.wdl, blitz_specialist=False
        )

    def new_game(self):
        self.new_games += 1

    def close(self):
        pass


class Out(io.StringIO):
    def lines(self):
        return self.getvalue().splitlines()


def engine(gate=None, **stub):
    out = Out()
    e = uci.UCIEngine(out=out)
    e._pipeline = StubPipeline(gate, **stub)
    e._loader = SimpleNamespace(join=lambda: None)
    return e, out


def wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def feed(e, out, steps):
    """Feed commands; a callable step waits for a condition on the output first."""

    def stream():
        for step in steps:
            if callable(step):
                assert wait_for(lambda: step(out.lines()))
            else:
                yield step + "\n"

    e.loop(stream())
    return out.lines()


def test_plain_go_answers_and_quit_waits():
    e, out = engine()
    lines = feed(e, out, ["position startpos", "go", "go", "quit"])
    assert [s for s in lines if s.startswith("bestmove")] == ["bestmove e2e4", "bestmove e2e4"]


def test_game_speed_is_independent_of_search_and_remaining_time():
    e, out = engine()
    lines = feed(e, out, [
        "uci",
        "go wtime 5000 btime 8000",
        "setoption name GameSpeed value Rapid",
        "setoption name AnalysisMode value exact",
        "go",
        "ucinewgame",
        "setoption name GameSpeed value bullet",
        "go",
        "setoption name gamespeed value blitz",
        "go movetime 100",
        "quit",
    ])
    assert "option name GameSpeed type combo default classical var classical var rapid var blitz" in lines
    assert "info string ChessDS ignored option GameSpeed value 'bullet'" in lines
    assert "info string ChessDS GameSpeed blitz models standard" in lines
    assert e._pipeline.contexts == [
        ("classical", "fast"), ("rapid", "exact"), ("rapid", "exact"), ("blitz", "exact")
    ]


def test_queued_search_keeps_its_own_speed():
    gate = threading.Event()
    e, out = engine(gate)
    feed(e, out, [
        "go",
        lambda _: bool(e._pipeline.calls),
        "setoption name GameSpeed value rapid",
        "go",
        "setoption name GameSpeed value blitz",
        lambda _: gate.set() or True,
        "go",
        "quit",
    ])
    assert e._pipeline.contexts == [("classical", "fast"), ("rapid", "fast"), ("blitz", "fast")]


def test_go_infinite_holds_bestmove_until_stop():
    e, out = engine()
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go infinite",
            lambda ls: any(s.startswith("info depth") for s in ls),
            lambda ls: time.sleep(0.2) or True,  # computed, and still no bestmove
            "isready",
            lambda ls: "readyok" in ls,
            "stop",
            lambda ls: "bestmove e2e4" in ls,
            "quit",
        ],
    )
    assert lines.index("readyok") < lines.index("bestmove e2e4")
    assert sum(s.startswith("bestmove") for s in lines) == 1


def test_stop_while_computing_answers_at_once_and_drops_the_lines():
    gate = threading.Event()
    e, out = engine(gate)
    t0 = [0.0]
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go infinite",
            lambda ls: bool(e._pipeline.calls),  # the search has started
            lambda ls: t0.__setitem__(0, time.monotonic()) or True,
            "stop",
            lambda ls: "bestmove 0000" in ls,
            lambda ls: t0.__setitem__(0, time.monotonic() - t0[0]) or True,
            "isready",
            lambda ls: "readyok" in ls,
            lambda ls: gate.set() or True,  # the computation finishes after the stop
            "position startpos moves e2e4",
            "go",
            lambda ls: ls[-1].startswith("bestmove") and ls[-1] != "bestmove 0000",
            "quit",
        ],
    )
    assert t0[0] < 0.2  # well inside Nibbler's 500 ms
    first = lines.index("bestmove 0000")
    assert not any(s.startswith("info") for s in lines[:first])  # nothing of the stopped search
    assert sum(s.startswith("info depth 1 multipv 1 ") for s in lines) == 1  # only the new search


def test_stop_while_computing_a_limited_go():
    gate = threading.Event()
    e, out = engine(gate)
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go nodes 1000",
            lambda ls: bool(e._pipeline.calls),
            "stop",
            lambda ls: "bestmove 0000" in ls,
            lambda ls: gate.set() or True,
            "quit",
        ],
    )
    assert lines.count("bestmove 0000") == 1 and not any(s.startswith("info") for s in lines)


def test_ponderhit_while_computing_gives_the_real_answer():
    gate = threading.Event()
    e, out = engine(gate)
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go ponder",
            lambda ls: bool(e._pipeline.calls),
            "ponderhit",
            lambda ls: gate.set() or True,
            lambda ls: "bestmove e2e4" in ls,
            "quit",
        ],
    )
    assert lines[-1] == "bestmove e2e4"


def test_new_go_without_stop_ends_the_held_search():
    e, out = engine()
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go infinite",
            lambda ls: any(s.startswith("info depth") for s in ls),
            "go",
            "quit",
        ],
    )
    assert [s for s in lines if s.startswith("bestmove")] == ["bestmove e2e4", "bestmove e2e4"]


def test_options_are_read_when_the_search_starts():
    gate = threading.Event()
    e, out = engine(gate)
    lines = feed(
        e,
        out,
        [
            "setoption name MultiPV value 2",
            "position startpos",
            "go",
            lambda ls: bool(e._pipeline.calls),
            "setoption name MultiPV value 4",
            "position startpos moves e2e4",
            lambda ls: gate.set() or True,
            "quit",
        ],
    )
    assert sum(s.startswith("info depth") for s in lines) == 2
    assert e._pipeline.calls == [(uci.STANDARD_START, ())]


def test_errors_are_reported_and_the_engine_keeps_answering():
    e, out = engine()
    lines = feed(e, out, ["position startpos moves bad", "go", "position startpos", "go", "quit"])
    assert "info string ChessDS error illegal move bad" in lines
    assert [s for s in lines if s.startswith("bestmove")] == ["bestmove 0000", "bestmove e2e4"]


def test_ucinewgame_runs_in_order_on_the_worker():
    e, out = engine()
    feed(e, out, ["position startpos", "go", "ucinewgame", "position startpos", "go", "quit"])
    assert e._pipeline.new_games == 1


def test_lc0_style_lines_least_probable_first():
    e, out = engine()
    lines = feed(e, out, ["setoption name MultiPV value 3", "position startpos", "go", "quit"])
    p_lines = [s for s in lines if "(P:" in s]
    assert p_lines == [
        "info string g1f3 (P: 20.00%)",
        "info string d2d4 (P: 30.20%)",
        "info string e2e4 (P: 41.23%)",
    ]
    assert lines.index(p_lines[-1]) < next(
        i for i, s in enumerate(lines) if s.startswith("info depth")
    )


def test_percent_small_values_never_read_zero():
    assert uci.percent(0.00000123) == "0.00012"
    assert uci.percent(0.5) == "50.00"


def moves_shown(lines):
    """The moves of every line that names one: MultiPV, Lc0-style and probability lines."""
    shown = set()
    for s in lines:
        if s.startswith("info depth"):
            shown.add(s.split()[-1])
        elif "(P:" in s or s.startswith("info string ChessDS move "):
            shown.add(s.split()[2] if "(P:" in s else s.split()[4])
    return shown


def test_go_searchmoves_restricts_the_lines_and_bestmove():
    e, out = engine()
    lines = feed(e, out, ["position startpos", "go searchmoves d2d4", "quit"])
    assert lines[-1] == "bestmove d2d4"
    assert moves_shown(lines) == {"d2d4"}
    # the allowed move keeps its unrestricted probability (0.302), as in the DSC engine
    assert "info depth 1 multipv 1 score cp 302 wdl 500 300 200 pv d2d4" in lines
    assert "info string ChessDS move d2d4 probability 0.3020" in lines
    assert "info string d2d4 (P: 30.20%)" in lines


def test_go_searchmoves_stops_at_the_next_keyword_and_ignores_illegal_moves():
    e, out = engine()
    lines = feed(
        e, out, ["position startpos", "go searchmoves c2c4 g1f3 e7e5 movetime 1000", "quit"]
    )
    assert lines[-1] == "bestmove g1f3"
    assert moves_shown(lines) == {"g1f3", "c2c4"}
    pv = [s for s in lines if s.startswith("info depth")]
    assert [s.split()[4] for s in pv] == ["1", "2"] and pv[0].endswith("pv g1f3")


def test_go_infinite_searchmoves_holds_the_restricted_move_until_stop():
    e, out = engine()
    lines = feed(
        e,
        out,
        [
            "position startpos",
            "go infinite searchmoves h2h4",
            lambda ls: any(s.startswith("info depth") for s in ls),
            "stop",
            lambda ls: any(s.startswith("bestmove") for s in ls),
            "quit",
        ],
    )
    assert [s for s in lines if s.startswith("bestmove")] == ["bestmove h2h4"]


def test_go_searchmoves_without_an_allowed_legal_move_answers_0000():
    e, out = engine()
    lines = feed(
        e, out, ["position startpos", "go searchmoves 0000", "go searchmoves e7e5", "quit"]
    )
    assert lines == ["bestmove 0000", "bestmove 0000"]


def test_plain_go_after_searchmoves_is_unrestricted():
    e, out = engine()
    lines = feed(e, out, ["position startpos", "go searchmoves d2d4", "go", "quit"])
    assert [s for s in lines if s.startswith("bestmove")] == ["bestmove d2d4", "bestmove e2e4"]


def test_wdl_and_result_lines_sum_to_1000():
    # Rounded one by one these give 122 649 228 (999) and 123 650 228 (1001).
    for wdl, expect in (
        ((0.12245, 0.64935, 0.2282), (123, 649, 228)),
        ((0.12275, 0.64955, 0.2277), (123, 649, 228)),
    ):
        e, out = engine(wdl=wdl)
        lines = feed(e, out, ["position startpos", "go", "quit"])
        pv = [s.split() for s in lines if s.startswith("info depth")]
        assert pv and all(tuple(int(x) for x in s[9:12]) == expect for s in pv)
        white, draw, black = expect
        assert (
            f"info string ChessDS result white {white / 1000:.3f} draw {draw / 1000:.3f} "
            f"black {black / 1000:.3f}"
        ) in lines


def test_permille_always_sums_to_1000_within_one_of_each_value():
    import random

    rng = random.Random(13)
    for _ in range(20000):
        raw = [rng.random() ** 3 for _ in range(3)]
        values = [v / sum(raw) for v in raw]
        ints = uci.permille(values)
        assert sum(ints) == 1000
        assert all(abs(i - 1000 * v) < 1 for i, v in zip(ints, values, strict=True))
    assert uci.permille((0.0, 1.0, 0.0)) == (0, 1000, 0)
    assert uci.permille((1.0, 0.0, 0.0)) == (1000, 0, 0)
