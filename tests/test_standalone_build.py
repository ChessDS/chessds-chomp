# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""The standalone builder's licence collection, source snapshot and generated README.

No freezing and no data: these call standalone/build.py's functions on small temporary folders.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

STANDALONE = Path(__file__).resolve().parents[1] / "standalone"


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("chomp_standalone_build", STANDALONE / "build.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _file(path: Path, text: str = "text\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _dist(name: str, version: str, site: Path, relatives: list[str]) -> dict:
    files = [{"installed": str(_file(site / r)), "relative": r} for r in relatives]
    return {
        "name": name,
        "version": version,
        "source_urls": [],
        "project_urls": [],
        "license": None,
        "license_files": files,
    }


def _bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    _file(bundle / "stockfish" / "Copying.txt", "GPL\n")
    _file(bundle / "stockfish" / "SOURCE.txt", "source\n")
    return bundle


def _probe(deps: list[dict]) -> dict:
    return {
        "dependencies": deps,
        "python": {
            "version": "3.11.0",
            "implementation": "CPython",
            "source_url": "u",
            "license_candidates": [],
        },
    }


STOCKFISH = {"asset": "a", "asset_sha256": "0", "binary_sha256": "0"}


def test_cache_files_are_never_licence_files(build):
    assert build.is_cache_file("packaging/licenses/__pycache__/_spdx.cpython-311.pyc")
    assert build.is_cache_file("x/licenses/thing.pyc")
    assert build.is_cache_file(".pytest_cache/README.md")
    assert build.is_cache_file("pkg\\licenses\\__pycache__\\a.txt")
    assert not build.is_cache_file("packaging-25.0.dist-info/licenses/LICENSE")
    assert not build.is_cache_file("packaging/licenses/_spdx.py")


def test_collector_skips_bytecode_and_uses_vendored_arrow_texts(build, tmp_path):
    site = tmp_path / "site"
    deps = [
        _dist(
            "packaging",
            "25.0",
            site,
            [
                "packaging-25.0.dist-info/licenses/LICENSE",
                "packaging/licenses/__pycache__/_spdx.cpython-311.pyc",
                "packaging/licenses/.pytest_cache/v/cache",
            ],
        ),
        _dist("pyarrow", "23.0.0", site, []),
    ]
    bundle = _bundle(tmp_path)
    python_license = _file(tmp_path / "PythonLICENSE.txt")
    build.collect_licenses(bundle, _probe(deps), python_license, None, STOCKFISH)
    out = bundle / "third_party_licenses"
    copied = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert not [
        c for c in copied if "__pycache__" in c or c.endswith(".pyc") or ".pytest_cache" in c
    ]
    assert "packaging/packaging-25.0.dist-info/licenses/LICENSE" in copied
    pins = json.loads((STANDALONE / "licenses" / "vendored.json").read_text())["distributions"][
        "pyarrow"
    ]
    for item in pins["files"]:
        shipped = out / "pyarrow" / item["installed_as"]
        assert shipped.read_bytes() == (STANDALONE / "licenses" / item["file"]).read_bytes()
    assert "apache-arrow-23.0.0" in (out / "pyarrow" / "SOURCE.txt").read_text()


@pytest.mark.parametrize(
    "deps, named",
    [
        ([("mystery", "1.0", ["mystery/licenses/__pycache__/a.cpython-311.pyc"])], "mystery 1.0"),
        ([("pyarrow", "24.0.0", [])], "pyarrow 24.0.0"),  # vendored texts are pinned to 23.0.0 only
    ],
)
def test_collector_fails_when_a_listed_distribution_has_no_licence(build, tmp_path, deps, named):
    site = tmp_path / "site"
    dists = [_dist("chess", "1.11.2", site, ["chess-1.11.2.dist-info/LICENSE.txt"])]
    dists += [_dist(n, v, site, files) for n, v, files in deps]
    with pytest.raises(build.BuildError, match=named):
        build.collect_licenses(
            _bundle(tmp_path), _probe(dists), _file(tmp_path / "PY.txt"), None, STOCKFISH
        )


def test_vendored_pins_hold_with_windows_line_endings(build, tmp_path):
    pins = json.loads((STANDALONE / "licenses" / "vendored.json").read_text())
    for name, entry in pins["distributions"].items():
        for item in entry["files"]:
            source = STANDALONE / "licenses" / item["file"]
            assert build.text_sha256(source) == item["sha256"], item["file"]
            crlf = tmp_path / item["file"]
            crlf.write_bytes(source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            assert build.text_sha256(crlf) == item["sha256"]
        assert build.vendored_licenses(name, entry["version"])[1]


def test_source_snapshot_can_run_its_benchmark_and_build(build, tmp_path):
    chess_src = tmp_path / "chess"
    _file(chess_src / "__init__.py", "")
    site = tmp_path / "site"
    chess = _dist(
        "chess",
        "1.11.2",
        site,
        ["chess/__pycache__/x.cpython-311.pyc", "chess-1.11.2.dist-info/LICENSE.txt"],
    )
    probe = {"dependencies": [chess], "chess_source": str(chess_src)}
    bundle = tmp_path / "bundle"
    build.source_snapshot(bundle, probe)
    snapshot = bundle / "source" / "chessds-chomp" / "standalone"
    for name in (
        "benchmark.py",
        "benchmark_games.pgn",
        "build.py",
        "licenses/vendored.json",
        "licenses/llvm-openmp-21.1.8-LICENSE.TXT",
        "licenses/apache-arrow-23.0.0-LICENSE.txt",
        "licenses/apache-arrow-23.0.0-NOTICE.txt",
    ):
        assert (snapshot / name).is_file(), name
    third = bundle / "source" / "third-party" / "chess"
    assert (third / "LICENSE").read_text() == "text\n" and not (third / "LICENSE-1").exists()
    assert not [p for p in bundle.rglob("*") if p.name == "__pycache__" or p.suffix == ".pyc"]


@pytest.mark.parametrize(
    "tag, needs",
    [
        ("macos-arm64", "This build needs macOS 26 or later and about 4.5 GB of free memory."),
        (
            "macos-x64",
            "This build needs macOS 14 or later, a CPU with AVX2 and about 4.5 GB of free memory.",
        ),
        (
            "linux-x64",
            "This build needs Linux (x86-64, glibc 2.35 or later), a CPU with AVX2 and about 4.5 GB\n"
            "of free memory.",
        ),
        (
            "windows-x64",
            "This build needs Windows 10 or later, a CPU with AVX2 and about 4.5 GB of free memory.",
        ),
    ],
)
def test_generated_readme(build, tag, needs):
    text = build.readme("1", "chessds-chomp", tag, 3.3e9)
    assert "isready loads" not in text
    assert "The first\nanalysis waits while the networks load in the background" in text
    assert "set GameSpeed to the game's time control: classical (the default),\n   rapid or blitz" in text
    assert "--game-speed rapid or --game-speed blitz" in text
    assert f"Ratings and the\nanalysis mode are engine options in your GUI.\n{needs}\n\nCode:" in text
    lite = build.readme("1.1", "chessds-chomp-lite", tag, 1.36e9, lite=True)
    assert "CHOMP Lite 1.1" in lite and "DSC-23M" in lite and "DSC-315M" not in lite
    assert "--game-speed rapid" in lite
