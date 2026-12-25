#!/usr/bin/env python3
# Copyright 2026 Albert W. Hamood (ChessDS)
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the offline, ready-to-run ChessDS CHOMP folder and archive for the current host.

Adapted from the standalone builder of the chessds-dsc package (its standalone/build.py, October
2026). It freezes this package alone: the DSC inference code and the fine-tuned BT4's loader are
its subpackages ``chessds_chomp.dsc`` and ``chessds_chomp.bt4``. Run it with the Python environment
to freeze (CPU PyTorch on Linux/Windows; on macOS, LightGBM needs Homebrew's libomp)::

    python standalone/build.py --data-dir /abs/data --stockfish-archive /abs/<sf_18 asset> \
        --dsc-weights-license /abs/LICENSE-weights --output /new/output [--runtime-dir <cache>]
    python standalone/build.py --runtime-only --stockfish-archive /abs/<asset> --output /new/out

It never downloads anything and never overwrites existing output. The data folder must match
standalone/data_manifest.json (data_manifest_lite.json with --lite) exactly, and the Stockfish archive must be the pinned official
sf_18 asset for this platform (standalone/stockfish_assets.json). ``--runtime-only`` freezes and
bundles everything except data, and runs the frozen ``--self-test`` (a proof of the imports);
it makes no archive. The full build writes ``<name>-<version>-<platform>.zip`` (``.tar.gz`` on
Linux) and deletes its scratch bundle folder once the archive is written and hashed.

Layout of the folder::

    chessds-chomp[.exe]  _internal/  data/{networks,models,tables}/  stockfish/  bundle.json
    LICENSE  NOTICE.md  LICENSE-weights-DSC-315M  README.txt  source/  third_party_licenses/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

STANDALONE = Path(__file__).resolve().parent
PACKAGE_ROOT = STANDALONE.parent  # chessds-chomp
PUBLIC = PACKAGE_ROOT.parent  # the folder that holds chessds-chomp
SOURCE_ROOTS = (PACKAGE_ROOT,)
PACKAGES = {"chessds_chomp": PACKAGE_ROOT}  # with its subpackages chessds_chomp.dsc and .bt4
# The snapshot folder is the repository's name, whatever the checkout folder is called (a clone,
# GitHub's source zip of tag v1 = chessds-chomp-1, or public/chessds-chomp).
SNAPSHOT_FOLDER = "chessds-chomp"
DATA_MANIFEST = STANDALONE / "data_manifest.json"
STOCKFISH_PINS = STANDALONE / "stockfish_assets.json"
LIBOMP_LICENSE = STANDALONE / "licenses" / "llvm-openmp-21.1.8-LICENSE.TXT"
VENDORED_LICENSES = STANDALONE / "licenses" / "vendored.json"
# Bytecode and tool caches are never licence material; they embed the builder's own paths.
CACHE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
CACHE_SUFFIXES = {".pyc", ".pyo"}
SCHEMA_VERSION = 1
CHUNK = 1024 * 1024
FILE_MODE = 0o644

sys.path.insert(0, str(STANDALONE))
from names import NAMES, STOCKFISH_ENV  # noqa: E402

# The child exits before freezing or copying data; the builder itself never imports torch.
PROBE = r"""
import importlib.metadata as md
import json, pathlib, platform, re, sys, sysconfig
import chess, lightgbm, numpy, pandas, pyarrow, scipy, safetensors, torch
import chessds_chomp
from chessds_chomp import bt4, dsc, pipeline, stockfish, uci

deps, seen = [], set()
for d in md.distributions():
    name = d.metadata.get("Name") or "unknown"
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    if normalized in seen:
        continue
    seen.add(normalized)
    urls = d.metadata.get_all("Project-URL") or []
    homepage = d.metadata.get("Home-page")
    sources = [u.split(",", 1)[-1].strip() for u in urls
               if any(k in u.split(",", 1)[0].lower() for k in ("source", "code", "repository"))]
    if not sources and homepage:
        sources = [homepage]
    files = []
    for f in d.files or []:
        if any(p.lower().startswith(("license", "licence", "copying", "notice", "copyright"))
               for p in pathlib.PurePosixPath(str(f)).parts):
            path = pathlib.Path(d.locate_file(f))
            if path.is_file():
                files.append({"installed": str(path.resolve()), "relative": str(f)})
    deps.append({"name": name, "version": d.version, "source_urls": sources, "project_urls": urls,
                 "license": d.metadata.get("License-Expression") or d.metadata.get("License"),
                 "license_files": files})
candidates = [pathlib.Path(sys.base_prefix) / "LICENSE.txt", pathlib.Path(sys.base_prefix) / "LICENSE",
              pathlib.Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"]
lib = pathlib.Path(lightgbm.__file__).resolve().parent
print(json.dumps({
    "engine_version": chessds_chomp.__version__,
    "uci_name": uci.ENGINE_NAME,
    "stockfish_env": stockfish.STOCKFISH_ENV,
    "stockfish_name": stockfish.ENGINE_NAME,
    "data_env": pipeline.ENV_DATA_DIR,
    "lightgbm_libs": sorted(str(p) for p in lib.rglob("lib_lightgbm*")),
    "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
               "executable": sys.executable,
               "source_url": "https://www.python.org/downloads/release/python-" + platform.python_version().replace(".", "") + "/",
               "license_candidates": [str(p) for p in candidates]},
    "torch": {"version": torch.__version__, "cuda": torch.version.cuda, "hip": torch.version.hip},
    "dependencies": sorted(deps, key=lambda d: (d["name"].lower(), d["version"])),
    "chess_source": str(pathlib.Path(chess.__file__).resolve().parent)}))
"""


class BuildError(RuntimeError):
    """A failed release precondition; existing output is never replaced."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_abs(value: str | Path | None, label: str, *, directory: bool = False) -> Path:
    path = Path(value).expanduser() if value else Path()
    ok = path.is_dir() if directory else path.is_file()
    if not value or not path.is_absolute() or not ok:
        kind = "directory" if directory else "file"
        raise BuildError(f"{label} must be the full path of an existing {kind}: {value}")
    return path.resolve()


def refuse_existing(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise BuildError(f"refusing to overwrite {path}")


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def copy_file(src: Path, dest: Path, mode: int | None = None) -> None:
    """An exclusive, bounded-memory copy; metadata is retained after the bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as source, dest.open("xb") as target:
        shutil.copyfileobj(source, target, CHUNK)
    shutil.copystat(src, dest)
    if mode is not None:
        os.chmod(dest, mode)


def place_data_file(src: Path, dest: Path) -> str:
    """Large inputs without a second copy where the file system allows it.

    macOS: an APFS clone (independent file, shared blocks). Elsewhere: a hard link to the
    verified input (CI inputs are disposable; the link shares the input's mode), else a copy.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Darwin":
        if subprocess.run(["/bin/cp", "-c", str(src), str(dest)], capture_output=True).returncode == 0:
            os.chmod(dest, FILE_MODE)
            return "clone"
    else:
        try:
            os.link(src, dest)
            os.chmod(dest, FILE_MODE)
            return "hardlink"
        except OSError:
            pass
    if dest.exists():
        dest.unlink()
    copy_file(src, dest, FILE_MODE)
    return "copy"


def host_tag(system: str | None = None, machine: str | None = None) -> str:
    system, machine = system or platform.system(), (machine or platform.machine()).lower()
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}.get(machine)
    os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(system)
    if not os_name or not arch or (system != "Darwin" and arch != "x64"):
        raise BuildError(f"unsupported standalone host: {system} {machine}")
    return f"{os_name}-{arch}"


def child_env() -> dict:
    env = os.environ.copy()
    roots = os.pathsep.join(str(r) for r in SOURCE_ROOTS)
    env["PYTHONPATH"] = roots + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def probe_environment() -> dict:
    result = subprocess.run(
        [sys.executable, "-c", PROBE], env=child_env(), capture_output=True, text=True, timeout=300
    )
    if result.returncode:
        raise BuildError(f"environment probe failed: {result.stderr.strip()[-2000:]}")
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise BuildError("environment probe did not return its JSON contract") from exc


def validate_probe(probe: dict, system: str) -> None:
    if probe["uci_name"] != NAMES["uci"]:
        raise BuildError(f"chessds_chomp.uci.ENGINE_NAME is {probe['uci_name']!r}, not {NAMES['uci']!r}")
    if probe["stockfish_env"] != STOCKFISH_ENV:
        raise BuildError("chessds_chomp.stockfish.STOCKFISH_ENV changed; update standalone/names.py")
    if probe["stockfish_name"] != "Stockfish 18":
        raise BuildError(f"the engine expects {probe['stockfish_name']!r}, not Stockfish 18")
    if system in ("Linux", "Windows") and (probe["torch"].get("cuda") or probe["torch"].get("hip")):
        raise BuildError("Linux/Windows builds require a CPU-only PyTorch installation")
    if not probe["lightgbm_libs"]:
        raise BuildError("LightGBM's native library was not found in the build environment")


PUBLIC_MANIFEST_KEYS = {"schema_version", "files", "file_count", "total_bytes"}
PUBLIC_FILE_KEYS = {"path", "bytes", "sha256"}


def validate_data(data_dir: Path, *, lite: bool = False) -> dict:
    """The data folder must equal the pinned manifest: same files, sizes and SHA-256.

    The manifest ships in source/, so it must hold only public fields (storage keys and source
    folders live in a private record, docs/dsc_release/release_2026_12/ENGINE_DATA_SOURCES.json).
    """
    pin = STANDALONE / "data_manifest_lite.json" if lite else DATA_MANIFEST
    manifest = json.loads(pin.read_text())
    if set(manifest) - PUBLIC_MANIFEST_KEYS or any(set(f) - PUBLIC_FILE_KEYS for f in manifest["files"]):
        raise BuildError("data_manifest.json must hold only path, bytes and sha256 per file")
    expected = {f["path"]: f for f in manifest["files"]}
    actual = {
        p.relative_to(data_dir).as_posix(): p
        for p in sorted(data_dir.rglob("*"))
        if p.is_file() or p.is_symlink()
    }
    if set(actual) != set(expected):
        extra, missing = sorted(set(actual) - set(expected)), sorted(set(expected) - set(actual))
        raise BuildError(f"data folder differs from the manifest: extra {extra}, missing {missing}")
    for rel, path in actual.items():
        if path.is_symlink():
            raise BuildError(f"data files must not be symlinks: {rel}")
        if path.stat().st_size != expected[rel]["bytes"] or sha256(path) != expected[rel]["sha256"]:
            raise BuildError(f"data file does not match the manifest: {rel}")
    return {"manifest_sha256": sha256(pin), "files": len(actual),
            "bytes": manifest["total_bytes"]}


def stockfish_pin(tag: str) -> tuple[dict, dict]:
    pins = json.loads(STOCKFISH_PINS.read_text())
    if tag not in pins["assets"]:
        raise BuildError(f"no pinned Stockfish asset for {tag}")
    return pins, pins["assets"][tag]


BINARY_MEMBER = re.compile(r"^stockfish/stockfish[^/]*$")
NOTICE_MEMBERS = ("Copying.txt", "AUTHORS", "README.md", "CITATION.cff")


def unpack_stockfish(archive: Path, tag: str, dest: Path) -> dict:
    """Verify the official archive and copy its binary, GPL text, authors and src/ into dest."""
    pins, pin = stockfish_pin(tag)
    if archive.name != pin["name"] or archive.stat().st_size != pin["bytes"] or sha256(archive) != pin["sha256"]:
        raise BuildError(f"{archive.name} is not the pinned Stockfish asset for {tag} ({pin['name']})")
    dest.mkdir(parents=True)
    windows = tag.startswith("windows")
    binary_name = "stockfish.exe" if windows else "stockfish"

    def safe(name: str) -> PurePosixPath:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "stockfish":
            raise BuildError(f"unexpected path in the Stockfish archive: {name}")
        return path

    entries = []  # (member name, reader)
    if archive.suffix == ".zip":
        z = zipfile.ZipFile(archive)
        for info in z.infolist():
            if not info.is_dir():
                entries.append((safe(info.filename).as_posix(), lambda i=info: z.open(i)))
    else:
        t = tarfile.open(archive)
        for member in t.getmembers():
            safe(member.name)
            if member.isfile():
                entries.append((member.name, lambda m=member: t.extractfile(m)))
            elif not member.isdir():
                raise BuildError(f"links are not expected in the Stockfish archive: {member.name}")
    names = [n for n, _ in entries]
    binaries = [n for n in names if BINARY_MEMBER.match(n) and not n.endswith((".md", ".txt", ".cff"))]
    if len(binaries) != 1:
        raise BuildError(f"expected one Stockfish binary in {archive.name}, found {binaries}")
    copied = []
    for name, reader in entries:
        rel = PurePosixPath(name).relative_to("stockfish")
        if name == binaries[0]:
            target, mode = dest / binary_name, 0o755
        elif rel.as_posix() in NOTICE_MEMBERS or rel.parts[0] == "src":
            target, mode = dest / Path(*rel.parts), FILE_MODE
        else:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with reader() as source, target.open("xb") as out:
            shutil.copyfileobj(source, out, CHUNK)
        os.chmod(target, mode)
        copied.append(rel.as_posix())
    if "Copying.txt" not in copied or not any(c.startswith("src/") for c in copied):
        raise BuildError("the Stockfish archive lacks Copying.txt or src/")
    binary = dest / binary_name
    (dest / "SOURCE.txt").write_text(
        f"{pins['version']} ({pins['license']}), the official release binary {binaries[0]}\n"
        f"from {pins['download_base']}{pin['name']} (SHA-256 {pin['sha256']}).\n"
        f"Release: {pins['release']}\nSource: {pins['source']}\n"
        f"Source archive: {pins['source_archive']}\n"
        "src/ holds the source files of this release; Copying.txt is its licence. src/ alone does\n"
        "not rebuild the binary: rebuilding needs the full source tree at the Source address above,\n"
        "with its scripts/ folder, and the NNUE network files named in src/evaluate.h (from\n"
        "https://tests.stockfishchess.org/nns), which the binary embeds.\n"
        "ChessDS CHOMP runs it as a separate program over the UCI protocol.\n",
        encoding="utf-8",
    )
    return {"asset": pin["name"], "asset_sha256": pin["sha256"], "member": binaries[0],
            "binary": f"stockfish/{binary_name}", "binary_sha256": sha256(binary),
            "binary_bytes": binary.stat().st_size, "files": len(copied)}


def source_hashes() -> dict:
    paths = [STANDALONE / "engine.py", STANDALONE / "build.py", STANDALONE / "names.py"]
    for package, root in PACKAGES.items():
        paths.append(root / "pyproject.toml")
        paths += sorted((root / package).rglob("*.py"))
    return {str(p.relative_to(PUBLIC)): sha256(p) for p in paths}


def runtime_identity(probe: dict, tag: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "platform": tag,
        "python": {k: probe["python"][k] for k in ("version", "implementation")},
        "dependencies": {d["name"]: d["version"] for d in probe["dependencies"]},
        "torch": probe["torch"],
        "source_sha256": source_hashes(),
        "freezer": f"PyInstaller --onedir --console --name {NAMES['executable']}",
    }


def inventory(directory: Path, *, allow_symlinks: bool = True) -> dict:
    out = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        mode = stat.S_IMODE(path.lstat().st_mode)
        if path.is_symlink():
            if not allow_symlinks:
                raise BuildError(f"Windows archives cannot contain POSIX symlinks: {relative}")
            if not path.resolve().is_relative_to(directory.resolve()) or not path.exists():
                raise BuildError(f"runtime symlink is broken or leaves its folder: {relative}")
            out[relative] = {"symlink": os.readlink(path), "mode": mode}
        elif path.is_file():
            out[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path), "mode": mode}
    return out


def _rpaths(binary: Path) -> list[str]:
    text = subprocess.run(["/usr/bin/otool", "-l", str(binary)], capture_output=True, text=True,
                          check=True).stdout
    lines = text.splitlines()
    return [lines[i + 2].split()[1] for i, line in enumerate(lines)
            if line.strip() == "cmd LC_RPATH" and i + 2 < len(lines)]


def unify_openmp_macos(runtime: Path, libomp: Path) -> dict:
    """Leave exactly one OpenMP runtime file in a frozen macOS folder.

    torch carries its own libomp (torch/lib) and LightGBM is built against Homebrew's; PyInstaller
    collects both (Homebrew's at the top of _internal, where it resolves ``@rpath`` through
    top-level files and symlinks such as libc10.dylib -> torch/lib/libc10.dylib). Two copies in one
    process abort with "OMP: Error #15". From source the engine runs with DYLD_LIBRARY_PATH sending
    both to Homebrew's libomp; the frozen folder does the same without environment variables: one
    real file, Homebrew's libomp, at _internal/libomp.dylib (re-signed ad hoc), and every other
    libomp in the tree replaced by a relative symlink to it. LightGBM's library is not modified.
    """
    internal = runtime / "_internal"
    top = internal / "libomp.dylib"
    lgbm = sorted(internal.rglob("lib_lightgbm.dylib"))
    copies = sorted(p for p in internal.rglob("libomp*.dylib") if p != top)
    if len(lgbm) != 1 or not copies:
        raise BuildError(f"unexpected OpenMP layout: lightgbm {lgbm}, other libomp {copies}")
    before = {
        "files": {p.relative_to(runtime).as_posix(): ("symlink" if p.is_symlink() else sha256(p))
                  for p in [top, *copies] if p.exists() or p.is_symlink()},
        "lightgbm_rpaths": _rpaths(lgbm[0]),
    }
    if top.exists() or top.is_symlink():
        top.unlink()
    copy_file(libomp, top, 0o755)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(top)], check=True, capture_output=True)
    links = []
    for path in copies:
        path.unlink()
        path.symlink_to(os.path.relpath(top, path.parent))
        links.append(f"{path.relative_to(runtime).as_posix()} -> {os.readlink(path)}")
    real = [p for p in internal.rglob("libomp*.dylib") if not p.is_symlink()]
    if real != [top] or any(p.resolve() != top.resolve() for p in internal.rglob("libomp*.dylib")):
        raise BuildError(f"OpenMP runtimes left in the folder: {real}")
    return {"before": before, "libomp_source": str(libomp), "libomp_sha256": sha256(libomp),
            "libomp_in_bundle": top.relative_to(runtime).as_posix(), "symlinks": links,
            "lightgbm_library": lgbm[0].relative_to(runtime).as_posix(),
            "lightgbm_rpaths": _rpaths(lgbm[0])}


def unify_openmp_macos_intel(runtime: Path) -> dict:
    """Intel Macs: one OpenMP runtime, torch's own libiomp5; LightGBM built without OpenMP.

    The torch 2.2.2 wheel for Intel macOS carries Intel's OpenMP runtime (torch/lib/libiomp5.dylib),
    and LightGBM's wheel needs a second runtime (libomp), which Homebrew builds for Intel Macs only
    from source; two runtimes in one process abort with "OMP: Error #15". The Intel build therefore
    installs LightGBM 4.6.0 from its source distribution with USE_OPENMP=OFF (single-threaded; the
    engine scores a few dozen rows per position). This checks that LightGBM links no OpenMP
    runtime and that the folder holds no libomp; torch's files are left as the wheel ships them.
    """
    internal = runtime / "_internal"
    lgbm = sorted(internal.rglob("lib_lightgbm.dylib"))
    iomp = sorted(p for p in internal.rglob("libiomp5.dylib") if not p.is_symlink())
    libomp = sorted(internal.rglob("libomp*.dylib"))
    if len(lgbm) != 1 or not iomp or libomp:
        raise BuildError(f"unexpected OpenMP layout (Intel): lightgbm {lgbm}, libiomp5 {iomp}, libomp {libomp}")
    links = subprocess.run(["/usr/bin/otool", "-L", str(lgbm[0])], check=True, capture_output=True,
                           text=True).stdout
    if re.search(r"lib(i|g)?omp", links.split("\n", 1)[1]):
        raise BuildError(f"LightGBM links an OpenMP runtime; install it with USE_OPENMP=OFF:\n{links}")
    main = [p for p in iomp if p.parent.name == "lib" and p.parent.parent.name == "torch"]
    if len(main) != 1:
        raise BuildError(f"torch/lib/libiomp5.dylib not found: {iomp}")
    return {"runtime": "libiomp5 from the torch wheel", "version": None,
            "lightgbm_openmp": False,
            "libomp_source": "torch wheel: torch/lib/libiomp5.dylib", "libomp_sha256": sha256(main[0]),
            "libomp_in_bundle": main[0].relative_to(runtime).as_posix(),
            "libiomp5_files": {p.relative_to(runtime).as_posix(): sha256(p) for p in iomp},
            "lightgbm_library": lgbm[0].relative_to(runtime).as_posix(), "lightgbm_rpaths": _rpaths(lgbm[0])}


def homebrew_libomp_version(libomp: Path) -> str:
    """Homebrew's libomp resolves to .../Cellar/libomp/<version>/lib/libomp.dylib."""
    parts = libomp.resolve().parts
    if "Cellar" in parts and parts.index("Cellar") + 2 < len(parts):
        return parts[parts.index("Cellar") + 2]
    raise BuildError(f"cannot read libomp's version from {libomp}; pass a Homebrew Cellar path")


def homebrew_libomp(probe: dict, given: str | None) -> Path:
    if given:
        return ensure_abs(given, "--libomp")
    for candidate in ("/opt/homebrew/opt/libomp/lib/libomp.dylib", "/usr/local/opt/libomp/lib/libomp.dylib"):
        if Path(candidate).is_file():
            return Path(candidate).resolve()
    raise BuildError("Homebrew's libomp was not found; install it (brew install libomp) or pass --libomp")


def validate_runtime(directory: Path, identity: dict) -> Path:
    receipt = directory / "runtime_receipt.json"
    runtime = directory / NAMES["executable"]
    if not receipt.is_file() or not runtime.is_dir():
        raise BuildError("runtime reuse requires runtime_receipt.json and the runtime folder")
    record = json.loads(receipt.read_text())
    if record.get("identity") != identity:
        raise BuildError("runtime reuse refused: source or environment identity mismatch")
    if inventory(runtime, allow_symlinks=not identity["platform"].startswith("windows")) != record.get("files"):
        raise BuildError("runtime reuse refused: runtime file hashes or symlinks changed")
    return runtime


def freeze_runtime(directory: Path, identity: dict, probe: dict, libomp: Path | None) -> Path:
    refuse_existing(directory)
    directory.mkdir()
    name = NAMES["executable"]
    with tempfile.TemporaryDirectory(prefix="chessds-chomp-pyinstaller-") as scratch:
        temp = Path(scratch)
        command = [sys.executable, "-m", "PyInstaller", "--onedir", "--console", "--name", name]
        for root in (*SOURCE_ROOTS, STANDALONE):
            command += ["--paths", str(root)]
        for package in PACKAGES:
            command += ["--collect-submodules", package]
        for module in ("pyarrow", "pyarrow.parquet", "lightgbm", "scipy.sparse", "names"):
            command += ["--hidden-import", module]
        command += ["--collect-binaries", "lightgbm", "--collect-data", "lightgbm"]  # VERSION.txt
        for unused in ("pytest", "IPython", "matplotlib", "torchvision", "torchaudio", "tkinter"):
            command += ["--exclude-module", unused]
        command += ["--distpath", str(directory), "--workpath", str(temp / "work"),
                    "--specpath", str(temp), "--clean", str(STANDALONE / "engine.py")]
        subprocess.run(command, env=child_env(), check=True)
    runtime = directory / name
    executable = runtime / (name + (".exe" if identity["platform"].startswith("windows") else ""))
    if not executable.is_file() or not (runtime / "_internal").is_dir():
        raise BuildError("PyInstaller did not produce the expected onedir runtime")
    if identity["platform"] == "macos-x64":
        openmp = unify_openmp_macos_intel(runtime)
    elif identity["platform"].startswith("macos"):
        openmp = unify_openmp_macos(runtime, libomp)
        openmp.update(runtime="libomp from Homebrew", version=homebrew_libomp_version(libomp))
    else:
        openmp = None
    files = inventory(runtime, allow_symlinks=not identity["platform"].startswith("windows"))
    write_json(directory / "runtime_receipt.json",
               {"identity": identity, "files": files, "command": command, "openmp": openmp})
    return runtime


def copy_runtime(runtime: Path, bundle: Path) -> str:
    if platform.system() == "Darwin":
        if subprocess.run(["/bin/cp", "-c", "-R", str(runtime), str(bundle)], capture_output=True).returncode == 0:
            return "clone"
        shutil.rmtree(bundle, ignore_errors=True)
    shutil.copytree(runtime, bundle, symlinks=True)
    return "copy"


def source_snapshot(bundle: Path, probe: dict) -> None:
    source = bundle / "source"
    skip = {"dist", "build", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
    for root in PACKAGES.values():
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if any(p in skip or p.endswith(".egg-info") for p in relative.parts):
                continue
            # .json keeps standalone/data_manifest.json and stockfish_assets.json (the pins)
            # .pgn keeps standalone/benchmark_games.pgn (benchmark.py's default input); .txt in any
            # case keeps the vendored licence texts the builder copies (llvm-openmp's is .TXT).
            if path.is_file() and (path.suffix.lower() in {".py", ".toml", ".md", ".txt", ".json", ".pgn"}
                                   or path.name in {"LICENSE", "NOTICE", "NOTICE.md", "MANIFEST.in"}):
                copy_file(path, source / SNAPSHOT_FOLDER / relative)
    chess = Path(probe["chess_source"])
    for path in sorted(chess.rglob("*.py")):
        copy_file(path, source / "third-party" / "chess" / "chess" / path.relative_to(chess))
    chess_dist = next((d for d in probe["dependencies"] if d["name"].lower() == "chess"), None)
    if not chess_dist or not license_files(chess_dist):
        raise BuildError("the installed chess distribution must provide its GPL licence and source")
    for i, item in enumerate(license_files(chess_dist)):
        copy_file(Path(item["installed"]), source / "third-party" / "chess" / ("LICENSE" if i == 0 else f"LICENSE-{i}"))
    write_json(source / "third-party" / "chess" / "provenance.json",
               {k: chess_dist[k] for k in ("name", "version", "source_urls")})


def is_cache_file(path: str) -> bool:
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    return bool(parts) and (PurePosixPath(parts[-1]).suffix.lower() in CACHE_SUFFIXES
                            or any(p in CACHE_PARTS for p in parts))


def license_files(dist: dict) -> list[dict]:
    """The distribution's installed licence files, without bytecode or cache files."""
    return [f for f in dist["license_files"]
            if not is_cache_file(f["relative"]) and not is_cache_file(Path(f["installed"]).name)]


def text_sha256(path: Path) -> str:
    """SHA-256 with CRLF read as LF: Windows checkouts may convert the vendored texts' line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def vendored_licenses(name: str, version: str, pins: Path = VENDORED_LICENSES) -> tuple[dict | None, list]:
    """Pinned upstream licence texts for a distribution whose wheel carries none (same version only)."""
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    entry = json.loads(pins.read_text(encoding="utf-8"))["distributions"].get(normalized)
    if not entry or entry["version"] != version:
        return None, []
    files = []
    for item in entry["files"]:
        source = pins.parent / item["file"]
        if not source.is_file() or text_sha256(source) != item["sha256"]:
            raise BuildError(f"vendored licence text missing or changed: {source.name}")
        files.append((source, item["installed_as"], item["url"]))
    return entry, files


def collect_licenses(bundle: Path, probe: dict, python_license: Path | None, openmp: dict | None,
                     stockfish: dict) -> None:
    licenses = bundle / "third_party_licenses"
    licenses.mkdir()
    missing = []
    for dist in probe["dependencies"]:
        name = dist["name"].replace("/", "_").replace("\\", "_")
        own = license_files(dist)
        for item in own:
            parts = ["_up_" if p == ".." else p for p in Path(item["relative"]).parts if p not in {"/", "."}]
            copy_file(Path(item["installed"]), licenses / name / Path(*parts))
        if own:
            continue
        entry, vendored = vendored_licenses(dist["name"], dist["version"])
        if not vendored:
            missing.append(f"{dist['name']} {dist['version']}")
            continue
        for source, installed_as, _ in vendored:
            copy_file(source, licenses / name / installed_as, FILE_MODE)
        (licenses / name / "SOURCE.txt").write_text(
            f"The installed {dist['name']} {dist['version']} distribution includes no licence files.\n"
            f"These are the upstream texts of that release ({entry['source']}):\n"
            + "".join(f"{installed_as}: {url}\n" for _, installed_as, url in vendored),
            encoding="utf-8")
    if missing:
        raise BuildError("no licence text for these bundled distributions (add the upstream texts to "
                         f"standalone/licenses/vendored.json): {', '.join(missing)}")
    candidates = [python_license] if python_license else [Path(p) for p in probe["python"]["license_candidates"]]
    found = next((p for p in candidates if p and p.is_file()), None)
    if found is None:
        raise BuildError("Python licence not found; pass --python-license with its full local path")
    copy_file(found, licenses / "Python" / "LICENSE.txt")
    if openmp and openmp.get("runtime") == "libiomp5 from the torch wheel":
        (licenses / "openmp").mkdir()
        (licenses / "openmp" / "SOURCE.txt").write_text(
            "OpenMP runtime: Intel's libiomp5, exactly as shipped inside the PyTorch wheel for Intel macOS,\n"
            "used by PyTorch. LightGBM 4.6.0 here is built from its source distribution without OpenMP.\n"
            f"File: {openmp['libomp_in_bundle']} (SHA-256 {openmp['libomp_sha256']}).\n"
            "It is distributed here as part of PyTorch; see third_party_licenses/torch/.\n",
            encoding="utf-8")
    elif openmp:
        v = openmp["version"]
        license_path = Path(openmp["libomp_source"]).resolve().parents[1] / "LICENSE.TXT"
        if not license_path.is_file() and v == "21.1.8":
            license_path = LIBOMP_LICENSE
        copy_file(license_path, licenses / "libomp" / "LICENSE.TXT")
        (licenses / "libomp" / "SOURCE.txt").write_text(
            f"LLVM OpenMP runtime (libomp) {v} from Homebrew, used by PyTorch and LightGBM.\n"
            f"File: {openmp['libomp_in_bundle']} (SHA-256 {openmp['libomp_sha256']}).\n"
            f"Source: https://github.com/llvm/llvm-project/releases/download/llvmorg-{v}/openmp-{v}.src.tar.xz\n",
            encoding="utf-8")
    copy_file(bundle / "stockfish" / "Copying.txt", licenses / "Stockfish" / "Copying.txt")
    copy_file(bundle / "stockfish" / "SOURCE.txt", licenses / "Stockfish" / "SOURCE.txt")
    metadata = [{k: d[k] for k in ("name", "version", "source_urls", "project_urls", "license")}
                for d in probe["dependencies"]]
    write_json(licenses / "versions_and_sources.json", {
        "python": {k: probe["python"][k] for k in ("version", "implementation", "source_url")},
        "distributions": metadata,
        "stockfish": {k: stockfish[k] for k in ("asset", "asset_sha256", "binary_sha256")},
        "openmp": None if not openmp else {k: openmp.get(k) for k in ("runtime", "version", "libomp_sha256")},
    })


# Floors measured on the release binaries (Apple silicon: Python and libraries built for macOS 26.0;
# Intel: SciPy for macOS 14.0); the x86-64 Stockfish builds are the avx2 assets.
# Linux: built on Ubuntu 22.04 (glibc 2.35); Windows: Python 3.11 on Windows 10 or later. Memory: the
# README's figure (peak 4.4 GB measured). The same requirements as the README's Requirements paragraph.
REQUIREMENTS = {
    "macos-arm64": "This build needs macOS 26 or later and about 4.5 GB of free memory.",
    "macos-x64": "This build needs macOS 14 or later, a CPU with AVX2 and about 4.5 GB of free memory.",
    "linux-x64": (
        "This build needs Linux (x86-64, glibc 2.35 or later), a CPU with AVX2 and about 4.5 GB\n"
        "of free memory."
    ),
    "windows-x64": "This build needs Windows 10 or later, a CPU with AVX2 and about 4.5 GB of free memory.",
}


def readme(version: str, executable: str, tag: str, data_bytes: int | None, *, lite: bool = False) -> str:
    size = f"about {data_bytes / 1e9:.1f} GB of networks, models and tables" if data_bytes else "data"
    dsc = "DSC-23M" if lite else "DSC-315M"
    edition = " Lite" if lite else ""
    text = f"""ChessDS CHOMP{edition} {version} (Chess Human Outcome and Move Prediction) — ready-to-run UCI chess engine

Python, Stockfish 18 and {size} are included. You do not need to install
anything or download more files.

1. Extract the archive into a folder on your computer.
2. Keep the whole folder together, including _internal, data and stockfish.
3. In your chess GUI, choose Add engine (or Manage engines), then select {executable}.
4. In the engine's settings, set GameSpeed to the game's time control: classical (the default),
   rapid or blitz. The setting stays until you change it. If your GUI does not show engine
   options, add --game-speed rapid or --game-speed blitz to the engine's arguments.
5. Start the engine. It reports the most probable human moves and the game-result forecast for
   the given ratings; it plays the move it finds most probable, it does not search for the best.

This build runs on {tag}. It uses your CPU and works without an internet connection. The first
analysis waits while the networks load in the background; later analysis is faster. Ratings and the
analysis mode are engine options in your GUI.
{REQUIREMENTS[tag]}

Code: GPL-3.0-or-later (LICENSE). NOTICE.md lists every bundled component and its licence:
{dsc} weights CC BY 4.0 (LICENSE-weights-{dsc}); Leela BT4, fine-tuned by ChessDS
(BT4_FT_ChessDS_Dec_26), GPL-3.0-or-later; Leela BT4-it332 GPL-3.0; Stockfish 18 GPL-3.0
(stockfish/Copying.txt; its source is in stockfish/src).
Editable source is in source/; third-party notices and versions are in third_party_licenses/.
"""
    if tag.startswith("macos"):
        text += (
            "\nThis macOS build is ad-hoc signed and not notarized, so macOS blocks it until you\n"
            "clear the download quarantine for this folder. Open Terminal and run, with this\n"
            "folder's path:\n"
            "    xattr -dr com.apple.quarantine /path/to/this/folder\n"
            "The first start on a computer waits for macOS to check the bundled libraries.\n"
        )
    elif tag.startswith("windows"):
        text += "\nThis Windows build is unsigned. Windows may require your permission to open it.\n"
    return text


def archive_suffix(tag: str) -> str:
    return ".tar.gz" if tag.startswith("linux-") else ".zip"


def make_archive(bundle: Path, archive: Path, tag: str, max_bytes: int | None) -> dict:
    refuse_existing(archive)
    if tag.startswith("windows-"):
        inventory(bundle, allow_symlinks=False)
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as zipped:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(bundle.parent).as_posix())
    elif tag.startswith("linux-"):
        with tarfile.open(archive, "x:gz", compresslevel=6, dereference=False) as tar:
            tar.add(bundle, arcname=bundle.name)
    elif tag.startswith("macos-"):
        # ditto keeps executable bits, resource forks and PyInstaller's framework symlinks; the
        # finished file is linked into place (no second copy) and the temporary name removed.
        temporary = archive.with_name(archive.name + ".partial")
        refuse_existing(temporary)
        subprocess.run(["/usr/bin/ditto", "-c", "-k", "--sequesterRsrc", "--keepParent",
                        str(bundle), str(temporary)], check=True)
        os.link(temporary, archive)
        temporary.unlink()
    else:
        raise BuildError(f"unknown archive platform: {tag}")
    size = archive.stat().st_size
    if max_bytes and size >= max_bytes:
        raise BuildError(f"archive is {size} bytes, at least the {max_bytes}-byte limit")
    return {"file": archive.name, "bytes": size, "sha256": sha256(archive)}


def run_self_test(executable: Path) -> dict:
    result = subprocess.run([str(executable), "--self-test"], capture_output=True, text=True,
                            timeout=900, cwd=tempfile.gettempdir())
    try:
        report = json.loads(result.stdout)
    except ValueError:
        report = {"stdout": result.stdout[-4000:]}
    report.update(returncode=result.returncode, stderr_tail=result.stderr[-4000:])
    if result.returncode != 0 or not report.get("pass"):
        raise BuildError(f"frozen self-test failed: {json.dumps(report)[:3000]}")
    return report


def build(args: argparse.Namespace) -> Path:
    output = Path(args.output).expanduser().absolute()
    if output.resolve().is_relative_to(PUBLIC.resolve()):
        raise BuildError("--output must be outside the package source trees")
    refuse_existing(output)
    stockfish_archive = ensure_abs(args.stockfish_archive, "--stockfish-archive")
    data_dir = None if args.runtime_only else ensure_abs(args.data_dir, "--data-dir", directory=True)
    weights_license = None if args.runtime_only else ensure_abs(args.dsc_weights_license, "--dsc-weights-license")
    python_license = ensure_abs(args.python_license, "--python-license") if args.python_license else None
    system, tag = platform.system(), host_tag()
    stockfish_pin(tag)
    probe = probe_environment()
    validate_probe(probe, system)
    libomp = homebrew_libomp(probe, args.libomp) if system == "Darwin" and tag != "macos-x64" else None
    data_record = validate_data(data_dir, lite=args.lite) if data_dir else None
    identity = runtime_identity(probe, tag)
    runtime = validate_runtime(Path(args.runtime_dir).resolve(), identity) if args.runtime_dir else None
    output.mkdir(parents=True, exist_ok=False)
    if runtime is None:
        runtime = freeze_runtime(output / "runtime", identity, probe, libomp)
    openmp = json.loads((runtime.parent / "runtime_receipt.json").read_text()).get("openmp")
    version = probe["engine_version"]
    suffix = "-runtime-only" if args.runtime_only else ""
    edition = "lite" if args.lite else "standard"
    stem = NAMES["executable"] + ("-lite" if args.lite else "")
    bundle = output / f"{stem}-{version}-{tag}{suffix}"
    runtime_copy = copy_runtime(runtime, bundle)
    executable = bundle / (NAMES["executable"] + (".exe" if system == "Windows" else ""))
    if args.lite:
        executable = executable.rename(bundle / (stem + executable.suffix))
    stockfish = unpack_stockfish(stockfish_archive, tag, bundle / "stockfish")
    placements = {}
    if data_dir:
        for path in sorted(data_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(data_dir)
                placements[rel.as_posix()] = place_data_file(path, bundle / "data" / rel)
    contract = {
        "schema_version": SCHEMA_VERSION, "name": NAMES["uci"] + (" Lite" if args.lite else ""),
        "edition": edition, "executable": executable.name,
        "engine_version": version, "platform": tag, "runtime_only": bool(args.runtime_only),
        "data": None if args.runtime_only else "data",
        "data_manifest_sha256": data_record["manifest_sha256"] if data_record else None,
        "stockfish": stockfish["binary"], "stockfish_sha256": stockfish["binary_sha256"],
    }
    write_json(bundle / "bundle.json", contract)
    copy_file(PACKAGE_ROOT / "LICENSE", bundle / "LICENSE")
    copy_file(PACKAGE_ROOT / "NOTICE.md", bundle / "NOTICE.md")
    if weights_license:
        copy_file(weights_license, bundle / ("LICENSE-weights-DSC-23M" if args.lite else "LICENSE-weights-DSC-315M"))
    source_snapshot(bundle, probe)
    collect_licenses(bundle, probe, python_license, openmp, stockfish)
    with (bundle / "README.txt").open("x", encoding="utf-8") as stream:
        stream.write(readme(version, executable.name, tag, data_record["bytes"] if data_record else None,
                            lite=args.lite))
    self_test = run_self_test(executable)
    files = inventory(bundle, allow_symlinks=system != "Windows")
    archived = None
    if not args.runtime_only:
        archived = make_archive(bundle, output / (bundle.name + archive_suffix(tag)), tag,
                                args.max_archive_bytes)
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10
        "status": "local candidate; not published",
        "bundle": bundle.name, "contract": contract, "archive": archived,
        "runtime_only": bool(args.runtime_only), "files": files, "runtime_identity": identity,
        "runtime_reused_from": str(runtime.parent) if args.runtime_dir else None,
        "runtime_copy": runtime_copy, "data": data_record, "data_placement": placements,
        "stockfish": stockfish, "openmp": openmp, "self_test": self_test,
        "signing": "ad-hoc; not notarized" if system == "Darwin" else "unsigned",
        "python": probe["python"],
        "dependencies": [{k: d[k] for k in ("name", "version", "source_urls")} for d in probe["dependencies"]],
    }
    write_json(output / "build_receipt.json", receipt)
    if archived and not args.keep_bundle:
        shutil.rmtree(bundle)  # the archive holds the same files; verify.py extracts it afresh
    print(f"Built: {output / archived['file'] if archived else bundle}\nReceipt: {output / 'build_receipt.json'}",
          flush=True)
    return bundle


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", help="the pinned data folder (networks/, models/, tables/)")
    p.add_argument("--stockfish-archive", required=True, help="the pinned official sf_18 asset")
    p.add_argument("--dsc-weights-license", help="CC BY 4.0 text for the DSC weights")
    p.add_argument("--lite", action="store_true", help="build CHOMP Lite with DSC-23M and packed Leela weights")
    p.add_argument("--output", required=True, help="new output directory (must not exist)")
    p.add_argument("--runtime-dir", help="existing runtime cache (runtime/ of an earlier output)")
    p.add_argument("--runtime-only", action="store_true", help="no data, no archive: prove the runtime")
    p.add_argument("--libomp", help="macOS: Homebrew's libomp.dylib (found automatically)")
    p.add_argument("--python-license", help="full path to Python's licence when the install omits it")
    p.add_argument("--max-archive-bytes", type=int, default=None)
    p.add_argument("--keep-bundle", action="store_true", help="keep the scratch folder after archiving")
    return p


def main() -> None:
    args = parser().parse_args()
    if not args.runtime_only and not (args.data_dir and args.dsc_weights_license):
        parser().error("a full build needs --data-dir and --dsc-weights-license")
    try:
        build(args)
    except (BuildError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Build refused: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
