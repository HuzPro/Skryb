"""Assemble the installer payload and compile it with Inno Setup.

The installer ships one whole version of Skryb: a standalone CPython runtime
with every package it needs (``installer/packages.txt``) and Skryb itself in
it, compiled and ready to start. Setup only has to unpack it. PyTorch is not
in it: the few models that run on it bring it along
(``skryb/transcription/pytorch_files.py``).

This module owns the build side: staging that payload and invoking ISCC.
The Inno Setup defines, the ISCC argument vector, the launcher shim, and
the runtime NOTICE are pure functions (unit-tested); copying files and
running subprocesses are thin, separately-named steps.
"""

import base64
import csv
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from release import APP_NAME
from release.app_exe import CONSOLE_EXE, HOST_DLL, build_host, build_programs, check_they_run
from release.errors import InstallerBuildError
from skryb.core.installed_versions import LEFT_BY_SETUPS_UP_TO_035, PROGRAMS, PYTHON_UP_TO_035


# The packages of an installed Skryb with the SHA-256 of each file, from scripts/list_packages.py.
_PACKAGES = Path("installer") / "packages.txt"

# Where ISCC is usually installed, searched when no path is given. Covers
# the standard machine install and the per-user winget install.
_ISCC_DEFAULT_LOCATIONS = (
    r"%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe",
    r"%ProgramFiles%\Inno Setup 6\ISCC.exe",
    r"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe",
)

# The settings window (Tauri) as scripts\build_ui.ps1 leaves it, and where it
# sits in the wheel: an installed Skryb.exe loads it from ui-bin/ to be the
# window (native/host/skryb.c), and skryb.ui.launcher looks for it there.
_UI_SHELL_BUILD = Path("ui") / "src-tauri" / "target" / "release" / "skryb_ui.dll"
_UI_SHELL_IN_WHEEL = "skryb/ui-bin/skryb_ui.dll"

# The native engines (Qwen3-ASR, Parakeet) as their build.sh leaves them, and
# where skryb.transcription.native_engine_dll looks for them when installed.
# native/cuda/build.py puts each one's NVIDIA build beside it (qasr_cuda.dll).
_NATIVE_ENGINE_BUILD = Path("native") / "engine" / "build" / "qasr.dll"
_NATIVE_ENGINE_IN_WHEEL = "skryb/transcription/qasr.dll"
_NATIVE_PARAKEET_BUILD = Path("native") / "parakeet" / "build" / "npk.dll"
_NATIVE_PARAKEET_IN_WHEEL = "skryb/transcription/npk.dll"
_NATIVE_DIARIZER_BUILD = Path("native") / "diar" / "build" / "nd.dll"
_NATIVE_DIARIZER_IN_WHEEL = "skryb/transcription/nd.dll"
# The NPU engine's CPU decoder, from native/tdt/build.py. Plain C, so there is no NVIDIA build of it.
_NATIVE_TDT_BUILD = Path("native") / "tdt" / "build" / "tdt_cpu.dll"
_NATIVE_TDT_IN_WHEEL = "skryb/transcription/tdt_cpu.dll"
# The engines for PCs without a GPU, from native/cpu/build.py: one build per instruction set, for Parakeet and Cohere one more.
_NATIVE_CPU_BUILDS = tuple(
    Path("native") / "cpu" / "build" / f"{name}.dll" for name in (
        "npk_cpu_sse41", "ct_cpu_sse41",
        *(f"{engine}_cpu_{instructions}" for engine in ("npk", "qasr", "nd", "ct") for instructions in ("avx2", "avxvnni", "avx512")),
    )
)


def iss_defines(version: str, payload_dir: Path) -> dict[str, str]:
    """Build the ``/D`` defines the ``.iss`` script reads."""
    return {
        "AppVersion": version, "PayloadDir": str(payload_dir), "NeededMB": str(_room_needed_mb(payload_dir)),
        "LeftUpTo035": _names(LEFT_BY_SETUPS_UP_TO_035), "PythonUpTo035": _names(f"{PROGRAMS}/{name}" for name in PYTHON_UP_TO_035),
    }


def _names(paths: Iterable[str]) -> str:
    return ",".join(paths).replace("/", "\\")


def _room_needed_mb(payload_dir: Path) -> int:
    """What Setup unpacks, in whole blocks as a disk counts it, and a tenth more for what Setup and Skryb write besides."""
    block = 4096
    blocks = sum(-(-path.stat().st_size // block) for path in payload_dir.rglob("*") if path.is_file())
    return -(-blocks * block * 11 // 10_000_000)


def build_iscc_args(
    iss_path: Path,
    output_dir: Path,
    output_basename: str,
    defines: dict[str, str],
) -> list[str]:
    """Build the ISCC argument vector (everything after ``ISCC.exe``)."""
    args = [f"/D{name}={value}" for name, value in defines.items()]
    args.append(f"/O{output_dir}")
    args.append(f"/F{output_basename}")
    args.append(str(iss_path))
    return args


def cmd_shim_text() -> str:
    """Return the ``skryb.cmd`` launcher placed on the user's PATH.

    It runs Skryb's own console program, so a Skryb started from a terminal is listed as "Skryb"
    too. pip's ``Scripts/skryb.exe`` would run it in a child ``python.exe``.
    """
    return "\r\n".join(
        [
            "@echo off",
            rf'"%~dp0..\python\{CONSOLE_EXE}" %*',
            "",
        ]
    )


def notice_text(version: str) -> str:
    """Return NOTICE.txt describing the bundled runtime and licensing."""
    return "\n".join(
        [
            f"{APP_NAME} {version} - Notices",
            "",
            "This application bundles a copy of the CPython runtime,",
            "distributed under the Python Software Foundation License. That",
            "license and the licenses of the components inside the CPython",
            "distribution are in PYTHON-LICENSE.txt.",
            "",
            "It also bundles the Python packages it needs. Each package's",
            "license is recorded in its .dist-info folder under",
            "Lib\\site-packages, and THIRD-PARTY-NOTICES.txt reproduces them",
            "all. libsndfile, inside the soundfile package, is under the LGPL:",
            "it is the file libsndfile_x64.dll in Lib\\site-packages\\",
            "_soundfile_data and can be replaced by another build of it.",
            "",
            "PyTorch, for the few models that need it, is downloaded with",
            "them from its makers and is not redistributed by this installer.",
            "",
            f"{APP_NAME} is open source, licensed under the Apache License,",
            "Version 2.0; see LICENSE.txt. Copyright 2026 Huzaifa Tatari.",
            "",
        ]
    )


# --- payload staging and compilation (I/O) -------------------------------


def stage_payload(
    repo_root: Path,
    payload_dir: Path,
    python_dir: Path,
    version: str,
    *,
    wheel_cache: Path | None = None,
) -> None:
    """Stage everything the installer ships: one version of Skryb as Setup unpacks it, and the launcher."""
    _require_standalone_runtime(python_dir)
    _reset_dir(payload_dir)
    folder = payload_dir / "version"
    shutil.copytree(python_dir, folder)
    _install_packages(folder / "python.exe", repo_root, wheel_cache=wheel_cache)
    _build_native_binaries(repo_root, folder, version)
    _drop_what_nothing_uses(folder)
    bundle_stdlib_zip(folder)
    bundle_site_packages_zip(folder)
    _write_licences(repo_root, folder, version)
    _compile_packages(folder / "python.exe", repo_root)
    _see_it_start(payload_dir, folder)
    _write_text(payload_dir / "bin" / "skryb.cmd", cmd_shim_text())


def clone_payload_for_version(
    repo_root: Path,
    source_payload_dir: Path,
    target_payload_dir: Path,
    python_dir: Path,
    version: str,
) -> None:
    """Hardlink-clone a staged payload and replace only the files that carry the release version."""
    _hardlink_tree(source_payload_dir, target_payload_dir)
    folder = target_payload_dir / "version"
    (folder / HOST_DLL).unlink(missing_ok=True)
    build_host(repo_root, folder, version, python_headers_dir=python_dir)
    (folder / "NOTICE.txt").unlink(missing_ok=True)
    _write_text(folder / "NOTICE.txt", notice_text(version))
    _rewrite_skryb_dist_info(folder / "Lib" / "site-packages", version)
    (folder / "Lib" / "site-packages" / "skryb" / "modules.bin").unlink(missing_ok=True)
    _run_in(folder / "python.exe", repo_root, "-I", str(repo_root / "release" / "startup_file.py"))
    _see_it_start(target_payload_dir, folder)


def _build_native_binaries(repo_root: Path, folder: Path, version: str) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        programs = pool.submit(build_programs, repo_root, folder, folder / "programs")
        host = pool.submit(build_host, repo_root, folder, version)
        programs.result()
        host.result()


def compile_installer(
    iss_path: Path,
    payload_dir: Path,
    version: str,
    output_dir: Path,
    iscc_path: Path,
    *,
    fast_compression: bool = False,
) -> Path:
    """Compile the installer with ISCC; return the produced setup .exe."""
    output_basename = f"{APP_NAME}-Setup-{version}"
    defines = iss_defines(version, payload_dir)
    if fast_compression:
        defines = {**defines, "Compression": "lzma2/fast", "SolidCompression": "no"}
    args = build_iscc_args(iss_path, output_dir, output_basename, defines)
    subprocess.run([str(iscc_path), *args], check=True, cwd=str(payload_dir.parent))
    return output_dir / f"{output_basename}.exe"


def locate_iscc(explicit: str) -> Path:
    """Find the Inno Setup compiler, preferring an explicit path."""
    if explicit.strip():
        return _require_existing(Path(explicit.strip()))
    discovered = shutil.which("ISCC")
    if discovered:
        return Path(discovered)
    for candidate in _ISCC_DEFAULT_LOCATIONS:
        expanded = Path(os.path.expandvars(candidate))
        if expanded.exists():
            return expanded
    raise InstallerBuildError(
        "Inno Setup compiler (ISCC.exe) not found; install Inno Setup 6 or "
        "pass --iscc with its path"
    )


def _require_existing(path: Path) -> Path:
    if not path.exists():
        raise InstallerBuildError(f"ISCC not found at {path}")
    return path


def _install_packages(
    python_exe: Path,
    repo_root: Path,
    *,
    wheel_cache: Path | None = None,
) -> None:
    """Into the copy of the runtime that ships: only the listed files, and Skryb's wheel."""
    uv = _uv_executable()
    subprocess.run(
        _install_requirements_command(python_exe, repo_root / _PACKAGES, uv=uv, wheel_cache=wheel_cache),
        check=True,
    )
    with tempfile.TemporaryDirectory() as scratch:
        wheel = _build_app_wheel(python_exe, repo_root, Path(scratch), uv=uv, wheel_cache=wheel_cache)
        subprocess.run(_install_wheel_command(python_exe, wheel, uv=uv), check=True)


def _uv_executable() -> str | None:
    return shutil.which("uv")


def _install_requirements_command(
    python_exe: Path,
    packages_file: Path,
    *,
    uv: str | None,
    wheel_cache: Path | None,
) -> list[str]:
    if uv:
        command = [
            uv, "pip", "install",
            "--python", str(python_exe),
            "--no-python-downloads",
            "--no-deps",
            "--no-compile-bytecode",
            "--link-mode", "copy",
            "--no-config",
            "--require-hashes",
            "--only-binary", ":all:",
        ]
        if wheel_cache is not None:
            command.extend(["--cache-dir", str(wheel_cache)])
        command.extend(["-r", str(packages_file)])
        return command
    command = [
        str(python_exe), "-m", "pip", "install",
        "--isolated", "--no-deps", "--no-compile", "--no-warn-script-location",
    ]
    if wheel_cache is not None:
        command.extend(["--cache-dir", str(wheel_cache)])
    command.extend(["--require-hashes", "--only-binary", ":all:", "-r", str(packages_file)])
    return command


def _build_wheel_command(
    python_exe: Path,
    source: Path,
    out_dir: Path,
    *,
    uv: str | None,
    wheel_cache: Path | None,
) -> list[str]:
    if uv:
        command = [
            uv, "build", "--wheel",
            "--python", str(python_exe),
            "--no-python-downloads",
            "--no-config",
            "--no-create-gitignore",
        ]
        if wheel_cache is not None:
            command.extend(["--cache-dir", str(wheel_cache)])
        command.extend(["--out-dir", str(out_dir), str(source)])
        return command
    command = [str(python_exe), "-m", "pip", "wheel", "--isolated", "--no-deps"]
    if wheel_cache is not None:
        command.extend(["--cache-dir", str(wheel_cache)])
    command.extend(["-w", str(out_dir), str(source)])
    return command


def _install_wheel_command(python_exe: Path, wheel: Path, *, uv: str | None) -> list[str]:
    if uv:
        return [
            uv, "pip", "install",
            "--python", str(python_exe),
            "--no-python-downloads",
            "--no-deps",
            "--no-compile-bytecode",
            "--link-mode", "copy",
            "--no-config",
            "--no-index",
            "--no-cache",
            str(wheel),
        ]
    return [
        str(python_exe), "-m", "pip", "install",
        "--isolated", "--no-deps", "--no-compile", "--no-warn-script-location",
        "--no-index", str(wheel),
    ]


def _build_app_wheel(
    python_exe: Path,
    repo_root: Path,
    scratch: Path,
    *,
    uv: str | None = None,
    wheel_cache: Path | None = None,
) -> Path:
    source = _stage_wheel_source(repo_root, scratch)
    subprocess.run(
        _build_wheel_command(python_exe, source, scratch, uv=uv, wheel_cache=wheel_cache),
        check=True,
    )
    wheels = list(scratch.glob("*.whl"))
    if len(wheels) != 1:
        raise InstallerBuildError(f"expected exactly one app wheel in {scratch}, found {len(wheels)}")
    _require_built_files_in_wheel(wheels[0])
    return wheels[0]


def _require_built_files_in_wheel(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    native = (_NATIVE_ENGINE_IN_WHEEL, _NATIVE_PARAKEET_IN_WHEEL, _NATIVE_DIARIZER_IN_WHEEL)
    for member in (
        _UI_SHELL_IN_WHEEL, *native, *(dll.replace(".dll", "_cuda.dll") for dll in native), _NATIVE_TDT_IN_WHEEL,
        *(f"skryb/transcription/{build.name}" for build in _NATIVE_CPU_BUILDS),
    ):
        if member not in names:
            raise InstallerBuildError(
                f"{wheel.name} is missing {member}; check "
                f"[tool.setuptools.package-data] in pyproject.toml"
            )


def _stage_wheel_source(repo_root: Path, scratch: Path) -> Path:
    # Build from a clean copy of just the project metadata and package, so
    # an in-repo venv or a stale build/ directory cannot pollute the wheel
    # (setuptools' scratch dir is also "build/") or slow the build down.
    # LICENSE.txt and NOTICE are declared in `license-files`, so setuptools
    # requires them next to pyproject.toml and embeds them in the wheel.
    source = scratch / "src"
    source.mkdir()
    for metadata_file in ("pyproject.toml", "LICENSE.txt", "NOTICE"):
        shutil.copyfile(repo_root / metadata_file, source / metadata_file)
    shutil.copytree(
        repo_root / "skryb",
        source / "skryb",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    _copy_ui_shell(repo_root, source / "skryb" / "ui-bin")
    _copy_native_engine(repo_root, source / "skryb" / "transcription")
    return source


def _copy_ui_shell(repo_root: Path, destination: Path) -> None:
    built = repo_root / _UI_SHELL_BUILD
    if not built.exists():
        raise InstallerBuildError(
            f"the settings window is not built ({built} is missing); "
            f"run scripts\\build_ui.ps1 first"
        )
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, destination / built.name)


def _copy_native_engine(repo_root: Path, destination: Path) -> None:
    for name, build in (
        ("Qwen3-ASR", _NATIVE_ENGINE_BUILD),
        ("Parakeet", _NATIVE_PARAKEET_BUILD),
        ("diarizer", _NATIVE_DIARIZER_BUILD),
    ):
        for built, script in (
            (repo_root / build, f"{build.parent.parent.as_posix()}/build.sh"),
            (repo_root / build.with_name(f"{build.stem}_cuda.dll"), "native/cuda/build.py"),
        ):
            if not built.exists():
                raise InstallerBuildError(
                    f"the native {name} engine is not built ({built} is missing); run {script} first"
                )
            shutil.copyfile(built, destination / built.name)
    decoder = repo_root / _NATIVE_TDT_BUILD
    if not decoder.exists():
        raise InstallerBuildError(f"the NPU engine's CPU decoder is not built ({decoder} is missing); run native/tdt/build.py first")
    shutil.copyfile(decoder, destination / decoder.name)
    for built in (repo_root / build for build in _NATIVE_CPU_BUILDS):
        if not built.exists():
            raise InstallerBuildError(f"a processor engine is not built ({built} is missing); run native/cpu/build.py first")
        shutil.copyfile(built, destination / built.name)


def _require_standalone_runtime(python_dir: Path) -> None:
    # A standalone CPython has python.exe AND Lib/ at its root; a virtualenv
    # (or its Scripts folder) has python.exe but no sibling Lib/, so this
    # rejects the common mistake of pointing --python-dir at a venv.
    if not (python_dir / "python.exe").exists() or not (python_dir / "Lib").is_dir():
        raise InstallerBuildError(
            f"--python-dir must point at a standalone CPython 3.12 runtime "
            f"(a folder containing python.exe and Lib\\), not a virtualenv or "
            f"its Scripts folder. Got: {python_dir}. Download one from "
            f"https://github.com/astral-sh/python-build-standalone (the "
            f"install_only Windows x86_64 build)."
        )


# Stdlib trees kept loose on disk because they hold non-Python data, wheels,
# launcher binaries, or third-party packages.
_KEEP_LOOSE_STDLIB_DIRS = frozenset({
    "site-packages",
    "ensurepip",
    "venv",
    "tkinter",
    "idlelib",
    "turtledemo",
    "lib2to3",
    "pydoc_data",
    "test",
    "__pycache__",
})

# What nobody can reach from Skryb. Of CPython: its C headers and link libraries (skryb_host.dll is built with them before
# they go), its editor, demos, tests and pip. Of the packages: their tests, type stubs, NumPy's Fortran/C build tools,
# and all but one of the models inside silero-vad.
_UNUSED = (
    "include", "libs", "Scripts",
    "Lib/ensurepip", "Lib/idlelib", "Lib/lib2to3", "Lib/pydoc_data", "Lib/test", "Lib/turtledemo", "Lib/venv",
    "DLLs/_test*.pyd", "DLLs/_ctypes_test.pyd",
    "tcl/nmake", "tcl/tix*", "tcl/*.lib", "tcl/*.sh", "tcl/tk8.6/demos",
    "Lib/site-packages/pip", "Lib/site-packages/pip-*", "Lib/site-packages/README.txt",
    "Lib/site-packages/**/tests", "Lib/site-packages/**/*.lib", "Lib/site-packages/**/*.pdb",
    "Lib/site-packages/**/*.pyi",
    "Lib/site-packages/numpy/f2py", "Lib/site-packages/numpy/_core/include", "Lib/site-packages/numpy/doc",
    "Lib/site-packages/silero_vad/data/*.onnx", "Lib/site-packages/silero_vad/data/*.safetensors",
)

# Third-party trees kept loose even if they look pure-Python: Skryb itself, certifi's CA bundle,
# and comtypes (which writes generated wrappers under comtypes/gen at runtime).
_KEEP_LOOSE_SITE_PACKAGES = frozenset({
    "skryb",
    "certifi",
    "comtypes",
})
_PURE_PYTHON_SUFFIXES = frozenset({".py", ".pyc", ".pyi"})
_PURE_PYTHON_NAMES = frozenset({"py.typed"})
_SITE_PACKAGES_ZIP = "_packages.zip"
_SITE_PACKAGES_PTH = "_packages.pth"

_PACK_SITE_PACKAGES_SCRIPT = (
    "from concurrent.futures import ThreadPoolExecutor\n"
    "import pathlib, py_compile, sys, zipfile\n"
    "site_dir = pathlib.Path(sys.argv[1])\n"
    "zip_path = pathlib.Path(sys.argv[2])\n"
    "tmp_pyc = pathlib.Path(sys.argv[3])\n"
    "targets = sys.argv[4:]\n"
    "py_files = []\n"
    "for name in sorted(targets):\n"
    "    entry = site_dir / name\n"
    "    if entry.is_file():\n"
    "        py_files.append((entry, entry.relative_to(site_dir)))\n"
    "    elif entry.is_dir():\n"
    "        for p in sorted(entry.rglob('*.py')):\n"
    "            if '__pycache__' not in p.relative_to(site_dir).parts:\n"
    "                py_files.append((p, p.relative_to(site_dir)))\n"
    "for _, rel in py_files:\n"
    "    (tmp_pyc / rel.parent).mkdir(parents=True, exist_ok=True)\n"
    "def compile_one(item):\n"
    "    src, rel = item\n"
    "    cfile = tmp_pyc / rel.with_suffix('.pyc')\n"
    "    py_compile.compile(str(src), cfile=str(cfile), dfile=rel.as_posix(), doraise=True)\n"
    "    return rel.with_suffix('.pyc').as_posix(), cfile.read_bytes()\n"
    "with ThreadPoolExecutor() as pool:\n"
    "    compiled = list(pool.map(compile_one, py_files))\n"
    "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:\n"
    "    for arcname, data in compiled:\n"
    "        zf.writestr(zipfile.ZipInfo(arcname), data)\n"
)

_PACK_STDLIB_SCRIPT = (
    "from concurrent.futures import ThreadPoolExecutor\n"
    "import pathlib, py_compile, sys, zipfile\n"
    "lib_dir = pathlib.Path(sys.argv[1])\n"
    "zip_path = pathlib.Path(sys.argv[2])\n"
    "tmp_pyc = pathlib.Path(sys.argv[3])\n"
    "keep = set(sys.argv[4:])\n"
    "py_files = [\n"
    "    (p, p.relative_to(lib_dir))\n"
    "    for p in sorted(lib_dir.rglob('*.py'))\n"
    "    if p.relative_to(lib_dir).parts[0] not in keep\n"
    "]\n"
    "for _, rel in py_files:\n"
    "    (tmp_pyc / rel.parent).mkdir(parents=True, exist_ok=True)\n"
    "def compile_one(item):\n"
    "    src, rel = item\n"
    "    cfile = tmp_pyc / rel.with_suffix('.pyc')\n"
    "    py_compile.compile(str(src), cfile=str(cfile), dfile=rel.as_posix(), doraise=True)\n"
    "    return rel.with_suffix('.pyc').as_posix(), cfile.read_bytes()\n"
    "with ThreadPoolExecutor() as pool:\n"
    "    compiled = list(pool.map(compile_one, py_files))\n"
    "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:\n"
    "    for arcname, data in compiled:\n"
    # Not zf.write: it stores when the file was compiled, so no two builds would be the same.
    "        zf.writestr(zipfile.ZipInfo(arcname), data)\n"
)


def stdlib_zip_name(python_dir: Path) -> str:
    """The zip name CPython searches first on ``sys.path`` (e.g. ``python312.zip``)."""
    for dll in sorted(python_dir.glob("python3*.dll")):
        if re.fullmatch(r"python3\d+", dll.stem.lower()):
            return f"{dll.stem.lower()}.zip"
    return f"python{sys.version_info.major}{sys.version_info.minor}.zip"


def bundle_stdlib_zip(python_dir: Path, *, compiler_exe: Path | None = None) -> Path:
    """Pack pure-Python stdlib bytecode into ``pythonXY.zip`` to slash Defender file opens."""
    lib_dir = python_dir / "Lib"
    zip_path = python_dir / stdlib_zip_name(python_dir)
    interpreter = compiler_exe or (python_dir / "python.exe")
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [
                str(interpreter),
                "-c",
                _PACK_STDLIB_SCRIPT,
                str(lib_dir),
                str(zip_path),
                scratch,
                *sorted(_KEEP_LOOSE_STDLIB_DIRS),
            ],
            check=True,
        )
    _prune_packed_stdlib_files(lib_dir)
    return zip_path


def bundle_site_packages_zip(python_dir: Path, *, compiler_exe: Path | None = None) -> Path | None:
    """Pack pure-Python third-party packages into ``_packages.zip`` + ``_packages.pth``.

    Only packages containing exclusively Python sources/stubs (no DLLs, ``.pyd`` extensions,
    or runtime data files) are packed; ``.dist-info`` metadata stays loose for licenses and
    ``importlib.metadata``.
    """
    site_dir = python_dir / "Lib" / "site-packages"
    if not site_dir.is_dir():
        return None
    targets = _packable_site_package_entries(site_dir)
    if not targets:
        return None
    zip_path = site_dir / _SITE_PACKAGES_ZIP
    interpreter = compiler_exe or (python_dir / "python.exe")
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [
                str(interpreter),
                "-c",
                _PACK_SITE_PACKAGES_SCRIPT,
                str(site_dir),
                str(zip_path),
                scratch,
                *targets,
            ],
            check=True,
        )
    _write_text(site_dir / _SITE_PACKAGES_PTH, f"{_SITE_PACKAGES_ZIP}\n")
    _prune_packed_site_packages(site_dir, targets)
    return zip_path


def _packable_site_package_entries(site_dir: Path) -> list[str]:
    entries: list[str] = []
    for entry in sorted(site_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if (
            name in _KEEP_LOOSE_SITE_PACKAGES
            or name.startswith(("_", "."))
            or name.endswith((".dist-info", ".egg-info", ".pth"))
        ):
            continue
        if entry.is_file():
            if entry.suffix == ".py" and not _has_companion_data_dir(site_dir, entry.stem):
                entries.append(name)
        elif entry.is_dir() and _is_pure_python_tree(entry):
            entries.append(name)
    return entries


def _has_companion_data_dir(site_dir: Path, stem: str) -> bool:
    """Single-file wrappers like ``soundfile.py`` look up ``_<name>_data`` relative to ``__file__``."""
    return (site_dir / f"_{stem}_data").is_dir()


def _is_pure_python_tree(package_dir: Path) -> bool:
    has_py = False
    for root, dirs, files in os.walk(package_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for filename in files:
            path = Path(root) / filename
            if path.suffix == ".py":
                has_py = True
            elif path.suffix not in _PURE_PYTHON_SUFFIXES and filename not in _PURE_PYTHON_NAMES:
                return False
    return has_py


def _prune_packed_site_packages(site_dir: Path, targets: Iterable[str]) -> None:
    pycache = site_dir / "__pycache__"
    for name in targets:
        target = site_dir / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink(missing_ok=True)
            if pycache.is_dir():
                for cached in pycache.glob(f"{target.stem}.*.pyc"):
                    cached.unlink(missing_ok=True)


def _prune_packed_stdlib_files(lib_dir: Path) -> None:
    for path in list(lib_dir.rglob("*.py")):
        if path.relative_to(lib_dir).parts[0] in _KEEP_LOOSE_STDLIB_DIRS:
            continue
        path.unlink(missing_ok=True)
    for cache_dir in list(lib_dir.rglob("__pycache__")):
        if cache_dir.relative_to(lib_dir).parts[0] in _KEEP_LOOSE_STDLIB_DIRS:
            continue
        shutil.rmtree(cache_dir, ignore_errors=True)
    dirs = sorted(
        (p for p in lib_dir.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for directory in dirs:
        if directory.relative_to(lib_dir).parts[0] in _KEEP_LOOSE_STDLIB_DIRS:
            continue
        _rmdir_if_empty(directory)


def _rmdir_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def _drop_what_nothing_uses(folder: Path) -> None:
    for pattern in _UNUSED:
        for path in list(folder.glob(pattern)):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)


def _write_licences(repo_root: Path, folder: Path, version: str) -> None:
    (folder / "LICENSE.txt").rename(folder / "PYTHON-LICENSE.txt")
    shutil.copyfile(repo_root / "LICENSE.txt", folder / "LICENSE.txt")
    _write_text(folder / "NOTICE.txt", notice_text(version))
    _run_in(folder / "python.exe", repo_root, "-m", "release.notices", str(folder / "THIRD-PARTY-NOTICES.txt"))


def _compile_packages(python_exe: Path, repo_root: Path) -> None:
    """So that nothing has to be compiled on the user's PC. Setup keeps the time of each source, which is what Python goes by."""
    libraries = python_exe.parent / "Lib"
    _run_in(python_exe, repo_root, "-m", "compileall", "-q", "-j", "0", str(libraries))
    _run_in(python_exe, repo_root, "-I", str(repo_root / "release" / "startup_file.py"))


def _see_it_start(payload_dir: Path, folder: Path) -> None:
    """Both programs run this version's Python once, from where Setup puts them."""
    shutil.copytree(folder / "programs", payload_dir / "python")
    check_they_run(payload_dir, folder.name)
    shutil.rmtree(payload_dir / "python")


def _run_in(python_exe: Path, repo_root: Path, *arguments: str) -> None:
    subprocess.run([str(python_exe), *arguments], check=True, cwd=repo_root)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _hardlink_tree(source: Path, target: Path) -> None:
    _reset_dir(target)
    for root, dirs, files in os.walk(source):
        rel_root = Path(root).relative_to(source)
        dest_root = target / rel_root
        for name in dirs:
            (dest_root / name).mkdir(exist_ok=True)
        for name in files:
            _link_or_copy(Path(root) / name, dest_root / name)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _rewrite_skryb_dist_info(site_packages: Path, version: str) -> None:
    """Replace ``skryb-*.dist-info`` with a fresh ``skryb-<version>.dist-info`` without mutating hardlinks."""
    dist_infos = sorted(
        path for path in site_packages.iterdir()
        if path.is_dir() and path.name.lower().startswith("skryb-") and path.name.lower().endswith(".dist-info")
    )
    if len(dist_infos) != 1:
        raise InstallerBuildError(
            f"expected exactly one skryb-*.dist-info in {site_packages}, found {len(dist_infos)}"
        )
    old_dist_info = dist_infos[0]
    new_name = f"skryb-{version}.dist-info"
    staged = site_packages / f".{new_name}.tmp"
    _reset_dir(staged)

    metadata_bytes = _rewrite_metadata_version(
        (old_dist_info / "METADATA").read_text(encoding="utf-8"),
        version,
    ).encode("utf-8")

    for src in sorted(old_dist_info.rglob("*")):
        rel = src.relative_to(old_dist_info)
        dst = staged / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif rel.as_posix() in ("RECORD", "direct_url.json"):
            continue
        elif rel.as_posix() == "METADATA":
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(metadata_bytes)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    old_record = old_dist_info / "RECORD"
    if old_record.is_file():
        rewritten = _rewrite_record(
            old_record.read_text(encoding="utf-8"),
            old_dist_info.name,
            new_name,
            metadata_bytes,
        )
        (staged / "RECORD").write_text(rewritten, encoding="utf-8")

    shutil.rmtree(old_dist_info)
    staged.rename(site_packages / new_name)


def _rewrite_metadata_version(metadata_text: str, version: str) -> str:
    lines = metadata_text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            break
        if line.startswith("Version:"):
            ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            lines[index] = f"Version: {version}{ending}"
            return "".join(lines)
    raise InstallerBuildError("skryb METADATA is missing a Version header")


def _rewrite_record(
    record_text: str,
    old_dist_info_name: str,
    new_dist_info_name: str,
    metadata_bytes: bytes,
) -> str:
    old_prefix = f"{old_dist_info_name}/"
    new_prefix = f"{new_dist_info_name}/"
    metadata_hash = _record_hash(metadata_bytes)
    metadata_size = str(len(metadata_bytes))
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    for row in csv.reader(io.StringIO(record_text)):
        if not row:
            continue
        entry = row[0].replace("\\", "/")
        if entry == f"{old_prefix}direct_url.json":
            continue
        if entry == f"{old_prefix}METADATA":
            writer.writerow([f"{new_prefix}METADATA", metadata_hash, metadata_size])
        elif entry == f"{old_prefix}RECORD":
            writer.writerow([f"{new_prefix}RECORD", "", ""])
        elif entry.startswith(old_prefix):
            writer.writerow([new_prefix + entry[len(old_prefix):], *row[1:]])
        else:
            writer.writerow(row)
    return output.getvalue()


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}"
