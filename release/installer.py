"""Assemble the installer payload and compile it with Inno Setup.

The installer ships a standalone CPython runtime, the Skryb wheel,
and the three requirements files. It does *not* bundle PyTorch: the
matching wheel set is pip-installed on the user's machine at setup time
from its hardware target. That keeps the published asset small enough for
a GitHub Release, sidestepping the multi-GB bundle problem.

This module owns the build side: staging that payload and invoking ISCC.
The Inno Setup defines, the ISCC argument vector, the launcher shim, and
the runtime NOTICE are pure functions (unit-tested); copying files and
running subprocesses are thin, separately-named steps.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from release import APP_NAME
from release.app_exe import CONSOLE_EXE, WINDOWED_EXE, build_app_exes
from release.build_target import BuildTarget
from release.errors import InstallerBuildError


# Only these modules of the build-time ``release`` package are shipped. Setup runs them in the Python
# it installed, to write THIRD-PARTY-NOTICES.txt and the file Skryb starts from.
_INSTALLED_TOOLS = ("__init__.py", "notices.py", "startup_file.py")

# Where ISCC is usually installed, searched when no path is given. Covers
# the standard machine install and the per-user winget install.
_ISCC_DEFAULT_LOCATIONS = (
    r"%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe",
    r"%ProgramFiles%\Inno Setup 6\ISCC.exe",
    r"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe",
)

# The settings window (Tauri) as scripts\build_ui.ps1 leaves it, and where it
# sits in the wheel: an installed Skryb.exe loads it from ui-bin/ to be the
# window (native/host/skryb_host.c), and skryb.ui.launcher looks for it there.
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
# The engines for PCs without a GPU, from native/cpu/build.py: one build per instruction set.
_NATIVE_CPU_BUILDS = tuple(
    Path("native") / "cpu" / "build" / f"{engine}_cpu_{instructions}.dll"
    for engine in ("npk", "qasr", "nd") for instructions in ("avx2", "avxvnni", "avx512")
)


def iss_defines(version: str, payload_dir: Path, wheel_filename: str) -> dict[str, str]:
    """Build the ``/D`` defines the ``.iss`` script reads."""
    defines = {
        "AppVersion": version,
        "PayloadDir": str(payload_dir),
        "WheelFile": wheel_filename,
        "PythonDigest": contents_digest(payload_dir / "python"),
        "PackagesDigest": contents_digest(payload_dir / "requirements"),
    }
    for target in BuildTarget:
        defines[_define_name(target)] = target.requirements_file
    return defines


def contents_digest(folder: Path) -> str:
    """A digest of the files under *folder*, the same for every build of the same contents.

    An update skips a part whose digest is the one Setup noted last time. So it leaves out what
    differs from build to build without mattering: Skryb's own programs, which are always copied,
    and Python's caches of compiled code.
    """
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if not path.is_file() or "__pycache__" in relative.parts or relative.name in (WINDOWED_EXE, CONSOLE_EXE):
            continue
        digest.update(f"{relative.as_posix()}\0{path.stat().st_size}\0".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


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
            "distribution are in the python\\ folder of this installation.",
            "",
            "The Python packages that power transcription (PyTorch,",
            "Transformers, and others) are downloaded from their official",
            "package indices during setup; they are not redistributed by",
            "this installer. Each installed package's license is recorded in",
            "its .dist-info folder under python\\Lib\\site-packages, and a",
            "consolidated summary is written to THIRD-PARTY-NOTICES.txt",
            "during installation.",
            "",
            f"{APP_NAME} is open source, licensed under the Apache License,",
            "Version 2.0; see LICENSE.txt. Copyright 2026 Huzaifa Tatari.",
            "",
        ]
    )


def _define_name(target: BuildTarget) -> str:
    return "Req" + target.slug.capitalize()


# --- payload staging and compilation (I/O) -------------------------------


def stage_payload(repo_root: Path, payload_dir: Path, python_dir: Path, version: str) -> str:
    """Stage everything the installer ships; return the wheel filename."""
    _require_standalone_runtime(python_dir)
    _reset_dir(payload_dir)
    wheel_filename = _build_app_wheel(python_dir, repo_root, payload_dir / "wheels")
    _copy_python_runtime(python_dir, payload_dir / "python")
    build_app_exes(repo_root, payload_dir / "python", version)
    _drop_developer_files(payload_dir / "python")
    _copy_requirements(repo_root, payload_dir / "requirements")
    _copy_installed_tools(repo_root, payload_dir / "tools" / "release")
    _copy_license(repo_root, payload_dir / "LICENSE.txt")
    _write_text(payload_dir / "NOTICE.txt", notice_text(version))
    _write_text(payload_dir / "bin" / "skryb.cmd", cmd_shim_text())
    return wheel_filename


def compile_installer(
    iss_path: Path,
    payload_dir: Path,
    version: str,
    wheel_filename: str,
    output_dir: Path,
    iscc_path: Path,
) -> Path:
    """Compile the installer with ISCC; return the produced setup .exe."""
    output_basename = f"{APP_NAME}-Setup-{version}"
    defines = iss_defines(version, payload_dir, wheel_filename)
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


def _build_app_wheel(python_dir: Path, repo_root: Path, wheels_dir: Path) -> str:
    # Build with the bundled runtime's own Python: it always ships pip, so
    # the interpreter that launched this script does not need pip itself.
    wheels_dir.mkdir(parents=True, exist_ok=True)
    python_exe = python_dir / "python.exe"
    with tempfile.TemporaryDirectory() as scratch:
        source = _stage_wheel_source(repo_root, Path(scratch))
        subprocess.run(
            [str(python_exe), "-m", "pip", "wheel", "--no-deps", "-w", str(wheels_dir), str(source)],
            check=True,
        )
    wheels = list(wheels_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise InstallerBuildError(
            f"expected exactly one app wheel in {wheels_dir}, found {len(wheels)}"
        )
    _require_built_files_in_wheel(wheels[0])
    return wheels[0].name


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

# Parts of CPython nobody can reach from Skryb: its C headers and link libraries (the exes are
# built with them, before they go), its editor and demos, and the installer of pip, which is there.
_DEVELOPER_FOLDERS = (
    "include", "libs", "Lib/idlelib", "Lib/turtledemo", "Lib/ensurepip", "tcl/tk8.6/demos",
)

_PACK_STDLIB_SCRIPT = (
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
    "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:\n"
    "    for src, rel in py_files:\n"
    "        cfile = tmp_pyc / rel.with_suffix('.pyc')\n"
    "        cfile.parent.mkdir(parents=True, exist_ok=True)\n"
    "        py_compile.compile(str(src), cfile=str(cfile), dfile=rel.as_posix(), doraise=True)\n"
    # Not zf.write: it stores when the file was compiled, so no two builds would be the same.
    "        zf.writestr(zipfile.ZipInfo(rel.with_suffix('.pyc').as_posix()), cfile.read_bytes())\n"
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


def _copy_python_runtime(python_dir: Path, destination: Path) -> None:
    shutil.copytree(python_dir, destination)
    bundle_stdlib_zip(destination)


def _drop_developer_files(python_dir: Path) -> None:
    for folder in _DEVELOPER_FOLDERS:
        shutil.rmtree(python_dir / folder, ignore_errors=True)


def _copy_requirements(repo_root: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for target in BuildTarget:
        _copy_required_file(repo_root, target.requirements_file, destination)
    for shared in ("requirements-all.txt", "requirements.txt"):
        _copy_required_file(repo_root, shared, destination)


def _copy_required_file(repo_root: Path, name: str, destination: Path) -> None:
    source = repo_root / name
    if not source.exists():
        raise InstallerBuildError(f"required payload file missing: {source}")
    shutil.copyfile(source, destination / name)


def _copy_installed_tools(repo_root: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for module in _INSTALLED_TOOLS:
        shutil.copyfile(repo_root / "release" / module, destination / module)


def _copy_license(repo_root: Path, destination: Path) -> None:
    source = repo_root / "LICENSE.txt"
    if not source.exists():
        raise InstallerBuildError(f"LICENSE.txt missing at {source}")
    shutil.copyfile(source, destination)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
