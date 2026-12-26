"""Build the Skryb Windows installer (setup .exe).

Usage::

    python build_installer.py --python-dir <standalone CPython 3.12 dir>
    python build_installer.py --python-dir ... --version 0.2.0 --iscc "C:\\...\\ISCC.exe"

Stages the installer payload (a standalone CPython runtime with the packages
in ``installer/packages.txt`` and the app installed in it) and compiles it with
Inno Setup into ``dist/Skryb-Setup-<version>.exe``. PyTorch is not in it: the
few models that need it download it.

The standalone CPython runtime is supplied via ``--python-dir`` (CI
downloads a python-build-standalone release; locally, point it at any
relocatable CPython 3.12). Inno Setup must be installed, or its compiler
path passed via ``--iscc``.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from release.errors import InstallerBuildError, ReleaseError
from release.installer import (
    clone_payload_for_version,
    compile_installer,
    locate_iscc,
    stage_payload,
)
from release.version import resolve_version


_REPO_ROOT = Path(__file__).resolve().parent
_ISS_PATH = _REPO_ROOT / "installer" / "Skryb.iss"


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    try:
        setups = _build(args)
    except ReleaseError as error:
        print(f"Installer build aborted: {error}", file=sys.stderr)
        return 1
    for setup in setups:
        print(f"Built {setup}")
    return 0


def _build(args: argparse.Namespace) -> list[Path]:
    version = resolve_version(args.version, _REPO_ROOT / "pyproject.toml")
    extra_versions = _extra_versions(args.also_version, version)
    python_dir = Path(args.python_dir)
    wheel_cache = Path(args.wheel_cache) if args.wheel_cache.strip() else None
    payload_dir = _REPO_ROOT / "build" / "installer-payload"
    output_dir = _REPO_ROOT / "dist"
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_payload(_REPO_ROOT, payload_dir, python_dir, version, wheel_cache=wheel_cache)
    targets: list[tuple[str, Path]] = [(version, payload_dir)]
    for extra in extra_versions:
        extra_payload = _REPO_ROOT / "build" / f"installer-payload-{extra}"
        clone_payload_for_version(_REPO_ROOT, payload_dir, extra_payload, python_dir, extra)
        targets.append((extra, extra_payload))

    iscc = locate_iscc(args.iscc)
    if len(targets) == 1:
        return [compile_installer(_ISS_PATH, payload_dir, version, output_dir, iscc)]
    built = _compile_all_installers(targets, output_dir, iscc)
    _order_mtimes(built)
    return built


def _extra_versions(raw_versions: list[str], primary_version: str) -> list[str]:
    extras: list[str] = []
    seen = {primary_version}
    for raw in raw_versions:
        extra = raw.strip().removeprefix("v")
        if not extra:
            continue
        if extra in seen:
            raise InstallerBuildError(f"duplicate version {extra!r} in --also-version")
        seen.add(extra)
        extras.append(extra)
    return extras


def _compile_all_installers(
    targets: list[tuple[str, Path]],
    output_dir: Path,
    iscc: Path,
) -> list[Path]:
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futures = [
            pool.submit(
                compile_installer,
                _ISS_PATH,
                target_payload,
                target_version,
                output_dir,
                iscc,
                fast_compression=index > 0,
            )
            for index, (target_version, target_payload) in enumerate(targets)
        ]
        return [future.result() for future in futures]


def _order_mtimes(paths: list[Path]) -> None:
    """Keep setup timestamps in build order so mtime-sorted callers see the primary version first."""
    previous = 0.0
    for path in paths:
        stat = path.stat()
        mtime = stat.st_mtime
        if mtime <= previous:
            mtime = previous + 1.0
            os.utime(path, (stat.st_atime, mtime))
        previous = mtime


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Skryb Windows installer.")
    parser.add_argument(
        "--python-dir",
        required=True,
        help="Path to a standalone CPython 3.12 runtime to bundle.",
    )
    parser.add_argument(
        "--version",
        default="",
        help="Release version. Defaults to the version in pyproject.toml.",
    )
    parser.add_argument(
        "--iscc",
        default="",
        help="Path to ISCC.exe. Auto-detected from the default install if omitted.",
    )
    parser.add_argument(
        "--wheel-cache",
        default="",
        help="Optional directory to cache downloaded wheels and build dependencies.",
    )
    parser.add_argument(
        "--also-version",
        action="append",
        default=[],
        help="Also build an installer for this version by cloning the staged payload.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
