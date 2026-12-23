"""Write down the files that an installed Skryb is made of besides its own, each with its SHA-256.

    python scripts/list_packages.py

``installer/packages.txt`` is what the installer brings. ``pytorch_files.json`` and ``openvino_files.json`` in
``skryb/transcription`` are what a model that runs on those downloads besides its own files. All get the newest version of
everything that fits, so nothing changes in a release that nobody has tried.

Run it on Windows with Python 3.12 after a change to requirements.txt, to PyTorch in requirements-amd.txt or
requirements-nvidia.txt, to OpenVINO in requirements-cpu.txt or to transformers below, and now and then for the packages'
own repairs. pip says what it would install. AMD publishes no checksums, so a new file of its is read once to make one,
and the big ones are over 2 GB.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Collection
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_CARDS = {"amd_rocm": "requirements-amd.txt", "nvidia_cuda": "requirements-nvidia.txt"}
_RUN_ON_PYTORCH = {"transformers", "torchaudio"}
# The newest one that starts with the huggingface_hub 1.31 of an old install. pip leaves a library alone at an update
# while it is new enough for Skryb, and transformers 5.25 asks for a newer one than that.
_TRANSFORMERS = "transformers==5.24.1"
# They ask for PyTorch as well, but Skryb has them for files and code that do without it. The second line is what those need.
_ONLY_ASK_FOR_IT = {"nano_parakeet", "silero_vad", "fermion_research"}
_THEY_NEED = ("sentencepiece", "zstandard")
_UNUSED = {"torchvision"}
_INSTALLER = _ROOT / "installer" / "packages.txt"
_PYTORCH = _ROOT / "skryb" / "transcription" / "pytorch_files.json"
_OPENVINO = _ROOT / "skryb" / "transcription" / "openvino_files.json"
_HEAD = "# What the installer puts beside Skryb, from scripts/list_packages.py. Don't edit it by hand.\n"


def main() -> None:
    skryb = _requirements("requirements.txt")
    installed = _what_pip_installs(
        [*(line for line in skryb if _name(line) not in _RUN_ON_PYTORCH | _ONLY_ASK_FOR_IT), *_THEY_NEED],
    ) | _what_pip_installs([line for line in skryb if _name(line) in _ONLY_ASK_FOR_IT], "--no-deps")
    _INSTALLER.write_text(_HEAD + "".join(_pinned(installed[name]) for name in sorted(installed)), encoding="utf-8")
    print("the installer:", len(installed), "files")
    _write_what_comes_with_openvino(installed)
    _write_what_comes_with_pytorch(skryb, installed.keys())


def _write_what_comes_with_openvino(installed: dict[str, dict[str, Any]]) -> None:
    beside = [f"{name}=={package['metadata']['version']}" for name, package in installed.items() if name not in _ONLY_ASK_FOR_IT]
    packages = _what_pip_installs([*(line for line in _requirements("requirements-cpu.txt") if _name(line) == "openvino"), *beside])
    files = [_listed(packages[name]["download_info"]) for name in sorted(packages.keys() - installed.keys())]
    print("OpenVINO:", len(files), "files,", sum(file["size"] for file in files) // 1_000_000, "MB")
    _OPENVINO.write_text(json.dumps(files, indent=1) + "\n", encoding="utf-8")


def _write_what_comes_with_pytorch(skryb: list[str], installed: Collection[str]) -> None:
    known = {file["url"]: file for files in json.loads(_PYTORCH.read_text(encoding="utf-8")).values() for file in files}
    files = {}
    for kind, name in _CARDS.items():
        lines = [line for line in _requirements(name) if _name(line) not in _UNUSED]
        packages = _what_pip_installs([*lines, *(line for line in skryb if _name(line) in _RUN_ON_PYTORCH), _TRANSFORMERS])
        come_along = [packages[package]["download_info"] for package in sorted(packages.keys() - set(installed))]
        files[kind] = [known.get(source["url"]) or _listed(source) for source in come_along]
        print(kind, len(files[kind]), "files,", sum(file["size"] for file in files[kind]) // 1_000_000, "MB")
    _PYTORCH.write_text(json.dumps(files, indent=1) + "\n", encoding="utf-8")


def _requirements(name: str) -> list[str]:
    """The packages in a requirements file and where to look for them, without the files it includes."""
    lines = (_ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if re.match(r"\w|--", line)]


def _name(requirement: str) -> str:
    return re.match(r"[\w.-]+", requirement)[0].lower().replace("-", "_")


def _what_pip_installs(requirements: list[str], *options: str) -> dict[str, dict[str, Any]]:
    """Every package pip would install for *requirements*, by name: its version and where it comes from."""
    # With fast-deps pip reads what a package needs from the end of its file, instead of fetching all of it.
    pip = [sys.executable, "-m", "pip", "install", "--isolated", "--no-cache-dir", "--quiet", "--use-feature=fast-deps"]
    with tempfile.TemporaryDirectory() as folder:
        listed = Path(folder) / "requirements.txt"
        listed.write_text("\n".join(requirements), encoding="utf-8")
        report = subprocess.run(
            [*pip, *options, "--dry-run", "--ignore-installed", "--report", "-", "-r", str(listed)],
            check=True, stdout=subprocess.PIPE, encoding="utf-8",
        ).stdout
    return {_name(package["metadata"]["name"]): package for package in json.loads(report)["install"]}


def _pinned(package: dict[str, Any]) -> str:
    sha256 = package["download_info"]["archive_info"]["hashes"]["sha256"]
    return f"{package['metadata']['name']}=={package['metadata']['version']} --hash=sha256:{sha256}\n"


def _listed(source: dict[str, Any]) -> dict[str, object]:
    sha256 = source["archive_info"].get("hashes", {}).get("sha256")
    with urllib.request.urlopen(source["url"]) as file:
        return {
            "url": source["url"], "size": int(file.headers["Content-Length"]),
            "sha256": sha256 or hashlib.file_digest(file, "sha256").hexdigest(),
        }


if __name__ == "__main__":
    main()
