"""Write skryb/transcription/pytorch_files.json: what a model that runs on PyTorch downloads besides its own files.

    python scripts/list_pytorch_files.py

Run it on Windows with Python 3.12 after a change to PyTorch in requirements-amd.txt or requirements-nvidia.txt, or to
transformers in requirements.txt. pip says what it would install for them on each card, and what Skryb needs anyway comes
off that list. AMD publishes no checksums, so its 2 GB of files are read once to make them.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CARDS = {"amd_rocm": "requirements-amd.txt", "nvidia_cuda": "requirements-nvidia.txt"}
_RUN_ON_PYTORCH = {"transformers", "torchaudio"}
# They ask for PyTorch as well, but Skryb has them for files and code that do without it.
_ONLY_ASK_FOR_IT = {"nano_parakeet", "silero_vad", "fermion_research"}
_UNUSED = {"torchvision"}


def main() -> None:
    skryb = _requirements("requirements.txt")
    needed_anyway = _what_pip_installs([line for line in skryb if _name(line) not in _RUN_ON_PYTORCH | _ONLY_ASK_FOR_IT])
    files = {}
    for kind, name in _CARDS.items():
        lines = [line for line in _requirements(name) if _name(line) not in _UNUSED]
        packages = _what_pip_installs([*lines, *(line for line in skryb if _name(line) in _RUN_ON_PYTORCH)])
        files[kind] = [_listed(packages[package]) for package in sorted(packages.keys() - needed_anyway.keys())]
        print(kind, len(files[kind]), "files,", sum(file["size"] for file in files[kind]) // 1_000_000, "MB")
    out = _ROOT / "skryb" / "transcription" / "pytorch_files.json"
    out.write_text(json.dumps(files, indent=1) + "\n", encoding="utf-8")


def _requirements(name: str) -> list[str]:
    """The packages in a requirements file and where to look for them, without the files it includes."""
    lines = (_ROOT / name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if re.match(r"\w|--", line)]


def _name(requirement: str) -> str:
    return re.match(r"[\w.-]+", requirement)[0].lower().replace("-", "_")


def _what_pip_installs(requirements: list[str]) -> dict[str, dict[str, object]]:
    """Every package pip would install for *requirements*, by name, and where it comes from."""
    # With fast-deps pip reads what a package needs from the end of its file, instead of fetching all of it.
    pip = [sys.executable, "-m", "pip", "install", "--isolated", "--no-cache-dir", "--quiet", "--use-feature=fast-deps"]
    with tempfile.TemporaryDirectory() as folder:
        listed = Path(folder) / "requirements.txt"
        listed.write_text("\n".join(requirements), encoding="utf-8")
        report = subprocess.run(
            [*pip, "--dry-run", "--ignore-installed", "--report", "-", "-r", str(listed)],
            check=True, stdout=subprocess.PIPE, encoding="utf-8",
        ).stdout
    return {_name(package["metadata"]["name"]): package["download_info"] for package in json.loads(report)["install"]}


def _listed(source: dict[str, object]) -> dict[str, object]:
    sha256 = source["archive_info"].get("hashes", {}).get("sha256")
    with urllib.request.urlopen(source["url"]) as file:
        return {
            "url": source["url"], "size": int(file.headers["Content-Length"]),
            "sha256": sha256 or hashlib.file_digest(file, "sha256").hexdigest(),
        }


if __name__ == "__main__":
    main()
