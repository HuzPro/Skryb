"""Fetches the parts of the CUDA toolkit the native engines build with: nvcc, the runtime, CCCL.

NVIDIA's per-component redistributable archives, checked against the sha256 in their manifest and merged
into one toolkit root (bin, include, lib, nvvm). No installer, no admin rights, no GPU needed.

    python native/cuda/fetch_toolkit.py [dest]    # dest defaults to native/cuda/build/toolkit
"""

import concurrent.futures
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "12.9.1"
ROOT = "https://developer.download.nvidia.com/compute/cuda/redist/"
COMPONENTS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def unpack(archive: bytes, dest: Path) -> None:
    """*archive* without its outermost folder: a zip for Windows, a tar with links and program files for Linux."""
    if archive.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            for member in files.infolist():
                inner = Path(*Path(member.filename).parts[1:])
                if member.is_dir() or not inner.parts:
                    continue
                target = dest / inner
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(files.read(member))
        return
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for member in files:
            member.name = member.name.partition("/")[2]
            if member.name:
                files.extract(member, dest, filter="data")


def _fetch_component(name: str, entry: dict[str, str]) -> bytes:
    data = fetch(ROOT + entry["relative_path"])
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{name}: sha256 mismatch")
    return data


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "build" / "toolkit"
    windows = sys.platform == "win32"
    if (dest / "bin" / ("nvcc.exe" if windows else "nvcc")).is_file():
        print(f"CUDA {VERSION} already at {dest}")
        return
    manifest = json.loads(fetch(f"{ROOT}redistrib_{VERSION}.json"))
    platform = "windows-x86_64" if windows else "linux-x86_64"
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(COMPONENTS)) as pool:
        downloads = {
            name: pool.submit(_fetch_component, name, manifest[name][platform])
            for name in COMPONENTS
        }
        archives = {name: downloads[name].result() for name in COMPONENTS}
    for name in COMPONENTS:
        unpack(archives.pop(name), dest)
        print(f"{name} {manifest[name]['version']}", flush=True)
    print(f"CUDA {VERSION} at {dest}")


if __name__ == "__main__":
    main()
