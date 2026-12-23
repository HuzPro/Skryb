"""AMD's package in small: two files that Skryb needs, and behind them far more that it doesn't."""

import hashlib
import io
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import requests

from skryb.downloads.archives import Archive
from skryb.downloads.chunked_file_downloader import HeadResult

RUNTIME = {"amd_comgr0702.dll": bytes(range(256)) * 900, "amdhip64_7.dll": b"MZ" + b"hip" * 30_000}


class AmdsServer:
    """Gives any part of the package, and notes which it was asked for. It can't be reached for the first *offline* tries."""

    def __init__(self, offline: int = 0) -> None:
        self.offline = offline
        self.asked_for: list[tuple[int, int]] = []
        written = io.BytesIO()
        with zipfile.ZipFile(written, "w", zipfile.ZIP_DEFLATED) as wheel:
            wheel.writestr("_rocm_sdk_core/__init__.py", "")
            for name, content in RUNTIME.items():
                wheel.writestr(f"_rocm_sdk_core/bin/{name}", content)
            wheel.writestr("_rocm_sdk_core/lib/llvm/bin/größer.exe", b"\0" * 50_000_000)
            members = wheel.infolist()
        self.package = written.getvalue()
        begins = [(member, member.header_offset + 30 + len(member.filename.encode())) for member in members[1:3]]
        self.files = tuple((member.filename.rsplit("/", 1)[1], start, member.compress_size) for member, start in begins)
        self.needed = members[3].header_offset

    def has_another_build(self) -> None:
        """Under the same address, and as long."""
        middle = self.needed // 2
        self.package = self.package[:middle] + b"another" + self.package[middle + 7 :]

    def stands_in_for_amds(self, monkeypatch: pytest.MonkeyPatch, amd_runtime: ModuleType, folder: Path) -> None:
        sha256 = hashlib.sha256(self.package[: self.needed]).hexdigest()
        monkeypatch.setattr(amd_runtime, "_PACKAGE", Archive("https://example.org/rocm_sdk_core-py3-none-win_amd64.whl", self.needed, sha256))
        monkeypatch.setattr(amd_runtime, "_FILES", self.files)
        monkeypatch.setattr(amd_runtime, "downloaded_hip_folder", lambda: folder)

    def head(self, _url: str) -> HeadResult:
        if self.offline:
            self.offline -= 1
            raise requests.exceptions.ConnectionError("getaddrinfo failed")
        return HeadResult(len(self.package), '"69a331e9-266ec494"', "bytes")

    def stream_range(self, _url: str, start: int, end: int) -> Iterator[bytes]:
        self.asked_for.append((start, end))
        yield self.package[start : end + 1]

    def get_full(self, _url: str) -> bytes:
        raise AssertionError("645 MB, all at once")
