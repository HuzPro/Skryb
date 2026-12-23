"""AMD's runtime, for a Radeon whose driver comes without one that Skryb can use.

Drivers for the RX 5000 and 6000 series bring an older one, and so did those for newer cards until May 2026. It is two
files, 44 MB to download and 125 MB on the disk, so only a PC with such a card gets them. AMD has them at the beginning of
a package of 645 MB, and only that beginning is fetched.

A Skryb up to 0.35 was installed with them on every PC with an AMD card. Where they are still in use, nothing is fetched.
"""

import re
import zlib
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from skryb.downloads.archives import Archive, ArchivesJob
from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader, HeadResult, HttpClient
from skryb.transcription.native_engine_dll import HIP_DLL, downloaded_hip_folder
from skryb.transcription.win32_display_adapters import display_adapters

# PCI device IDs of the chips in NATIVE_GPU_ARCHS, those on a card first: RX 5000 to 9000 with the mobile and Pro cards of
# their time, Radeon 660M to 890M and 8040S to 8060S. From the table in AMD's topology.c and, for what is newer, from the
# names in libdrm's amdgpu.ids (December 2026). Later ones have a driver with the runtime.
_CARDS = r"PCI\\VEN_1002&DEV_(73[14A-F]|74[2-9]|75[59])"
_BUILT_IN = r"PCI\\VEN_1002&DEV_(1681|164D|15BF|15C8|190[012]|150E|1586|1114)"
_PACKAGE = Archive(
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", 43_940_120,
    "c0284343be3311838d6b058c2232de96ae0be3e0a6c36f68eb5216f125e4941d",
)
# Where they are in it, and how many bytes they take there.
_FILES = (("amd_comgr0702.dll", 394, 39_349_305), (HIP_DLL, 39_349_762, 4_590_358))


def radeon_here() -> str | None:
    """The name of a Radeon that the engines have code for. Windows knows it, whatever its driver can do."""
    adapters = display_adapters()
    return next((name for ours in (_CARDS, _BUILT_IN) for name, ids in adapters if re.match(ours, ids, re.IGNORECASE)), None)


def still_to_come(radeon: str) -> str:
    return f"Skryb needs another {_PACKAGE.size // 1_000_000 + 1} MB to use your {radeon}, and gets them when you're online."


def amd_runtime_job(http: HttpClient) -> ArchivesJob:
    return ArchivesJob("amd-runtime", (_PACKAGE,), downloaded_hip_folder(), HIP_DLL, ChunkedFileDownloader(_OnlyItsBeginning(http)), _take_out)


def _take_out(beginning: Path, folder: Path) -> None:
    folder.mkdir(parents=True)
    packed = beginning.read_bytes()
    for name, start, length in _FILES:
        (folder / name).write_bytes(zlib.decompress(packed[start:start + length], -zlib.MAX_WBITS))


class _OnlyItsBeginning:
    """The package as if it ended after the two files."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http

    def head(self, url: str) -> HeadResult:
        return replace(self._http.head(url), content_length=_PACKAGE.size)

    def stream_range(self, url: str, start: int, end: int) -> Iterable[bytes]:
        return self._http.stream_range(url, start, end)

    def get_full(self, url: str) -> bytes:
        raise RuntimeError(f"The server of {url} only gives all of it at once")
