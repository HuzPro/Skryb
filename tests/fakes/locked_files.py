import math
from pathlib import Path

import pytest

from skryb.core import text_file


def lock(monkeypatch: pytest.MonkeyPatch, *names: str, times: float = math.inf) -> None:
    """Files of these names can't be opened the first *times* times, as on Windows while another program keeps them to itself."""
    read, refused = Path.read_bytes, []

    def refuse_or_read(path: Path) -> bytes:
        if path.name in names and len(refused) < times:
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", refuse_or_read)
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)
