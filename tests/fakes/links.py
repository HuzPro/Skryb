"""Folders that are links, as people make them to keep a big model on another drive."""

import sys
from pathlib import Path


def move_behind_a_link(folder: Path, other_drive: Path) -> Path:
    """Move *folder* to *other_drive* and leave a link to it in its place; where it is then."""
    other_drive.mkdir(exist_ok=True)
    real = folder.rename(other_drive / folder.name)
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(real), str(folder))
    else:
        folder.symlink_to(real, target_is_directory=True)
    return real
