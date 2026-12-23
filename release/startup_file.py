"""Write the one file Skryb starts from (skryb/_bundle.py).

This module ships inside the install payload. Setup runs it after every install and update, in the Python it installed.
"""

import sys
from pathlib import Path

from skryb import _bundle
from skryb.__main__ import PREWARM_LIBRARIES, import_libraries


def modules_of_a_start() -> dict[str, str]:
    """All of Skryb, and what the libraries it opens with bring along. Nothing of Skryb runs for this."""
    import_libraries(PREWARM_LIBRARIES)
    site = Path(_bundle.SITE)
    libraries = {
        name: source for name, module in sys.modules.items()
        if (source := getattr(module, "__file__", None) or "").endswith(".py") and Path(source).is_relative_to(site)
    }
    own = {_name_of(source.relative_to(site)): str(source) for source in sorted((site / "skryb").rglob("*.py"))}
    return libraries | own


def _name_of(source: Path) -> str:
    return ".".join(source.parent.parts if source.name == "__init__.py" else source.with_suffix("").parts)


if __name__ == "__main__":
    _bundle.write(modules_of_a_start(), next(Path(_bundle.SITE).glob("skryb-*.dist-info")).name)
