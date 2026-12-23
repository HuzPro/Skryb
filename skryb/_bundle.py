"""The modules a start needs, read from one file instead of hundreds.

Windows Defender checks every file the first time it is opened after an update, a restart or new virus definitions, and
a hard disk has to look for each one. Setup writes the file after every install and update (release/startup_file.py).

It is used only in the version of Skryb it was made for, and only while every source in it is still the one its code was
made from, which is what Python asks of its own .pyc files too. Otherwise, and in a checkout, which never has the file,
everything is imported as ever.
"""

import marshal
import os
import sys
from _frozen_importlib import ModuleSpec
from _frozen_importlib_external import MAGIC_NUMBER, SourceFileLoader, _compile_bytecode, spec_from_file_location

# The folder Skryb is installed in beside its libraries. Every path in the file starts there.
SITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(SITE, "skryb", "modules.bin")
_HEAD = len(MAGIC_NUMBER) + 4
# Empty when this start uses the file. The log isn't open yet by then, so core/startup_log.py says it later.
unused_because = ""


class _Loader(SourceFileLoader):
    def __init__(self, name: str, path: str, code: memoryview) -> None:
        super().__init__(name, path)
        self._code = code

    def get_code(self, fullname: str) -> object:
        return _compile_bytecode(self._code, fullname, source_path=self.path)


class _Finder:
    def __init__(self, modules: dict[str, tuple[str, int, int]], code: memoryview) -> None:
        self._modules = modules
        self._code = code

    def find_spec(self, name: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if name not in self._modules:
            return None
        source, start, end = self._modules[name]
        source = os.path.join(SITE, source)
        return spec_from_file_location(name, source, loader=_Loader(name, source, self._code[start:end]))


def install() -> None:
    global unused_because
    try:
        sys.meta_path.insert(0, _read())
    except (OSError, ValueError, EOFError, TypeError) as error:
        unused_because = str(error)


def _read() -> _Finder:
    with open(FILE, "rb") as file:
        content = memoryview(file.read())
    if content[:len(MAGIC_NUMBER)] != MAGIC_NUMBER:
        raise ValueError("it was made by another Python")
    body = _HEAD + int.from_bytes(content[len(MAGIC_NUMBER):_HEAD], "little")
    version, sources, modules, length = marshal.loads(content[_HEAD:body])
    if len(content) - body != length:
        raise ValueError("it is cut short")
    if not os.path.isdir(os.path.join(SITE, version)):
        raise ValueError(f"it was made for {version}")
    for folder, recorded in sources.items():
        found = _on_disk(folder, recorded)
        for name in recorded:
            if found.get(name) != recorded[name]:
                raise ValueError(f"{os.path.join(folder, name)} has changed or is gone")
    return _Finder(modules, content[body:])


def _on_disk(folder: str, names: "dict[str, object]") -> dict[str, tuple[int, int]]:
    """The size and time of each file. Windows gives a whole folder's at once, so none of them is opened."""
    with os.scandir(os.path.join(SITE, folder)) as entries:
        stats = {entry.name: entry.stat() for entry in entries if entry.name in names}
    return {name: (stat.st_size, stat.st_mtime_ns) for name, stat in stats.items()}


def write(sources: dict[str, str], version: str) -> None:
    """Make the file from the modules named in *sources*, each with the path of its source.

    *version* is the folder beside Skryb that pip names after the version it installed.
    """
    modules, folders, code, end = {}, {}, [], 0
    for name, source in sources.items():
        path = os.path.relpath(source, SITE)
        folder, file_name = os.path.split(path)
        folders.setdefault(folder, {})[file_name] = None
        code.append(marshal.dumps(SourceFileLoader(name, source).get_code(name)))
        start, end = end, end + len(code[-1])
        modules[name] = (path, start, end)
    head = marshal.dumps((version, {folder: _on_disk(folder, names) for folder, names in folders.items()}, modules, end))
    with open(FILE + ".new", "wb") as file:
        file.write(MAGIC_NUMBER + len(head).to_bytes(_HEAD - len(MAGIC_NUMBER), "little") + head + b"".join(code))
        file.flush()
        os.fsync(file.fileno())  # or a power cut could leave a file of the right size with holes in it
    os.replace(FILE + ".new", FILE)
