"""Build Skryb.exe and skryb-cli.exe, the programs that start whichever version of Skryb is in use (skryb.c).

    python native/host/build.py <folder>

Every update leaves them as they are, so the same source has to give the same programs: they say "1.0" and not the number
of the release, and the time of the build is left out. The manifest and the size of the stack are those of the Python
programs that they stood in for up to 0.42.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
_STACK = 2_000_000
# They may lie beside the DLLs of 0.35, which Windows would take before anything else, so they need none of those.
# Their C runtime is the part of Windows: vcruntime compiled in, the universal CRT shared.
_LINKER_FLAGS = ("/NODEFAULTLIB:libucrt.lib", "ucrt.lib", "/MANIFEST:NO", "/Brepro", f"/STACK:{_STACK}", "/IMPLIB:unused.lib")
_PROGRAMS = (
    ("Skryb.exe", (), ("/SUBSYSTEM:WINDOWS", "user32.lib")),
    ("skryb-cli.exe", ("/DSKRYB_CONSOLE",), ("/SUBSYSTEM:CONSOLE",)),
)
_RESOURCES = """#pragma code_page(65001)
1 ICON "{icon}"
1 24 "{manifest}"
1 VERSIONINFO
FILEVERSION 1,0,0,0
PRODUCTVERSION 1,0,0,0
FILEOS 0x40004L
FILETYPE 1L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "Skryb"
            VALUE "FileDescription", "Skryb"
            VALUE "FileVersion", "1.0"
            VALUE "InternalName", "{name}"
            VALUE "OriginalFilename", "{name}.exe"
            VALUE "ProductName", "Skryb"
            VALUE "ProductVersion", "1.0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"""


def main() -> None:
    target = Path(sys.argv[1]).resolve()
    target.mkdir(parents=True, exist_ok=True)
    environment, compiler = _msvc()
    for exe, compiler_flags, linker_flags in _PROGRAMS:
        with tempfile.TemporaryDirectory() as work:
            resources = _RESOURCES.format(
                name=Path(exe).stem, icon=_quoted(ROOT / "brand" / "skryb.ico"), manifest=_quoted(HERE / "skryb.manifest"),
            )
            (Path(work) / "app.rc").write_text(resources, encoding="utf-8")
            _run([_on_path("rc.exe", environment["PATH"]), "/nologo", "/fo", "app.res", "app.rc"], environment, work)
            _run(
                [str(compiler), "/nologo", "/O2", "/W3", "/MT", *compiler_flags, str(HERE / "skryb.c"), "app.res",
                 f"/Fe:{target / exe}", "/link", *_LINKER_FLAGS, *linker_flags],
                environment, work,
            )
        print(f"built {target / exe}")


def _msvc() -> tuple[dict[str, str], Path]:
    spec = importlib.util.spec_from_file_location("skryb_native_tdt_build", ROOT / "native" / "tdt" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._msvc()


def _run(command: list[str], environment: dict[str, str], work: str) -> None:
    subprocess.run(command, check=True, env=environment, cwd=work)


def _on_path(program: str, path: str) -> str:
    return next(str(Path(folder) / program) for folder in path.split(os.pathsep) if (Path(folder) / program).is_file())


def _quoted(path: Path) -> str:
    return str(path).replace("\\", "\\\\")


if __name__ == "__main__":
    main()
