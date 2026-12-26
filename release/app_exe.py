"""Build the programs an installed Skryb runs as, and what each version adds to them.

Windows names a process after its program file, so a Skryb started through ``pythonw.exe`` shows
as "Python". Skryb.exe, for the shortcuts, and skryb-cli.exe, for the ``skryb`` command in a
terminal, are small programs of Skryb's own (``native/host/skryb.c``) that every update leaves
where they are. They load ``skryb_host.dll`` (``native/host/skryb_host.c``) of the version that is
to run, which runs the Python beside it in their process.

Each program is made to match the Python program it stands in for: the same stack size and the same
manifest, both read from the bundled runtime, so a new CPython build cannot leave them behind.
"""

import contextlib
import importlib.util
import json
import re
import struct
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePath

from release import APP_NAME
from release.errors import InstallerBuildError

WINDOWED_EXE = f"{APP_NAME}.exe"
CONSOLE_EXE = "skryb-cli.exe"
HOST_DLL = "skryb_host.dll"

_PROGRAM_SOURCE = Path("native") / "host" / "skryb.c"
_HOST_SOURCE = Path("native") / "host" / "skryb_host.c"
_ICON = Path("brand") / "skryb.ico"
_TRAY_LOADING_ICONS = {2: Path("brand") / "tray-loading-dark.ico", 3: Path("brand") / "tray-loading-light.ico"}
_MSVC_FINDER = Path("native") / "tdt" / "build.py"
_MSVC_CACHE_LOCK = threading.Lock()
_MSVC_CACHE: dict[Path, tuple[dict[str, str], Path]] = {}
# The programs may lie beside the DLLs of 0.35, which Windows would take before anything else, so they need none of those.
# Their C runtime is the part of Windows: vcruntime compiled in, the universal CRT shared with Python.
_WINDOWS_OWN_C_RUNTIME = ("/NODEFAULTLIB:libucrt.lib", "ucrt.lib")
# (the exe, the Python program it stands in for, compiler flags, linker flags)
_PROGRAMS = (
    (WINDOWED_EXE, "pythonw.exe", (), ("/SUBSYSTEM:WINDOWS", "user32.lib")),
    (CONSOLE_EXE, "python.exe", ("/DSKRYB_CONSOLE",), ("/SUBSYSTEM:CONSOLE",)),
)
# With the number of the release in them, no two releases would have the same, and every update would have to replace them.
_PROGRAMS_VERSION = "1.0"
# python312.dll only on the way into Python: the icon by the clock, the keys and the model come first.
_HOST_LINKER_FLAGS = (
    *_WINDOWS_OWN_C_RUNTIME, "/DELAYLOAD:python312.dll", "delayimp.lib", "user32.lib", "shell32.lib", "advapi32.lib",
)
_LARGEST_VERSION_PART = 65535
_STARTS_IN_SECONDS = 60
_AN_UPDATE = "999.0.0"
# Win32: LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE, RT_MANIFEST, and an exe's own manifest.
_LOAD_AS_DATA = 0x2 | 0x20
_MANIFEST_RESOURCE = 24
_APP_MANIFEST_ID = 1
# A stand-in `skryb` module: it reports how Python was started, so the check never opens the app.
_REPORTER = "import json, sys\nopen(sys.argv[1], 'w', encoding='utf-8').write(json.dumps([sys.executable, sys.argv[2:]]))\nsys.exit(7)\n"


def file_version(version: str) -> tuple[int, int, int, int]:
    """The four numbers Windows stores for ``version``; a pre-release suffix has no place in them."""
    numbers = re.match(r"[0-9]+(?:\.[0-9]+){0,3}", version)
    if numbers is None:
        raise InstallerBuildError(f"version {version!r} doesn't start with a number")
    parts = [int(part) for part in numbers.group().split(".")]
    if max(parts) > _LARGEST_VERSION_PART:
        raise InstallerBuildError(f"version {version!r} has a part above {_LARGEST_VERSION_PART}, the most Windows stores")
    return tuple(parts + [0] * (4 - len(parts)))  # type: ignore[return-value]


def resource_script(
    version: str,
    exe_name: str,
    icon: PurePath,
    manifest: PurePath | None = None,
    extra_icons: dict[int, PurePath] | None = None,
) -> str:
    """The resources compiled into a program or a DLL: its icon, its manifest and the details Windows shows.

    Task Manager names a process by ``FileDescription``, so that is the app's name.
    """
    numbers = ",".join(str(part) for part in file_version(version))
    details = {
        "CompanyName": APP_NAME,
        "FileDescription": APP_NAME,
        "FileVersion": version,
        "InternalName": Path(exe_name).stem,
        "OriginalFilename": exe_name,
        "ProductName": APP_NAME,
        "ProductVersion": version,
    }
    values = "\n".join(f'            VALUE "{name}", "{_quoted(value)}"' for name, value in details.items())
    icon_lines = [f'1 ICON "{_quoted(str(icon))}"']
    if extra_icons:
        for resource_id, extra in sorted(extra_icons.items()):
            icon_lines.append(f'{resource_id} ICON "{_quoted(str(extra))}"')
    icons = "\n".join(icon_lines)
    kind = 2 if exe_name.endswith(".dll") else 1
    embedded = "" if manifest is None else f'{_APP_MANIFEST_ID} {_MANIFEST_RESOURCE} "{_quoted(str(manifest))}"\n'
    return f"""#pragma code_page(65001)
{icons}
{embedded}1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
FILEOS 0x40004L
FILETYPE {kind}L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
{values}
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"""


def stack_size(exe: Path) -> int:
    """The stack ``exe`` reserves for its main thread, from its header."""
    header = exe.read_bytes()[:4096]
    optional_header = struct.unpack_from("<I", header, 0x3C)[0] + 24
    return struct.unpack_from("<Q", header, optional_header + 72)[0]


def manifest_of(exe: Path) -> bytes:
    """The manifest compiled into ``exe``, byte for byte. Windows only, like the build itself."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LoadLibraryExW.restype = kernel.FindResourceW.restype = kernel.LoadResource.restype = wintypes.HANDLE
    kernel.LockResource.restype = ctypes.c_void_p
    kernel.LoadLibraryExW.argtypes = (wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD)
    kernel.FindResourceW.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.LPVOID)
    for function in (kernel.LoadResource, kernel.SizeofResource):
        function.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.LockResource.argtypes = kernel.FreeLibrary.argtypes = (wintypes.HANDLE,)
    module = kernel.LoadLibraryExW(str(exe), None, _LOAD_AS_DATA)
    found = kernel.FindResourceW(module, _APP_MANIFEST_ID, _MANIFEST_RESOURCE) if module else None
    if not found:
        raise InstallerBuildError(f"{exe} has no manifest to copy (Windows error {ctypes.get_last_error()})")
    data = ctypes.string_at(kernel.LockResource(kernel.LoadResource(module, found)), kernel.SizeofResource(module, found))
    kernel.FreeLibrary(module)
    return data


def build_programs(repo_root: Path, python_dir: Path, programs_dir: Path) -> None:
    """Skryb.exe and skryb-cli.exe, each like the program of *python_dir* that it stands in for."""
    environment, compiler = _msvc_toolchain(repo_root)
    programs_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(_PROGRAMS)) as pool:
        futures = [
            pool.submit(_build_one_program, repo_root, python_dir, programs_dir, compiler, environment, spec)
            for spec in _PROGRAMS
        ]
        for future in futures:
            future.result()


def _build_one_program(
    repo_root: Path,
    python_dir: Path,
    programs_dir: Path,
    compiler: Path,
    environment: dict[str, str],
    spec: tuple[str, str, tuple[str, ...], tuple[str, ...]],
) -> None:
    exe_name, interpreter, compiler_flags, linker_flags = spec
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        manifest = work / "python.manifest"
        manifest.write_bytes(manifest_of(python_dir / interpreter))
        resources = resource_script(_PROGRAMS_VERSION, exe_name, repo_root / _ICON, manifest)
        _compile_and_link(
            compiler, environment, work, repo_root / _PROGRAM_SOURCE, resources, programs_dir / exe_name, compiler_flags,
            # /Brepro leaves the time of the build out: the same source gives the same program.
            (*_WINDOWS_OWN_C_RUNTIME, *linker_flags, "/MANIFEST:NO", "/Brepro", f"/STACK:{stack_size(python_dir / interpreter)}"),
        )
    _require_no_installed_dlls(programs_dir / exe_name, python_dir, compiler.with_name("dumpbin.exe"), environment)


def build_host(
    repo_root: Path,
    python_dir: Path,
    version: str,
    python_headers_dir: Path | None = None,
) -> None:
    """``skryb_host.dll`` of this version, beside the Python it runs."""
    environment, compiler = _msvc_toolchain(repo_root)
    headers = python_headers_dir or python_dir
    icons = {number: repo_root / icon for number, icon in _TRAY_LOADING_ICONS.items()}
    with tempfile.TemporaryDirectory() as scratch:
        _compile_and_link(
            compiler, environment, Path(scratch), repo_root / _HOST_SOURCE,
            resource_script(version, HOST_DLL, repo_root / _ICON, extra_icons=icons), python_dir / HOST_DLL,
            ("/LD", f'/DSKRYB_VERSION="{version}"', f"/I{headers / 'include'}"),
            (f"/LIBPATH:{headers / 'libs'}", *_HOST_LINKER_FLAGS),
        )


def _compile_and_link(
    compiler: Path, environment: dict[str, str], work: Path, source: Path, resources: str, target: Path,
    compiler_flags: tuple[str, ...], linker_flags: tuple[str, ...],
) -> None:
    (work / "app.rc").write_text(resources, encoding="utf-8")
    _run(["rc.exe", "/nologo", "/fo", "app.res", "app.rc"], environment, work)
    _run(
        [str(compiler), "/nologo", "/O2", "/W3", "/MT", *compiler_flags, str(source), "app.res", f"/Fe:{target}",
         "/link", "/IMPLIB:unused.lib", *linker_flags],
        environment, work,
    )


def dlls_needed_to_start(dependents_listing: str) -> list[str]:
    """The DLLs Windows loads before a program runs, from ``dumpbin /dependents``.

    The ones it lists after them as delay-loaded are only loaded when first called.
    """
    at_start = dependents_listing.split("following dependencies:", 1)[-1].split("delay load dependencies:", 1)[0]
    return [line.strip() for line in at_start.splitlines() if line.strip().lower().endswith(".dll")]


def _require_no_installed_dlls(exe: Path, python_dir: Path, dumpbin: Path, environment: dict[str, str]) -> None:
    listing = subprocess.run(
        [str(dumpbin), "/nologo", "/dependents", str(exe)], check=True, env=environment, capture_output=True, text=True,
    ).stdout
    needed = dlls_needed_to_start(listing)
    installed = [name for name in needed if (python_dir / name).exists()]
    if installed or not needed:
        raise InstallerBuildError(
            f"{exe.name} needs {', '.join(installed) or 'an unreadable list of DLLs'} to start; "
            f"beside 0.35's files it would load the one of that Python"
        )


def check_they_run(app: Path, version_folder: str) -> None:
    """Start both programs in *app*, laid out as Setup leaves it, and see that they run the Python of *version_folder*.

    Then as after an update that was started once: the update while it comes up, and that version after it didn't, though a
    Skryb is running then. It is that version, which was started in its place.
    """
    import _winapi

    starts, update = app / "starts.txt", app / _AN_UPDATE
    starts.write_text(f"{version_folder}\n", encoding="ascii")
    try:
        _check_both_start(app, version_folder)
        _winapi.CreateJunction(str(app / version_folder), str(update))
        (update / "tried").touch()
        starts.write_text(f"{_AN_UPDATE}\n{version_folder}\n", encoding="ascii")
        with _mutex(f"Local\\Skryb-coming-up-{_AN_UPDATE}"):
            _check_both_start(app, _AN_UPDATE)
        with _mutex("Local\\Skryb"):
            _check_both_start(app, version_folder)
    finally:
        starts.unlink()
        (app / version_folder / "tried").unlink(missing_ok=True)
        if update.exists():
            update.rmdir()


@contextlib.contextmanager
def _mutex(name: str) -> Iterator[None]:
    """As a program that is running has made it."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateMutexW.restype = ctypes.c_void_p
    made = ctypes.c_void_p(kernel.CreateMutexW(None, False, name))
    try:
        yield
    finally:
        kernel.CloseHandle(made)


def _check_both_start(app: Path, version_folder: str) -> None:
    for exe_name, interpreter, *_ in _PROGRAMS:
        _check_it_starts_python(app / "python" / exe_name, app / version_folder / interpreter)


def _check_it_starts_python(exe: Path, interpreter: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        (work / "skryb").mkdir()
        (work / "skryb" / "__init__.py").write_text("", encoding="utf-8")
        (work / "skryb" / "__main__.py").write_text(_REPORTER, encoding="utf-8")
        report = work / "started.json"
        arguments = ["--page", "Größe ✓ and spaces", ""]
        # -m looks in the working folder first, so this runs the stand-in even where Skryb is installed.
        result = subprocess.run([str(exe), str(report), *arguments], cwd=work, timeout=_STARTS_IN_SECONDS)
        started = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
    if result.returncode != 7 or started != [str(interpreter), arguments]:
        raise InstallerBuildError(
            f"{exe.name} did not start the bundled Python as {interpreter.name} does: "
            f"exit code {result.returncode}, reported {started!r}"
        )


def _msvc_toolchain(repo_root: Path) -> tuple[dict[str, str], Path]:
    key = repo_root.resolve()
    with _MSVC_CACHE_LOCK:
        cached = _MSVC_CACHE.get(key)
        if cached is None:
            cached = _load_msvc_finder(repo_root)()
            _MSVC_CACHE[key] = cached
        return cached


def _load_msvc_finder(repo_root: Path):
    spec = importlib.util.spec_from_file_location("skryb_native_tdt_build", repo_root / _MSVC_FINDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._msvc


def _run(command: list[str], environment: dict[str, str], work: Path) -> None:
    # Windows finds a program on the caller's PATH, not the child's, so the SDK tools are looked up here.
    program = _on_path(command[0], environment["PATH"])
    subprocess.run([program, *command[1:]], check=True, env=environment, cwd=work)


def _on_path(program: str, path: str) -> str:
    if Path(program).is_absolute():
        return program
    for folder in path.split(";"):
        if (Path(folder) / program).is_file():
            return str(Path(folder) / program)
    raise InstallerBuildError(f"{program} was not found; install the Windows SDK with Visual Studio's C++ tools")


def _quoted(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '""')
