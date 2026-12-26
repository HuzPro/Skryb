"""Tests for the details compiled into Skryb.exe and skryb-cli.exe.

Compiling them needs Visual Studio and the bundled Python, so that runs in the installer build,
which also starts each exe and checks the Python it brings up. What is tested here is the data
that build is given: the version numbers, the resources, and the stack size read from Python's exe.
"""

import struct
import threading
from pathlib import Path, PureWindowsPath

import pytest

import release.app_exe as app_exe
from release.app_exe import CONSOLE_EXE, HOST_DLL, WINDOWED_EXE, build_host, build_programs, dlls_needed_to_start, file_version, resource_script, stack_size
from release.errors import InstallerBuildError


class TestTheVersionWindowsStores:
    @pytest.mark.parametrize(
        ("version", "numbers"),
        [
            ("0.18.1", (0, 18, 1, 0)),
            ("1.0", (1, 0, 0, 0)),
            ("2", (2, 0, 0, 0)),
            ("10.20.30.40", (10, 20, 30, 40)),
            ("0.0.0", (0, 0, 0, 0)),
            ("65535.65535.65535", (65535, 65535, 65535, 0)),
        ],
    )
    def test_a_release_version_becomes_four_numbers(self, version, numbers):
        assert file_version(version) == numbers

    @pytest.mark.parametrize("version", ["0.19.0rc1", "0.19.0.dev3+g1a2b3c4", "0.19.0-beta", "0.19.0 ", "0.19.0.1.2"])
    def test_whatever_follows_the_numbers_is_left_out(self, version):
        assert file_version(version)[:3] == (0, 19, 0)

    @pytest.mark.parametrize("version", ["", " ", "v0.18.1", "rc1", ".5", "٣.١", "-1.0"])
    def test_a_version_that_does_not_start_with_a_number_is_refused(self, version):
        with pytest.raises(InstallerBuildError, match="doesn't start with a number"):
            file_version(version)

    def test_a_number_windows_cannot_store_is_refused(self):
        with pytest.raises(InstallerBuildError, match="65535"):
            file_version("0.65536.0")


class TestTheResourcesOfAnExe:
    def test_task_manager_is_given_the_apps_name_and_the_release_version(self):
        script = resource_script("0.18.1", WINDOWED_EXE, Path("skryb.ico"), Path("python.manifest"))

        assert 'VALUE "FileDescription", "Skryb"' in script
        assert 'VALUE "ProductName", "Skryb"' in script
        assert 'VALUE "FileVersion", "0.18.1"' in script
        assert 'VALUE "ProductVersion", "0.18.1"' in script
        assert "FILEVERSION 0,18,1,0" in script
        assert "PRODUCTVERSION 0,18,1,0" in script

    @pytest.mark.parametrize(("exe", "internal"), [(WINDOWED_EXE, "Skryb"), (CONSOLE_EXE, "skryb-cli")])
    def test_each_exe_is_named_as_itself_and_described_as_skryb(self, exe, internal):
        script = resource_script("0.18.1", exe, Path("skryb.ico"), Path("python.manifest"))

        assert f'VALUE "OriginalFilename", "{exe}"' in script
        assert f'VALUE "InternalName", "{internal}"' in script
        assert 'VALUE "FileDescription", "Skryb"' in script

    def test_windows_is_told_which_of_them_is_a_library_and_that_one_has_no_manifest(self):
        library = resource_script("0.36.0", HOST_DLL, Path("skryb.ico"), extra_icons={2: Path("dark.ico")})
        program = resource_script("1.0", WINDOWED_EXE, Path("skryb.ico"), Path("python.manifest"))

        assert "FILETYPE 2L" in library and " 24 " not in library
        assert "FILETYPE 1L" in program and '1 24 "python.manifest"' in program

    def test_a_pre_release_keeps_its_full_name_in_the_text_and_only_numbers_in_the_header(self):
        script = resource_script("0.19.0rc1", WINDOWED_EXE, Path("skryb.ico"), Path("python.manifest"))

        assert 'VALUE "FileVersion", "0.19.0rc1"' in script
        assert "FILEVERSION 0,19,0,0" in script

    def test_the_icon_and_the_manifest_are_compiled_in_from_any_folder(self):
        folder = r"C:\Users\Zoë O'Hara\Skryb builds (new)"

        script = resource_script("0.18.1", WINDOWED_EXE, PureWindowsPath(folder, "skryb.ico"), PureWindowsPath(folder, "python.manifest"))

        # A backslash is doubled, or the resource compiler would read it as an escape.
        assert r'''1 ICON "C:\\Users\\Zoë O'Hara\\Skryb builds (new)\\skryb.ico"''' in script
        assert r'''1 24 "C:\\Users\\Zoë O'Hara\\Skryb builds (new)\\python.manifest"''' in script
        assert script.startswith("#pragma code_page(65001)")

    def test_extra_tray_loading_icons_are_compiled_under_their_resource_ids(self):
        folder = r"C:\Users\Zoë O'Hara\Skryb builds (new)"
        script = resource_script(
            "0.24.1",
            WINDOWED_EXE,
            PureWindowsPath(folder, "skryb.ico"),
            PureWindowsPath(folder, "python.manifest"),
            extra_icons={
                2: PureWindowsPath(folder, "tray-loading-dark.ico"),
                3: PureWindowsPath(folder, "tray-loading-light.ico"),
            },
        )

        assert r'''1 ICON "C:\\Users\\Zoë O'Hara\\Skryb builds (new)\\skryb.ico"''' in script
        assert r'''2 ICON "C:\\Users\\Zoë O'Hara\\Skryb builds (new)\\tray-loading-dark.ico"''' in script
        assert r'''3 ICON "C:\\Users\\Zoë O'Hara\\Skryb builds (new)\\tray-loading-light.ico"''' in script

    def test_committed_tray_loading_icons_are_transparent_blue_marks_not_the_green_logo(self):
        from PIL import Image

        brand = Path(__file__).resolve().parents[2] / "brand"
        for name in ("tray-loading-dark.ico", "tray-loading-light.ico"):
            with Image.open(brand / name) as icon:
                rgba = icon.convert("RGBA")
                assert rgba.getpixel((0, 0))[3] == 0, f"{name} must not have a solid square tile"
                raw = rgba.tobytes()
                opaque = [raw[i : i + 4] for i in range(0, len(raw), 4) if raw[i + 3] > 200]
                assert opaque, f"{name} should draw visible mark pixels"
                # Loading palette is blue-dominant, never the emerald app logo.
                assert sum(px[2] for px in opaque) > sum(px[1] for px in opaque)


def _exe_reserving(stack: int, header_at: int = 0x80) -> bytes:
    """The start of a 64-bit program file whose header asks for ``stack`` bytes of stack."""
    dos = bytearray(header_at)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, header_at)
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<QQ", optional, 72, stack, 4096)
    return bytes(dos) + b"PE\0\0" + bytes(20) + bytes(optional)


class TestTheStackAnExeReserves:
    @pytest.mark.parametrize("stack", [2_000_000, 1_048_576, 8_388_608, 0])
    def test_it_is_read_from_the_programs_header(self, tmp_path, stack):
        exe = tmp_path / "pythonw.exe"
        exe.write_bytes(_exe_reserving(stack))

        assert stack_size(exe) == stack

    def test_the_header_is_found_wherever_the_file_puts_it(self, tmp_path):
        exe = tmp_path / "python.exe"
        exe.write_bytes(_exe_reserving(2_000_000, header_at=0x108) + bytes(50_000))

        assert stack_size(exe) == 2_000_000


_SKRYB_EXE_DEPENDENTS = """
Dump of file C:/payload/python/Skryb.exe

File Type: EXECUTABLE IMAGE

  Image has the following dependencies:

    api-ms-win-crt-heap-l1-1-0.dll
    api-ms-win-crt-runtime-l1-1-0.dll
    KERNEL32.dll
    api-ms-win-crt-string-l1-1-0.dll

  Image has the following delay load dependencies:

    python312.dll

  Summary

       11000 .data
        3000 .text
"""

_PYTHONW_EXE_DEPENDENTS = """
Dump of file C:/payload/python/pythonw.exe

File Type: EXECUTABLE IMAGE

  Image has the following dependencies:

    python312.dll
    VCRUNTIME140.dll
    api-ms-win-crt-runtime-l1-1-0.dll
    KERNEL32.dll

  Summary

        1000 .data
"""


class TestTheDllsAnExeNeedsToStart:
    def test_a_dll_loaded_only_on_first_use_is_not_one_of_them(self):
        assert dlls_needed_to_start(_SKRYB_EXE_DEPENDENTS) == [
            "api-ms-win-crt-heap-l1-1-0.dll", "api-ms-win-crt-runtime-l1-1-0.dll", "KERNEL32.dll",
            "api-ms-win-crt-string-l1-1-0.dll",
        ]

    def test_an_exe_linked_like_pythons_own_needs_the_install_folders_dlls(self):
        assert dlls_needed_to_start(_PYTHONW_EXE_DEPENDENTS)[:2] == ["python312.dll", "VCRUNTIME140.dll"]

    @pytest.mark.parametrize("listing", ["", "dumpbin : fatal error LNK1181: cannot open input file", "\n\n  Summary\n"])
    def test_a_listing_that_names_no_dll_gives_none(self, listing):
        assert dlls_needed_to_start(listing) == []


class TestMsvcToolchainAndParallelBuilds:
    def test_msvc_lookup_is_cached_across_concurrent_calls(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(app_exe, "_MSVC_CACHE", {})
        calls = 0
        barrier = threading.Barrier(2)

        def fake_finder():
            nonlocal calls
            calls += 1
            return {"PATH": "C:\\msvc"}, Path("C:\\msvc\\cl.exe")

        monkeypatch.setattr(app_exe, "_load_msvc_finder", lambda _root: fake_finder)
        results: list[tuple[dict[str, str], Path]] = []

        def worker() -> None:
            barrier.wait()
            results.append(app_exe._msvc_toolchain(tmp_path))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert calls == 1
        assert len(results) == 2
        assert results[0] == results[1]

    def test_build_programs_compiles_both_exes_and_checks_each(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(app_exe, "_MSVC_CACHE", {})
        monkeypatch.setattr(app_exe, "_load_msvc_finder", lambda _root: (lambda: ({"PATH": "C:\\msvc"}, Path("C:\\msvc\\cl.exe"))))
        monkeypatch.setattr(app_exe, "manifest_of", lambda _exe: b"<assembly/>")
        monkeypatch.setattr(app_exe, "stack_size", lambda _exe: 2_000_000)

        compiled: list[str] = []
        checked: list[str] = []
        lock = threading.Lock()

        def fake_compile(_compiler, _env, _work, _src, _res, target: Path, _cflags, _lflags) -> None:
            target.write_bytes(b"MZ")
            with lock:
                compiled.append(target.name)

        def fake_check(exe: Path, _python_dir: Path, _dumpbin: Path, _env: dict[str, str]) -> None:
            with lock:
                checked.append(exe.name)

        monkeypatch.setattr(app_exe, "_compile_and_link", fake_compile)
        monkeypatch.setattr(app_exe, "_require_no_installed_dlls", fake_check)

        build_programs(tmp_path / "repo", tmp_path / "python", tmp_path / "programs")

        assert set(compiled) == {WINDOWED_EXE, CONSOLE_EXE}
        assert set(checked) == {WINDOWED_EXE, CONSOLE_EXE}

    def test_build_host_uses_explicit_python_headers_dir_when_provided(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(app_exe, "_MSVC_CACHE", {})
        monkeypatch.setattr(app_exe, "_load_msvc_finder", lambda _root: (lambda: ({"PATH": "C:\\msvc"}, Path("C:\\msvc\\cl.exe"))))

        recorded: list[tuple[Path, tuple[str, ...], tuple[str, ...]]] = []

        def fake_compile(_compiler, _env, _work, _src, _res, target: Path, cflags: tuple[str, ...], lflags: tuple[str, ...]) -> None:
            recorded.append((target, cflags, lflags))

        monkeypatch.setattr(app_exe, "_compile_and_link", fake_compile)
        staged = tmp_path / "staged"
        headers = tmp_path / "standalone-python"

        build_host(tmp_path / "repo", staged, "99.0.0")
        build_host(tmp_path / "repo", staged, "99.0.0", python_headers_dir=headers)

        assert recorded[0][0] == staged / HOST_DLL
        assert f"/I{staged / 'include'}" in recorded[0][1]
        assert f"/LIBPATH:{staged / 'libs'}" in recorded[0][2]
        assert recorded[1][0] == staged / HOST_DLL
        assert f"/I{headers / 'include'}" in recorded[1][1]
        assert f"/LIBPATH:{headers / 'libs'}" in recorded[1][2]
