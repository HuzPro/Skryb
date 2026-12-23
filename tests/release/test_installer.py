"""Tests for assembling the Inno Setup installer.

The installer is compiled by Inno Setup's command-line compiler (ISCC),
parameterised with ``/D`` defines so one ``.iss`` script serves every
build. Constructing those defines and the ISCC argument vector is pure
data work and is tested here; copying the payload and invoking ISCC are
thin I/O steps exercised in CI. The launcher shim and the runtime NOTICE
text are also pinned down, since both ship verbatim to users.
"""

import json
import os
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from release.errors import InstallerBuildError
from release.installer import (
    _INSTALLED_TOOLS,
    _NATIVE_CPU_BUILDS,
    _UI_SHELL_IN_WHEEL,
    _drop_developer_files,
    _require_standalone_runtime,
    _stage_wheel_source,
    build_iscc_args,
    bundle_stdlib_zip,
    contents_digest,
    cmd_shim_text,
    iss_defines,
    notice_text,
    stdlib_zip_name,
)
from skryb.ui.launcher import SETTINGS_WINDOW_FLAG


class TestTellingWhetherAPartChanged:
    def _python(self, folder: Path, *, seconds: int = 0) -> Path:
        """A bundled Python in small; *seconds* moves the time it was built."""
        (folder / "Lib" / "site-packages" / "pip" / "__pycache__").mkdir(parents=True)
        (folder / "python.exe").write_bytes(b"MZ python")
        (folder / "python312.dll").write_bytes(b"MZ dll")
        (folder / "Lib" / "helper.py").write_text("X = 1\n", encoding="utf-8")
        os.utime(folder / "Lib" / "helper.py", (1_765_000_000, 1_765_000_000))
        (folder / "Lib" / "site-packages" / "pip" / "ünïcode.txt").write_text("نعم", encoding="utf-8")
        bundle_stdlib_zip(folder, compiler_exe=Path(sys.executable))
        (folder / "Skryb.exe").write_bytes(b"MZ built at %d" % seconds)
        (folder / "skryb-cli.exe").write_bytes(b"MZ built at %d" % seconds)
        (folder / "Lib" / "site-packages" / "pip" / "__pycache__" / "x.pyc").write_bytes(b"%d" % seconds)
        for path in folder.rglob("*"):
            os.utime(path, (seconds, seconds))
        return folder

    def test_two_builds_of_the_same_python_look_the_same(self, tmp_path: Path):
        first, second = self._python(tmp_path / "a", seconds=1), self._python(tmp_path / "b", seconds=2_000_000)

        assert contents_digest(first) == contents_digest(second)

    @pytest.mark.parametrize("change", [
        lambda python: (python / "python312.dll").write_bytes(b"MZ newer"),
        lambda python: (python / "Lib" / "new.txt").write_text("", encoding="utf-8"),
        lambda python: (python / "python.exe").rename(python / "python3.exe"),
        lambda python: (python / "python312.zip").unlink(),
    ])
    def test_a_file_changed_added_renamed_or_gone_makes_it_look_different(self, tmp_path: Path, change):
        python = self._python(tmp_path / "python")
        before = contents_digest(python)

        change(python)

        assert contents_digest(python) != before


class TestIssDefines:
    def test_says_what_the_python_and_the_requirements_contain(self, tmp_path: Path):
        for folder in ("python", "requirements"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "file.txt").write_text(folder, encoding="utf-8")

        defines = iss_defines("0.2.0", tmp_path, "app.whl")

        assert defines["PythonDigest"] == contents_digest(tmp_path / "python")
        assert defines["PackagesDigest"] == contents_digest(tmp_path / "requirements")
        assert defines["PythonDigest"] != defines["PackagesDigest"]

    def test_carries_the_version_payload_and_wheel(self):
        defines = iss_defines("0.2.0", Path("payload"), "skryb-0.2.0-py3-none-any.whl")

        assert defines["AppVersion"] == "0.2.0"
        assert defines["PayloadDir"] == str(Path("payload"))
        assert defines["WheelFile"] == "skryb-0.2.0-py3-none-any.whl"

    def test_maps_each_target_to_its_requirements_file(self):
        defines = iss_defines("0.2.0", Path("payload"), "app.whl")

        assert defines["ReqCpu"] == "requirements-cpu.txt"
        assert defines["ReqCuda"] == "requirements-nvidia.txt"
        assert defines["ReqRocm"] == "requirements-amd.txt"


class TestBuildIsccArgs:
    def test_turns_each_define_into_a_d_flag(self):
        args = build_iscc_args(
            Path("setup.iss"), Path("dist"), "Skryb-Setup-0.2.0", {"AppVersion": "0.2.0"}
        )

        assert "/DAppVersion=0.2.0" in args

    def test_sets_the_output_dir_and_basename(self):
        args = build_iscc_args(
            Path("setup.iss"), Path("out"), "Skryb-Setup-0.2.0", {}
        )

        assert f"/O{Path('out')}" in args
        assert "/FSkryb-Setup-0.2.0" in args

    def test_passes_the_script_path_last(self):
        args = build_iscc_args(Path("installer/Skryb.iss"), Path("dist"), "x", {})

        assert args[-1] == str(Path("installer/Skryb.iss"))


class TestLauncherShim:
    def test_the_skryb_command_runs_skrybs_own_console_program_with_what_was_typed(self):
        shim = cmd_shim_text()

        assert shim.splitlines() == ["@echo off", r'"%~dp0..\python\skryb-cli.exe" %*']
        # cmd.exe needs CRLF line ends.
        assert shim.endswith("\r\n") and "\n" not in shim.replace("\r\n", "")


class TestValidatingThePythonRuntime:
    def test_accepts_a_standalone_runtime(self, tmp_path: Path):
        (tmp_path / "python.exe").write_text("", encoding="utf-8")
        (tmp_path / "Lib").mkdir()

        _require_standalone_runtime(tmp_path)  # does not raise

    def test_rejects_a_virtualenv_scripts_folder(self, tmp_path: Path):
        # A venv's Scripts folder has python.exe but no sibling Lib/.
        (tmp_path / "python.exe").write_text("", encoding="utf-8")

        with pytest.raises(InstallerBuildError):
            _require_standalone_runtime(tmp_path)


class TestBundlingStdlibZip:
    def test_matches_the_python_dll_version_in_the_runtime_folder(self, tmp_path: Path):
        (tmp_path / "python3.dll").write_bytes(b"")
        (tmp_path / "python312.dll").write_bytes(b"")

        assert stdlib_zip_name(tmp_path) == "python312.zip"

    def test_packs_pure_stdlib_bytecode_and_leaves_site_packages_and_data_loose(self, tmp_path: Path):
        (tmp_path / "python312.dll").write_bytes(b"")
        lib = tmp_path / "Lib"
        (lib / "demo_pkg").mkdir(parents=True)
        (lib / "demo_pkg" / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
        (lib / "demo_pkg" / "sub.py").write_text("def greet(): return 'ok'\n", encoding="utf-8")
        (lib / "helper.py").write_text("X = 1\n", encoding="utf-8")
        (lib / "site-packages" / "third_party").mkdir(parents=True)
        (lib / "site-packages" / "third_party" / "__init__.py").write_text("KEEP = True\n", encoding="utf-8")
        (lib / "ensurepip").mkdir(parents=True)
        (lib / "ensurepip" / "__init__.py").write_text("WHEEL = True\n", encoding="utf-8")
        (lib / "ctypes" / "macholib").mkdir(parents=True)
        (lib / "ctypes" / "macholib" / "README.ctypes").write_text("keep data\n", encoding="utf-8")
        (lib / "ctypes" / "__init__.py").write_text("C = 1\n", encoding="utf-8")

        zip_path = bundle_stdlib_zip(tmp_path, compiler_exe=Path(sys.executable))

        assert zip_path == tmp_path / "python312.zip"
        with zipfile.ZipFile(zip_path) as archive:
            names = set(archive.namelist())
        assert names == {"helper.pyc", "demo_pkg/__init__.pyc", "demo_pkg/sub.pyc", "ctypes/__init__.pyc"}
        assert not (lib / "helper.py").exists()
        assert not (lib / "demo_pkg").exists()
        assert (lib / "site-packages" / "third_party" / "__init__.py").is_file()
        assert (lib / "ensurepip" / "__init__.py").is_file()
        assert (lib / "ctypes" / "macholib" / "README.ctypes").is_file()


class TestLeavingOutWhatOnlyDevelopersNeed:
    def test_the_headers_the_editor_and_the_demos_go_and_the_rest_stays(self, tmp_path: Path):
        gone = ("include", "libs", "Lib/idlelib", "Lib/turtledemo", "Lib/ensurepip", "tcl/tk8.6/demos")
        kept = ("Lib/site-packages/pip", "Lib/venv", "Lib/tkinter", "tcl/tk8.6/ttk", "DLLs")
        for folder in (*gone, *kept):
            (tmp_path / folder / "inner").mkdir(parents=True)
            (tmp_path / folder / "inner" / "file.txt").write_text("x", encoding="utf-8")

        _drop_developer_files(tmp_path)

        assert not [folder for folder in gone if (tmp_path / folder).exists()]
        assert all((tmp_path / folder / "inner" / "file.txt").is_file() for folder in kept)


class TestRuntimeNotice:
    def test_states_the_python_runtime_and_runtime_installed_packages(self):
        notice = notice_text("0.2.0")

        assert "0.2.0" in notice
        assert "Python Software Foundation" in notice
        assert "THIRD-PARTY-NOTICES" in notice
        assert "LICENSE" in notice

    def test_states_the_app_is_apache_licensed_not_proprietary(self):
        notice = notice_text("0.2.0")

        assert "Apache License" in notice
        assert "Huzaifa Tatari" in notice
        assert "proprietary" not in notice.lower()


def _fake_repo(root: Path, *, ui_built: bool = True, engine_built: bool = True) -> Path:
    repo = root / "repo"
    (repo / "skryb").mkdir(parents=True)
    (repo / "skryb" / "__init__.py").write_text("", encoding="utf-8")
    for name in ("pyproject.toml", "LICENSE.txt", "NOTICE"):
        (repo / name).write_text(name, encoding="utf-8")
    if ui_built:
        window = repo / "ui" / "src-tauri" / "target" / "release" / "skryb_ui.dll"
        window.parent.mkdir(parents=True)
        window.write_bytes(b"MZ settings window")
    if engine_built:
        dll = repo / "native" / "engine" / "build" / "qasr.dll"
        dll.parent.mkdir(parents=True)
        dll.write_bytes(b"MZ native engine")
        parakeet = repo / "native" / "parakeet" / "build" / "npk.dll"
        parakeet.parent.mkdir(parents=True)
        parakeet.write_bytes(b"MZ native parakeet")
        diarizer = repo / "native" / "diar" / "build" / "nd.dll"
        diarizer.parent.mkdir(parents=True)
        diarizer.write_bytes(b"MZ native diarizer")
        for amd in (dll, parakeet, diarizer):
            amd.with_name(f"{amd.stem}_cuda.dll").write_bytes(b"MZ nvidia " + amd.name.encode())
        decoder = repo / "native" / "tdt" / "build" / "tdt_cpu.dll"
        decoder.parent.mkdir(parents=True)
        decoder.write_bytes(b"MZ cpu decoder")
        for build in _NATIVE_CPU_BUILDS:
            (repo / build).parent.mkdir(parents=True, exist_ok=True)
            (repo / build).write_bytes(b"MZ " + build.name.encode())
    (repo / "skryb" / "transcription").mkdir()
    (root / "scratch").mkdir()
    return repo


class TestStageWheelSource:
    def test_stages_package_metadata_and_license_files(self, tmp_path):
        # pyproject.toml declares `license-files = ["LICENSE.txt", "NOTICE"]`,
        # so the staged wheel source must carry them or the build fails.
        repo = _fake_repo(tmp_path)

        source = _stage_wheel_source(repo, tmp_path / "scratch")

        assert (source / "pyproject.toml").is_file()
        assert (source / "LICENSE.txt").is_file()
        assert (source / "NOTICE").is_file()
        assert (source / "skryb" / "__init__.py").is_file()

    def test_puts_the_built_settings_window_where_the_installed_app_looks(self, tmp_path):
        repo = _fake_repo(tmp_path)

        source = _stage_wheel_source(repo, tmp_path / "scratch")

        shipped = source / "skryb" / "ui-bin" / "skryb_ui.dll"
        assert shipped.read_bytes() == b"MZ settings window"

    def test_puts_the_native_engine_where_the_installed_app_looks(self, tmp_path):
        repo = _fake_repo(tmp_path)

        source = _stage_wheel_source(repo, tmp_path / "scratch")

        assert (source / "skryb" / "transcription" / "qasr.dll").read_bytes() == b"MZ native engine"
        assert (source / "skryb" / "transcription" / "npk.dll").read_bytes() == b"MZ native parakeet"
        assert (source / "skryb" / "transcription" / "nd.dll").read_bytes() == b"MZ native diarizer"
        assert (source / "skryb" / "transcription" / "tdt_cpu.dll").read_bytes() == b"MZ cpu decoder"

    def test_puts_every_build_of_the_processor_engines_there_too(self, tmp_path):
        source = _stage_wheel_source(_fake_repo(tmp_path), tmp_path / "scratch")

        for name in (f"{engine}_cpu_{build}.dll" for engine in ("npk", "qasr", "nd") for build in ("avx2", "avxvnni", "avx512")):
            assert (source / "skryb" / "transcription" / name).read_bytes() == b"MZ " + name.encode()

    def test_puts_each_engines_nvidia_build_beside_it(self, tmp_path):
        repo = _fake_repo(tmp_path)

        source = _stage_wheel_source(repo, tmp_path / "scratch")

        for name in ("qasr", "npk", "nd"):
            assert (source / "skryb" / "transcription" / f"{name}_cuda.dll").read_bytes() == b"MZ nvidia " + f"{name}.dll".encode()

    def test_refuses_to_build_an_installer_without_an_nvidia_build(self, tmp_path):
        repo = _fake_repo(tmp_path)
        (repo / "native" / "diar" / "build" / "nd_cuda.dll").unlink()

        with pytest.raises(InstallerBuildError, match=r"nd_cuda\.dll is missing.*native/cuda/build\.py"):
            _stage_wheel_source(repo, tmp_path / "scratch")

    def test_refuses_to_build_an_installer_without_the_native_parakeet_engine(self, tmp_path):
        repo = _fake_repo(tmp_path)
        (repo / "native" / "parakeet" / "build" / "npk.dll").unlink()

        with pytest.raises(InstallerBuildError, match=r"native/parakeet/build\.sh"):
            _stage_wheel_source(repo, tmp_path / "scratch")

    def test_refuses_to_build_an_installer_without_the_npu_engines_cpu_decoder(self, tmp_path):
        repo = _fake_repo(tmp_path)
        (repo / "native" / "tdt" / "build" / "tdt_cpu.dll").unlink()

        with pytest.raises(InstallerBuildError, match=r"native/tdt/build\.py"):
            _stage_wheel_source(repo, tmp_path / "scratch")

    def test_refuses_to_build_an_installer_without_one_of_the_processor_engines(self, tmp_path):
        repo = _fake_repo(tmp_path)
        (repo / "native" / "cpu" / "build" / "npk_cpu_avxvnni.dll").unlink()

        with pytest.raises(InstallerBuildError, match=r"native/cpu/build\.py"):
            _stage_wheel_source(repo, tmp_path / "scratch")

    def test_refuses_to_build_an_installer_without_the_native_engine(self, tmp_path):
        repo = _fake_repo(tmp_path, engine_built=False)

        with pytest.raises(InstallerBuildError, match=r"native/engine/build\.sh"):
            _stage_wheel_source(repo, tmp_path / "scratch")

    def test_refuses_to_build_an_installer_without_the_settings_window(self, tmp_path):
        repo = _fake_repo(tmp_path, ui_built=False)

        with pytest.raises(InstallerBuildError, match=r"build_ui\.ps1"):
            _stage_wheel_source(repo, tmp_path / "scratch")


_SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "installer" / "Skryb.iss"


def _packaged_patterns() -> set[str]:
    """The files pyproject.toml puts in the wheel beside the code, with the globs it uses filled in."""
    with (_SETUP_SCRIPT.parents[1] / "pyproject.toml").open("rb") as handle:
        patterns = tomllib.load(handle)["tool"]["setuptools"]["package-data"]["skryb"]
    return {"skryb/" + pattern.replace("ui-bin/*.dll", "ui-bin/skryb_ui.dll") for pattern in patterns}


def _setup_script_section(name: str) -> list[str]:
    """The entries of one section of the Setup script, comments left out."""
    section = _SETUP_SCRIPT.read_text(encoding="utf-8").split(f"[{name}]", 1)[1].split("\n[", 1)[0]
    return [line.strip() for line in section.splitlines() if line.strip() and not line.lstrip().startswith(";")]


def _entry(line: str) -> dict[str, str]:
    """``Name: "a"; Filename: "b"`` as a dict."""
    return {key.strip(): value.strip().strip('"') for key, value in (part.split(":", 1) for part in line.split(";"))}


class TestTheSetupScript:
    def test_every_shortcut_that_opens_the_app_starts_skrybs_own_exe(self):
        shortcuts = [_entry(line) for line in _setup_script_section("Icons")]
        opens_the_app = [shortcut for shortcut in shortcuts if "Uninstall" not in shortcut["Name"]]

        assert [shortcut["Name"] for shortcut in opens_the_app] == [r"{group}\{#AppName}", r"{autodesktop}\{#AppName}"]
        for shortcut in opens_the_app:
            # Through pythonw.exe, Windows lists the running app as "Python".
            assert shortcut["Filename"] == r"{app}\python\{#AppName}.exe"
            assert "Parameters" not in shortcut
            assert shortcut["WorkingDir"] == "{app}"
            # The file Skryb repaints in the colour chosen in Settings.
            assert shortcut["IconFilename"] == r"{app}\skryb.ico"

    def test_the_app_reopened_after_an_update_is_skrybs_own_exe(self):
        reopened = [_entry(line) for line in _setup_script_section("Run")]

        assert len(reopened) == 1
        assert reopened[0]["Filename"] == r"{app}\python\{#AppName}.exe"
        assert "Parameters" not in reopened[0]
        assert reopened[0]["WorkingDir"] == "{app}"
        # A silent in-app update must reopen Skryb, so this never gets skipifsilent.
        assert reopened[0]["Flags"].split() == ["nowait", "postinstall"]

    def test_nothing_setup_links_or_starts_runs_the_app_through_python(self):
        entries = _setup_script_section("Icons") + _setup_script_section("Run")

        assert not [line for line in entries if "python.exe" in line.lower() or "pythonw.exe" in line.lower()]

    def test_shortcuts_left_by_earlier_versions_are_pointed_at_skrybs_own_exe_on_every_install(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        after_copying = code.split("if CurStep = ssPostInstall then", 1)[1].split("if CurStep = ssDone then", 1)[0]

        assert "PointOldShortcutsAtSkryb();" in after_copying
        # WScript.Shell reads a shortcut as empty when its path has a character outside the system
        # code page, so one named "Skryb ✓.lnk" would be skipped. Explorer's own object reads it.
        assert "CreateOleObject('Shell.Application')" in code
        assert "WScript.Shell')" not in code
        assert code.isascii(), "Setup reads the script as ANSI: a character outside ASCII in it is a gamble"
        # The desktop, the Start menu with its Startup folder, and where taskbar pins are kept.
        for folder in ("{userdesktop}", "{userprograms}", r"{userappdata}\Microsoft\Internet Explorer\Quick Launch"):
            assert f"ExpandConstant('{folder}')" in code

    def test_the_running_skryb_exe_is_moved_aside_before_setup_looks_for_programs_to_close(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        # Setup calls PrepareToInstall first, then asks Windows what is using the files it will copy.
        before_the_copy = code.split("function PrepareToInstall(", 1)[1].split("end;", 1)[0]
        when_setup_ends = code.split("procedure DeinitializeSetup();", 1)[1].split("end;", 1)[0]

        assert "SetRunningAppExeAside();" in before_the_copy
        # An install that stopped before the copy must not leave the shortcuts without their exe.
        assert "SettleAppExeSetAside();" in when_setup_ends

    def test_only_an_in_app_update_leaves_parts_out_and_only_when_nothing_in_them_changed(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        still_installed = code.split("function StillInstalled(", 1)[1].split("end;", 1)[0]
        before_the_copy = code.split("function PrepareToInstall(", 1)[1].split("end;", 1)[0]
        entries = [_entry(line) for line in _setup_script_section("Files")]
        skipped = [entry["Source"] for entry in entries if "Check" in entry]

        assert "UpdatingCopyPid() > 0" in still_installed and "<> ''" in still_installed
        # Setup asks which files it will copy right after this, to see what is using them.
        assert "FindWhatToKeep();" in before_the_copy
        assert skipped == [r"{#PayloadDir}\python\*"]

    def test_skrybs_own_programs_are_copied_even_when_the_python_is_kept(self):
        entries = {entry["Source"]: entry for entry in map(_entry, _setup_script_section("Files"))}

        for program in (r"{#PayloadDir}\python\{#AppName}.exe", r"{#PayloadDir}\python\{#CliName}-cli.exe"):
            assert "Check" not in entries[program]
        assert entries[r"{#PayloadDir}\python\*"]["Excludes"] == r"\{#AppName}.exe,\{#CliName}-cli.exe"

    def test_a_part_is_noted_as_installed_only_after_it_is(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        steps = code.split("procedure CurStepChanged(", 1)[1].split("procedure CurUninstallStepChanged(", 1)[0]
        packages = code.split("function InstallPackages(", 1)[1].split("procedure InitializeWizard", 1)[0]

        copying, copied = steps.split("if CurStep = ssPostInstall then", 1)
        assert "NoteInstalled('Python', '')" in copying
        assert "NoteInstalled('Python', '{#PythonDigest}')" in copied
        assert packages.index("NoteInstalled('Packages', '')") < packages.index("InstallApp()") < packages.index(
            "NoteInstalled('Packages', ChosenPackages())",
        )

    def test_setup_stops_before_it_copies_anything_when_another_program_uses_a_file(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        steps = code.split("procedure CurStepChanged(", 1)[1]
        # ssInstall comes before the first file is copied, and Abort() still stops Setup there.
        before_copying = steps.split("if CurStep = ssInstall then", 1)[1].split("if CurStep = ssPostInstall then", 1)[0]

        assert before_copying.index("StopIfFilesAreHeld();") < before_copying.index("NoteInstalled(")
        assert "Abort();" in code.split("procedure StopIfFilesAreHeld();", 1)[1].split("{ ---", 1)[0]

    def test_a_running_skryb_is_closed_before_setup_gives_up_on_the_files_it_holds(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        waiting = code.split("function WaitForHeldFiles(", 1)[1].split("{ Before the first file", 1)[0]
        closing = code.split("procedure CloseProgramsUsing(", 1)[1].split("{ Some programs", 1)[0]
        allowed = code.split("function MayCloseWhatIsInTheWay(", 1)[1].split("end;", 1)[0]

        # Setup's own request to close programs comes after ssInstall. Left to that, 0.31.0 and 0.32.0
        # stopped with "Another program is using python3.dll" whenever Skryb was open.
        assert waiting.index("FirstHeldFile();") < waiting.index("CloseProgramsUsing(HeldFile);") < waiting.index("Sleep(")
        assert "MayCloseWhatIsInTheWay()" in waiting
        assert closing.index("RmRegisterResources(") < closing.index("RmShutdown(") < closing.index("RmEndSession(")
        # Without force Windows leaves a program that has no window open, which Skryb mostly is.
        assert "RmShutdown(Session, RM_FORCE_SHUTDOWN, 0)" in closing
        # Someone who answered "do not close them" is asked to close the program instead.
        assert "WizardForm.PreparingYesRadio.Checked" in allowed and "'/NOCLOSEAPPLICATIONS'" in allowed

    def test_a_stuck_skryb_is_closed_even_when_the_update_keeps_its_python(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        also_looked_at = code.split("procedure RegisterExtraCloseApplicationsResources();", 1)[1].split("end;", 1)[0]

        # Setup closes what uses the files it copies, and such an update copies none that Skryb has open.
        assert r"ExpandConstant('{app}\python\python3.dll')" in also_looked_at

    def test_an_update_that_stops_starts_the_skryb_it_closed(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        when_setup_ends = code.split("procedure DeinitializeSetup();", 1)[1].split("end;", 1)[0]
        reopening = code.split("procedure ReopenAfterStoppedUpdate();", 1)[1].split("{ Setup ending", 1)[0]

        # Its exe is back under its own name first, and a finished install is started by [Run].
        in_order = ["SettleAppExeSetAside();", "if InstallFinished then", "ReopenAfterStoppedUpdate();"]
        assert [when_setup_ends.index(line) for line in in_order] == sorted(when_setup_ends.index(line) for line in in_order)
        assert "UpdatingCopyPid() <= 0" in reopening
        assert r"ExpandConstant('{app}\python\{#AppName}.exe')" in reopening

    def test_updates_leave_no_wheels_or_half_deleted_packages_behind(self):
        cleared = {_entry(line)["Name"] for line in _setup_script_section("InstallDelete")}
        wheels = next(_entry(line) for line in _setup_script_section("Files") if "wheels" in line)

        assert {r"{app}\wheels\*.whl", r"{app}\python\Lib\site-packages\~*"} <= cleared
        assert "deleteafterinstall" in wheels["Flags"].split()

    def test_every_install_and_update_writes_the_file_skryb_starts_from_once_the_new_version_is_there(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        installing = code.split("function InstallDependencies(", 1)[1].split("{ ---", 1)[0]
        writing = code.split("procedure WriteStartupFile();", 1)[1].split("end;", 1)[0]
        cleared = {_entry(line)["Name"] for line in _setup_script_section("InstallDelete")}

        # An update that keeps the packages brings a new Skryb all the same.
        in_order = ["InstallApp()", "WriteStartupFile();", "not KeepsPackages then"]
        assert [installing.index(step) for step in in_order] == sorted(installing.index(step) for step in in_order)
        # Isolated, or it could take in libraries of a Python 3.12 the user has installed.
        assert r"""'-I "' + ExpandConstant('{app}\tools\release\startup_file.py')""" in writing
        assert "startup_file.py" in _INSTALLED_TOOLS
        assert r"{app}\python\Lib\site-packages\skryb\modules.bin" in cleared

    def test_an_old_settings_window_is_found_whichever_program_it_runs_as(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        closing = code.split("procedure WaitForOldSettingsWindows(", 1)[1].split("end;", 1)[0]

        # Up to 0.18 the window was skryb-ui.exe; now it is Skryb.exe started with this flag.
        assert "''skryb-ui.exe''" in closing
        assert "''{#AppName}.exe''" in closing
        assert f"'' {SETTINGS_WINDOW_FLAG}''" in closing

    def test_after_a_failed_update_the_window_gets_time_to_hand_over_but_is_never_closed(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        waiting = code.split("procedure WaitForOldSettingsWindows(", 1)[1].split("end;", 1)[0]
        reopening = code.split("procedure ReopenAfterStoppedUpdate();", 1)[1].split("{ Setup ending", 1)[0]

        assert waiting.index("Wait-Process") < waiting.index("if ThenClose then") < waiting.index("Stop-Process")
        # First, or the Skryb it starts would not find the page the window was on.
        assert reopening.index("WaitForOldSettingsWindows(False);") < reopening.index("Exec(")
        assert "WaitForOldSettingsWindows(not InstallFailed);" in code

    def test_the_old_settings_window_is_closed_after_setup_run_by_hand_too(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        after_copying = code.split("if CurStep = ssPostInstall then", 1)[1].split("if CurStep = ssDone then", 1)[0]

        # Left open, it takes the place of the new Skryb's window. A Skryb without a model then took
        # its own window for closed and quit with "Skryb needs a model before it can work".
        assert after_copying.index("InstallDependencies()") < after_copying.index("WaitForOldSettingsWindows(")
        assert "UpdatingCopyPid()" not in after_copying

    def test_uninstalling_closes_an_open_skryb_before_its_files_are_deleted(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]
        before_deleting = code.split("if CurUninstallStep = usUninstall then", 1)[1]
        allowed = code.split("function MayCloseWhatIsInTheWay(", 1)[1].split("{ Setup asks Windows", 1)[0]

        # Up to 0.32.1 it stayed running, and its folder was left behind.
        assert "WaitForHeldFiles();" in before_deleting
        # The uninstaller has no wizard, so reading its page there would stop with an error.
        assert allowed.index("if IsUninstaller() then") < allowed.index("WizardForm.")

    def test_uninstalling_takes_what_the_window_keeps_for_itself_and_an_update_leaves_it(self):
        window = json.loads((_SETUP_SCRIPT.parents[1] / "ui" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
        folder = "{localappdata}\\" + window["identifier"]

        assert {"Type": "filesandordirs", "Name": folder} in [_entry(line) for line in _setup_script_section("UninstallDelete")]
        assert folder not in {_entry(line)["Name"] for line in _setup_script_section("InstallDelete")}

    def test_a_silent_update_never_waits_on_a_message_nobody_sees(self):
        code = _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]

        assert "MsgBox(" in code
        assert code.count("MsgBox(") == code.count("SuppressibleMsgBox(")

    def test_skryb_exe_looks_for_the_settings_window_where_the_wheel_puts_it(self):
        host = (_SETUP_SCRIPT.parents[1] / "native" / "host" / "skryb_host.c").read_text(encoding="utf-8")
        beside_the_exe = "Lib/site-packages/" + _UI_SHELL_IN_WHEEL

        assert 'L"' + beside_the_exe.replace("/", r"\\") + '"' in host
        assert f'L"{SETTINGS_WINDOW_FLAG}"' in host
        assert _UI_SHELL_IN_WHEEL in _packaged_patterns()

    def test_the_skryb_it_reopens_after_an_update_can_follow_the_users_own_folder_links(self):
        directives = _setup_script_section("Setup")

        # Left on (Inno Setup's default since 6.7.0), the reopened app inherits the guard and
        # every model folder that is a junction to another drive fails to open with error 448.
        assert "RedirectionGuard=no" in directives
        assert "PrivilegesRequired=lowest" in directives
