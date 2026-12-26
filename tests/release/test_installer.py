"""Tests for assembling the Inno Setup installer.

The installer is compiled by Inno Setup's command-line compiler (ISCC),
parameterised with ``/D`` defines so one ``.iss`` script serves every
build. Constructing those defines and the ISCC argument vector is pure
data work and is tested here; copying the payload and invoking ISCC are
thin I/O steps exercised in CI. The launcher shim and the runtime NOTICE
text are also pinned down, since both ship verbatim to users.
"""

import base64
import csv
import hashlib
import io
import json
import os
import re
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

import build_installer
import release.installer as installer_module
from release.errors import InstallerBuildError
from release.installer import (
    _NATIVE_CPU_BUILDS,
    _UI_SHELL_IN_WHEEL,
    _build_wheel_command,
    _drop_what_nothing_uses,
    _install_requirements_command,
    _install_wheel_command,
    _require_standalone_runtime,
    _rewrite_metadata_version,
    _rewrite_skryb_dist_info,
    _stage_wheel_source,
    build_iscc_args,
    bundle_site_packages_zip,
    bundle_stdlib_zip,
    clone_payload_for_version,
    cmd_shim_text,
    iss_defines,
    notice_text,
    stdlib_zip_name,
)
from skryb.core.build_info import _version_from_dist_info
from skryb.core.installed_versions import LEFT_BY_SETUPS_UP_TO_035, PYTHON_UP_TO_035
from skryb.transcription.pytorch_files import FILES as PYTORCH_FILES
from skryb.ui.launcher import FROM_FLAG, SETTINGS_WINDOW_FLAG

_REPO = Path(__file__).resolve().parents[2]


class TestIssDefines:
    def test_carries_the_version_the_payload_and_the_room_it_takes_on_a_disk_with_some_to_spare(self, tmp_path):
        (tmp_path / "version" / "Lib").mkdir(parents=True)
        (tmp_path / "version" / "python312.dll").write_bytes(bytes(7_000_000))
        for number in range(500):  # each takes a whole block of 4 KB
            (tmp_path / "version" / "Lib" / f"{number}.py").write_text("x = 1\n", encoding="utf-8")

        defines = iss_defines("0.2.0", tmp_path)

        assert (defines["AppVersion"], defines["PayloadDir"], defines["NeededMB"]) == ("0.2.0", str(tmp_path), "10")

    def test_tells_the_uninstaller_by_name_what_older_setups_left(self, tmp_path):
        defines = iss_defines("0.36.0", tmp_path)

        assert defines["LeftUpTo035"].split(",") == [name.replace("/", "\\") for name in LEFT_BY_SETUPS_UP_TO_035]
        assert defines["PythonUpTo035"].split(",") == ["python\\" + name for name in PYTHON_UP_TO_035]
        # Setup takes a space for the end of a name, too.
        assert not {" ", '"', "/"} & set(defines["LeftUpTo035"] + defines["PythonUpTo035"])
        # What it declares nowhere stops the build if it isn't given, so the uninstaller never goes without.
        script = _SETUP_SCRIPT.read_text(encoding="utf-8")
        assert all(f"{{#{name}}}" in script for name in defines) and "#ifndef LeftUpTo035" not in script and "#ifndef PythonUpTo035" not in script


class TestThePackagesInTheInstaller:
    def _names(self) -> set[str]:
        lines = (_REPO / "installer" / "packages.txt").read_text(encoding="utf-8").splitlines()
        return {_name(line) for line in lines if not line.startswith("#")}

    def test_every_one_is_a_fixed_version_with_the_checksum_of_its_file(self):
        lines = [line for line in (_REPO / "installer" / "packages.txt").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]

        assert len(lines) > 30
        for line in lines:
            assert re.fullmatch(r"[\w.-]+==[\w.]+ --hash=sha256:[0-9a-f]{64}", line), line

    def test_they_are_everything_skryb_asks_for_but_what_comes_with_a_model_that_runs_on_pytorch(self):
        asked_for = {_name(line) for line in (_REPO / "requirements.txt").read_text(encoding="utf-8").splitlines() if re.match(r"\w", line)}

        assert asked_for - self._names() == {"transformers", "torchaudio"}
        assert "torch" not in self._names()

    def test_nothing_is_brought_twice(self):
        with_pytorch = {_name(file["url"].rsplit("/", 1)[1]) for files in json.loads(PYTORCH_FILES.read_text(encoding="utf-8")).values() for file in files}

        assert "torch" in with_pytorch
        assert not with_pytorch & self._names()


def _name(requirement_or_file: str) -> str:
    return re.split(r"[=<>;]|-\d", requirement_or_file, maxsplit=1)[0].strip().lower().replace("-", "_")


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

    def test_parallel_packing_keeps_member_order_and_timestamps_deterministic(self, tmp_path: Path):
        outputs = []
        for label in ("first", "second"):
            runtime = tmp_path / label
            runtime.mkdir()
            (runtime / "python312.dll").write_bytes(b"")
            lib = runtime / "Lib"
            for index in range(25):
                pkg = lib / f"pkg_{index:02d}"
                pkg.mkdir(parents=True)
                (pkg / "__init__.py").write_text(f"N = {index}\n", encoding="utf-8")
                (pkg / "mod.py").write_text(f"def fn(): return {index}\n", encoding="utf-8")
            zip_path = bundle_stdlib_zip(runtime, compiler_exe=Path(sys.executable))
            with zipfile.ZipFile(zip_path) as archive:
                outputs.append([(info.filename, info.date_time) for info in archive.infolist()])

        assert outputs[0] == outputs[1]
        assert [name for name, _ in outputs[0]] == sorted(name for name, _ in outputs[0])


class TestBundlingSitePackagesZip:
    def test_packs_only_pure_python_third_party_packages_and_writes_pth(self, tmp_path: Path):
        site = tmp_path / "Lib" / "site-packages"
        (site / "pure_pkg" / "sub").mkdir(parents=True)
        (site / "pure_pkg" / "__init__.py").write_text("VAL = 7\n", encoding="utf-8")
        (site / "pure_pkg" / "sub" / "mod.py").write_text("def ok(): return 7\n", encoding="utf-8")
        (site / "pure_pkg" / "py.typed").write_text("", encoding="utf-8")
        (site / "solo_mod.py").write_text("SOLO = 'yes'\n", encoding="utf-8")
        # Companion data folder keeps soundfile-style wrapper loose.
        (site / "wrapper.py").write_text("WRAP = True\n", encoding="utf-8")
        (site / "_wrapper_data").mkdir()
        (site / "_wrapper_data" / "lib.dll").write_bytes(b"MZ")
        # Packages with binaries/data, Skryb itself, certifi, comtypes, and dist-info stay loose.
        (site / "native_pkg").mkdir()
        (site / "native_pkg" / "__init__.py").write_text("N = 1\n", encoding="utf-8")
        (site / "native_pkg" / "_ext.pyd").write_bytes(b"MZ")
        (site / "data_pkg").mkdir()
        (site / "data_pkg" / "__init__.py").write_text("D = 1\n", encoding="utf-8")
        (site / "data_pkg" / "model.bin").write_bytes(b"data")
        for keep_name in ("skryb", "certifi", "comtypes"):
            (site / keep_name).mkdir()
            (site / keep_name / "__init__.py").write_text("KEEP = 1\n", encoding="utf-8")
        (site / "pure_pkg-1.0.dist-info").mkdir()
        (site / "pure_pkg-1.0.dist-info" / "METADATA").write_text("Name: pure_pkg\n", encoding="utf-8")

        zip_path = bundle_site_packages_zip(tmp_path, compiler_exe=Path(sys.executable))

        assert zip_path == site / "_packages.zip"
        assert (site / "_packages.pth").read_text(encoding="utf-8") == "_packages.zip\n"
        with zipfile.ZipFile(zip_path) as archive:
            assert set(archive.namelist()) == {"pure_pkg/__init__.pyc", "pure_pkg/sub/mod.pyc", "solo_mod.pyc"}
        assert not (site / "pure_pkg").exists()
        assert not (site / "solo_mod.py").exists()
        assert (site / "wrapper.py").is_file()
        assert (site / "native_pkg" / "_ext.pyd").is_file()
        assert (site / "data_pkg" / "model.bin").is_file()
        for keep_name in ("skryb", "certifi", "comtypes"):
            assert (site / keep_name / "__init__.py").is_file()
        assert (site / "pure_pkg-1.0.dist-info" / "METADATA").is_file()

    def test_returns_none_when_no_site_packages_are_packable(self, tmp_path: Path):
        site = tmp_path / "Lib" / "site-packages"
        (site / "skryb").mkdir(parents=True)
        (site / "skryb" / "__init__.py").write_text("", encoding="utf-8")

        assert bundle_site_packages_zip(tmp_path, compiler_exe=Path(sys.executable)) is None
        assert not (site / "_packages.zip").exists()
        assert not (site / "_packages.pth").exists()


class TestPackageInstallCommands:
    def test_uses_uv_with_hashes_and_optional_wheel_cache(self, tmp_path: Path):
        python_exe = tmp_path / "python.exe"
        packages = tmp_path / "packages.txt"
        cache = tmp_path / "wheel-cache"
        source = tmp_path / "src"
        wheel = tmp_path / "skryb-0.39.1-py3-none-any.whl"

        req_cmd = _install_requirements_command(python_exe, packages, uv="uv", wheel_cache=cache)
        req_no_cache = _install_requirements_command(python_exe, packages, uv="uv", wheel_cache=None)
        build_cmd = _build_wheel_command(python_exe, source, tmp_path, uv="uv", wheel_cache=cache)
        install_wheel_cmd = _install_wheel_command(python_exe, wheel, uv="uv")

        assert req_cmd[:4] == ["uv", "pip", "install", "--python"]
        assert "--require-hashes" in req_cmd and "--only-binary" in req_cmd and ":all:" in req_cmd
        assert "--no-deps" in req_cmd and "--no-compile-bytecode" in req_cmd
        assert "--cache-dir" in req_cmd and str(cache) in req_cmd
        assert "--cache-dir" not in req_no_cache
        assert build_cmd[:3] == ["uv", "build", "--wheel"]
        assert "--cache-dir" in build_cmd and str(cache) in build_cmd
        assert "--no-index" in install_wheel_cmd and "--no-cache" in install_wheel_cmd

    def test_falls_back_to_isolated_pip_with_optional_wheel_cache(self, tmp_path: Path):
        python_exe = tmp_path / "python.exe"
        packages = tmp_path / "packages.txt"
        cache = tmp_path / "wheel-cache"
        source = tmp_path / "src"
        wheel = tmp_path / "skryb-0.39.1-py3-none-any.whl"

        req_cmd = _install_requirements_command(python_exe, packages, uv=None, wheel_cache=cache)
        req_no_cache = _install_requirements_command(python_exe, packages, uv=None, wheel_cache=None)
        build_cmd = _build_wheel_command(python_exe, source, tmp_path, uv=None, wheel_cache=cache)
        install_wheel_cmd = _install_wheel_command(python_exe, wheel, uv=None)

        assert req_cmd[:4] == [str(python_exe), "-m", "pip", "install"]
        assert "--isolated" in req_cmd and "--require-hashes" in req_cmd
        assert "--cache-dir" in req_cmd and str(cache) in req_cmd
        assert "--cache-dir" not in req_no_cache
        assert build_cmd[:4] == [str(python_exe), "-m", "pip", "wheel"]
        assert "--isolated" in build_cmd and "--cache-dir" in build_cmd and str(cache) in build_cmd
        assert "--isolated" in install_wheel_cmd and "--no-index" in install_wheel_cmd


def _fake_staged_payload(root: Path, version: str = "0.39.1") -> Path:
    payload = root / "source-payload"
    ver = payload / "version"
    site = ver / "Lib" / "site-packages"
    dist_info = site / f"skryb-{version}.dist-info"
    (dist_info / "licenses").mkdir(parents=True)
    (ver / "programs").mkdir(parents=True)
    (site / "skryb").mkdir(parents=True)
    (payload / "bin").mkdir(parents=True)

    (ver / "python.exe").write_bytes(b"MZ python")
    (ver / "python312.zip").write_bytes(b"PK stdlib")
    (ver / "skryb_host.dll").write_bytes(f"MZ host {version}".encode("utf-8"))
    (ver / "NOTICE.txt").write_text(notice_text(version), encoding="utf-8")
    (ver / "programs" / "Skryb.exe").write_bytes(b"MZ skryb")
    (payload / "bin" / "skryb.cmd").write_text(cmd_shim_text(), encoding="utf-8")

    init_bytes = b'"""Skryb package."""\n'
    (site / "skryb" / "__init__.py").write_bytes(init_bytes)
    (site / "skryb" / "modules.bin").write_bytes(f"bundle:{dist_info.name}".encode("utf-8"))

    metadata = f"Metadata-Version: 2.4\nName: skryb\nVersion: {version}\n\nLong description mentioning {version} body\n"
    wheel_meta = "Wheel-Version: 1.0\nGenerator: setuptools\n"
    license_bytes = b"Apache License 2.0\n"
    (dist_info / "METADATA").write_text(metadata, encoding="utf-8")
    (dist_info / "WHEEL").write_text(wheel_meta, encoding="utf-8")
    (dist_info / "licenses" / "LICENSE.txt").write_bytes(license_bytes)
    (dist_info / "direct_url.json").write_text(f'{{"url": "file:///tmp/skryb-{version}-py3-none-any.whl"}}', encoding="utf-8")

    def _rec_hash(data: bytes) -> str:
        return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")

    meta_bytes = metadata.encode("utf-8")
    wheel_bytes = wheel_meta.encode("utf-8")
    rows = [
        [f"{dist_info.name}/METADATA", _rec_hash(meta_bytes), str(len(meta_bytes))],
        [f"{dist_info.name}/WHEEL", _rec_hash(wheel_bytes), str(len(wheel_bytes))],
        [f"{dist_info.name}/licenses/LICENSE.txt", _rec_hash(license_bytes), str(len(license_bytes))],
        [f"{dist_info.name}/direct_url.json", _rec_hash(b"x"), "1"],
        [f"{dist_info.name}/RECORD", "", ""],
        ["skryb/__init__.py", _rec_hash(init_bytes), str(len(init_bytes))],
    ]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    (dist_info / "RECORD").write_text(buf.getvalue(), encoding="utf-8")
    return payload


class TestClonePayloadForVersion:
    def test_rewrites_dist_info_metadata_and_record_hashes(self, tmp_path: Path):
        payload = _fake_staged_payload(tmp_path, "0.39.1")
        site = payload / "version" / "Lib" / "site-packages"

        _rewrite_skryb_dist_info(site, "99.0.0")

        assert not (site / "skryb-0.39.1.dist-info").exists()
        new_dist = site / "skryb-99.0.0.dist-info"
        assert new_dist.is_dir()
        assert not (new_dist / "direct_url.json").exists()
        assert _version_from_dist_info(site) == "99.0.0"

        metadata_bytes = (new_dist / "METADATA").read_bytes()
        expected_hash = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(metadata_bytes).digest()).rstrip(b"=").decode("ascii")
        assert b"Version: 99.0.0\n" in metadata_bytes
        assert b"Long description mentioning 0.39.1 body" in metadata_bytes

        rows = {row[0]: (row[1], row[2]) for row in csv.reader(io.StringIO((new_dist / "RECORD").read_text(encoding="utf-8")))}
        assert rows["skryb-99.0.0.dist-info/METADATA"] == (expected_hash, str(len(metadata_bytes)))
        assert rows["skryb-99.0.0.dist-info/RECORD"] == ("", "")
        assert "skryb-99.0.0.dist-info/WHEEL" in rows
        assert "skryb-99.0.0.dist-info/licenses/LICENSE.txt" in rows
        assert "skryb/__init__.py" in rows
        assert not any("0.39.1" in path or "direct_url.json" in path for path in rows)

    def test_rejects_metadata_without_version_header(self):
        with pytest.raises(InstallerBuildError, match="Version header"):
            _rewrite_metadata_version("Name: skryb\n\nVersion: in body\n", "99.0.0")

    def test_clones_with_hardlinks_without_mutating_source_payload(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        source = _fake_staged_payload(tmp_path, "0.39.1")
        target = tmp_path / "target-payload"
        repo = tmp_path / "repo"
        python_dir = tmp_path / "standalone-python"

        host_calls: list[tuple[Path, str, Path | None]] = []
        run_calls: list[tuple[Path, tuple[str, ...]]] = []
        started_calls: list[tuple[Path, Path]] = []

        def fake_build_host(_repo: Path, folder: Path, ver: str, python_headers_dir: Path | None = None) -> None:
            host_calls.append((folder, ver, python_headers_dir))
            (folder / "skryb_host.dll").write_bytes(f"MZ host {ver}".encode("utf-8"))

        def fake_run_in(python_exe: Path, _repo: Path, *arguments: str) -> None:
            run_calls.append((python_exe, arguments))
            site = python_exe.parent / "Lib" / "site-packages"
            dist_name = next(site.glob("skryb-*.dist-info")).name
            (site / "skryb" / "modules.bin").write_bytes(f"bundle:{dist_name}".encode("utf-8"))

        def fake_see_it_start(payload_dir: Path, folder: Path) -> None:
            started_calls.append((payload_dir, folder))

        monkeypatch.setattr(installer_module, "build_host", fake_build_host)
        monkeypatch.setattr(installer_module, "_run_in", fake_run_in)
        monkeypatch.setattr(installer_module, "_see_it_start", fake_see_it_start)

        clone_payload_for_version(repo, source, target, python_dir, "99.0.0")

        # Source payload must be completely untouched.
        assert (source / "version" / "skryb_host.dll").read_bytes() == b"MZ host 0.39.1"
        assert "0.39.1" in (source / "version" / "NOTICE.txt").read_text(encoding="utf-8")
        assert _version_from_dist_info(source / "version" / "Lib" / "site-packages") == "0.39.1"
        assert (source / "version" / "Lib" / "site-packages" / "skryb" / "modules.bin").read_bytes() == b"bundle:skryb-0.39.1.dist-info"

        # Target payload has all version-specific files updated and shared files hardlinked.
        assert (target / "version" / "skryb_host.dll").read_bytes() == b"MZ host 99.0.0"
        assert "99.0.0" in (target / "version" / "NOTICE.txt").read_text(encoding="utf-8")
        assert "0.39.1" not in (target / "version" / "NOTICE.txt").read_text(encoding="utf-8")
        assert _version_from_dist_info(target / "version" / "Lib" / "site-packages") == "99.0.0"
        assert (target / "version" / "Lib" / "site-packages" / "skryb" / "modules.bin").read_bytes() == b"bundle:skryb-99.0.0.dist-info"

        assert os.stat(source / "version" / "python312.zip").st_ino == os.stat(target / "version" / "python312.zip").st_ino
        assert os.stat(source / "version" / "skryb_host.dll").st_ino != os.stat(target / "version" / "skryb_host.dll").st_ino
        assert host_calls == [(target / "version", "99.0.0", python_dir)]
        assert run_calls == [(target / "version" / "python.exe", ("-I", str(repo / "release" / "startup_file.py")))]
        assert started_calls == [(target, target / "version")]


class TestStagePayloadOrchestration:
    def test_forwards_wheel_cache_and_runs_programs_and_host_builds(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        python_dir = tmp_path / "standalone"
        (python_dir / "Lib").mkdir(parents=True)
        (python_dir / "python.exe").write_bytes(b"MZ")
        payload_dir = tmp_path / "payload"
        cache_dir = tmp_path / "wheel-cache"
        events: list[str] = []

        def fake_install(_exe: Path, _repo: Path, *, wheel_cache: Path | None = None) -> None:
            assert wheel_cache == cache_dir
            events.append("install")

        def fake_programs(_repo: Path, _folder: Path, _programs_dir: Path) -> None:
            events.append("programs")

        def fake_host(_repo: Path, _folder: Path, _version: str) -> None:
            events.append("host")

        monkeypatch.setattr(installer_module, "_install_packages", fake_install)
        monkeypatch.setattr(installer_module, "build_programs", fake_programs)
        monkeypatch.setattr(installer_module, "build_host", fake_host)
        monkeypatch.setattr(installer_module, "_drop_what_nothing_uses", lambda _f: events.append("drop"))
        monkeypatch.setattr(installer_module, "bundle_stdlib_zip", lambda _f: events.append("zip"))
        monkeypatch.setattr(installer_module, "bundle_site_packages_zip", lambda _f: events.append("site-zip"))
        monkeypatch.setattr(installer_module, "_write_licences", lambda _r, _f, _v: events.append("licences"))
        monkeypatch.setattr(installer_module, "_compile_packages", lambda _e, _r: events.append("compile"))
        monkeypatch.setattr(installer_module, "_see_it_start", lambda _p, _f: events.append("start"))

        installer_module.stage_payload(tmp_path / "repo", payload_dir, python_dir, "0.39.1", wheel_cache=cache_dir)

        assert events[0] == "install"
        assert set(events[1:3]) == {"programs", "host"}
        assert events[3:] == ["drop", "zip", "site-zip", "licences", "compile", "start"]
        assert (payload_dir / "bin" / "skryb.cmd").is_file()


class TestBuildInstallerCli:
    def test_stages_once_clones_also_versions_and_compiles_in_parallel(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
        monkeypatch.setattr(build_installer, "_REPO_ROOT", tmp_path)
        monkeypatch.setattr(build_installer, "_ISS_PATH", tmp_path / "installer" / "Skryb.iss")
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "skryb"\nversion = "0.39.1"\n', encoding="utf-8")

        staged: list[tuple[Path, Path, str, Path | None]] = []
        cloned: list[tuple[Path, Path, Path, str]] = []
        compiled: list[tuple[str, Path, bool]] = []

        def fake_stage(_repo: Path, payload_dir: Path, python_dir: Path, version: str, *, wheel_cache: Path | None = None) -> None:
            staged.append((payload_dir, python_dir, version, wheel_cache))

        def fake_clone(_repo: Path, source: Path, target: Path, python_dir: Path, version: str) -> None:
            cloned.append((source, target, python_dir, version))

        def fake_compile(
            _iss: Path,
            payload_dir: Path,
            version: str,
            output_dir: Path,
            _iscc: Path,
            *,
            fast_compression: bool = False,
        ) -> Path:
            compiled.append((version, payload_dir, fast_compression))
            setup = output_dir / f"Skryb-Setup-{version}.exe"
            setup.write_bytes(version.encode("utf-8"))
            # Simulate 99.0.0 finishing slightly earlier than the primary version.
            stamp = 1_700_000_000.0 if version == "99.0.0" else 1_700_000_010.0
            os.utime(setup, (stamp, stamp))
            return setup

        monkeypatch.setattr(build_installer, "stage_payload", fake_stage)
        monkeypatch.setattr(build_installer, "clone_payload_for_version", fake_clone)
        monkeypatch.setattr(build_installer, "locate_iscc", lambda _explicit: tmp_path / "ISCC.exe")
        monkeypatch.setattr(build_installer, "compile_installer", fake_compile)

        rc = build_installer.main([
            "--python-dir", str(tmp_path / "py"),
            "--wheel-cache", str(tmp_path / "cache"),
            "--also-version", "99.0.0",
        ])

        assert rc == 0
        assert staged == [(tmp_path / "build" / "installer-payload", tmp_path / "py", "0.39.1", tmp_path / "cache")]
        assert cloned == [(
            tmp_path / "build" / "installer-payload",
            tmp_path / "build" / "installer-payload-99.0.0",
            tmp_path / "py",
            "99.0.0",
        )]
        assert {ver: (payload, fast) for ver, payload, fast in compiled} == {
            "0.39.1": (tmp_path / "build" / "installer-payload", False),
            "99.0.0": (tmp_path / "build" / "installer-payload-99.0.0", True),
        }
        primary = tmp_path / "dist" / "Skryb-Setup-0.39.1.exe"
        extra = tmp_path / "dist" / "Skryb-Setup-99.0.0.exe"
        assert primary.stat().st_mtime < extra.stat().st_mtime
        out_lines = capsys.readouterr().out.strip().splitlines()
        assert out_lines == [f"Built {primary}", f"Built {extra}"]

    def test_rejects_duplicate_also_version(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
        monkeypatch.setattr(build_installer, "_REPO_ROOT", tmp_path)
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "skryb"\nversion = "0.39.1"\n', encoding="utf-8")

        rc = build_installer.main(["--python-dir", str(tmp_path / "py"), "--also-version", "0.39.1"])

        assert rc == 1
        assert "duplicate version" in capsys.readouterr().err


class TestLeavingOutWhatNothingUses:
    def test_developers_files_tests_pip_and_spare_models_go_and_the_rest_stays(self, tmp_path: Path):
        site = "Lib/site-packages"
        gone = (
            "include/Python.h", "libs/python312.lib", "Scripts/pip.exe", "Lib/idlelib/idle.py", "Lib/ensurepip/__init__.py",
            "Lib/venv/__init__.py", "DLLs/_testcapi.pyd", "tcl/tk86t.lib", "tcl/tix8.4.3/Tix.tcl", "tcl/tk8.6/demos/widget",
            f"{site}/pip/__init__.py", f"{site}/pip-26.3.1.dist-info/METADATA", f"{site}/numpy/_core/tests/test_ünïcode.py",
            f"{site}/numpy/_core/lib/npymath.lib", f"{site}/numpy/__init__.pyi", f"{site}/numpy/f2py/f2py2e.py",
            f"{site}/numpy/_core/include/numpy/arrayobject.h", f"{site}/silero_vad/data/silero_vad.onnx",
        )
        kept = (
            "python.exe", "Lib/tkinter/__init__.py", "DLLs/_ctypes.pyd", "tcl/tk8.6/ttk/ttk.tcl", f"{site}/numpy/__init__.py",
            f"{site}/numpy/testing/__init__.py", f"{site}/numpy-2.5.5.dist-info/METADATA", f"{site}/pipelines/__init__.py",
            f"{site}/silero_vad/data/silero_vad.jit",
        )
        for name in (*gone, *kept):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("x", encoding="utf-8")

        _drop_what_nothing_uses(tmp_path)

        left = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
        assert left == set(kept)

    def test_of_the_speech_detector_the_one_model_skryb_reads_is_left(self):
        from skryb.meetings import silero

        assert "silero_vad.jit" in Path(silero.__file__).read_text(encoding="utf-8")


class TestRuntimeNotice:
    def test_states_the_python_runtime_and_the_packages_that_come_with_it(self):
        notice = notice_text("0.2.0")

        assert "0.2.0" in notice
        assert "Python Software Foundation" in notice
        assert "THIRD-PARTY-NOTICES" in notice
        assert "LICENSE" in notice
        # The one licence among them with a condition on how the file is shipped.
        assert "LGPL" in notice and "libsndfile" in notice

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

        everywhere = [f"{engine}_cpu_{build}.dll" for engine in ("npk", "qasr", "nd", "ct") for build in ("avx2", "avxvnni", "avx512")]
        for name in ("npk_cpu_sse41.dll", "ct_cpu_sse41.dll", *everywhere):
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
    section = _SETUP_SCRIPT.read_text(encoding="utf-8").split(f"\n[{name}]\n", 1)[1].split("\n[", 1)[0]
    return [line.strip() for line in section.splitlines() if line.strip() and not line.lstrip().startswith(";")]


def _entry(line: str) -> dict[str, str]:
    """``Name: "a"; Filename: "b"`` as a dict."""
    return {key.strip(): value.strip().strip('"') for key, value in (part.split(":", 1) for part in line.split(";"))}


def _code() -> str:
    return _SETUP_SCRIPT.read_text(encoding="utf-8").split("[Code]", 1)[1]


def _code_between(start: str, end: str) -> str:
    return _code().split(start, 1)[1].split(end, 1)[0]


def _assert_in_this_order(code: str, steps: list[str]) -> None:
    at = -1
    for step in steps:
        at = code.find(step, at + 1)
        assert at >= 0, f"{step} doesn't come after what goes before it"


class TestTheSetupScript:
    def test_every_shortcut_that_opens_the_app_starts_skrybs_own_exe(self):
        shortcuts = [_entry(line) for line in _setup_script_section("Icons")]
        opens_the_app = [shortcut for shortcut in shortcuts if "Uninstall" not in shortcut["Name"]]

        assert [shortcut["Name"] for shortcut in opens_the_app] == [r"{group}\{#AppName}", r"{autodesktop}\{#AppName}"]
        assert r"Result := ExpandConstant('{app}\python\{#AppName}.exe');" in _code_between("function SkrybExe(", "{ [Run] starts")
        for shortcut in opens_the_app:
            # Through pythonw.exe, Windows lists the running app as "Python".
            assert shortcut["Filename"].startswith("{code:SkrybExe|")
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
        code = _code()

        # Only when Skryb.exe is there: an install that had to stop never gets that far.
        _assert_in_this_order(code, ["if CurStep = ssDone then", "PointOldShortcutsAtSkryb();"])
        # WScript.Shell reads a shortcut as empty when its path has a character outside the system
        # code page, so one named "Skryb ✓.lnk" would be skipped. Explorer's own object reads it.
        assert "CreateOleObject('Shell.Application')" in code
        assert "WScript.Shell')" not in code
        assert code.isascii(), "Setup reads the script as ANSI: a character outside ASCII in it is a gamble"
        # The desktop, the Start menu with its Startup folder, and where taskbar pins are kept.
        for folder in ("{userdesktop}", "{userprograms}", r"{userappdata}\Microsoft\Internet Explorer\Quick Launch"):
            assert f"ExpandConstant('{folder}')" in code

    def test_an_update_changes_no_file_of_the_skryb_that_is_there(self):
        entries = [_entry(line) for line in _setup_script_section("Files")]
        script = _SETUP_SCRIPT.read_text(encoding="utf-8")
        choosing = _code_between("procedure ChooseVersionFolder();", "function VersionFolder(")

        assert {entry["DestDir"] for entry in entries} == {"{code:VersionFolder}", r"{app}\bin", "{app}"}
        # The only file that goes into {app} itself. Skryb paints it, and it comes with the first install only.
        assert [entry["Source"] for entry in entries if entry["DestDir"] == "{app}"] == [r"..\brand\skryb.ico"]
        assert "onlyifdoesntexist" in entries[0]["Flags"]
        assert "[InstallDelete]" not in script
        # Never a folder that is there already: a Skryb of the same version may be running from it, or another setup be at work.
        assert "while not CreateDir(VersionDir) and DirExists(VersionDir) do" in choosing
        assert "ChooseVersionFolder();" in _code_between("function PrepareToInstall(", "{ Setup run by hand asks")

    def test_skryb_gets_a_folder_of_its_own_wherever_other_things_are(self):
        """Typed, from the command line or remembered. Everything beside it went with Skryb when it was uninstalled."""
        choosing = _code_between("procedure KeepToItsOwnFolder();", "{ For the folder from the command line")
        signs = _code_between("function SkrybIsIn(", "end;")
        directives = _setup_script_section("Setup")

        _assert_in_this_order(choosing, ["while HoldsAnything(Folder) and not SkrybIsIn(Folder) do", "+ '{#AppName}';", "WizardForm.DirEdit.Text := Folder;"])
        # With the page for it and without, as in a silent install.
        assert "KeepToItsOwnFolder();" in _code_between("procedure InitializeWizard();", "end;")
        _assert_in_this_order(_code_between("function NextButtonClick(", "end;"), ["if CurPageID = wpSelectDir then", "KeepToItsOwnFolder();", "Result := True;"])
        # Shown before anything is written. Inno Setup would ask about the folder that was typed, which isn't the one Skryb gets.
        assert "AlwaysShowDirOnReadyPage=yes" in directives and "DirExistsWarning=no" in directives
        # A Skryb is updated where it is, by what every setup has put there first or early.
        assert re.findall(r"\) \+ '([^']+)'", signs) == ["skryb.ico", r"python\{#AppName}.exe", r"python\Lib\site-packages\skryb"]
        assert [_entry(line)["Source"].rsplit("\\", 1)[1] for line in _setup_script_section("Files")[:2]] == ["skryb.ico", "skryb_host.dll"]

    def test_uninstalling_deletes_skryb_by_name_and_the_folder_only_when_nothing_else_is_in_it(self):
        deleted = [_entry(line) for line in _setup_script_section("UninstallDelete")]
        deleting = _code_between("procedure DeleteSkryb();", "function InitializeUninstall(")

        in_the_folder = [entry for entry in deleted if entry["Name"].startswith("{app}")]
        assert {entry["Type"] for entry in in_the_folder} == {"files", "dirifempty"}
        assert in_the_folder[-1] == {"Type": "dirifempty", "Name": "{app}"}
        assert not [entry["Name"] for entry in in_the_folder if "*" in entry["Name"]]
        # The Python in there can be somebody's own, and 0.35's files have names that others use as well.
        _assert_in_this_order(deleting, [
            "if IsAVersion(Found.Name) then", "DelTree(", "WildcardMatch(Found.Name, 'unins???.dat') and (Found.SizeLow = 0)",
            r"if DirExists(App + 'python\Lib\site-packages\skryb') then", "'{#PythonUpTo035}', True",
            r"if FileExists(App + 'tools\release\notices.py') then", "'{#LeftUpTo035}', False",
        ])
        assert "DeleteSkryb();" in _code().split("if CurUninstallStep = usUninstall then", 1)[1]

    def test_skryb_is_only_asked_to_close_when_the_new_version_can_start(self):
        steps = _code_between("function HandOver(): Boolean;", "{ [Run] starts the new version.")

        _assert_in_this_order(steps, [
            "NewVersionCan('check')", "WaitForUpdatingCopy();", "WriteProgress('starting'",
            "WaitForOldSettingsWindows(True);", "CloseSkryb();", "NewVersionCan('take-over')",
        ])

    def test_the_new_version_takes_over_before_the_first_shortcut_and_a_failure_takes_everything_back(self):
        """What comes before Inno Setup takes back by itself, and it has shortcuts, the entry in Windows' list of apps and the
        uninstaller still to make. A first install that failed left all of them, and an update the number of the new version."""
        script, taking_over = _code(), _code_between("function SkrybExe(", "{ [Run] starts")

        # Too late to cancel from there on: the new version would be the one that starts, without its shortcuts.
        _assert_in_this_order(taking_over, ["if not TakenOver then", "CancelButton.Enabled := False;", "HandOver();", "if not TakenOver then", "Abort();"])
        assert script.count("HandOver();") == 1
        assert "AddBinToPath();" in script.split("if CurStep = ssPostInstall then", 1)[1]
        assert "CurPageChanged(" not in script and "GetCustomSetupExitCode(" not in script

    def test_an_update_leaves_the_shortcuts_to_skryb_alone(self):
        """Inno Setup deletes one before it makes it anew, and takes it away again when a later step fails. Whoever looked for Skryb in
        the Start menu after an update that was ended just then found nothing."""
        shortcuts = [_entry(line) for line in _setup_script_section("Icons")]
        deleted = [_entry(line) for line in _setup_script_section("UninstallDelete")]
        what_they_start = _code_between("function SkrybExe(", "{ [Run] starts")

        # Whoever installed another copy elsewhere gets the shortcut to that one.
        _assert_in_this_order(what_they_start, ["HandOver();", "if FileExists(Shortcut) and (CompareText(WizardForm.PrevAppDir, ", "Result := ''", "else"])
        for shortcut in (shortcuts[0], shortcuts[2]):
            its_file = shortcut["Name"] + ".lnk"
            assert shortcut["Filename"] == "{code:SkrybExe|" + its_file + "}"
            assert shortcut["Flags"] == "createonlyiffileexists"
            assert {"Type": "files", "Name": its_file} in deleted
        # Somebody can have put other things in there: only when it is empty.
        assert {"Type": "dirifempty", "Name": "{group}"} in deleted

    def test_a_second_setup_stops_before_it_closes_skryb_or_writes_a_file(self):
        """One run by hand closed the Skryb whose meeting an update waited for, and then both put the same files in place."""
        turn = _code_between("function IsItsTurn(): Boolean;", "function WhoseTurnItIs(")
        preparing = _code_between("function PrepareToInstall(", "{ Setup run by hand asks")

        _assert_in_this_order(turn, ["if Turn = 0 then", "NewMutex(", "ERROR_ALREADY_EXISTS", "CloseHandle(Turn);", "Turn := 0;"])
        _assert_in_this_order(preparing, ["IsItsTurn();", "if NotItsTurn then", "WhoseTurnItIs(", "ChooseVersionFolder();"])
        assert "IsItsTurn();" in _code_between("function InitializeUninstall(", "end;")
        # Inno Setup's own would end an update before it can open the Skryb again that closed for it.
        assert not [line for line in _setup_script_section("Setup") if line.startswith("SetupMutex")]

    def test_what_setup_tells_skryb_is_in_utf_8(self):
        """The path of the log is in it, so for somebody called Zoë the reason of a stop was lost."""
        assert "SaveStringsToUTF8FileWithoutBOM(ProgressFile, Lines, False)" in _code_between("function WriteProgress(", "procedure ")
        assert "SaveStringToFile(" not in _code()

    def test_a_skryb_that_stays_open_is_told_until_it_can_have_read_it_and_waited_for_however_long_a_meeting_takes(self):
        waiting = _code_between("procedure WaitForUpdatingCopy();", "{ Up to 0.35 the settings window")

        # Setup can't write while Skryb or its window reads. Told only once, one update in a few dozen waited for ever in a test that reads a lot.
        _assert_in_this_order(waiting, [
            "UpdatingCopyKeepsRunning()", "repeat", "if not Told then", "Told := WriteProgress('ready'",
            "until WaitForSingleObject(UpdatingCopy, BetweenLooksMilliseconds) <> WAIT_TIMEOUT", "else", "WaitForExitMilliseconds",
        ])

    def test_the_process_that_is_waited_for_is_the_one_that_started_setup_even_if_its_number_is_given_away(self):
        # A Skryb that ended while setup unpacked leaves its number to any other program.
        assert "OpenProcess(SYNCHRONIZE, False, UpdatingCopyPid())" in _code_between("function InitializeSetup(", "end;")
        assert "OpenProcess(" not in _code_between("procedure WaitForUpdatingCopy();", "{ Up to 0.35 the settings window")

    def test_setup_run_by_hand_closes_a_running_skryb_before_it_copies_anything(self):
        steps = _code_between("procedure CurStepChanged(", "function InitializeUninstall(")
        # ssInstall comes before the first file is copied, and Abort() still stops Setup there.
        before_copying = steps.split("if CurStep = ssPostInstall then", 1)[0]
        asked = _code_between("procedure RegisterExtraCloseApplicationsResources();", "{ Up to here")

        assert "(CurStep = ssInstall) and (UpdatingCopyPid() <= 0) and not CloseSkryb()" in before_copying
        assert "Abort();" in before_copying
        # None of the files it copies is in use, so without this it wouldn't ask first.
        assert r"ExpandConstant('{app}\python\{#AppName}.exe')" in asked
        assert "if UpdatingCopyPid() > 0 then" in asked

    def test_a_running_skryb_is_closed_before_setup_gives_up_on_the_files_it_holds(self):
        waiting = _code_between("function WaitForHeldFiles(", "function CloseSkryb(")
        closing = _code_between("procedure CloseProgramsUsing(", "{ Some programs")
        allowed = _code_between("function MayCloseWhatIsInTheWay(", "{ By force")

        _assert_in_this_order(waiting, ["FirstHeldFile();", "CloseProgramsUsing(HeldFile);", "Sleep("])
        assert "MayCloseWhatIsInTheWay()" in waiting
        _assert_in_this_order(closing, ["RmRegisterResources(", "RmShutdown(", "RmEndSession("])
        # Without force Windows leaves a program that has no window open, which Skryb mostly is.
        assert "RmShutdown(Session, RM_FORCE_SHUTDOWN, 0)" in closing
        # Someone who answered "do not close them" is asked to close the program instead.
        assert "WizardForm.PreparingYesRadio.Checked" in allowed and "'/NOCLOSEAPPLICATIONS'" in allowed

    def test_an_update_leaves_an_agents_connection_alone(self):
        held = _code_between("function FirstHeldFile(): String;", "function RmStartSession(")
        in_an_update = held.split("else", 1)[1]

        assert "{#AppName}.exe" in in_an_update and "cli" not in in_an_update

    def test_an_update_that_stops_leaves_nothing_behind_and_starts_the_skryb_it_closed(self):
        when_setup_ends = _code_between("procedure DeinitializeSetup();", "{ --- step hooks")
        reopening = _code_between("procedure ReopenAfterStoppedUpdate();", "{ Setup ending")

        _assert_in_this_order(when_setup_ends, [
            "if InstallFinished then", "WriteFailure();", "if (FirstInstall or not TakenOver)", "DelTree(VersionDir", "if FirstInstall then",
            r"DelTree(ExpandConstant('{app}\python')", "ReopenAfterStoppedUpdate();",
        ])
        # Before Setup makes any folder. Later that one is no sign of a Skryb any more, which must never be deleted here.
        _assert_in_this_order(_code_between("function PrepareToInstall(", "{ Setup run by hand asks"), [
            r"FirstInstall := not DirExists(ExpandConstant('{app}\python'));", "ChooseVersionFolder();",
        ])
        assert _code().count("FirstInstall :=") == 1
        assert "UpdatingCopyPid() <= 0" in reopening
        assert r"ExpandConstant('{app}\python\{#AppName}.exe')" in reopening

    def test_an_old_settings_window_is_found_whichever_program_it_runs_as(self):
        closing = _code_between("procedure WaitForOldSettingsWindows(", "end;")

        # Up to 0.18 the window was skryb-ui.exe; now it is Skryb.exe started with this flag.
        assert "''skryb-ui.exe''" in closing
        assert "''{#AppName}.exe''" in closing
        assert f"'' {SETTINGS_WINDOW_FLAG}''" in closing

    def test_after_a_failed_update_the_window_gets_time_to_hand_over_but_is_never_closed(self):
        waiting = _code_between("procedure WaitForOldSettingsWindows(", "end;")
        reopening = _code_between("procedure ReopenAfterStoppedUpdate();", "{ Setup ending")

        _assert_in_this_order(waiting, ["Wait-Process", "if ThenClose then", "Stop-Process"])
        # First, or the Skryb it starts would not find the page the window was on.
        _assert_in_this_order(reopening, ["WaitForOldSettingsWindows(False);", "Exec("])

    def test_the_old_settings_window_is_closed_after_setup_run_by_hand_too(self):
        steps = _code_between("function HandOver(): Boolean;", "{ [Run] starts the new version.")

        # Left open, it takes the place of the new Skryb's window. A Skryb without a model then took
        # its own window for closed and quit with "Skryb needs a model before it can work".
        assert "UpdatingCopyPid()" not in steps
        _assert_in_this_order(steps, ["if not UpdatingCopyKeepsRunning() then", "WaitForOldSettingsWindows(True);"])

    def test_uninstalling_closes_an_open_skryb_and_agents_before_their_files_are_deleted(self):
        before_deleting = _code().split("if CurUninstallStep = usUninstall then", 1)[1]
        allowed = _code_between("function MayCloseWhatIsInTheWay(", "{ By force")
        held = _code_between("function FirstHeldFile(): String;", "function RmStartSession(").split("else", 1)[0]

        # Up to 0.32.1 it stayed running, and its folder was left behind.
        assert "WaitForHeldFiles();" in before_deleting
        assert r"'{app}\python\*.exe*'" in held
        # The uninstaller has no wizard, so reading its page there would stop with an error.
        _assert_in_this_order(allowed, ["if IsUninstaller() then", "WizardForm."])

    def test_uninstalling_takes_what_the_window_keeps_for_itself(self):
        window = json.loads((_SETUP_SCRIPT.parents[1] / "ui" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
        folder = "{localappdata}\\" + window["identifier"]

        assert {"Type": "filesandordirs", "Name": folder} in [_entry(line) for line in _setup_script_section("UninstallDelete")]

    def test_a_silent_update_never_waits_on_a_message_nobody_sees(self):
        # But for the one that a Skryb up to 0.35 can't show itself. Nothing waits for that one: Skryb is open again.
        the_last_thing = _code_between("procedure DeinitializeSetup();", "{ --- step hooks")
        _assert_in_this_order(the_last_thing, ["ReopenAfterStoppedUpdate();", "not UpdatingCopyKeepsRunning() then", " MsgBox(WhatItLacks("])

        assert _code().count("MsgBox(") - 1 == _code().count("SuppressibleMsgBox(") > 0

    def test_skryb_exe_looks_for_the_settings_window_where_the_wheel_puts_it(self):
        program = (_REPO / "native" / "host" / "skryb.c").read_text(encoding="utf-8")
        in_the_version = "/Lib/site-packages/" + _UI_SHELL_IN_WHEEL

        assert 'L"' + in_the_version.replace("/", r"\\") + '"' in program
        assert f'L"{SETTINGS_WINDOW_FLAG}"' in program and f'L"{FROM_FLAG}"' in program
        assert _UI_SHELL_IN_WHEEL in _packaged_patterns()

    def test_the_skryb_it_reopens_after_an_update_can_follow_the_users_own_folder_links(self):
        directives = _setup_script_section("Setup")

        # Left on (Inno Setup's default since 6.7.0), the reopened app inherits the guard and
        # every model folder that is a junction to another drive fails to open with error 448.
        assert "RedirectionGuard=no" in directives
        assert "PrivilegesRequired=lowest" in directives

    def test_every_file_keeps_its_exact_time_or_the_one_file_skryb_starts_from_would_not_be_used(self):
        directives = _setup_script_section("Setup")

        assert "TimeStampsInUTC=yes" in directives and "TimeStampRounding=0" in directives
