# Releasing Skryb

The release artifact is a Windows installer, `Skryb-Setup-<version>.exe`, of
about 50 MB. It is the same for every PC and downloads nothing: it holds a
standalone CPython 3.12, every package Skryb needs and Skryb's own engines for
AMD and NVIDIA cards and for the processor. PyTorch isn't in it. The few models
that run on PyTorch download it with their own files.

## Pick the version

Versions are `MAJOR.MINOR.PATCH`, decided by the commit types since the last
release:

| Since the last release | Bump | Example |
|---|---|---|
| Only `fix:`, `perf:`, `docs:`, `test:`, `chore:` and the like | PATCH | 0.2.0 -> 0.2.1 |
| At least one `feat:`: something people can see or turn on | MINOR | 0.2.1 -> 0.3.0 |
| A breaking change, `feat!:` or a `BREAKING CHANGE:` line: settings that don't carry over, a dropped GPU or Windows version | MAJOR | 1.4.2 -> 2.0.0 |

Before 1.0.0 a breaking change bumps MINOR instead. 1.0.0 is cut by hand
once Skryb is stable.

The helper applies those rules (run `git fetch --tags` first):

```powershell
python -m release.next_version           # prints e.g. "0.3.0 (minor: 12 commits since v0.2.1)"
python -m release.next_version --apply   # also writes it into pyproject.toml
```

## Cut a release

Land a commit on `main` that sets the new version in `pyproject.toml` and
whose message starts with `release:` and that same version:

```
release: v0.2.0
```

The release gate fails if the two differ: the installed app reports
`pyproject.toml`'s version, so a mismatched tag would have its updater offer
the same update forever.

The [`CI` workflow](.github/workflows/ci.yml) runs the tests and builds the
installer on every push and pull request. For that commit it also tags
`v0.2.0` and publishes a GitHub Release with the `setup.exe`, once the tests,
the type check and the installer build have passed. Any other commit stops before
publishing, so ordinary merges never release. The settings window and the native engines
are rebuilt only when their sources changed; otherwise the run reuses the last
build of the same sources.

The leading `v` is optional, a trailing squash-merge `(#NN)` is ignored, and
the version is read from the first line only. Running the workflow by hand
(Actions tab, on `main`, with "Publish a release" ticked) is an escape hatch
for re-runs; leave its version blank to use `pyproject.toml`. Without the tick
a manual run only builds and tests.

## Build the installer locally

Requires Windows, [Inno Setup 6](https://jrsoftware.org/isdl.php), Visual
Studio's C++ tools, and a relocatable CPython 3.12 (a
[python-build-standalone](https://github.com/astral-sh/python-build-standalone)
`install_only` build). Build the settings window and the native engines first.
[native/README.md](native/README.md) says what the engines need, and the build
stops with the name of the script to run when one is missing.

```powershell
.\scripts\build_ui.ps1
python build_installer.py --python-dir C:\path\to\standalone\python
python build_installer.py --python-dir ... --version 0.2.0 --iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
```

Output: `dist/Skryb-Setup-<version>.exe`. The `--iscc` path is
auto-detected from the default install location when omitted.

The build (`release/installer.py`) copies the CPython, installs the packages
into it, compiles everything, and starts Skryb's parts once to see that nothing
is missing. Three lists say which files a Skryb is made of, each with its
SHA-256:

| List | What it holds |
|---|---|
| `installer/packages.txt` | What the installer brings |
| `skryb/transcription/pytorch_files.json` | PyTorch and what goes with it, for the models that run on it |
| `skryb/transcription/openvino_files.json` | Intel's OpenVINO, for the models that run on an NPU or on Intel graphics |

`python scripts/list_packages.py` writes them anew. Run it after a change to the
requirements files, and now and then for the packages' own repairs.

## What the installer does on the user's machine

It installs per user, in `%LOCALAPPDATA%\Programs\Skryb`, with no admin prompt.
In a folder that holds anything else it makes one called `Skryb`, so `D:\Programs`
becomes `D:\Programs\Skryb`. Every version has a folder of its own there:

```
python\Skryb.exe, skryb-cli.exe   what shortcuts, the taskbar and agents start
bin\skryb.cmd                     puts `skryb` on the user's PATH
starts.txt                        the version those run, and the one before it
0.36.0\                           one version, whole, with its own Python
```

1. Setup unpacks the new version into a new folder. It changes no file of a
   Skryb that is already there.
2. The new version's own Python reads all of itself (`check` in
   `skryb/core/installed_versions.py`). If it can't, setup deletes the folder
   and the old version stays.
3. The new version takes over (`take-over` in the same file): `starts.txt` names
   it, and the two small programs are put in place if they have changed.
4. Setup makes the Start menu entry and, if asked, one on the desktop, unless
   they are there already, and adds `skryb` to the PATH.

A first install that fails in any of these steps leaves nothing. An update that
fails leaves the old version until step 3 is done, and the new one from then on.

`Skryb.exe` and `skryb-cli.exe` (`native/host/skryb.c`) only run the folder that
`starts.txt` names, in their own process, so Task Manager lists the app as
"Skryb" and not "Python". The settings window is the same `Skryb.exe`, started
with `--settings-window`.

The first start of a new version leaves the file `tried` in its folder, and
Skryb writes `works` there once it is up. With the first and without the second,
the version before it starts instead, and says so. About two minutes after a new
version has come up, it deletes the one before it.

Up to 0.35 all of Skryb was in `python\`, with PyTorch beside it. The update
away from it leaves that folder until the new version has come up, and then
keeps only what a model of the user still needs from it.

Skryb starts from one file, `skryb\modules.bin` (`release/startup_file.py`),
which the build makes. A start uses it only while every source it was made from
is still the one on disk (`skryb/_bundle.py`), so changing a file of an installed
Skryb by hand takes effect at once and only makes the next starts slower.

Uninstalling removes what is Skryb's, by name, and the folder if nothing else is
in it. Up to 0.35 setup took any folder that was typed, with whatever was in it.
Settings, history and models stay.

## Silent / unattended install

```
Skryb-Setup-<version>.exe /VERYSILENT /SUPPRESSMSGBOXES
```

It ends with 0, with 7 when it hasn't begun because another setup is at work or
the disk is too full, and with 4 or 5 when it failed. `/DIR=` chooses the folder.
`/TARGET=`, which chose the graphics card up to 0.35, is ignored.

## In-app updates

An installed copy (one with `unins000.exe` beside its folder) reads
`releases/latest/download/latest.json` 15 s after start and then hourly, unless
Settings > Updates turns that off. A newer `Skryb-Setup-<version>.exe` is
downloaded to `%LOCALAPPDATA%\Skryb\updates` and checked against its SHA-256.
Only then is it offered, in a notice, the tray menu and Settings > Updates.
**Restart and update** starts

```
Skryb-Setup-<version>.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /FORCECLOSEAPPLICATIONS /KEEPSRUNNING /WAITPID=<skryb pid> /LOG=<updates>\install-<version>.log /PROGRESSFILE=<updates>\install-progress.json
```

and Skryb goes on working while setup unpacks. Once setup writes that the new
version is ready, Skryb waits for a dictation or a meeting to end and quits.
Setup then has the new version take over and starts it, which takes about half a
second. If setup has to stop, it starts the old version again, which says that
the update didn't finish. A version that took over and then didn't come up isn't
offered again until there is a newer one.

Up to 0.35 Skryb quits first and doesn't send `/KEEPSRUNNING`. Setup still does
all of the above for it, but nobody can dictate until it has unpacked.

A copy running from a git checkout keeps updating through git instead.

## Licensing

Skryb is open source under the Apache License 2.0 (`LICENSE.txt`,
copyright statement in `NOTICE`). Python packages and downloaded model weights
have separate licenses. The application's license does not grant rights to
use a model or its outputs.

The installer redistributes CPython and the packages in
`installer/packages.txt`, all under licences that allow it. PyTorch, OpenVINO,
AMD's runtime and the model weights come from their makers, at the moment a user
needs them, and are not redistributed. The installer ships:

- `LICENSE.txt` - the Apache License 2.0 covering Skryb itself.
- `NOTICE.txt` - covers the bundled CPython runtime (PSF license) and
  states the app's own license and copyright.
- `PYTHON-LICENSE.txt` - CPython's own license and those of what is inside it.
- `THIRD-PARTY-NOTICES.txt` - the licenses of all bundled packages, generated
  at the build by `release/notices.py`.
