"""What the workflow asks about a release (.github/workflows/ci.yml).

    python scripts/release.py version "<the message of the last commit>"   the version it releases, or exit code 1
                                                                           (2 when Cargo.toml has another one)
    python scripts/release.py changes                                      what is new since the last release, in Markdown
    python scripts/release.py check                                        fails unless these tell releases apart

A commit on main releases when its message begins with `release:` and a version, such as `release: v0.43.0`. That has to be
the version in Cargo.toml: the installed app reports that one, so with another its updater would offer the release for ever.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

_RELEASE = re.compile(r"\s*release\b\s*:?\s*v?(\d+\.\d+\.\d+)(?![-+.\w])", re.IGNORECASE)
_HEADINGS = {"feat": "New", "fix": "Fixed", "perf": "Faster and lighter"}
_SUBJECT = re.compile(r"^(?P<type>feat|fix|perf)(?:\([^)]*\))?!?:\s*(?P<title>\S.*)$", re.IGNORECASE)


def version_released_by(message: str) -> str | None:
    found = _RELEASE.match(message.partition("\n")[0])
    return found[1] if found else None


def version_here() -> str:
    cargo = tomllib.loads((Path(__file__).parents[1] / "Cargo.toml").read_text(encoding="utf-8"))
    return cargo["workspace"]["package"]["version"]


def changes(subjects: list[str]) -> str:
    titles: dict[str, list[str]] = {kind: [] for kind in _HEADINGS}
    for subject in subjects:
        if match := _SUBJECT.match(subject.strip()):
            title = match["title"].strip().rstrip(".")
            titles[match["type"].lower()].append(f"- {title[0].upper()}{title[1:]}.")
    return "\n\n".join(f"### {_HEADINGS[kind]}\n" + "\n".join(lines) for kind, lines in titles.items() if lines)


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def _check() -> None:
    assert version_released_by("release: v0.43.0") == version_released_by("Release 0.43.0 (#42)\n\nmore") == "0.43.0"
    for other in ("fix: release 0.43.0", "released 0.43.0", "chore: tidy\n\nrelease: v0.43.0", "release: soon", "release: v0.43.0-rc1", ""):
        assert version_released_by(other) is None, other
    listed = changes(["feat: a new thing", "fix(ui)!: that one.", "docs: nothing", "feat: another", "no kind"])
    assert listed == "### New\n- A new thing.\n- Another.\n\n### Fixed\n- That one.", listed


def main(arguments: list[str]) -> int:
    if arguments[:1] == ["version"]:
        version = version_released_by(arguments[1])
        if version is None:
            return 1
        if version != version_here():
            print(f"The commit releases {version}, and Cargo.toml says {version_here()}.", file=sys.stderr)
            return 2
        print(version)
    elif arguments == ["changes"]:
        last = _git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*").strip()
        print(changes(_git("log", "--format=%s", f"{last}..HEAD").splitlines()))
    elif arguments == ["check"]:
        _check()
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
