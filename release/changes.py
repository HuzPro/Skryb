"""The "what's new" part of a release page: the commit titles since the last release, without the upkeep."""

import re
import subprocess

_HEADINGS = {"feat": "New", "fix": "Fixed", "perf": "Faster and lighter"}
_SUBJECT = re.compile(r"^(?P<type>feat|fix|perf)(?:\([^)]*\))?!?:\s*(?P<title>\S.*)$", re.IGNORECASE)


def changes(subjects: list[str]) -> str:
    """Markdown lists of what is new, fixed and faster, or an empty string."""
    titles: dict[str, list[str]] = {kind: [] for kind in _HEADINGS}
    for subject in subjects:
        if match := _SUBJECT.match(subject.strip()):
            title = match["title"].strip().rstrip(".")
            titles[match["type"].lower()].append(f"- {title[0].upper()}{title[1:]}.")
    return "\n\n".join(f"### {_HEADINGS[kind]}\n" + "\n".join(lines) for kind, lines in titles.items() if lines)


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def main() -> None:
    last = _git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*").strip()
    print(changes(_git("log", "--format=%s", f"{last}..HEAD").splitlines()))


if __name__ == "__main__":
    main()
