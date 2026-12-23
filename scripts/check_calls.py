"""Fails when pyright found a call or a hook that doesn't fit what it calls: check_calls.py <file with its --outputjson>.

A test with a stand-in for either of the two passes such a mistake, and the app crashes on it. What else pyright finds,
mostly values that may be None, doesn't count.
"""

import json
import re
import sys
from pathlib import Path

_DOES_NOT_FIT = re.compile(
    r"accepts too (few|many)|[Ee]xtra parameter|[Kk]eyword parameter|No parameter named|Expected \d+ (more )?positional"
    r"|Arguments? missing|[Pp]arameter .* is missing|name mismatch",
)


def misfits(report: dict) -> list[str]:
    """The file, line and message of each finding in pyright's *report* that says a call or a hook doesn't fit."""
    return [
        f"{item['file']}:{item['range']['start']['line'] + 1}: {item['message']}"
        for item in report["generalDiagnostics"] if _DOES_NOT_FIT.search(item["message"])
    ]


def main(path: str) -> int:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not report["summary"]["filesAnalyzed"]:
        print("Pyright read no files.")
        return 1
    found = misfits(report)
    print("\n".join(found) or "Every call fits what it calls.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
