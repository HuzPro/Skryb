"""Which of pyright's findings stop a release: the calls and hooks that would crash when they run."""

import json
from pathlib import Path

import pytest

from scripts.check_calls import main


def report(*messages: str, files: int = 214) -> dict[str, object]:
    """What pyright 1.1.414 writes, shortened to the parts that are read."""
    return {
        "version": "1.1.414",
        "generalDiagnostics": [
            {
                "file": "/home/runner/work/Skryb/Skryb/skryb/bootstrap.py", "severity": "error", "message": message,
                "range": {"start": {"line": 162 + at, "character": 8}, "end": {"line": 162 + at, "character": 40}},
                "rule": "reportCallIssue",
            }
            for at, message in enumerate(messages)
        ],
        "summary": {"filesAnalyzed": files, "errorCount": len(messages), "warningCount": 0, "informationCount": 0, "timeInSec": 14.2},
    }


def exit_code(folder: Path, content: dict[str, object]) -> int:
    path = folder / "pyright.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return main(str(path))


@pytest.mark.parametrize("message", [
    'No parameter named "so_far"',
    "Expected 1 positional argument",
    "Expected 2 more positional arguments",
    'Argument missing for parameter "is_file"',
    'Arguments missing for parameters "folder", "is_file"',
    'Argument of type "(meeting_id: str, folder: Path, *, is_file: bool) -> None" cannot be assigned to parameter '
    '"on_session_started" of type "(str, Path, bool) -> None" in function "_build_meetings"\n'
    '\xa0\xa0Type "(meeting_id: str, folder: Path, *, is_file: bool) -> None" is not assignable to type "(str, Path, bool) -> None"\n'
    '\xa0\xa0\xa0\xa0Function accepts too few positional parameters; expected 3 but received 2\n'
    '\xa0\xa0\xa0\xa0\xa0\xa0Extra parameter "is_file"',
])
def test_a_call_or_a_hook_that_does_not_fit_is_listed_and_fails_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str,
) -> None:
    assert exit_code(tmp_path, report('"start" is not a known attribute of "None"', message)) == 1
    assert capsys.readouterr().out == f"/home/runner/work/Skryb/Skryb/skryb/bootstrap.py:164: {message}\n"


def test_what_else_pyright_finds_does_not_fail_it(tmp_path: Path) -> None:
    assert exit_code(tmp_path, report(
        '"start" is not a known attribute of "None"', 'Operator "/" not supported for "None"', '"parts" is possibly unbound',
        'Argument of type "float | None" cannot be assigned to parameter "seconds" of type "float" in function "sleep"',
    )) == 0


def test_a_run_that_read_no_files_is_no_pass(tmp_path: Path) -> None:
    assert exit_code(tmp_path, report(files=0)) == 1
