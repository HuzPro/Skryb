"""A meeting's model and the one somebody dictates with are often in one DLL, and both can be at work on the graphics card at the same
time. So no engine may keep anything that changes in a variable the whole DLL has: one would write over the other's numbers."""

import re
from pathlib import Path

import pytest

_NATIVE = Path(__file__).resolve().parents[2] / "native"
_SOURCES = [file for engine in ("engine", "parakeet", "diar") for file in sorted((_NATIVE / engine).glob("*.h*"))]
_NOT_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|^[ \t]*#(?:[^\n]*\\\n)*[^\n]*', re.DOTALL | re.MULTILINE)
_NO_VARIABLE = r"(?:static\s+)?const(?:expr)?\b|using\b|typedef\b|(?:template\b.*?>\s*)?(?:struct|class|enum|union)\b"


def _variables_of_the_whole_dll(source: str) -> list[str]:
    code = _NOT_CODE.sub(" ", source.replace("\r", ""))
    in_functions = re.findall(r"\bstatic\s+(?!const(?:expr)?\b)[^;{}()]*[;=]", code)
    outside = [part.strip() for part in _outside_braces(code).split(";")]
    return [*in_functions, *(part for part in outside if part and "(" not in part and not re.match(_NO_VARIABLE, part))]


def _outside_braces(code: str) -> str:
    """What stands in no braces but a namespace's."""
    code, depth, outside = re.sub(r"\b(?:namespace\s*\w*|extern\s*)\s*{", " ", code), 0, []
    for character in code:
        if character == "{":
            depth += 1
        elif character == "}":
            depth = max(depth - 1, 0)
            outside.append("" if depth else ";")
        elif not depth:
            outside.append(character)
    return "".join(outside)


@pytest.mark.parametrize("source", _SOURCES, ids=lambda file: f"{file.parent.name}/{file.name}")
def test_two_engines_of_one_dll_have_no_variable_in_common(source: Path) -> None:
    assert _variables_of_the_whole_dll(source.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("shared", [
    "float* room(size_t n) {\n    static float* kept = nullptr;\n    return kept;\n}",
    "namespace {\nvoid run() {}\nstd::vector<void*> blocks;\n}",
    "static int calls = 0;",
    "extern \"C\" {\nbool busy = false;\n}",
])
def test_such_a_variable_is_noticed_wherever_it_stands(shared: str) -> None:
    assert _variables_of_the_whole_dll(f"#include <vector>\nconstexpr int kRows = 8;\n{shared}\nint next() {{ return 1; }}")
