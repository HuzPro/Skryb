import re
from collections import defaultdict
from pathlib import Path

_CSS = (Path(__file__).parents[2] / "ui" / "src" / "index.css").read_text(encoding="utf-8")
_PAINT = re.compile(r"#[0-9a-f]{3,8}\b|\b(?:rgb|oklch|color-mix|blur)\(|gradient|transparent", re.IGNORECASE)
_NO_SHADOW = "0 0 #0000"


def _tokens(start: str, end: str) -> dict[str, list[str]]:
    """Every value that part of index.css gives each token."""
    values = defaultdict(list)
    for name, value in re.findall(r"(--[\w-]+):\s*([^;]+);", _CSS[_CSS.index(start):_CSS.index(end)]):
        values[name].append(value)
    return values


_THEMES = _tokens("/* Default: the original look. */", "/* The logo's tile")
_CONTRAST = _tokens("@media (forced-colors: active)", "@layer base")


def test_a_contrast_theme_replaces_every_colour_shadow_and_blur_of_all_four_themes_light_and_dark() -> None:
    painted = {name for name, values in _THEMES.items() if any(_PAINT.search(value) for value in values)}

    assert len(painted) > 40
    # What dims the page behind a dialog does so in any colours.
    assert painted - set(_CONTRAST) == {"--overlay"}


def test_a_contrast_theme_wins_over_the_themes_and_brings_no_colours_but_its_own() -> None:
    for name, values in _CONTRAST.items():
        assert len(values) == 1, name
        assert values[0].endswith(" !important"), name
        assert not re.search(r"#|rgb\(|oklch\(", values[0].replace(_NO_SHADOW, "")), name
