"""Each test gets its own APPDATA and LOCALAPPDATA, with a settings file pointing at its own meetings folder."""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Home:
    root: Path

    @property
    def appdata(self) -> Path:
        return self.root / "Roaming"

    @property
    def local(self) -> Path:
        return self.root / "Local"

    @property
    def meetings(self) -> Path:
        return self.root / "Meetings"

    @property
    def diagnostics(self) -> Path:
        return self.appdata / "Skryb" / "diagnostics"

    def settings(self, *, enabled: bool = False, dictation_history: bool = False, language: str = "en") -> None:
        path = self.appdata / "Skryb" / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "meetings": {"folder": str(self.meetings), "language": language},
            "agents": {"enabled": enabled, "dictation_history": dictation_history},
        }), encoding="utf-8")

    def env(self) -> dict[str, str]:
        """This process's environment as a child sees it: these folders, and no say in how it encodes output."""
        env = {key: value for key, value in os.environ.items() if key not in ("PYTHONIOENCODING", "PYTHONUTF8")}
        return {**env, "APPDATA": str(self.appdata), "LOCALAPPDATA": str(self.local), "PYTHONUTF8": "0"}

    def command(self, *arguments: str) -> list[str]:
        return [sys.executable, "-m", "skryb", *arguments]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Home:
    made = Home(tmp_path)
    monkeypatch.setenv("APPDATA", str(made.appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(made.local))
    made.meetings.mkdir(parents=True)
    made.settings()
    return made
