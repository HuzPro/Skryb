"""Agent access, saved through the same Settings endpoint as everything else, and read by ``skryb mcp``."""

from typing import Any

import pytest

from tests.ui.rig import Rig


def _settings(rig: Rig) -> dict[str, Any]:
    status, settings = rig.call("GET", "/api/settings")
    assert status == 200
    return settings


def test_a_fresh_install_keeps_agents_away_from_meetings_and_dictations(rig: Rig) -> None:
    assert _settings(rig)["agents"] == {"enabled": False, "dictation_history": False}


@pytest.mark.parametrize("agents", [
    {"enabled": True, "dictation_history": False},
    {"enabled": True, "dictation_history": True},
    {"enabled": False, "dictation_history": True},
])
def test_agent_access_saves_without_reloading_the_dictation_model(rig: Rig, agents: dict[str, bool]) -> None:
    settings = _settings(rig)
    settings["agents"] = agents

    status, reply = rig.call("PUT", "/api/settings", settings)

    assert status == 200 and reply["engine_reload_started"] is False
    assert (rig.config.get("agents.enabled"), rig.config.get("agents.dictation_history")) == (
        agents["enabled"], agents["dictation_history"],
    )
    assert _settings(rig)["agents"] == agents


def test_a_saved_value_that_is_not_true_reads_as_off(rig: Rig) -> None:
    rig.config.set("agents.enabled", "true")
    rig.config.set("agents.dictation_history", 1)

    assert _settings(rig)["agents"] == {"enabled": False, "dictation_history": False}


@pytest.mark.parametrize("agents, problem", [
    ({"enabled": "yes", "dictation_history": False}, "settings.agents.enabled must be true or false."),
    ({"enabled": True}, "settings.agents.dictation_history is missing."),
    (None, "settings.agents must be an object."),
])
def test_agent_settings_that_make_no_sense_are_refused_whole(rig: Rig, agents: object, problem: str) -> None:
    settings = _settings(rig)
    settings["agents"] = agents

    status, reply = rig.call("PUT", "/api/settings", settings)

    assert status == 400 and reply["detail"] == problem
    assert rig.config.get("agents.enabled") is None
