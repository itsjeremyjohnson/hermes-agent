"""Strict platform toolsets reach the TUI/Desktop agent as a zero-tool selection."""

import hermes_yaml as yaml
import pytest

from hermes_constants import get_hermes_home
from tui_gateway import server


@pytest.fixture
def agent_config(monkeypatch):
    for name in ("HERMES_TUI_TOOLSETS", "HERMES_DESKTOP", "HERMES_DESKTOP_TERMINAL", "HERMES_MODEL",
                 "HERMES_INFERENCE_MODEL", "HERMES_TUI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    return {
        "model": {"default": "local-model", "provider": "custom", "base_url": "http://127.0.0.1:9/v1",
                  "api_key": "test-key"},
    }


def test_strict_profile_without_a_cli_entry_builds_a_tui_agent_with_no_tools(agent_config):
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({
        **agent_config,
        "agent": {"strict_platform_toolsets": True},
        "platform_toolsets": {"discord": ["memory"]},
    }), encoding="utf-8")

    agent = server._make_agent("sid-strict", "key-strict")

    assert (agent.enabled_toolsets, sorted(agent.valid_tool_names)) == ([], [])


@pytest.mark.parametrize(("overrides", "restricted"), [
    ({"agent": {"strict_platform_toolsets": True}, "platform_toolsets": "invalid"}, True),
    ({"platform_toolsets": {"cli": ["memory"]}, "mcp_servers": ["invalid"]}, True),
    ({"mcp_servers": ["invalid"]}, False),
], ids=["strict", "saved-cli", "unrestricted"])
def test_agent_toolset_resolution_failure_honors_profile_restrictions(agent_config, capsys, overrides, restricted):
    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({**agent_config, **overrides}), encoding="utf-8",
    )

    agent = server._make_agent("sid-resolution-failure", "key-resolution-failure")
    notice = capsys.readouterr().err

    if restricted:
        assert (agent.enabled_toolsets, sorted(agent.valid_tool_names)) == ([], [])
        assert "configured CLI toolsets could not be resolved; disabling all toolsets" in notice
    else:
        assert agent.enabled_toolsets is None and "read_file" in agent.valid_tool_names
        assert "disabling all toolsets" not in notice
