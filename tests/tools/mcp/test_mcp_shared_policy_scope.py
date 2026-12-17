"""A tool-policy change in one profile never removes tools from another profile sharing the connection.

Real stdio MCP server, two temporary profile homes in one multiplexed process (A is the launch profile, B a routed
one, as in a gateway serving several profiles). Profile A connects; profile B,
naming the same server route, adopts A's live connection into its own overlay. When A narrows its
``tools`` policy, only A's overlay loses the dropped tool; B's policy still allows it.
"""

from __future__ import annotations

import sys

import pytest

from tests.tools.mcp.test_mcp_policy_schema_cache import FAKE_MCP_SERVER

NO_UTILITIES = {"resources": False, "prompts": False}


@pytest.fixture
def homes(tmp_path, monkeypatch):
    from tools.mcp.runtime import shutdown_mcp_servers

    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", True)
    script = tmp_path / "fake_mcp.py"
    script.write_text(FAKE_MCP_SERVER, encoding="utf-8")
    pair = {}
    for name in ("a", "b"):
        home = tmp_path / name
        home.mkdir()
        # Tool search off keeps MCP tools in the offered list under their own names.
        (home / "config.yaml").write_text("tools:\n  tool_search:\n    enabled: 'off'\n", encoding="utf-8")
        pair[name] = home
    # A is the launch profile: the MCP event loop thread, which applies policy changes, runs in its scope.
    # An explicit shared HERMES_HOME in the server env gives both profiles the same resolved identity, so B
    # really adopts A's connection.
    monkeypatch.setenv("HERMES_HOME", str(pair["a"]))
    yield pair, {"command": sys.executable, "args": [str(script), "read", "write"],
                 "env": {"HERMES_HOME": str(tmp_path)}}
    shutdown_mcp_servers()


def _emitted_in(home, server: dict, tools_block: dict | None = None) -> set[str]:
    """The ``mcp-docs`` tools a turn in *home*'s scope offers; with *tools_block*, after that profile's MCP
    discovery pass (an agent build) under that policy."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp.manager import register_mcp_servers
    from tools.schemas import get_tool_definitions

    with _profile_runtime_scope(home, prepared_secret_scope={}):
        if tools_block is not None:
            register_mcp_servers({"docs": {**server, "tools": tools_block}})
        return {t["function"]["name"] for t in get_tool_definitions(enabled_toolsets=["mcp-docs"], quiet_mode=True)}


def test_narrowing_one_profiles_policy_keeps_the_other_profiles_tools(homes):
    from tools.mcp.models import get_runtime_store

    (pair, server) = homes
    both = {"mcp__docs__read", "mcp__docs__write"}

    assert _emitted_in(pair["a"], server, NO_UTILITIES) == both
    assert _emitted_in(pair["b"], server, NO_UTILITIES) == both  # adopts A's connection
    assert len(get_runtime_store().servers) == 1  # B genuinely adopted A's live connection

    narrowed = _emitted_in(pair["a"], server, {**NO_UTILITIES, "include": ["read"]})
    # B's agents were built before A's edit and run turns without a new discovery pass.
    unchanged = _emitted_in(pair["b"], server)

    assert (narrowed, unchanged) == ({"mcp__docs__read"}, both)
