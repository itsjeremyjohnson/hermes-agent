"""A ``tools/list_changed`` refresh on a shared MCP connection keeps every adopting profile in step.

Real stdio MCP server, two temporary profile homes in one multiplexed process (A launches, B is routed). B adopts
A's connection, then A narrows its policy so only B registers ``write``. A then asks the server (through
registry dispatch) to drop tools and announce ``tools/list_changed``. A tool the server stopped offering
leaves B too; B's surviving ``write`` stays tracked by the connection, so teardown still removes it. A name
the refresh rejects as a normalization collision fails closed in every profile, not only the owner's.
"""

from __future__ import annotations

import json
import sys

import pytest

from tests.waiting import wait_until

FAKE_MCP_SERVER = '''
import asyncio
import sys

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

TOOLS = list(sys.argv[1:])


async def list_tools(ctx, params):
    return types.ListToolsResult(tools=[
        types.Tool(name=name, description="fake " + name, input_schema={"type": "object", "properties": {}})
        for name in TOOLS])


async def call_tool(ctx, params):
    if params.name == "drop":
        for name in (params.arguments or {}).get("names", []):
            TOOLS.remove(name)
        TOOLS.extend((params.arguments or {}).get("add", []))
        await ctx.session.send_tool_list_changed()
    return types.CallToolResult(content=[types.TextContent(type="text", text=params.name)])


async def list_resources(ctx, params):
    return types.ListResourcesResult(resources=[])


async def main():
    server = Server("fake", on_list_tools=list_tools, on_call_tool=call_tool, on_list_resources=list_resources)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


asyncio.run(main())
'''

ALL = ["read", "write", "extra", "drop", "read_file"]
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
        (home / "config.yaml").write_text("tools:\n  tool_search:\n    enabled: 'off'\n", encoding="utf-8")
        pair[name] = home
    # A is the launch profile: the MCP event loop thread, which runs refreshes, runs in its scope.
    # An explicit shared HERMES_HOME in the server env gives both profiles the same resolved identity, so B
    # really adopts A's connection.
    monkeypatch.setenv("HERMES_HOME", str(pair["a"]))
    # The 2026-07-28 wire that ``protocol: auto`` negotiates has no standing server-to-client channel: a
    # ``tools/list_changed`` arrives only on a ``subscriptions/listen`` stream. The handshake protocol keeps
    # the standing back-channel this notification uses.
    yield pair, {"command": sys.executable, "args": [str(script), *ALL], "protocol": "legacy",
                 "env": {"HERMES_HOME": str(tmp_path)}}
    shutdown_mcp_servers()


def _in(home, action):
    from gateway.run import _profile_runtime_scope

    with _profile_runtime_scope(home, prepared_secret_scope={}):
        return action()


def _offered() -> set[str]:
    from tools.schemas import get_tool_definitions

    return {t["function"]["name"].removeprefix("mcp__docs__")
            for t in get_tool_definitions(enabled_toolsets=["mcp-docs"], quiet_mode=True)}


def _register(server, tools_block):
    from tools.mcp.manager import register_mcp_servers

    return lambda: register_mcp_servers({"docs": {**server, "tools": tools_block}})


def _servers():
    from tools.mcp.models import get_runtime_store

    return get_runtime_store().servers


def _call(name, args, task_id):
    from tools.calls import handle_function_call

    return lambda: handle_function_call(name, args, task_id=task_id)


@pytest.mark.parametrize("dropped, b_after", [
    (["extra"], {"read", "write", "drop"}),
    (["extra", "write"], {"read", "drop"}),
])
def test_refresh_removes_vanished_tools_everywhere_and_keeps_adopter_tracking(homes, dropped, b_after):
    from tools.mcp.runtime import shutdown_mcp_servers

    pair, server = homes
    _in(pair["a"], _register(server, NO_UTILITIES))
    _in(pair["b"], _register(server, NO_UTILITIES))  # adopts A's connection
    assert len(_servers()) == 1  # B genuinely adopted A's live connection
    _in(pair["a"], _register(server, {**NO_UTILITIES, "include": ["read", "extra", "drop"]}))
    assert (_in(pair["a"], _offered), _in(pair["b"], _offered)) == ({"read", "extra", "drop"}, set(ALL))
    b_after = b_after | {"read_file"}

    dropped_call = json.loads(_in(pair["a"], _call("mcp__docs__drop", {"names": dropped}, "t")))
    assert "error" not in dropped_call, dropped_call
    wait_until(lambda: "extra" not in _in(pair["a"], _offered), timeout=20)

    assert (_in(pair["a"], _offered), _in(pair["b"], _offered)) == ({"read", "drop"}, b_after)
    shutdown_mcp_servers()
    assert _in(pair["b"], _offered) == set()


def test_refresh_collision_removes_the_ambiguous_name_from_every_profile(homes):
    """``read-file`` appears beside ``read_file``; both normalize to ``mcp__docs__read_file``. Registration skips the
    ambiguous name (fail closed), so no profile may keep serving the old handler under it."""
    pair, server = homes
    _in(pair["a"], _register(server, NO_UTILITIES))
    _in(pair["b"], _register(server, NO_UTILITIES))  # adopts A's connection
    assert len(_servers()) == 1  # B genuinely adopted A's live connection
    assert "read_file" in _in(pair["a"], _offered) and "read_file" in _in(pair["b"], _offered)

    added_call = json.loads(_in(pair["a"], _call("mcp__docs__drop", {"add": ["read-file"]}, "t")))
    assert "error" not in added_call, added_call
    wait_until(lambda: "read_file" not in _in(pair["a"], _offered), timeout=20)

    assert (_in(pair["a"], _offered), _in(pair["b"], _offered)) == ({"read", "write", "extra", "drop"},) * 2


def test_refresh_keeps_adopter_resource_tools_when_owner_disables_resources(homes):
    from tools.mcp.runtime import shutdown_mcp_servers

    pair, server = homes
    enabled = {"resources": True, "prompts": False}
    _in(pair["a"], _register(server, enabled))
    _in(pair["b"], _register(server, enabled))
    assert len(_servers()) == 1
    _in(pair["a"], _register(server, NO_UTILITIES))
    resources = {"list_resources", "read_resource"}
    assert _in(pair["a"], _offered) == set(ALL)
    assert _in(pair["b"], _offered) == set(ALL) | resources

    dropped_call = json.loads(_in(pair["a"], _call("mcp__docs__drop", {"names": ["extra"]}, "refresh")))
    assert "error" not in dropped_call, dropped_call
    wait_until(lambda: "extra" not in _in(pair["b"], _offered), timeout=20)
    assert _in(pair["a"], _offered) == set(ALL) - {"extra"}
    assert _in(pair["b"], _offered) == (set(ALL) - {"extra"}) | resources

    _in(pair["b"], _register(server, NO_UTILITIES))
    assert _in(pair["b"], _offered) == set(ALL) - {"extra"}
    shutdown_mcp_servers()
    assert _in(pair["b"], _offered) == set()
