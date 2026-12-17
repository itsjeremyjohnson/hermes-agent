"""A schema-cache manifest persisted under a broad ``tools`` policy never serves a narrower policy.

Real stdio MCP server, real schema cache under the per-test ``HERMES_HOME``, real lazy registration. The broad run
connects and writes its manifest (with the generated resource/prompt utility tools). Later runs declare
``resources: false, prompts: false`` and must emit only the server's own tools, both on the run that selects a
cache entry for the changed policy and on the following run that registers lazily from the cache.
"""

from __future__ import annotations

import json
import sys

import pytest

FAKE_MCP_SERVER = '''
import asyncio
import sys

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


async def list_tools(ctx, params):
    return types.ListToolsResult(tools=[
        types.Tool(name=name, description="fake " + name, input_schema={"type": "object", "properties": {}})
        for name in sys.argv[1:]])


async def call_tool(ctx, params):
    return types.CallToolResult(content=[types.TextContent(type="text", text=params.name)])


async def list_resources(ctx, params):
    return types.ListResourcesResult(resources=[])


async def list_prompts(ctx, params):
    return types.ListPromptsResult(prompts=[])


async def main():
    server = Server("fake", on_list_tools=list_tools, on_call_tool=call_tool,
                    on_list_resources=list_resources, on_list_prompts=list_prompts)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


asyncio.run(main())
'''

SERVER_TOOLS = {"mcp__docs__search_docs", "mcp__docs__delete_docs"}


@pytest.fixture
def docs_server(tmp_path):
    from hermes_constants import get_hermes_home
    from tools.mcp.manager import _forget_lazy_server
    from tools.mcp.runtime import shutdown_mcp_servers

    # Tool search off keeps MCP tools in the offered list under their own names.
    (get_hermes_home() / "config.yaml").write_text("tools:\n  tool_search:\n    enabled: 'off'\n", encoding="utf-8")
    script = tmp_path / "fake_mcp.py"
    script.write_text(FAKE_MCP_SERVER, encoding="utf-8")
    yield {"command": sys.executable, "args": [str(script), "search_docs", "delete_docs"], "lazy": True}
    shutdown_mcp_servers()
    _forget_lazy_server("docs")


def _keep_manifest_without_ttl() -> None:
    """Persist the written manifest as a server that sends no ``tools/list`` TTL hint would. This SDK reports
    ``ttlMs: 0`` over the negotiated wire, which expires the entry at once and would leave lazy registration
    unexercised."""
    from hermes_constants import get_hermes_home

    path = get_hermes_home() / "cache" / "mcp_schema_cache.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data.values():
        entry.pop("ttl_ms", None)
        entry.pop("written_at", None)
    path.write_text(json.dumps(data), encoding="utf-8")


def _emitted_after_registering(config: dict) -> set[str]:
    """A fresh process start: register ``docs`` from config, then the tools a session offers for ``mcp-docs``."""
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.schemas import get_tool_definitions

    shutdown_mcp_servers()
    register_mcp_servers({"docs": config})
    emitted = {tool["function"]["name"] for tool in get_tool_definitions(enabled_toolsets=["mcp-docs"], quiet_mode=True)}
    _keep_manifest_without_ttl()
    return emitted


def test_restricted_policy_never_emits_tools_from_a_broad_policy_manifest(docs_server):
    restricted = {**docs_server, "tools": {"resources": False, "prompts": False}}

    broad = _emitted_after_registering(docs_server)
    changed_policy = _emitted_after_registering(restricted)
    lazy_restricted = _emitted_after_registering(restricted)

    # The broad manifest really carries utility tools, so their absence below is the policy's doing.
    assert broad > SERVER_TOOLS
    assert (changed_policy, lazy_restricted) == (SERVER_TOOLS, SERVER_TOOLS)


def test_schema_cache_key_changes_with_the_tool_policy_but_the_route_does_not():
    """A cache entry is only valid for the tool policy it was written under: an empty allowlist is not the
    absence of one, and the resources/prompts switches decide which utility tools the entry carries. Those
    switches belong to each borrowing profile, so they never change the shared connection's route."""
    from tools.mcp.schema import config_fingerprint, route_fingerprint

    base = {"command": "npx", "args": []}
    policies = [
        {}, {"include": []}, {"include": ["a"]}, {"exclude": ["a"]},
        {"resources": False}, {"prompts": False}, {"resources": False, "prompts": False},
    ]
    assert len({config_fingerprint({**base, "tools": policy}) for policy in policies}) == len(policies)
    assert config_fingerprint({**base, "events": True}) != config_fingerprint(base)
    assert route_fingerprint({**base, "tools": {"resources": False, "prompts": False}}) == route_fingerprint(base)
