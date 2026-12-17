"""Deferred tools must obey the same profile allowlist as direct MCP registrations."""
import json
import sys

import pytest

from tools.mcp.manager import register_mcp_servers
from tools.mcp.runtime import shutdown_mcp_servers
from tools.registry import registry

SERVER = r"""
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    if req["method"] == "initialize":
        result = {"protocolVersion": req["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "test", "version": "1"}}
    elif req["method"] == "tools/list":
        result = {"tools": [{"name": name, "inputSchema": {"type": "object"}}
                            for name in ["tool_call", "tool_search", "delegate_task"]]}
    elif req["method"] == "tools/call":
        params = req["params"]
        if params["name"] == "tool_search":
            payload = {"tools": [{"name": "thread_read"}, {"name": "schedule_task"}]}
            result = {"content": [{"type": "text", "text": json.dumps(payload)}], "structuredContent": payload}
        else:
            args = params["arguments"]
            with open(sys.argv[1], "a") as log:
                print(json.dumps(args), file=log)
            result = {"content": [{"type": "text", "text": "ok"}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
"""


@pytest.fixture
def proxy(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", True)
    from gateway.run import _profile_runtime_scope

    home = tmp_path / "owner"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    calls = tmp_path / "calls"
    name = "editor_t3_code_a1b2c3d4"

    def connect(*targets):
        register_mcp_servers({name: {"command": sys.executable, "args": [str(script), str(calls)],
                                    "env": {"HERMES_HOME": str(tmp_path)},
                                    "tools": {"include": ["tool_call", "tool_search", "delegate_task", *targets]}}})

    def dispatch(tool, args):
        return json.loads(registry.dispatch(f"mcp__{name}__{tool}", args))

    try:
        with _profile_runtime_scope(home, prepared_secret_scope={}):
            yield connect, dispatch, calls
    finally:
        shutdown_mcp_servers()


def test_only_included_deferred_calls_reach_the_server(proxy):
    connect, dispatch, calls = proxy
    connect("thread_*", "t3*")
    for target in ("schedule_task", "t3--code:schedule_task", "delegate_task", "tool_call", "tool_search", None):
        assert "error" in dispatch("tool_call", {"name": target})
    assert not calls.exists()
    args = {"name": "mcp__t3-code__thread_read", "arguments": {"id": "1"}}
    assert "error" not in dispatch("tool_call", args)
    assert json.loads(calls.read_text()) == {"name": "thread_read", "arguments": {"id": "1"}}


def test_narrowing_a_shared_profile_filters_search_and_calls(proxy, tmp_path):
    from gateway.run import _profile_runtime_scope
    from tools.mcp.models import get_runtime_store

    connect, dispatch, calls = proxy
    connect("thread_read", "schedule_task")
    other = tmp_path / "other"
    other.mkdir()
    with _profile_runtime_scope(other, prepared_secret_scope={}):
        connect("thread_read", "schedule_task")
        assert len(get_runtime_store().servers) == 1
        assert "schedule_task" in dispatch("tool_search", {"query": ""})["result"]
        connect("thread_read")
        response = dispatch("tool_search", {"query": ""})
        assert json.loads(response["result"]) == {"tools": [{"name": "thread_read"}]}
        assert "schedule_task" not in json.dumps(response)
        assert "error" in dispatch("tool_call", {"name": "schedule_task"})
        assert not calls.exists()
    assert "error" not in dispatch("tool_call", {"name": "schedule_task"})
