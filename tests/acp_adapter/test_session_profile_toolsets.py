"""A profile's tool restrictions, MCP filters and fallback chain reach ACP sessions (T3 Code runs profiles over ACP).

Every test goes through the one seam Hermes exposes to a client: a real ``HermesACPAgent`` creates an ACP session
(``new_session`` + ``prompt``) on a per-test ``HERMES_HOME`` whose ``config.yaml`` the test writes. The only fakes
are external: a local OpenAI-compatible HTTP server standing in for the model provider, a local stdio MCP server
standing in for T3 Code's injected server, and a closed network (see ``_offline_model_inventory``). Tests assert
what the client observes: the tool definitions the session sends to the model, the model's answer, and the output
of ``/tools``.
"""

import asyncio
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import acp
import pytest
import hermes_yaml as yaml
from acp.schema import McpServerStdio, TextContentBlock

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from hermes_constants import get_hermes_home
from toolsets import register_config_toolsets

FAKE_MCP_SERVER = '''
import asyncio
import sys

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

TOOL_NAMES = sys.argv[1:]


async def list_tools(ctx, params):
    return types.ListToolsResult(tools=[
        types.Tool(name=name, description="fake " + name, input_schema={"type": "object", "properties": {}})
        for name in TOOL_NAMES])


async def call_tool(ctx, params):
    return types.CallToolResult(content=[types.TextContent(type="text", text=params.name)])


async def main():
    server = Server("fake", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


asyncio.run(main())
'''


# ``mcp_servers.<name>.tools`` block that drops the generated list_resources/read_resource/list_prompts/get_prompt tools.
NO_UTILITY_TOOLS = {"tools": {"resources": False, "prompts": False}}


class FakeOpenAI:
    """OpenAI-compatible ``/v1/chat/completions`` endpoint that records requests and answers with fixed text, or
    fails every completion with ``fail_status``."""

    def __init__(self, answer: str = "plain answer", fail_status: int | None = None):
        endpoint = self
        self.requests: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self.path.endswith("/chat/completions"):
                    self.send_error(404)
                    return
                endpoint.requests.append(body)
                if endpoint.fail_status:
                    payload = json.dumps({"error": {"message": "endpoint down", "type": "server_error"}}).encode()
                    self.send_response(endpoint.fail_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if not body.get("stream"):  # auxiliary calls (title generation) are not streamed
                    payload = json.dumps({
                        "id": "c1", "object": "chat.completion", "model": "fake-model",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": endpoint.answer}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                chunks = [
                    {"delta": {"role": "assistant", "content": endpoint.answer}, "finish_reason": None},
                    {"delta": {}, "finish_reason": "stop"},
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for choice in chunks:
                    event = {"id": "c1", "object": "chat.completion.chunk", "model": "fake-model",
                             "choices": [{"index": 0, **choice}],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.answer, self.fail_status = answer, fail_status
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    @property
    def offered_tool_names(self) -> set[str]:
        """Tool names in the latest turn's completion request (auxiliary calls such as title generation do not stream)."""
        turn_requests = [request for request in self.requests if request.get("stream")]
        return {tool["function"]["name"] for tool in turn_requests[-1].get("tools") or []}


class Profile:
    """One Hermes profile on the per-test ``HERMES_HOME`` plus the ACP client side of a session."""

    def __init__(self, tmp_path: Path, endpoints: list[FakeOpenAI], monkeypatch, home: Path):
        self._tmp_path, self._endpoints, self._monkeypatch, self.home = tmp_path, endpoints, monkeypatch, home
        self.model_endpoint = self.start_endpoint()
        self._mcp_script = tmp_path / "fake_mcp.py"
        self._mcp_script.write_text(FAKE_MCP_SERVER, encoding="utf-8")

    def start_endpoint(self, **kwargs) -> FakeOpenAI:
        endpoint = FakeOpenAI(**kwargs)
        self._endpoints.append(endpoint)
        return endpoint

    def write_config(self, config: dict | None = None, *, endpoint: FakeOpenAI | None = None) -> None:
        full = {
            "model": {"default": "fake-model", "provider": "custom", "api_key": "test-key",
                      "base_url": (endpoint or self.model_endpoint).base_url},
            "mcp_discovery_timeout": 30,  # stdio servers spawn real processes; the agent build waits for them
            "tools": {"tool_search": {"enabled": "off"}},  # keep MCP/deferred tools in the offered list under their own names
            **(config or {}),
        }
        (self.home / "config.yaml").write_text(yaml.safe_dump(full, sort_keys=False), encoding="utf-8")

    def mcp_server(self, *tool_names: str) -> dict:
        """``mcp_servers`` entry (config shape) for a stdio server exposing ``tool_names``."""
        return {"command": sys.executable, "args": [str(self._mcp_script), *tool_names]}

    def injected_mcp_server(self, name: str, *tool_names: str) -> McpServerStdio:
        """The server a client such as T3 Code injects through ``new_session(mcp_servers=...)``."""
        return McpServerStdio(name=name, command=sys.executable, args=[str(self._mcp_script), *tool_names], env=[])

    def ask(self, *texts: str, mcp_servers: tuple[McpServerStdio, ...] = ()) -> SimpleNamespace:
        """New ACP session on this profile's home, one prompt per text (``"hello"`` when none). ``answer`` is the text
        the client received for the last prompt."""
        self._monkeypatch.setenv("HERMES_HOME", str(self.home))
        return asyncio.run(self._ask(list(texts) or ["hello"], list(mcp_servers)))

    async def _ask(self, texts: list[str], mcp_servers: list[McpServerStdio]) -> SimpleNamespace:
        agent = HermesACPAgent(session_manager=SessionManager())
        client = MagicMock(spec=acp.Client)
        client.session_update = AsyncMock()
        client.request_permission = AsyncMock()
        agent._conn = client
        session = await agent.new_session(cwd=str(self._tmp_path), mcp_servers=mcp_servers)
        for text in texts:
            client.session_update.reset_mock()
            response = await agent.prompt(
                prompt=[TextContentBlock(type="text", text=text)], session_id=session.session_id)
            updates = [call.args[1] if len(call.args) > 1 else call.kwargs["update"]
                       for call in client.session_update.call_args_list]
            answer = "".join(
                u.content.text for u in updates if getattr(u, "session_update", "") == "agent_message_chunk")
        return SimpleNamespace(answer=answer, stop_reason=response.stop_reason)


@pytest.fixture(autouse=True)
def _offline_model_inventory(monkeypatch):
    """Replaces the fixture of the same name in ``conftest.py``, which stubs Hermes' own model inventory. These tests
    run the real inventory and close the external network instead: connections to anything but loopback fail, which
    is what the inventory's registry and catalog fetches see on an offline machine."""
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def is_loopback(host) -> bool:
        return host in ("127.0.0.1", "::1", "localhost")

    def connect(sock, address, *args):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not is_loopback(address[0]):
            raise ConnectionRefusedError(f"network closed in test: {address[0]}")
        return real_connect(sock, address, *args)

    def getaddrinfo(host, *args, **kwargs):
        if not is_loopback(host):
            raise socket.gaierror(f"network closed in test: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.fixture
def make_profile(tmp_path, monkeypatch):
    """Factory for profiles on separate homes; the first is the per-test ``HERMES_HOME``, later ones get a home
    under ``tmp_path``. All share one process, like consecutive ACP sessions of a long-lived server."""
    endpoints: list[FakeOpenAI] = []
    profiles: list[Profile] = []
    initial_home = get_hermes_home()

    def make() -> Profile:
        home = initial_home if not profiles else tmp_path / f"profile-{len(profiles) + 1}"
        home.mkdir(exist_ok=True)
        profiles.append(Profile(tmp_path, endpoints, monkeypatch, home))
        return profiles[-1]

    yield make
    from tools.mcp_tool_lifecycle import shutdown_mcp_servers

    shutdown_mcp_servers()
    for endpoint in endpoints:
        endpoint.close()
    # Config-defined toolsets live in the process-global toolset table: drop them with the config.
    for prof in profiles:
        prof.write_config({})
    monkeypatch.setenv("HERMES_HOME", str(initial_home))
    register_config_toolsets()


@pytest.fixture
def profile(make_profile):
    return make_profile()


def _t3_server(profile, *tool_names):
    return (profile.injected_mcp_server("t3-code", *tool_names),)


def test_profile_toolsets_minus_disabled_toolsets_are_the_tools_offered_to_the_model(profile):
    profile.write_config({
        "platform_toolsets": {"acp": ["memory", "todo", "terminal", "file"]},
        "agent": {"disabled_toolsets": ["terminal"]},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {
        "memory", "todo_list", "read_file", "write_file", "patch", "search_files"}


def test_profile_without_acp_toolsets_is_offered_the_hermes_acp_default(profile):
    profile.write_config({"platform_toolsets": {"cli": ["memory"]}})
    profile.ask()
    assert {"terminal", "write_file", "patch", "execute_code", "delegate_task"} <= profile.model_endpoint.offered_tool_names


def test_tools_of_a_configured_mcp_server_are_offered(profile):
    profile.write_config({
        "platform_toolsets": {"acp": ["memory"]},
        "mcp_servers": {"docs": {**profile.mcp_server("search_docs"), **NO_UTILITY_TOOLS}},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"memory", "mcp__docs__search_docs"}


def test_tools_of_a_disabled_mcp_server_are_not_offered(profile):
    profile.write_config({
        "platform_toolsets": {"acp": ["memory"]},
        "mcp_servers": {"docs": {**profile.mcp_server("search_docs"), "enabled": False}},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"memory"}


def test_empty_acp_toolset_list_offers_exactly_the_injected_mcp_tools(profile):
    profile.write_config({
        "platform_toolsets": {"acp": []},
        "acp": {"mcp_tools": {"t3-code": {"resources": False, "prompts": False}}},
    })
    profile.ask(mcp_servers=_t3_server(profile, "delegate_task", "task_status"))
    assert profile.model_endpoint.offered_tool_names == {"mcp__t3_code__delegate_task", "mcp__t3_code__task_status"}


def test_tools_command_lists_exactly_the_injected_mcp_tools_for_an_empty_acp_toolset_list(profile):
    profile.write_config({
        "platform_toolsets": {"acp": []},
        "acp": {"mcp_tools": {"t3-code": {"resources": False, "prompts": False}}},
    })
    turn = profile.ask("/tools", mcp_servers=_t3_server(profile, "delegate_task"))
    assert turn.answer == "Available tools (1):\n  mcp__t3_code__delegate_task: fake delegate_task"


def test_failed_primary_endpoint_answers_from_the_first_fallback_provider(profile):
    primary = profile.start_endpoint(fail_status=401)
    fallback = profile.start_endpoint(answer="answer from the fallback endpoint")
    profile.write_config({
        "fallback_providers": [{"provider": "custom", "model": "fake-model", "base_url": fallback.base_url,
                                "api_key": "test-key"}],
    }, endpoint=primary)
    assert profile.ask().answer == "answer from the fallback endpoint"


def test_failed_primary_endpoint_without_fallback_providers_reports_the_failure_to_the_client(profile):
    primary = profile.start_endpoint(fail_status=401)
    profile.write_config({}, endpoint=primary)
    assert "Provider said: HTTP 401: endpoint down" in profile.ask().answer


def test_toolsets_and_injected_mcp_tools_survive_a_model_switch_rebuild(profile):
    profile.write_config({
        "platform_toolsets": {"acp": ["memory", "todo"]},
        "agent": {"disabled_toolsets": ["todo"]},
    })
    profile.ask("/model fake-model-b", "hello again", mcp_servers=_t3_server(profile, "delegate_task"))
    assert profile.model_endpoint.offered_tool_names == {"memory", "mcp__t3_code__delegate_task"}


def test_custom_read_only_toolsets_offer_exactly_their_tools(profile):
    profile.write_config({
        "custom_toolsets": {"skills-readonly": ["skills_list", "skill_view"],
                            "file-readonly": ["read_file", "search_files"]},
        "platform_toolsets": {"acp": ["skills-readonly", "file-readonly"]},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"skills_list", "skill_view", "read_file", "search_files"}


def test_disabling_write_only_custom_toolsets_leaves_exactly_the_read_tools(profile):
    profile.write_config({
        "custom_toolsets": {"file-readonly": ["read_file", "search_files"], "file-write": ["write_file", "patch"]},
        "platform_toolsets": {"acp": ["file-readonly", "file-write"]},
        "agent": {"disabled_toolsets": ["file-write"]},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"read_file", "search_files"}


def test_narrowing_a_custom_toolset_narrows_the_tools_offered_by_a_toolset_that_includes_it(profile):
    wide = {"reader": ["read_file", "search_files", "write_file"]}
    profile.write_config({
        "custom_toolsets": {"review": ["reader", "memory"], **wide},
        "platform_toolsets": {"acp": ["review"]},
    })
    profile.ask()
    profile.write_config({
        "custom_toolsets": {"review": ["reader", "memory"], "reader": ["read_file", "search_files"]},
        "platform_toolsets": {"acp": ["review"]},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"memory", "read_file", "search_files"}


def test_disabling_a_custom_toolset_that_includes_an_mcp_toolset_removes_that_servers_tools(profile):
    profile.write_config({
        "custom_toolsets": {"research": ["mcp-docs", "read_file"]},
        "platform_toolsets": {"acp": ["memory"]},
        "agent": {"disabled_toolsets": ["research"]},
        "mcp_servers": {"docs": {**profile.mcp_server("search_docs"), **NO_UTILITY_TOOLS}},
    })
    profile.ask()
    assert profile.model_endpoint.offered_tool_names == {"memory"}


def test_custom_toolset_that_includes_an_mcp_toolset_emits_that_servers_tools(profile):
    # ACP appends ``mcp-<server>`` for every connected server itself, so a bundle's include of an MCP toolset can only
    # be observed through the tool-definition entry point every other surface (gateway, CLI) uses.
    from model_tools import get_tool_definitions
    from tools.mcp_tool_discovery import register_mcp_servers

    profile.write_config({"custom_toolsets": {"research": ["mcp-docs", "read_file"]}})
    register_mcp_servers({"docs": {**profile.mcp_server("search_docs"), **NO_UTILITY_TOOLS}})
    emitted = {tool["function"]["name"] for tool in get_tool_definitions(enabled_toolsets=["research"], quiet_mode=True)}
    assert emitted == {"read_file", "mcp__docs__search_docs"}


def test_acp_mcp_tools_exclude_removes_matching_tools_of_an_injected_server(profile):
    profile.write_config({
        "platform_toolsets": {"acp": []},
        "acp": {"mcp_tools": {"t3-code": {"exclude": ["t3_project_*"], "resources": False, "prompts": False}}},
    })
    profile.ask(mcp_servers=_t3_server(profile, "delegate_task", "t3_project_create", "t3_project_delete"))
    assert profile.model_endpoint.offered_tool_names == {"mcp__t3_code__delegate_task"}


def test_acp_mcp_tools_empty_include_offers_no_tools_of_an_injected_server(profile):
    profile.write_config({
        "platform_toolsets": {"acp": ["memory"]},
        "acp": {"mcp_tools": {"t3-code": {"include": [], "resources": False, "prompts": False}}},
    })
    profile.ask(mcp_servers=_t3_server(profile, "delegate_task", "t3_project_create"))
    assert profile.model_endpoint.offered_tool_names == {"memory"}


def test_changing_an_injected_servers_filter_applies_to_the_next_session_in_the_same_process(profile):
    def config(include):
        return {"platform_toolsets": {"acp": ["memory"]},
                "acp": {"mcp_tools": {"t3-code": {"include": include, "resources": False, "prompts": False}}}}

    t3 = _t3_server(profile, "delegate_task", "task_status", "t3_project_create")
    profile.write_config(config(["delegate_task", "task_status"]))
    profile.ask(mcp_servers=t3)
    profile.write_config(config([]))
    profile.ask(mcp_servers=t3)
    assert profile.model_endpoint.offered_tool_names == {"memory"}


def test_each_profile_gets_its_own_tools_when_sessions_alternate_between_profiles_in_one_process(make_profile):
    restricted, executor = make_profile(), make_profile()
    restricted.write_config({
        "custom_toolsets": {"file-readonly": ["read_file", "search_files"]},
        "platform_toolsets": {"acp": ["memory", "file-readonly"]},
        "acp": {"mcp_tools": {"t3-code": {"include": ["task_status"], "resources": False, "prompts": False}}},
    })
    executor.write_config({
        "platform_toolsets": {"acp": ["memory", "file"]},
        "acp": {"mcp_tools": {"t3-code": {"resources": False, "prompts": False}}},
    })

    def offered(profile) -> set[str]:
        profile.ask(mcp_servers=_t3_server(profile, "delegate_task", "task_status"))
        return profile.model_endpoint.offered_tool_names

    assert [offered(restricted), offered(executor), offered(restricted)] == [
        {"memory", "read_file", "search_files", "mcp__t3_code__task_status"},
        {"memory", "read_file", "write_file", "patch", "search_files",
         "mcp__t3_code__delegate_task", "mcp__t3_code__task_status"},
        {"memory", "read_file", "search_files", "mcp__t3_code__task_status"},
    ]


def test_strict_platform_toolsets_offer_no_native_tools_to_an_acp_profile_without_an_acp_entry(profile):
    profile.write_config({
        "platform_toolsets": {"cli": ["memory", "terminal"]},
        "agent": {"strict_platform_toolsets": True},
        "acp": {"mcp_tools": {"t3-code": {"include": ["task_status"], "resources": False, "prompts": False}}},
    })
    profile.ask(mcp_servers=_t3_server(profile, "delegate_task", "task_status"))
    assert profile.model_endpoint.offered_tool_names == {"mcp__t3_code__task_status"}
