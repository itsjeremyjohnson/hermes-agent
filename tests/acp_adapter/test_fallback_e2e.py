"""ACP sessions route through the profile's fallback chain and persist the route they own.

Real ``HermesACPAgent`` + ``SessionManager`` + ``AIAgent`` on the per-test ``HERMES_HOME`` with a real
``config.yaml``. The only fakes are external: two loopback OpenAI-compatible providers (the primary answers
429 while it is "down"; the backup always answers) and the ACP client connection. Every assertion is on the
requests the providers received or the text the client was sent.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, MagicMock

import acp
import pytest
import hermes_yaml as yaml
from acp.schema import TextContentBlock

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from hermes_constants import get_hermes_home
from persistence.conversation.sessions import ReplaceSessionConfig
from persistence_assembly import open_persistence, profile_scope


class Provider:
    """``/v1/chat/completions`` on loopback: records ``(model, bearer key)`` per turn request; answers 429
    while ``down``, else streams ``answer``."""

    def __init__(self, answer: str):
        provider = self
        self.answer, self.down, self.turns = answer, False, []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self.path.endswith("/chat/completions"):
                    self.send_error(404)
                    return
                if body.get("stream"):  # auxiliary calls (title generation) are not streamed
                    provider.turns.append((body.get("model"), self.headers.get("Authorization")))
                if provider.down:
                    self._send_json(429, {"error": {"message": "rate limited", "type": "rate_limit_error"}})
                elif not body.get("stream"):
                    self._send_json(200, {
                        "id": "c1", "object": "chat.completion", "model": body.get("model"),
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "title"}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for choice in ({"delta": {"role": "assistant", "content": provider.answer}, "finish_reason": None},
                                   {"delta": {}, "finish_reason": "stop"}):
                        event = {"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                                 "choices": [{"index": 0, **choice}],
                                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")

            def _send_json(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def providers():
    primary, backup = Provider("from primary"), Provider("from backup")
    yield primary, backup
    primary.close()
    backup.close()


def write_config(primary: Provider, backup: Provider, *, fallback_model: str = "backup-model",
                 default_provider: str = "custom:primary", primary_key: dict | None = None) -> None:
    config = {
        "model": {"default": "primary-model", "provider": default_provider},
        "providers": {
            "primary": {"name": "primary", "base_url": primary.base_url, **(primary_key or {"api_key": "primary-key"})},
            "backup": {"name": "backup", "base_url": backup.base_url, "api_key": "backup-key"},
        },
        "fallback_providers": [{"provider": "custom:backup", "model": fallback_model}],
        "platform_toolsets": {"acp": []},
        "tools": {"tool_search": {"enabled": "off"}},
    }
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


class Client:
    """The ACP client side: one ``HermesACPAgent`` (one adapter process) over a ``SessionManager``."""

    def __init__(self, manager: SessionManager | None = None):
        self.agent = HermesACPAgent(session_manager=manager or SessionManager())
        self.conn = MagicMock(spec=acp.Client)
        self.conn.session_update = AsyncMock()
        self.conn.request_permission = AsyncMock()
        self.agent._conn = self.conn

    def new_session(self, cwd) -> str:
        return asyncio.run(self.agent.new_session(cwd=str(cwd), mcp_servers=[])).session_id

    def ask(self, session_id: str, text: str = "hello") -> str:
        self.conn.session_update.reset_mock()
        asyncio.run(self.agent.prompt(prompt=[TextContentBlock(type="text", text=text)], session_id=session_id))
        updates = [call.args[1] if len(call.args) > 1 else call.kwargs["update"]
                   for call in self.conn.session_update.call_args_list]
        return "".join(u.content.text for u in updates if getattr(u, "session_update", "") == "agent_message_chunk")


PRIMARY = ("primary-model", "Bearer primary-key")


def test_new_session_answers_from_the_profile_fallback_when_the_primary_is_rate_limited(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    primary.down = True
    client = Client()
    session = client.new_session(tmp_path)

    assert client.ask(session) == "from backup"
    assert set(primary.turns) == {PRIMARY}
    assert backup.turns == [("backup-model", "Bearer backup-key")]


def test_fallback_chain_edited_between_turns_reaches_the_cached_session_agent(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    client = Client()
    session = client.new_session(tmp_path)
    assert client.ask(session) == "from primary"

    write_config(primary, backup, fallback_model="edited-backup-model")
    primary.down = True

    assert client.ask(session) == "from backup"
    assert backup.turns == [("edited-backup-model", "Bearer backup-key")]


def test_fallback_activated_by_a_rate_limit_stays_in_use_for_its_cooldown_after_a_chain_edit(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    primary.down = True
    client = Client()
    session = client.new_session(tmp_path)
    assert client.ask(session) == "from backup"

    write_config(primary, backup, fallback_model="edited-backup-model")
    primary.turns, backup.turns = [], []

    # The refresh adopts the edit for later turns, but never swaps out the fallback serving the cooldown.
    assert client.ask(session) == "from backup"
    assert (primary.turns, backup.turns) == ([], [("backup-model", "Bearer backup-key")])


def test_unreadable_config_between_turns_keeps_the_last_good_fallback_chain(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    client = Client()
    session = client.new_session(tmp_path)
    assert client.ask(session) == "from primary"

    (get_hermes_home() / "config.yaml").write_text("fallback_providers: [", encoding="utf-8")
    primary.down = True

    assert client.ask(session) == "from backup"
    assert backup.turns == [("backup-model", "Bearer backup-key")]


def test_session_restored_after_a_fallback_turn_resumes_on_the_primary_route(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    primary.down = True
    first = Client()
    session = first.new_session(tmp_path)
    assert first.ask(session) == "from backup"

    primary.down, primary.turns, backup.turns = False, [], []
    restarted = Client(SessionManager())  # a new adapter process: restores the session from state.db

    assert restarted.ask(session) == "from primary"
    assert (primary.turns, backup.turns) == ([PRIMARY], [])


def test_named_custom_provider_session_restores_its_own_endpoint_and_key(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    first = Client()
    session = first.new_session(tmp_path)
    assert first.ask(session) == "from primary"

    # The profile's default moves to another named provider; the saved session keeps its own.
    write_config(primary, backup, default_provider="custom:backup")
    primary.turns = []
    restarted = Client(SessionManager())

    assert restarted.ask(session) == "from primary"
    assert (primary.turns, backup.turns) == ([PRIMARY], [])


def test_moved_named_endpoint_restores_on_its_current_endpoint_with_its_key(providers, tmp_path):
    primary, backup = providers
    write_config(primary, backup)
    first = Client()
    session = first.new_session(tmp_path)
    assert first.ask(session) == "from primary"

    moved = Provider("from moved primary")
    try:
        write_config(moved, backup)  # providers.primary now points at another endpoint
        primary.turns = []
        restarted = Client(SessionManager())

        assert restarted.ask(session) == "from moved primary"
        assert (primary.turns, moved.turns, backup.turns) == ([], [PRIMARY], [])
    finally:
        moved.close()


def test_legacy_bare_custom_row_recovers_the_one_matching_account(providers, tmp_path, monkeypatch):
    primary, backup = providers
    monkeypatch.setenv("PRIMARY_API_KEY", "primary-key")
    write_config(primary, backup, primary_key={"key_env": "PRIMARY_API_KEY"})
    first = Client()
    session = first.new_session(tmp_path)
    assert first.ask(session) == "from primary"
    # The row as Hermes before the named-identity fix saved it: the bare billing class plus the endpoint.
    db = open_persistence(profile_scope(home=get_hermes_home()))
    try:
        db.sessions.replace_session_config(
            session,
            ReplaceSessionConfig(
                model_config={"cwd": str(tmp_path), "provider": "custom", "base_url": primary.base_url},
                model="primary-model",
            ),
        )
    finally:
        db.close()

    write_config(primary, backup, default_provider="custom:backup", primary_key={"key_env": "PRIMARY_API_KEY"})
    primary.turns = []
    restarted = Client(SessionManager())

    assert restarted.ask(session) == "from primary"
    assert (primary.turns, backup.turns) == ([PRIMARY], [])
