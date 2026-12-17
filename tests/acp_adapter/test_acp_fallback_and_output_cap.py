"""Fallback routes preserve the primary and obey the configured output limit."""

from __future__ import annotations

import contextvars
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager, _output_cap_from_config
from agent.anthropic_adapter import cap_anthropic_output, fit_thinking_budget
from agent.chat_completion_helpers import _hold_to_hard_output_cap
from agent.turn_truncation import (
    _count_capped_truncation,
    _hard_cap_spent,
    continue_codex_incomplete,
)
from persistence_assembly import open_persistence, profile_scope


def test_persist_after_fallback_keeps_primary_route(tmp_path):
    """When _fallback_activated is True and _primary_runtime exists, _persist writes the primary route."""
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        agent = SimpleNamespace(
            model="primary-model",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_mode="chat_completions",
            provider_route="custom:demo-gateway",
            _acp_requested_provider="custom:demo-gateway",
            _fallback_activated=True,
            _primary_runtime={
                "provider": "custom",
                "requested_provider": "custom:demo-gateway",
                "base_url": "https://proxy.example.invalid/v1",
                "api_mode": "anthropic_messages",
            },
        )
        manager = SessionManager(db=db, agent_factory=lambda: agent)
        state = manager.create_session(cwd=str(tmp_path))
        state.history.append({"role": "user", "content": "hello"})
        manager.save_session(state.session_id)

        meta = dict(db.sessions.get(state.session_id).model_config)
        assert meta == {
            "cwd": str(tmp_path),
            "provider": "custom:demo-gateway",
            "base_url": "https://proxy.example.invalid/v1",
            "api_mode": "anthropic_messages",
        }
    finally:
        db.close()


def test_make_agent_passes_fallback_chain_turn_cap_and_output_cap(tmp_path, monkeypatch):
    """SessionManager._make_agent passes fallback_model, max_iterations, max_tokens, and _hard_output_cap."""
    cfg = {
        "model": {"default": "primary-model", "provider": "openrouter"},
        "fallback_providers": [{"provider": "anthropic", "model": "claude-sonnet-4-5"}],
        "agent": {"max_turns": 17, "max_output_tokens": 4096},
    }
    captured = {}

    class _FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.model = kwargs.get("model")

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        manager = SessionManager(db=db)
        with (
            patch("hermes_cli.config.load_config", return_value=cfg),
            patch(
                "hermes_cli.runtime_provider.resolve_runtime_provider",
                return_value={
                    "provider": "openrouter",
                    "api_mode": "chat_completions",
                    "base_url": "https://openrouter.ai/api/v1",
                    "api_key": "k",
                },
            ),
            patch("hermes_cli.mcp_startup.ensure_mcp_discovery_before_agent_build"),
            patch("run_agent.AIAgent", _FakeAgent),
        ):
            agent = manager._make_agent(session_id="s-1", cwd=str(tmp_path))

        assert captured["max_iterations"] == 17
        assert captured["max_tokens"] == 4096
        assert captured["fallback_model"] == [{"provider": "anthropic", "model": "claude-sonnet-4-5"}]
        assert agent._hard_output_cap == 4096
    finally:
        db.close()


def test_run_agent_turn_refreshes_fallback_chain(tmp_path):
    """HermesACPAgent._run_agent_turn refreshes the live fallback chain before run_conversation."""
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": "ok", "messages": []}
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        manager = SessionManager(db=db, agent_factory=lambda: agent)
        server = HermesACPAgent(session_manager=manager)
        state = manager.create_session(cwd=str(tmp_path))
        expected_chain = [{"provider": "openrouter", "model": "fb-model"}]
        with (
            patch("hermes_cli.config_effective.load_user_config_effective", return_value={"fallback_providers": expected_chain}),
            patch("gateway.run_config_loaders.GatewayConfigLoadersMixin._apply_fallback_chain_to_agent") as apply_mock,
        ):
            res = contextvars.copy_context().run(
                server._run_agent_turn,
                state=state,
                session_id=state.session_id,
                user_text="hi",
                user_content="hi",
                conn=None,
                loop=MagicMock(),
                approval_cb=None,
                edit_approval_requester=None,
            )
        assert res["final_response"] == "ok"
        apply_mock.assert_called_once_with(agent, expected_chain)
    finally:
        db.close()


def test_output_cap_from_config_validation():
    assert _output_cap_from_config(None) is None
    assert _output_cap_from_config(True) is None
    assert _output_cap_from_config(False) is None
    assert _output_cap_from_config(0) is None
    assert _output_cap_from_config(-10) is None
    assert _output_cap_from_config("bad") is None
    assert _output_cap_from_config("8192") == 8192
    assert _output_cap_from_config(4096) == 4096


def test_hold_to_hard_output_cap_all_transports():
    # OpenAI / chat_completions + extra_body
    agent = SimpleNamespace(_hard_output_cap=2048, api_mode="chat_completions")
    kw = {"max_tokens": 16384, "max_completion_tokens": 8192, "extra_body": {"max_output_tokens": 65535}}
    _hold_to_hard_output_cap(agent, kw)
    assert kw == {"max_tokens": 2048, "max_completion_tokens": 2048, "extra_body": {"max_output_tokens": 2048}}

    # Anthropic manual thinking refit and drop when too small
    ant_kw = {"model": "claude-3-7-sonnet", "max_tokens": 16000, "thinking": {"type": "enabled", "budget_tokens": 8000}}
    cap_anthropic_output(ant_kw, 6000)
    assert ant_kw["max_tokens"] == 6000
    assert ant_kw["thinking"]["budget_tokens"] == 1904  # 6000 - 4096

    tiny_kw = {"model": "claude-3-7-sonnet", "max_tokens": 16000, "thinking": {"type": "enabled", "budget_tokens": 8000}}
    cap_anthropic_output(tiny_kw, 1024)
    assert tiny_kw["max_tokens"] == 1024
    assert "thinking" not in tiny_kw

    # Bedrock Converse
    bed_agent = SimpleNamespace(_hard_output_cap=2000, api_mode="bedrock_converse")
    bed_kw = {
        "inferenceConfig": {"maxTokens": 8000},
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 5000}},
    }
    _hold_to_hard_output_cap(bed_agent, bed_kw)
    assert bed_kw["inferenceConfig"]["maxTokens"] == 2000
    assert bed_kw["additionalModelRequestFields"]["thinking"]["budget_tokens"] == 1024


def test_codex_incomplete_shares_one_recovery_under_hard_cap():
    cap = 2048
    agent = MagicMock(
        max_tokens=cap,
        quiet_mode=True,
        log_prefix="",
        _hard_output_cap=cap,
        _capped_truncations=0,
        _codex_incomplete_retries=0,
        _codex_reasoning_only_streak=0,
        _ephemeral_max_output_tokens=None,
    )
    agent._build_assistant_message.side_effect = lambda msg, fr: {
        "role": "assistant",
        "content": msg.content,
        "finish_reason": fr,
    }
    agent._interim_assistant_visible_text.side_effect = lambda msg: (msg or {}).get("content") or ""
    incomplete = SimpleNamespace(status="incomplete", incomplete_details={"reason": "max_output_tokens"}, usage=None)
    messages = [{"role": "user", "content": "write an essay"}]

    first = continue_codex_incomplete(
        agent,
        SimpleNamespace(content="part one", tool_calls=None, reasoning=None, codex_reasoning_items=None),
        "incomplete",
        messages=messages,
        conversation_history=None,
        api_call_count=1,
        response=incomplete,
    )
    second = continue_codex_incomplete(
        agent,
        SimpleNamespace(content="part two", tool_calls=None, reasoning=None, codex_reasoning_items=None),
        "incomplete",
        messages=messages,
        conversation_history=None,
        api_call_count=2,
        response=incomplete,
    )
    assert first is None
    assert second is not None
    assert second["partial"] is True
    assert second["output_cap_hit"] == cap


@pytest.mark.asyncio
async def test_acp_finish_turn_emits_cap_notice_and_max_tokens_stop_reason(tmp_path):
    agent = MagicMock()
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        manager = SessionManager(db=db, agent_factory=lambda: agent)
        server = HermesACPAgent(session_manager=manager)
        conn = MagicMock()
        conn.session_update = AsyncMock()
        server._conn = conn
        state = manager.create_session(cwd=str(tmp_path))
        result = {"final_response": "partial text", "messages": [], "output_cap_hit": 4096}

        resp = await server._finish_turn(state, state.session_id, conn, result, None, streamed_message=True)
        assert resp.stop_reason == "max_tokens"
        updates = [call.args[1] if len(call.args) > 1 else call.kwargs.get("update") for call in conn.session_update.await_args_list]
        sent_texts = [u.content.text for u in updates if hasattr(u, "content") and hasattr(u.content, "text")]
        assert any("output cap 4,096 tokens" in t for t in sent_texts)
    finally:
        db.close()
