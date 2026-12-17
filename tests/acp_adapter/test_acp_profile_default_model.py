"""The profile's configured model is the ACP picker's ``default`` row.

T3 Code builds its model list for a provider from ``SessionModelState.available_models``. A delegated
task with ``model: "default"`` must resolve to this profile's ``model.provider``/``model.default``, an
omitted model takes the first row, and the configured model must stay selectable by its own id.

Covers both:
- v0.23.4's default ``GatewayACPAgent`` + ``gateway_session_meta.model_state`` (unit + real-wire), and
- legacy in-process ``HermesACPAgent(session_manager=SessionManager())`` + ``model_catalog`` helpers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from acp.exceptions import RequestError
from acp.schema import ModelInfo, SessionModelState
from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.gateway_session_meta import config_options, model_state
from acp_adapter.model_catalog import (
    PROFILE_DEFAULT_MODEL_ID,
    agent_provider_identity,
    profile_default,
    runs_profile_default,
    with_profile_default,
)
from acp_adapter.modes import DEFAULT_MODE
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from persistence_assembly import open_persistence, profile_scope
from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.fixtures.storage_read import session_row

PROFILE = """model:
  default: model-main
  provider: custom:demo-gateway
  base_url: http://127.0.0.1:9/v1
  api_mode: chat_completions
providers:
  demo-gateway:
    name: Demo-Gateway
    api: http://127.0.0.1:9/v1
    api_key: test-placeholder
    transport: chat_completions
    default_model: gpt-4o-mini
    discover_models: false
platform_toolsets:
  acp: [file]
"""
CONFIGURED = "custom:demo-gateway:model-main"
OTHER = "custom:demo-gateway:gpt-4o-mini"


def _write_profile(config: str = PROFILE) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(config, encoding="utf-8")


def _agent(config: str = PROFILE) -> HermesACPAgent:
    _write_profile(config)
    return HermesACPAgent(session_manager=SessionManager())


def _ids(models) -> list[str]:
    return [m.model_id for m in models.available_models]


def _route(agent) -> tuple:
    return agent.provider, agent.base_url, agent.api_mode, agent.model


# ---------------------------------------------------------------------------
# model_catalog helpers
# ---------------------------------------------------------------------------


def test_profile_default_parses_dict_string_auto_and_missing():
    _write_profile(PROFILE)
    assert profile_default() == ("custom:demo-gateway", "model-main")

    _write_profile(PROFILE.replace("  provider: custom:demo-gateway\n", "  provider: Custom:Demo-Gateway\n"))
    assert profile_default() == ("custom:demo-gateway", "model-main")

    _write_profile(PROFILE.replace("  provider: custom:demo-gateway\n", "  provider: auto\n"))
    assert profile_default() == ("", "model-main")

    _write_profile("model: model-main\n")
    assert profile_default() == ("", "model-main")

    _write_profile(PROFILE.replace("  default: model-main\n", ""))
    assert profile_default() is None


def test_runs_profile_default_handles_explicit_and_auto_providers():
    assert runs_profile_default(("custom:demo-gateway", "model-main"), "Custom:Demo-Gateway", "model-main")
    assert not runs_profile_default(("custom:demo-gateway", "model-main"), "custom", "model-main")
    assert not runs_profile_default(("custom:demo-gateway", "model-main"), "custom:demo-gateway", "gpt-4o-mini")
    assert runs_profile_default(("", "model-main"), "openrouter", "model-main")
    assert not runs_profile_default(("", "model-main"), "openrouter", "gpt-4o-mini")


def test_agent_provider_identity_respects_fallback_and_named_custom_routes():
    live = SimpleNamespace(provider="custom", provider_route="Custom:Demo-Gateway", _acp_requested_provider="custom:old")
    assert agent_provider_identity(live, on_fallback=False) == "custom:demo-gateway"
    assert agent_provider_identity(live, on_fallback=True) == "custom"

    legacy = SimpleNamespace(provider="custom", _acp_requested_provider="custom:demo-gateway")
    assert agent_provider_identity(legacy, on_fallback=False) == "custom:demo-gateway"
    assert agent_provider_identity(legacy, on_fallback=True) == "custom"

    fb = SimpleNamespace(provider="custom", requested_provider="custom:backup", provider_route="custom:demo-gateway")
    assert agent_provider_identity(fb, on_fallback=True) == "custom:backup"

    malformed = SimpleNamespace(provider="custom", provider_route="custom:", _acp_requested_provider="custom: ")
    assert agent_provider_identity(malformed, on_fallback=False) == "custom"

    builtin = SimpleNamespace(provider="openai-codex", provider_route="custom:ignored")
    assert agent_provider_identity(builtin, on_fallback=False) == "openai-codex"


def test_with_profile_default_handles_none_picker_and_deduplication():
    assert with_profile_default(None, None, on_default=False) is None

    empty_default = with_profile_default(None, ("custom:demo-gateway", "model-main"), on_default=False)
    assert empty_default is not None
    assert empty_default.current_model_id == ""
    assert _ids(empty_default) == [PROFILE_DEFAULT_MODEL_ID, CONFIGURED]

    existing = SessionModelState(
        available_models=[ModelInfo(model_id=CONFIGURED, name=CONFIGURED), ModelInfo(model_id=OTHER, name=OTHER)],
        current_model_id=CONFIGURED,
    )
    wrapped = with_profile_default(existing, ("custom:demo-gateway", "model-main"), on_default=True)
    assert wrapped is not None
    assert wrapped.current_model_id == PROFILE_DEFAULT_MODEL_ID
    assert _ids(wrapped) == [PROFILE_DEFAULT_MODEL_ID, CONFIGURED, OTHER]


# ---------------------------------------------------------------------------
# gateway_session_meta.model_state & config_options
# ---------------------------------------------------------------------------


def test_gateway_model_state_leads_with_profile_default_and_tracks_switch():
    _write_profile(PROFILE)
    on_default = model_state({"model": "model-main", "provider": "custom:demo-gateway"})
    assert on_default is not None
    assert on_default.current_model_id == "default"
    assert _ids(on_default) == ["default", CONFIGURED, OTHER]
    assert on_default.available_models[0].name == f"Profile default ({CONFIGURED})"

    opts = config_options(on_default, {"model": "model-main", "provider": "custom:demo-gateway"}, DEFAULT_MODE)
    model_opt = next(opt for opt in opts if opt.id == "model")
    assert model_opt.current_value == "default"
    assert [choice.value for choice in model_opt.options] == ["default", CONFIGURED, OTHER]

    switched = model_state({"model": "gpt-4o-mini", "provider": "custom:demo-gateway"})
    assert switched is not None
    assert switched.current_model_id == OTHER
    assert _ids(switched) == ["default", CONFIGURED, OTHER]


def test_gateway_model_state_handles_fallback_inventory_failure_and_no_default():
    _write_profile(PROFILE)
    on_fb = model_state({"model": "model-main", "provider": "custom:demo-gateway", "fallback_activated": True})
    assert on_fb is not None
    assert on_fb.current_model_id == CONFIGURED

    with patch("acp_adapter.model_catalog.build_model_state", side_effect=RuntimeError("inventory down")):
        recovered = model_state({"model": "model-main", "provider": "custom:demo-gateway"})
    assert recovered is not None
    assert recovered.current_model_id == "default"
    assert _ids(recovered) == ["default", CONFIGURED]

    _write_profile(PROFILE.replace("  default: model-main\n", ""))
    no_default = model_state({"model": "gpt-4o-mini", "provider": "custom:demo-gateway"})
    assert no_default is not None
    assert "default" not in _ids(no_default)
    assert no_default.current_model_id == OTHER


# ---------------------------------------------------------------------------
# GatewayACPAgent.set_session_model & set_config_option (mock RPC)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_line", "expected_payload"),
    [
        ("  provider: custom:demo-gateway\n", {"provider": "custom:demo-gateway", "model": "model-main"}),
        ("  provider: Custom:Demo-Gateway\n", {"provider": "custom:demo-gateway", "model": "model-main"}),
        ("  provider: auto\n", {"model": "model-main"}),
        ("", {"model": "model-main"}),
    ],
    ids=["named-custom", "mixed-case-custom", "auto", "unset"],
)
async def test_gateway_set_session_model_default_resolves_profile_payload(provider_line, expected_payload):
    _write_profile(PROFILE.replace("  provider: custom:demo-gateway\n", provider_line))
    agent = GatewayACPAgent()
    calls = []

    class RPC:
        async def rpc(self, method, **params):
            calls.append((method, params))
            if method == "session.resume":
                return {"execution_generation": 2, "revision": 5, "info": expected_payload}
            assert method == "session.mutate"
            return {"status": "applied"}

    agent._gateway = RPC()
    agent._aliases["editor-id"] = "logical-id"
    await agent.set_session_model(model_id="default", session_id="editor-id")

    mutation = next(params for method, params in calls if method == "session.mutate")
    assert mutation["session_id"] == "logical-id"
    assert mutation["operation"] == "model"
    assert mutation["payload"] == expected_payload
    assert agent._mutations.pending == {}


@pytest.mark.asyncio
async def test_gateway_set_session_model_default_rejects_when_unconfigured():
    _write_profile(PROFILE.replace("  default: model-main\n", ""))
    agent = GatewayACPAgent()
    calls = []

    class RPC:
        async def rpc(self, method, **params):
            calls.append((method, params))
            return {"execution_generation": 1, "revision": 1}

    agent._gateway = RPC()
    with pytest.raises(RequestError) as exc:
        await agent.set_session_model(model_id="default", session_id="s1")
    assert exc.value.code == -32602
    assert calls == []


@pytest.mark.asyncio
async def test_gateway_set_config_option_model_default_switches_and_reports_default():
    _write_profile(PROFILE)
    agent = GatewayACPAgent()
    info = {"model": "gpt-4o-mini", "provider": "custom:demo-gateway", "edit_approval_policy": "ask"}
    mutations = []

    class RPC:
        async def rpc(self, method, **params):
            if method == "session.mutate":
                mutations.append((params["operation"], params["payload"]))
                info["model"] = params["payload"]["model"]
                if "provider" in params["payload"]:
                    info["provider"] = params["payload"]["provider"]
                return {"status": "applied"}
            if method == "session.info":
                return dict(info)
            return {"execution_generation": 1, "revision": 1, "info": dict(info)}

    agent._gateway = RPC()
    agent._snapshots["s1"] = {"execution_generation": 1, "revision": 1}
    reply = await agent.set_config_option(config_id="model", session_id="s1", value="default")

    assert mutations == [("model", {"provider": "custom:demo-gateway", "model": "model-main"})]
    model_opt = next(opt for opt in reply.config_options if opt.id == "model")
    assert model_opt.current_value == "default"
    assert model_opt.options[0].value == "default"


# ---------------------------------------------------------------------------
# Real-wire GatewayACPAgent against isolated gateway daemon
# ---------------------------------------------------------------------------


_CLIPROXY_DAEMON = {
    "model": {
        "default": "model-main",
        "provider": "custom:demo-gateway",
        "api_mode": "chat_completions",
    },
    "providers": {
        "demo-gateway": {
            "name": "Demo-Gateway",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key": "loopback-only",
            "api_mode": "chat_completions",
            "default_model": "gpt-4o-mini",
            "discover_models": False,
        }
    },
}


def _wire_cliproxy_to_peer(daemon, model_peer):
    home = daemon[0]
    url = f"http://127.0.0.1:{model_peer.server_port}/v1"
    config = json.loads((home / "config.yaml").read_text())
    config["model"]["base_url"] = url
    config["providers"]["demo-gateway"]["base_url"] = url
    (home / "config.yaml").write_text(json.dumps(config))


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
@pytest.mark.parametrize("daemon", [_CLIPROXY_DAEMON], indirect=True)
async def test_real_wire_gateway_acp_default_alias_roundtrip(daemon, tmp_path, model_peer):
    _wire_cliproxy_to_peer(daemon, model_peer)
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
        created = await acp.rpc("session/new", cwd=str(tmp_path), mcpServers=[])
        result = created["result"]
        sid = result["sessionId"]

        assert result["models"]["currentModelId"] == "default", result["models"]
        avail = [m["modelId"] for m in result["models"]["availableModels"]]
        assert avail[0] == "default"
        assert CONFIGURED in avail and OTHER in avail

        # Switch away to another model on the same named provider.
        moved = await acp.rpc("session/set_model", sessionId=sid, modelId=OTHER)
        assert "result" in moved, moved
        loaded_other = await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        assert loaded_other["result"]["models"]["currentModelId"] == OTHER, loaded_other["result"]["models"]

        # Switch back via modelId="default" (the exact call T3 Code sends for delegated tasks).
        back = await acp.rpc("session/set_model", sessionId=sid, modelId="default")
        assert "result" in back, back
        async with viewer(daemon) as ws:
            info = await ws.rpc("session.info", session_id=sid)
            assert (info.get("provider"), info.get("model")) == ("custom:demo-gateway", "model-main"), info

        # Also exercise config option selection with value="default".
        cfg_reply = await acp.rpc("session/set_config_option", sessionId=sid, configId="model", value="default")
        assert "result" in cfg_reply, cfg_reply
        model_opt = next(opt for opt in cfg_reply["result"]["configOptions"] if opt["id"] == "model")
        assert model_opt["currentValue"] == "default"

        turn = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "WS_SHARED default"}])
        assert turn["result"]["stopReason"] == "end_turn", turn
        assert model_peer.requests[-1]["model"] == "model-main", model_peer.requests[-1]


# ---------------------------------------------------------------------------
# Legacy in-process HermesACPAgent + SessionManager
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_load_resume_and_fork_lead_with_the_profile_default():
    acp_agent = _agent()
    new = await acp_agent.new_session(cwd="/tmp")
    loaded = await acp_agent.load_session(cwd="/tmp", session_id=new.session_id)
    resumed = await acp_agent.resume_session(cwd="/tmp", session_id=new.session_id)
    forked = await acp_agent.fork_session(cwd="/tmp", session_id=new.session_id)

    for models in (new.models, loaded.models, resumed.models, forked.models):
        assert models.current_model_id == "default"
        assert models.available_models[0].model_id == "default"
        assert models.available_models[0].name == f"Profile default ({CONFIGURED})"


@pytest.mark.asyncio
async def test_session_restored_in_a_new_adapter_process_still_reports_default():
    acp_agent = _agent()
    new = await acp_agent.new_session(cwd="/tmp")
    state = acp_agent.session_manager.get_session(new.session_id)
    state.history.append({"role": "user", "content": "hello"})
    acp_agent.session_manager.save_session(new.session_id)

    restored = await _agent().load_session(cwd="/tmp", session_id=new.session_id)

    assert restored.models.current_model_id == "default"


def test_persist_keeps_fallback_provider_instead_of_build_time_custom_identity(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        fb_agent = SimpleNamespace(
            model="fallback-model",
            provider="openrouter",
            provider_route="custom:demo-gateway",
            _acp_requested_provider="custom:demo-gateway",
            _fallback_activated=True,
            base_url="https://openrouter.ai/api/v1",
            api_mode="chat_completions",
        )
        manager = SessionManager(db=db, agent_factory=lambda: fb_agent)
        state = manager.create_session(cwd=str(tmp_path))
        state.history.append({"role": "user", "content": "turn on fallback"})
        manager.save_session(state.session_id)
        meta = json.loads(session_row(db, state.session_id)["model_config"])
        assert meta["provider"] == "openrouter"
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider_line", "model", "ids", "label"), [
    ("  provider: auto\n", "model-main", ["default", "custom:model-main", OTHER], "model-main"),
    ("", "model-main", ["default", "custom:model-main", OTHER], "model-main"),
    ("  provider: auto\n", "qwen3:8b", ["default", "custom:qwen3:8b", OTHER], "qwen3:8b"),
    ("  provider: Custom:Demo-Gateway\n", "model-main", ["default", CONFIGURED, OTHER], CONFIGURED),
], ids=["auto", "unset", "auto-model-with-colon", "mixed-case-provider"])
async def test_a_fresh_session_reports_default_whatever_the_configured_provider(provider_line, model, ids, label):
    # With ``auto`` or no provider only the model is configured, so the provider the session resolved is not
    # compared and the bare model gets no row of its own.
    acp_agent = _agent(PROFILE.replace("  provider: custom:demo-gateway\n", provider_line).replace(
        "default: model-main", f"default: {model}"))
    new = await acp_agent.new_session(cwd="/tmp")

    assert (new.models.current_model_id, _ids(new.models)) == ("default", ids)
    assert new.models.available_models[0].name == f"Profile default ({label})"


@pytest.mark.asyncio
async def test_the_configured_model_is_listed_under_its_named_endpoint_id():
    acp_agent = _agent()
    new = await acp_agent.new_session(cwd="/tmp")
    await acp_agent.set_session_model(model_id=OTHER, session_id=new.session_id)
    moved = await acp_agent.resume_session(cwd="/tmp", session_id=new.session_id)

    assert (moved.models.current_model_id, _ids(moved.models)) == (OTHER, ["default", CONFIGURED, OTHER])


@pytest.mark.asyncio
@pytest.mark.parametrize("start", ["switched-away", "config-edited"])
async def test_default_rebuilds_the_session_on_the_route_a_fresh_session_gets(start):
    acp_agent = _agent()
    new = await acp_agent.new_session(cwd="/tmp")
    if start == "switched-away":
        await acp_agent.set_session_model(model_id=OTHER, session_id=new.session_id)
    else:
        # A session keeps its route after a config edit until someone asks for ``default``.
        _write_profile(PROFILE.replace("chat_completions", "codex_responses").replace("127.0.0.1:9", "127.0.0.1:10"))

    await acp_agent.set_session_model(model_id="default", session_id=new.session_id)
    back = await acp_agent.resume_session(cwd="/tmp", session_id=new.session_id)
    fresh = await acp_agent.new_session(cwd="/tmp")

    assert back.models.current_model_id == "default"
    assert _route(acp_agent.session_manager.get_session(new.session_id).agent) == _route(
        acp_agent.session_manager.get_session(fresh.session_id).agent)


def test_slash_model_default_returns_to_the_configured_model():
    acp_agent = _agent()
    state = acp_agent.session_manager.create_session(cwd="/tmp")
    acp_agent._handle_slash_command(f"/model {OTHER}", state)

    reply = acp_agent._handle_slash_command("/model default", state)

    assert "model-main" in reply and state.model == "model-main"


@pytest.mark.asyncio
@pytest.mark.parametrize(("fallback_model", "current"), [("gpt-4o-mini", OTHER), ("model-main", CONFIGURED)],
                         ids=["other-model", "same-model-other-account"])
async def test_a_session_on_its_fallback_route_is_not_reported_as_default(fallback_model, current):
    acp_agent = _agent()
    new = await acp_agent.new_session(cwd="/tmp")
    # What ``agent.route_binding.bind_route_entry`` leaves after a turn falls back to a ``custom:demo-gateway`` entry.
    # A fallback to the same model on another pooled account leaves the model, provider, endpoint and transport.
    agent = acp_agent.session_manager.get_session(new.session_id).agent
    agent.requested_provider = "custom:demo-gateway"
    if fallback_model != agent.model:
        agent.model, agent.provider = fallback_model, "custom:demo-gateway"
    agent._fallback_activated = True

    on_fallback = await acp_agent.resume_session(cwd="/tmp", session_id=new.session_id)

    assert on_fallback.models.current_model_id == current


@pytest.mark.asyncio
async def test_profile_without_a_default_model_offers_and_accepts_no_default():
    acp_agent = _agent(PROFILE.replace("  default: model-main\n", ""))
    new = await acp_agent.new_session(cwd="/tmp")

    assert "default" not in _ids(new.models)
    with pytest.raises(RequestError) as exc:
        await acp_agent.set_session_model(model_id="default", session_id=new.session_id)
    assert exc.value.code == -32602
