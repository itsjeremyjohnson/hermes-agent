"""Unit tests for example core memory guard: ``memory.excluded_contexts`` and
active provider plugin section ``excluded_contexts`` (e.g. ``plugins.hermes-memory-store``)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.agent_init import _init_memory
from agent.agent_init_memory_provider import memory_provider_excluded_context
from agent.agent_init_params import _GATEWAY_IDENTITY_PARAMS


def _stub_agent(*, memory_agent_context=None):
    return SimpleNamespace(
        enabled_toolsets=[],
        disabled_toolsets=[],
        memory_agent_context=memory_agent_context,
        session_id="sess-1",
        session_cwd="/tmp",
        _session_db=None,
        _emit_startup_warning=lambda msg: None,
        _emit_warning=lambda msg: None,
        _emit_status=lambda msg: None,
        _emit_notice=lambda msg: None,
        tools=[],
        valid_tool_names=set(),
        **{f"_{p}": None for p in _GATEWAY_IDENTITY_PARAMS},
    )


def test_excluded_contexts_matches_core_memory_section():
    cfg = {"memory": {"provider": "holographic", "excluded_contexts": ["cron", "flush"]}}
    assert memory_provider_excluded_context(_stub_agent(), cfg, "holographic", "cron") == "cron"
    assert memory_provider_excluded_context(_stub_agent(memory_agent_context="flush"), cfg, "holographic", "cli") == "flush"
    assert memory_provider_excluded_context(_stub_agent(), cfg, "holographic", "flush") == "flush"
    assert memory_provider_excluded_context(_stub_agent(), cfg, "holographic", "telegram") is None


def test_excluded_contexts_reads_active_provider_plugin_section_for_holographic():
    """sample's ``plugins.hermes-memory-store.excluded_contexts: [cron, flush]`` keeps cron & flush out."""
    cfg = {
        "memory": {"provider": "holographic"},
        "plugins": {"hermes-memory-store": {"excluded_contexts": ["cron", "flush"]}},
    }
    assert memory_provider_excluded_context(_stub_agent(), cfg, "holographic", "cron") == "cron"
    assert memory_provider_excluded_context(_stub_agent(memory_agent_context="flush"), cfg, "holographic", "cli") == "flush"
    assert memory_provider_excluded_context(_stub_agent(), cfg, "holographic", "acp") is None
    # Another provider does not inherit hermes-memory-store's section
    assert memory_provider_excluded_context(_stub_agent(), cfg, "honcho", "cron") is None


def test_init_memory_skips_provider_load_when_context_excluded():
    cfg = {
        "memory": {"provider": "holographic", "memory_enabled": False, "user_profile_enabled": False},
        "plugins": {"hermes-memory-store": {"excluded_contexts": ["cron", "flush"]}},
    }
    agent = _stub_agent()
    with (
        patch("agent.agent_init.resolve_memory_provider") as resolve_mock,
        patch("agent.memory_manager_tools.inject_memory_provider_tools"),
    ):
        _init_memory(agent, cfg, skip_memory=False, platform="cron")
    assert agent._memory_manager is None
    resolve_mock.assert_not_called()


def test_init_memory_loads_provider_when_context_not_excluded():
    cfg = {
        "memory": {"provider": "holographic", "memory_enabled": False, "user_profile_enabled": False},
        "plugins": {"hermes-memory-store": {"excluded_contexts": ["cron", "flush"]}},
    }
    agent = _stub_agent()
    fake_provider = MagicMock()
    fake_provider.name = "holographic"
    with (
        patch("agent.agent_init.resolve_memory_provider", return_value=fake_provider) as resolve_mock,
        patch("agent.memory_manager.MemoryManager.initialize_for_agent", return_value=True),
        patch("agent.memory_manager_tools.inject_memory_provider_tools"),
    ):
        _init_memory(agent, cfg, skip_memory=False, platform="telegram")
    assert agent._memory_manager is not None
    resolve_mock.assert_called_once()
