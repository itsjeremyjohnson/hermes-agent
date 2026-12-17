from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import hermes_yaml as yaml

import model_tools
import toolsets as toolsets_mod
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.tools_config import _get_platform_tools, _platform_toolsets_explicitly_saved
from tools import mcp_schema_cache as msc
from tools import mcp_tool as mt
from tools import mcp_tool_discovery as mtd
from tools import mcp_tool_registration as mtr
from tools.mcp_tool_schema import (
    apply_acp_mcp_tool_filters,
    profile_acp_mcp_tool_filters,
    tool_policy,
)
from tools.registry import ToolRegistry

def _write_profile_config(home: Path, config_dict: dict) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    cfg = dict(config_dict)
    tools_cfg = dict(cfg.get("tools") or {})
    tools_cfg["tool_search"] = {"enabled": "off"}
    cfg["tools"] = tools_cfg
    cfg_path = home / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _emitted_tool_names(
    config: dict,
    platform: str,
    *,
    include_default_mcp_servers: bool = False,
    disabled_toolsets: list[str] | None = None,
) -> set[str]:
    enabled = sorted(_get_platform_tools(config, platform, include_default_mcp_servers=include_default_mcp_servers))
    defs = model_tools.get_tool_definitions(
        enabled_toolsets=enabled,
        disabled_toolsets=disabled_toolsets,
        quiet_mode=True,
    )
    return {t["function"]["name"] for t in defs}


@pytest.fixture(autouse=True)
def _clean_scoped_custom_toolsets():
    """Keep profile-scoped custom_toolsets isolated per test."""
    snapshot = dict(toolsets_mod._SCOPED_CONFIG_TOOLSETS)
    yield
    with toolsets_mod._config_toolsets_lock:
        toolsets_mod._SCOPED_CONFIG_TOOLSETS.clear()
        toolsets_mod._SCOPED_CONFIG_TOOLSETS.update(snapshot)
        toolsets_mod._definitions_generation += 1
    toolsets_mod._resolve_toolset_memo.clear()
    model_tools._clear_tool_defs_cache()


@pytest.fixture
def plugin_platform(tmp_path, monkeypatch):
    """Register a synthetic plugin platform that profiles do not list in platform_toolsets."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "plugin-plat-home"
    _write_profile_config(home, {})
    monkeypatch.setenv("HERMES_HOME", str(home))
    platform_registry.register(
        PlatformEntry(name="plugchat", label="Plugchat", adapter_factory=lambda cfg: None, check_fn=lambda: True)
    )
    yield "plugchat"
    platform_registry.unregister("plugchat")


# ---------------------------------------------------------------------------
# 1. agent.strict_platform_toolsets
# ---------------------------------------------------------------------------


class TestStrictPlatformToolsets:
    def test_default_config_sets_strict_platform_toolsets_false(self):
        assert DEFAULT_CONFIG["agent"]["strict_platform_toolsets"] is False

    def test_unlisted_plugin_platform_gets_no_tools_when_strict(self, plugin_platform):
        listed_elsewhere = {"platform_toolsets": {"cli": ["memory"]}}
        strict = {**listed_elsewhere, "agent": {"strict_platform_toolsets": True}}

        assert _get_platform_tools(strict, plugin_platform) == set()
        assert _emitted_tool_names(strict, plugin_platform) == set()
        # Without strict mode, the plugin platform falls back to the full core bundle.
        assert len(_emitted_tool_names(listed_elsewhere, plugin_platform)) > 10

    def test_unlisted_builtin_platform_gets_no_tools_when_strict(self, tmp_path, monkeypatch):
        home = tmp_path / "strict-builtin"
        cfg = {
            "agent": {"strict_platform_toolsets": True},
            "platform_toolsets": {"cli": ["memory"]},
            "mcp_servers": {"docs": {"command": "echo", "args": ["ok"]}},
        }
        _write_profile_config(home, cfg)
        monkeypatch.setenv("HERMES_HOME", str(home))

        assert _get_platform_tools(cfg, "telegram", include_default_mcp_servers=True) == set()
        assert _get_platform_tools(cfg, "acp", include_default_mcp_servers=True) == set()
        assert _emitted_tool_names(cfg, "telegram") == set()

    def test_null_or_malformed_entry_fails_closed_when_strict(self, tmp_path, monkeypatch):
        home = tmp_path / "strict-malformed"
        cfg = {
            "agent": {"strict_platform_toolsets": True},
            "platform_toolsets": {"telegram": None, "discord": "not-a-list"},
        }
        _write_profile_config(home, cfg)
        monkeypatch.setenv("HERMES_HOME", str(home))

        assert _get_platform_tools(cfg, "telegram") == set()
        assert _get_platform_tools(cfg, "discord") == set()

    def test_explicitly_saved_predicate_returns_true_when_strict(self):
        strict_cfg = {"agent": {"strict_platform_toolsets": True}, "platform_toolsets": {"acp": ["memory"]}}
        non_strict_cfg = {"platform_toolsets": {"acp": ["memory"]}}
        assert _platform_toolsets_explicitly_saved(strict_cfg, "cli") is True
        assert _platform_toolsets_explicitly_saved(non_strict_cfg, "cli") is False

    def test_listed_platform_keeps_its_declared_toolsets_when_strict(self, plugin_platform):
        cfg = {
            "agent": {"strict_platform_toolsets": True},
            "platform_toolsets": {plugin_platform: ["memory", "todo"]},
        }
        assert _emitted_tool_names(cfg, plugin_platform) == {"memory", "todo_list"}


# ---------------------------------------------------------------------------
# 2. Profile-scoped custom_toolsets & cache invalidation
# ---------------------------------------------------------------------------


class TestCustomToolsetsAndIsolation:
    def test_direct_tools_forward_includes_and_builtin_protection(self, tmp_path, monkeypatch):
        home = tmp_path / "custom-home"
        cfg = {
            "custom_toolsets": {
                "bundle-ro": ["file-ro", "skills-ro", "memory"],
                "skills-ro": ["skills_list", "skill_view"],
                "file-ro": ["read_file", "search_files"],
                "file": ["read_file"],  # built-in name: must be ignored, never shadowed
                "bad-shape": "not-a-list",
            }
        }
        _write_profile_config(home, cfg)
        monkeypatch.setenv("HERMES_HOME", str(home))

        toolsets_mod.register_config_toolsets()

        assert toolsets_mod.resolve_toolset("skills-ro") == ["skill_view", "skills_list"]
        assert toolsets_mod.resolve_toolset("file-ro") == ["read_file", "search_files"]
        assert toolsets_mod.resolve_toolset("bundle-ro") == [
            "memory", "read_file", "search_files", "skill_view", "skills_list"
        ]
        # Built-in `file` toolset must keep its write tools.
        assert {"read_file", "write_file", "patch", "search_files"} <= set(toolsets_mod.resolve_toolset("file"))
        assert toolsets_mod.validate_toolset("bad-shape") is False

    def test_narrowing_or_removing_custom_toolset_invalidates_model_tools_cache(self, tmp_path, monkeypatch):
        home = tmp_path / "narrow-home"
        _write_profile_config(home, {
            "custom_toolsets": {"my-files": ["read_file", "search_files", "write_file"]},
        })
        monkeypatch.setenv("HERMES_HOME", str(home))

        wide = {
            t["function"]["name"]
            for t in model_tools.get_tool_definitions(enabled_toolsets=["my-files"], quiet_mode=True)
        }
        assert wide == {"read_file", "search_files", "write_file"}

        gen_before = toolsets_mod.toolset_definitions_generation()
        _write_profile_config(home, {
            "custom_toolsets": {"my-files": ["read_file", "search_files"]},
        })
        toolsets_mod.register_config_toolsets()
        assert toolsets_mod.toolset_definitions_generation() > gen_before

        narrow = {
            t["function"]["name"]
            for t in model_tools.get_tool_definitions(enabled_toolsets=["my-files"], quiet_mode=True)
        }
        assert narrow == {"read_file", "search_files"}

        # Removing the custom toolset drops it completely.
        _write_profile_config(home, {})
        toolsets_mod.register_config_toolsets()
        assert toolsets_mod.validate_toolset("my-files") is False
        empty = model_tools.get_tool_definitions(enabled_toolsets=["my-files"], quiet_mode=True)
        assert empty == []

    def test_custom_toolset_resolves_mcp_toolset_once_registered(self, tmp_path, monkeypatch):
        home = tmp_path / "mcp-custom-home"
        _write_profile_config(home, {
            "custom_toolsets": {"docs-plus": ["mcp-docs", "memory"]},
        })
        monkeypatch.setenv("HERMES_HOME", str(home))

        reg = ToolRegistry()
        monkeypatch.setattr("tools.registry.registry", reg)

        # Before MCP server connects, mcp-docs is not yet a known toolset.
        toolsets_mod.register_config_toolsets()
        assert "mcp__docs__search" not in toolsets_mod.resolve_toolset("docs-plus")

        # After MCP server connects, re-running registration classifies mcp-docs as an include.
        reg.register(
            name="mcp__docs__search",
            toolset="mcp-docs",
            schema={"name": "mcp__docs__search", "description": "search", "parameters": {"type": "object", "properties": {}}},
            handler=lambda args, **kw: "{}",
        )
        toolsets_mod.register_config_toolsets()
        assert toolsets_mod.resolve_toolset("docs-plus") == ["mcp__docs__search", "memory"]

    def test_multiplexed_profiles_do_not_leak_custom_toolsets(self, tmp_path, monkeypatch):
        home_a = tmp_path / "profile-a"
        home_b = tmp_path / "profile-b"
        home_c = tmp_path / "profile-c"
        cfg_a = {"custom_toolsets": {"shared-name": ["read_file", "write_file"], "only-a": ["memory"]}}
        cfg_b = {"custom_toolsets": {"shared-name": ["read_file"], "only-b": ["todo_list"]}}
        cfg_c = {}
        _write_profile_config(home_a, cfg_a)
        _write_profile_config(home_b, cfg_b)
        _write_profile_config(home_c, cfg_c)

        # Register Profile A
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        toolsets_mod.register_config_toolsets()
        assert toolsets_mod.resolve_toolset("shared-name") == ["read_file", "write_file"]
        assert toolsets_mod.validate_toolset("only-a") is True

        # Switch to Profile B — must NOT inherit Profile A's wider definition or `only-a`.
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        toolsets_mod.register_config_toolsets()
        assert toolsets_mod.resolve_toolset("shared-name") == ["read_file"]
        assert toolsets_mod.validate_toolset("only-a") is False
        assert toolsets_mod.validate_toolset("only-b") is True

        # Switch to Profile C (no custom_toolsets) — sees neither A nor B.
        monkeypatch.setenv("HERMES_HOME", str(home_c))
        assert toolsets_mod.validate_toolset("shared-name") is False
        assert toolsets_mod.validate_toolset("only-a") is False
        assert toolsets_mod.validate_toolset("only-b") is False

        # Switch back to Profile A — its own overlay is still intact and did not leak `only-b`.
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        assert toolsets_mod.resolve_toolset("shared-name") == ["read_file", "write_file"]
        assert toolsets_mod.validate_toolset("only-a") is True
        assert toolsets_mod.validate_toolset("only-b") is False

        # Also verify get_tool_definitions cache isolation across profiles.
        a_names = {t["function"]["name"] for t in model_tools.get_tool_definitions(["shared-name"], quiet_mode=True)}
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        b_names = {t["function"]["name"] for t in model_tools.get_tool_definitions(["shared-name"], quiet_mode=True)}
        assert a_names == {"read_file", "write_file"}
        assert b_names == {"read_file"}

    def test_custom_only_platform_list_does_not_inject_x_search(self, tmp_path, monkeypatch):
        home = tmp_path / "custom-only-xai"
        cfg = {
            "custom_toolsets": {"skills-readonly": ["skills_list", "skill_view"]},
            "platform_toolsets": {"acp": ["skills-readonly"]},
        }
        _write_profile_config(home, cfg)
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr("hermes_cli.tools_config._xai_credentials_present", lambda: True)

        enabled = _get_platform_tools(cfg, "acp", include_default_mcp_servers=False)
        assert enabled == {"skills-readonly"}


# ---------------------------------------------------------------------------
# 3. MCP tool_policy, profile ACP filter helpers, and live policy reconcile
# ---------------------------------------------------------------------------


class TestMcpToolPolicyAndReconcile:
    def test_tool_policy_distinguishes_absent_include_from_empty_include(self):
        assert tool_policy({}) == {"include": None, "exclude": [], "resources": True, "prompts": True}
        assert tool_policy({"tools": {"include": []}}) == {
            "include": [], "exclude": [], "resources": True, "prompts": True
        }
        assert tool_policy({"tools": {"include": ["b", "a"], "resources": False, "prompts": "no"}}) == {
            "include": ["a", "b"], "exclude": [], "resources": False, "prompts": False
        }

    def test_profile_acp_mcp_tool_filters_handles_valid_and_invalid_entries(self):
        cfg = {
            "acp": {
                "mcp_tools": {
                    "t3-code": {"include": ["task_status"], "resources": False, "prompts": False},
                    "broken": "not-a-dict",
                }
            }
        }
        filters = profile_acp_mcp_tool_filters(cfg)
        assert filters["t3-code"] == {"include": ["task_status"], "resources": False, "prompts": False}
        assert filters["broken"] == {"include": [], "resources": False, "prompts": False}

        configs = {"t3-code": {"command": "node"}, "other": {"command": "python"}}
        apply_acp_mcp_tool_filters(configs, cfg)
        assert configs["t3-code"]["tools"] == {"include": ["task_status"], "resources": False, "prompts": False}
        assert "tools" not in configs["other"]

    def test_reconcile_tool_policy_updates_connected_server_tools(self, monkeypatch):
        reg = ToolRegistry()
        monkeypatch.setattr("tools.registry.registry", reg)
        for attr in ("_servers", "_server_scope_keys", "_server_tool_scopes", "_mcp_tool_server_names",
                     "_server_trust_levels", "_tool_read_only_hints", "_server_cost_policies",
                     "_lazy_server_configs", "_lazy_server_fingerprints", "_lazy_server_tool_names"):
            monkeypatch.setattr(mt, attr, {})

        server = mt.MCPServerTask("t3-code")
        server.session = MagicMock()
        server.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(resources=object(), prompts=object()))
        server._tools = [
            SimpleNamespace(name="delegate_task", description="d", inputSchema={"type": "object", "properties": {}}),
            SimpleNamespace(name="task_status", description="s", inputSchema={"type": "object", "properties": {}}),
            SimpleNamespace(name="schedule_task", description="sc", inputSchema={"type": "object", "properties": {}}),
        ]
        server._config = {
            "command": "fake",
            "tools": {"include": ["delegate_task", "task_status", "schedule_task"], "resources": False, "prompts": False},
        }
        server._refresh_lock = asyncio.Lock()
        server._registered_tool_names = mtr._register_server_tools("t3-code", server, server._config)
        assert set(server._registered_tool_names) == {
            "mcp__t3_code__delegate_task", "mcp__t3_code__task_status", "mcp__t3_code__schedule_task"
        }

        key = mtd._server_key("t3-code", mt._mcp_registry_scope(), current=False)
        mt._servers[key] = server
        mt._server_scope_keys[key] = mt._mcp_registry_scope()

        # Run _apply_tool_policy directly on a fresh event loop when _reconcile_tool_policy calls _run_on_mcp_loop.
        monkeypatch.setattr(mtd._loop, "_run_on_mcp_loop", lambda coro_fn, **kw: asyncio.run(coro_fn()))

        # Narrow policy (drop schedule_task)
        mtd._reconcile_tool_policy({
            "t3-code": {
                "command": "fake",
                "tools": {"include": ["task_status"], "resources": False, "prompts": False},
            }
        })
        assert set(reg.get_tool_names_for_toolset("mcp-t3-code")) == {"mcp__t3_code__task_status"}
        assert set(server._registered_tool_names) == {"mcp__t3_code__task_status"}

        # Empty allowlist drops all remaining tools
        mtd._reconcile_tool_policy({
            "t3-code": {
                "command": "fake",
                "tools": {"include": [], "resources": False, "prompts": False},
            }
        })
        assert reg.get_tool_names_for_toolset("mcp-t3-code") == []
        assert server._registered_tool_names == []

        # Widening policy restores newly allowed tools
        mtd._reconcile_tool_policy({
            "t3-code": {
                "command": "fake",
                "tools": {"include": ["delegate_task", "task_status"], "resources": False, "prompts": False},
            }
        })
        assert set(reg.get_tool_names_for_toolset("mcp-t3-code")) == {
            "mcp__t3_code__delegate_task", "mcp__t3_code__task_status"
        }
