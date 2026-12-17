"""Profile settings resolve against the owning home before loading defaults."""

from __future__ import annotations

import logging
from pathlib import Path

from agent.secret_scope import reset_secret_scope, set_secret_scope
from gateway.config_loader import read_yaml_layers
from hermes_cli.config import _expand_env_vars, defer_unset_env_ref_warnings
from hermes_cli.config_effective import load_profile_config_effective, profile_env_scope


def test_read_yaml_layers_expand_env_false_keeps_refs_verbatim(tmp_path, caplog):
    (tmp_path / "config.yaml").write_text(
        "api_server:\n  key: ${env:PRIMARY_ONLY_SECRET}\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        raw = read_yaml_layers(tmp_path, expand_env=False)
    assert raw["api_server"]["key"] == "${env:PRIMARY_ONLY_SECRET}"
    assert not any("PRIMARY_ONLY_SECRET" in r.getMessage() for r in caplog.records)


def test_defer_unset_env_ref_warnings_suppresses_until_scoped(caplog):
    with caplog.at_level(logging.WARNING):
        with defer_unset_env_ref_warnings():
            res = _expand_env_vars({"secret": "${env:UNSET_PRE_DOTENV_KEY_478}"})
    assert res["secret"] == "${env:UNSET_PRE_DOTENV_KEY_478}"
    assert not any("UNSET_PRE_DOTENV_KEY_478" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.WARNING):
        _expand_env_vars({"secret": "${env:UNSET_PRE_DOTENV_KEY_478}"})
    assert any("UNSET_PRE_DOTENV_KEY_478" in r.getMessage() for r in caplog.records)


def test_load_profile_config_effective_resolves_target_home_env_not_caller_scope(tmp_path, caplog):
    caller_home = tmp_path / "caller"
    target_home = tmp_path / "target"
    caller_home.mkdir()
    target_home.mkdir()
    (target_home / ".env").write_text("TARGET_SECRET=from-target-dotenv\n", encoding="utf-8")
    (target_home / "config.yaml").write_text("token: ${env:TARGET_SECRET}\n", encoding="utf-8")

    # Simulate running inside caller_home's secret scope where TARGET_SECRET is absent.
    tok = set_secret_scope({"CALLER_ONLY": "1"}, profile_home=str(caller_home))
    try:
        with caplog.at_level(logging.WARNING):
            cfg = load_profile_config_effective(target_home)
    finally:
        reset_secret_scope(tok)

    assert cfg["token"] == "from-target-dotenv"
    assert not any("TARGET_SECRET" in r.getMessage() for r in caplog.records)


def test_profile_env_scope_noop_when_unstamped_or_same_home(tmp_path):
    home = tmp_path / "same"
    home.mkdir()
    with profile_env_scope(home):
        pass
    tok = set_secret_scope({"K": "v"}, profile_home=str(home))
    try:
        with profile_env_scope(home):
            assert _expand_env_vars("${env:K}") == "v"
    finally:
        reset_secret_scope(tok)
