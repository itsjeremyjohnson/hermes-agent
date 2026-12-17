"""``custom_toolsets`` are profile islands: one process serves many profiles, and each profile's toolset
definitions resolve only inside that profile's scope (the multiplexed gateway's per-turn scope)."""

from __future__ import annotations

import hermes_yaml as yaml

from gateway.run import _profile_runtime_scope
from tools.toolsets import register_config_toolsets, resolve_toolset, validate_toolset


def _home(tmp_path, name, config):
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return home


def test_each_profile_resolves_only_its_own_custom_toolsets(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", True)
    reader = _home(tmp_path, "reader", {"custom_toolsets": {"team": ["read_file"]}})
    writer = _home(tmp_path, "writer", {"custom_toolsets": {"team": ["write_file"]}})
    plain = _home(tmp_path, "plain", {})

    # Every profile registers before any resolves, as interleaved agent builds do.
    for home in (reader, writer, plain):
        with _profile_runtime_scope(home, prepared_secret_scope={}):
            register_config_toolsets()

    observed = []
    for home in (reader, writer, plain, reader):
        with _profile_runtime_scope(home, prepared_secret_scope={}):
            observed.append((resolve_toolset("team"), validate_toolset("team")))

    assert observed == [
        (["read_file"], True),
        (["write_file"], True),
        ([], False),
        (["read_file"], True),
    ]
