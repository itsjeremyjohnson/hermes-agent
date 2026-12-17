"""Marker isolation through client admission and child environments."""

import pytest

from agent.session_client_env import (
    accept_client_env,
    client_env_scope,
    collect_client_env,
    toolchain_environ,
)


@pytest.mark.parametrize("daemon", [{}, {"SESSION_WAKE_RUN": "1"}])
def test_ordinary_session_cannot_inherit_another_clients_marker(daemon):
    key = "SESSION_WAKE_RUN"
    wake = accept_client_env(collect_client_env({key: "1"}), {})
    ordinary = accept_client_env(collect_client_env({"PATH": "/usr/bin"}), {})
    with client_env_scope(wake):
        assert toolchain_environ(daemon)[key] == "1"
        with client_env_scope(ordinary):
            assert key not in toolchain_environ(daemon)
        assert toolchain_environ(daemon)[key] == "1"
    assert toolchain_environ(daemon) == daemon
