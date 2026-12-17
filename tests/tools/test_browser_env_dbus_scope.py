"""Verify build_browser_env strips host DBUS_SESSION_BUS_ADDRESS unless opted in."""
from __future__ import annotations

import pytest


def test_build_browser_env_strips_host_dbus_by_default(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setattr("bots.desktop.runtime.desktop_env", lambda env: dict(env))
    env = browser_session.build_browser_env()
    assert "DBUS_SESSION_BUS_ADDRESS" not in env


def test_build_browser_env_preserves_bot_desktop_private_dbus(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    seen_before_desktop = {}

    def fake_desktop_env(env):
        seen_before_desktop.update(env)
        out = dict(env)
        out["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/tmp/bot-desktop-private/bus"
        out["DISPLAY"] = ":99"
        return out

    monkeypatch.setattr("bots.desktop.runtime.desktop_env", fake_desktop_env)
    env = browser_session.build_browser_env()
    assert "DBUS_SESSION_BUS_ADDRESS" not in seen_before_desktop
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/tmp/bot-desktop-private/bus"
    assert env["DISPLAY"] == ":99"


def test_build_browser_env_preserve_dbus_true_keeps_host_bus(monkeypatch):
    from browser import session as browser_session
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setattr("bots.desktop.runtime.desktop_env", lambda env: dict(env))
    env = browser_session.build_browser_env(preserve_dbus=True)
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/run/user/1000/bus"


def test_real_profile_launch_passes_preserve_dbus_true(monkeypatch, tmp_path):
    from browser import session_real_profile as rp
    captured = {}

    monkeypatch.setattr("hermes_cli.browser_connect.chromium_executable", lambda name: "/usr/bin/chromium")
    monkeypatch.setattr("hermes_cli.browser_connect.real_profile_copy_dir", lambda name: tmp_path)
    monkeypatch.setattr("hermes_cli.browser_connect.snapshot_real_profile", lambda name: (True, None))
    monkeypatch.setattr("browser.session.ensure_screen_for_headed_chromium", lambda: None)
    monkeypatch.setattr("browser.session.build_browser_env", lambda *, preserve_dbus=False: {"PRESERVE_SEEN": str(preserve_dbus)})

    def fake_launch(*args, **kwargs):
        captured["env"] = kwargs.get("env")
        return type("L", (), {"http_url": "http://127.0.0.1:9222", "cdp_url": "ws://127.0.0.1:9222", "user_data_dir": str(tmp_path)})(), None

    monkeypatch.setattr("browser.launcher.launch_chromium", fake_launch)
    cdp, err = rp._launch("chrome")
    assert err is None
    assert cdp == "ws://127.0.0.1:9222"
    assert captured["env"] == {"PRESERVE_SEEN": "True"}
