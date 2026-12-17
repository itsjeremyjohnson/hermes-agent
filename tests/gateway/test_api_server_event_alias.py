"""The configured callback alias exists only on the default listener."""
import aiohttp
import pytest

from gateway.config import Platform, load_gateway_config
from gateway.platforms.api_server import APIServerAdapter


def _configured_adapter(tmp_path, monkeypatch, port, path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "platforms:\n"
        "  api_server:\n"
        "    enabled: true\n"
        "    extra:\n"
        "      host: 127.0.0.1\n"
        f"      port: {port}\n"
        "      key: 7b798833f7aa4e6f4719e9f110bbb77dc12148dfac98c76f82109d53af31a2bd\n"
        "      platform_event_routes:\n"
        f"        {path}: google_chat\n",
        encoding="utf-8",
    )
    return APIServerAdapter(load_gateway_config().platforms[Platform.API_SERVER])


def test_gateway_shorthand_loads_event_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "gateway:\n  api_server:\n    enabled: true\n    platform_event_routes:\n      /chat-hook: google_chat\n",
        encoding="utf-8",
    )
    config = load_gateway_config().platforms[Platform.API_SERVER]
    assert config.extra["platform_event_routes"] == {"/chat-hook": "google_chat"}


@pytest.mark.asyncio
async def test_configured_callback_reaches_platform_dispatch(tmp_path, monkeypatch, unused_tcp_port):
    adapter = _configured_adapter(tmp_path, monkeypatch, unused_tcp_port, "/chat-hook")
    try:
        assert await adapter.connect() is True
        async with aiohttp.ClientSession() as client:
            root = f"http://127.0.0.1:{unused_tcp_port}"
            async with client.post(f"{root}/chat-hook", json={}) as response:
                assert response.status == 503
                assert (await response.json())["error"]["code"] == "platform_unavailable"
            async with client.post(f"{root}/chat-hook/extra", json={}) as response:
                assert response.status == 404
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_reserved_callback_alias_refuses_to_start(tmp_path, monkeypatch, unused_tcp_port):
    adapter = _configured_adapter(tmp_path, monkeypatch, unused_tcp_port, "/v1/models")
    try:
        assert await adapter.connect() is False
        assert adapter.fatal_error_code == "api_server_platform_event_routes_invalid"
        assert adapter.fatal_error_retryable is False
    finally:
        await adapter.disconnect()
