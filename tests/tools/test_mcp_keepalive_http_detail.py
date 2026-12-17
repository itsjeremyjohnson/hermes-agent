"""Only the current keepalive rejection may supply a diagnostic; bodies and secrets remain private."""
import asyncio
import logging

import httpx
import pytest

from tools.mcp_tool import MCPServerTask
from tools.mcp_tool_errors import _make_http_rejection_recorder
import tools.mcp_tool_server_run as run_mod

exceptions = pytest.importorskip("mcp.shared.exceptions", reason="MCP SDK not installed")

_URL = "https://mcp-google.example.test/mcp"
_OPAQUE = "Server returned an error response"


def _response(status, url=_URL, body=b'{"error":"rate limited"}'):
    return httpx.Response(status, request=httpx.Request("POST", url),
                          headers={"content-type": "application/json"}, content=body)


class _Session:
    """Remote session whose ping draws ``response`` (through the real recorder hook, as httpx would)
    and then fails with ``error``."""

    def __init__(self, record, response, error):
        self._record, self._response, self._error = record, response, error

    async def send_ping(self):
        if self._response is not None:
            await self._record(self._response)
        raise self._error


async def _fail_one_keepalive(monkeypatch, caplog, *, error, response=None, earlier=None,
                              retries=0, elapsed=None, shutdown=False):
    """One keepalive wake on a connected HTTP task whose probe fails with ``error``. ``earlier`` is a
    rejection the client saw before the probe (an old tool call). Returns (warning text, suspect reason)."""
    task = MCPServerTask("google")
    task._config = {"url": _URL}
    task._reconnect_retries = retries
    record = _make_http_rejection_recorder(task._http_rejection)
    if earlier is not None:
        await record(earlier)
    task.session = _Session(record, response, error)

    real_wait = asyncio.wait

    async def timeout_wake(waiters, timeout=None, return_when=None):
        # Advance the clock only after the failed probe, not for the keepalive interval.
        if task._suspect_reason is not None:
            if shutdown:
                asyncio.get_running_loop().call_soon(task._shutdown_event.set)
                return await real_wait(waiters, timeout=timeout)
            elif elapsed is not None:
                elapsed[0] += timeout
        return set(), set(waiters)

    monkeypatch.setattr(run_mod.asyncio, "wait", timeout_wake)
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        reason = await asyncio.wait_for(task._wait_for_lifecycle_event(), timeout=10)
    assert reason == ("shutdown" if shutdown else "reconnect"), reason
    warnings = [r.getMessage() for r in caplog.records if "keepalive failed, triggering" in r.getMessage()]
    assert len(warnings) == 1, warnings
    return warnings[0], task._suspect_reason


@pytest.mark.asyncio
async def test_opaque_keepalive_failure_names_the_429_drawn_by_the_probe(monkeypatch, caplog):
    warning, suspect = await _fail_one_keepalive(
        monkeypatch, caplog, response=_response(429),
        error=exceptions.MCPError(code=-32603, message=_OPAQUE))
    detail = f"MCPError: {_OPAQUE} (HTTP 429 from POST {_URL})"
    assert warning == ("MCP server 'google' keepalive failed, triggering reconnect "
                       f"(state: connected → degraded): {detail}")
    assert suspect == f"keepalive failed: {detail}"


@pytest.mark.asyncio
async def test_rejection_recorded_before_the_probe_is_not_attached(monkeypatch, caplog):
    warning, suspect = await _fail_one_keepalive(
        monkeypatch, caplog, earlier=_response(503, body=b"old outage"),
        error=exceptions.MCPError(code=-32603, message=_OPAQUE))
    assert warning.endswith(f"degraded): MCPError: {_OPAQUE}"), warning
    assert suspect == f"keepalive failed: MCPError: {_OPAQUE}"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    TimeoutError("ping timed out"),
    ConnectionError("connection reset by peer"),
    exceptions.MCPError(code=-32000, message="Session not found"),
], ids=["timeout", "connection-error", "json-rpc-message"])
async def test_non_opaque_failure_logs_as_before(monkeypatch, caplog, error):
    """Even with a 429 recorded during the probe, a failure that already says what happened is logged
    with the pre-text."""
    warning, suspect = await _fail_one_keepalive(monkeypatch, caplog, response=_response(429), error=error)
    assert warning == ("MCP server 'google' keepalive failed, triggering reconnect "
                       f"(state: connected → degraded): {type(error).__name__}: {error}")
    assert suspect == f"keepalive failed: {type(error).__name__}: {error}"


@pytest.mark.asyncio
async def test_rejection_detail_shows_neither_url_query_userinfo_nor_body(monkeypatch, caplog):
    url = "https://svc:SECRETPASS@mcp-google.example.test/mcp?sig=SECRETSIG&api_key=SECRETKEY"
    body = (b'{"message":"denied","api_key":"SECRETJSONKEY1234"} '
            b"Authorization: Bearer SECRETBEARER1234 token=SECRETTOKEN1234")
    warning, suspect = await _fail_one_keepalive(
        monkeypatch, caplog, response=_response(401, url=url, body=body),
        error=exceptions.MCPError(code=-32603, message=_OPAQUE))
    for text in (warning, suspect):
        assert text.endswith(f"MCPError: {_OPAQUE} (HTTP 401 from POST {_URL})"), text
        assert "SECRET" not in text, text


@pytest.mark.asyncio
async def test_credential_cut_by_the_recorder_body_limit_never_reaches_the_detail(monkeypatch, caplog):
    """The recorder keeps only the head of the body; a cut inside a quoted credential drops the closing
    quote that value-shaped redaction keys on, so the credential would survive (Sol r1-P1)."""
    body = b'{"error":"rate limited","access_token":"' + b"Zq7" * 200 + b'"}'
    warning, suspect = await _fail_one_keepalive(
        monkeypatch, caplog, response=_response(429, body=body),
        error=exceptions.MCPError(code=-32603, message=_OPAQUE))
    for text in (warning, suspect):
        assert f"HTTP 429 from POST {_URL}" in text, text
        assert "Zq7" not in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize("status,earlier,retries,seconds", [
    (429, None, 0, 1),
    (429, None, 3, 8),
    (429, None, 10, 60),
    (503, None, 3, 0),
    (None, 429, 3, 0),
])
async def test_only_fresh_http_429_delays_reconnect_with_capped_jitter(
        monkeypatch, caplog, status, earlier, retries, seconds):
    # Randomness and the clock are external boundaries; run the real lifecycle/probe/recorder.
    monkeypatch.setattr("tools.mcp_tool_common.random.uniform", lambda low, high: 1.2)
    elapsed = [0.0]
    await _fail_one_keepalive(
        monkeypatch, caplog, error=exceptions.MCPError(code=-32603, message=_OPAQUE),
        response=_response(status) if status is not None else None,
        earlier=_response(earlier) if earlier is not None else None,
        retries=retries, elapsed=elapsed)
    assert elapsed[0] == pytest.approx(seconds * 1.2)


@pytest.mark.asyncio
async def test_shutdown_interrupts_429_backoff(monkeypatch, caplog):
    await _fail_one_keepalive(
        monkeypatch, caplog, error=exceptions.MCPError(code=-32603, message=_OPAQUE),
        response=_response(429), retries=5, shutdown=True)
