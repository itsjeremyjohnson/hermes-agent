"""Transient rate limits keep tools available without spending the reconnect budget."""

import asyncio
import json
import time

import pytest

from tools import mcp_tool, mcp_tool_discovery, mcp_tool_handlers, mcp_tool_loop
from tools.mcp_tool import MCPServerTask

_URL = "https://mcp.example.test/mcp"


def _http_error(status):
    """What the Streamable HTTP transport raises for a refused connect whose status its recorder saw."""
    return ConnectionError(f"MCP server 'rl': Streamable HTTP connect failed (Server returned an error "
                           f"response (HTTP {status} from POST {_URL}))")


@pytest.mark.no_isolate
@pytest.mark.parametrize("script,grace,parks,offered", [
    # The incident: a proven session, then more refused reconnects than the budget allows, then recovery.
    (["proven"] + [429] * 8 + ["hold"], 900, 0, [True] * 7),
    # Any other HTTP failure keeps the old ladder.
    (["proven"] + [503] * 4 + ["hold"], 900, 1, []),
    # A 429 run past the grace window falls back to the ladder.
    (["proven"] + [429] * 4 + ["hold"], 0, 1, [False] * 3),
    # A flapping session after one 429 is charged as before: the run ends on that clean return.
    (["proven", 429] + ["flap"] * 4 + ["hold"], 900, 1, []),
    # A parked server's self-probe that gets a 429 re-parks at once instead of starting a run.
    (["proven"] + [503] * 4 + [429, "hold"], 900, 2, []),
])
def test_http_429_run_keeps_tools_until_it_ends(monkeypatch, tmp_path, script, grace, parks, offered):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_tool, "_MAX_RECONNECT_RETRIES", 3)
    monkeypatch.setattr(mcp_tool, "_RATE_LIMIT_GRACE_SECONDS", grace, raising=False)
    real_sleep = asyncio.sleep

    async def fast_sleep(_delay, *args, **kwargs):
        await real_sleep(0)

    monkeypatch.setattr(mcp_tool.asyncio, "sleep", fast_sleep)
    state = {"step": 0, "parks": 0, "offered": [], "held": False}

    class _Task(MCPServerTask):
        def _is_http(self):
            return False

        def _deregister_tools(self):
            state["parks"] += 1
            # The parked self-probe fires at once (after _park clears the event).
            asyncio.get_running_loop().call_soon(self._reconnect_event.set)

        async def _run_stdio(self, config):
            step = script[state["step"]]
            state["step"] += 1
            if isinstance(step, int):
                if step == 429 and state["step"] > 1 and script[state["step"] - 2] == 429:
                    state["offered"].append(mcp_tool_handlers._make_check_fn("rl")())
                self._http_rejection = {"status": step, "method": "POST", "url": _URL}
                raise _http_error(step)
            self.session = object()
            self._ready.set()
            self._ever_connected = True
            self._session_proven = False
            if step == "flap":  # handshakes, then drops before proving health
                self.session = None
                return "reconnect"
            self._mark_session_proven()
            if step == "proven":  # a proven session whose keepalive was refused
                self.session = None
                return "reconnect"
            state["held"] = True
            await self._shutdown_event.wait()
            return "shutdown"

    async def scenario():
        task = _Task("rl")
        monkeypatch.setitem(mcp_tool._servers, "rl", task)
        run_task = asyncio.ensure_future(task.run({"command": "x"}))
        for _ in range(5000):
            await real_sleep(0)
            if state["held"]:
                break
        outcome = (state["held"], state["parks"], state["offered"], getattr(task, "_rate_limited_since", None))
        task._shutdown_event.set()
        task._reconnect_event.set()
        await asyncio.wait_for(run_task, timeout=15)
        return outcome

    assert asyncio.run(scenario()) == (True, parks, offered, None)


@pytest.mark.parametrize("rate_limited,expected,strikes,signals", [
    (True, "MCP server 'rl' is rate limiting requests (HTTP 429); Hermes is reconnecting with backoff. "
           "This tool is still available: retry this call in about a minute.", [], 0),
    (False, "MCP server 'rl' transport is down; reconnect requested. Do NOT retry this tool immediately "
            "— give it a few seconds to come back.", ["rl"], 1),
])
def test_call_during_429_run_is_retryable_without_strike_or_reconnect(
        monkeypatch, rate_limited, expected, strikes, signals):
    task = MCPServerTask("rl")
    task._rate_limited_since = time.monotonic() if rate_limited else None
    seen = {"strikes": [], "signals": 0}

    def strike(name, **kwargs):
        seen["strikes"].append(name)

    def signal(server):
        seen["signals"] += 1
        return True

    monkeypatch.setattr(mcp_tool_discovery, "_get_connected_server_for_call", lambda name: task)
    monkeypatch.setattr(mcp_tool, "_bump_server_error", strike)
    monkeypatch.setattr(mcp_tool_loop, "_signal_reconnect", signal)
    server, error = mcp_tool_handlers._acquire_call_server("rl", 0.01)
    assert (server, json.loads(error)["error"], seen["strikes"], seen["signals"]) == (None, expected, strikes, signals)
