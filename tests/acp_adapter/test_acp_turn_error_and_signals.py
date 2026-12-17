"""ACP reports turn failures and handles available shutdown signals."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import acp
import pytest
from acp.schema import TextContentBlock

from acp_adapter.entry import _running_session_ids, _setup_logging
from acp_adapter.server import HermesACPAgent, _turn_failure_error
from acp_adapter.session import SessionManager

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_setup_logging_preserves_hermes_queue_handler():
    root = logging.getLogger()
    orig = list(root.handlers)
    try:
        queue_h = logging.NullHandler()
        queue_h._hermes_queue = True
        other_h = logging.NullHandler()
        root.handlers[:] = [other_h, queue_h]
        _setup_logging()
        assert queue_h in root.handlers
        assert other_h not in root.handlers
    finally:
        root.handlers[:] = orig


def test_turn_failure_error_redacts_flattens_and_bounds():
    exc = RuntimeError("line1\nBearer sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789\n" + "x" * 2000)
    err = _turn_failure_error(exc)
    assert isinstance(err, acp.RequestError)
    assert err.code == -32603
    msg = str(err)
    assert "\n" not in msg
    assert "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789" not in msg
    assert len(msg) <= 1000
    assert msg.endswith("\u2026")


def test_running_session_ids_supports_gateway_and_inprocess_agents():
    inproc = SimpleNamespace(session_manager=SimpleNamespace(running_session_ids=lambda: ["s-1"]))
    gw = SimpleNamespace(_admissions={"s-gw-1": "adm-1"})
    assert _running_session_ids(inproc) == ["s-1"]
    assert _running_session_ids(gw) == ["s-gw-1"]


@pytest.mark.asyncio
async def test_prompt_raises_request_error_and_drains_queue_in_order(tmp_path):
    agent = MagicMock()
    agent.model = "test-model"
    agent.provider = "openrouter"
    manager = SessionManager(agent_factory=lambda: agent, db=None)
    server = HermesACPAgent(session_manager=manager)
    server._conn = MagicMock(spec=acp.Client)
    resp = await server.new_session(cwd=str(tmp_path))
    sid = resp.session_id
    state = manager.get_session(sid)
    state.queued_prompts.extend(["fail", "B", "C"])

    events = []

    async def session_update(_sid, update, **_kwargs):
        if not hasattr(update, "content"):
            return
        text = getattr(update.content, "text", "") or ""
        events.append(("user" if update.session_update == "user_message_chunk" else "agent", text))
        await asyncio.sleep(0)

    def run_conversation(*, user_message, **kwargs):
        events.append(("run", user_message))
        if user_message == "fail":
            raise RuntimeError("queued turn broke")
        return {"final_response": f"{user_message} done", "messages": []}

    server._conn.session_update = session_update
    state.agent.run_conversation.side_effect = run_conversation

    response = await server.prompt(prompt=[TextContentBlock(type="text", text="first")], session_id=sid)
    for _ in range(20):
        await asyncio.sleep(0)

    assert response.stop_reason == "end_turn"
    assert [e for e in events if e[0] != "agent" or e[1]] == [
        ("run", "first"),
        ("agent", "first done"),
        ("user", "fail"),
        ("run", "fail"),
        ("agent", "Hermes ACP turn failed: RuntimeError: queued turn broke"),
        ("user", "B"),
        ("run", "B"),
        ("agent", "B done"),
        ("user", "C"),
        ("run", "C"),
        ("agent", "C done"),
    ]
    assert (state.is_running, state.queued_prompts, state.draining) == (False, [], False)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(
    ("signum", "variant"),
    [
        (signal.SIGTERM, "sighup"),
        (getattr(signal, "SIGHUP", None), "sighup"),
        (signal.SIGTERM, "no-sighup"),
    ],
)
def test_shutdown_signal_logged_with_and_without_sighup(tmp_path, signum, variant):
    child_code = textwrap.dedent("""
        import logging, os, signal, sys, time
        from types import SimpleNamespace

        if sys.argv[2] == "no-sighup":
            del signal.SIGHUP
        from acp_adapter.entry import _install_shutdown_signal_logging

        logger = logging.getLogger("acp-shutdown-test")
        logger.addHandler(logging.StreamHandler(sys.stderr))
        agent = SimpleNamespace(session_manager=SimpleNamespace(running_session_ids=lambda: ["s-1"]))
        _install_shutdown_signal_logging(agent, logger)
        os.kill(os.getpid(), int(sys.argv[1]))
        time.sleep(10)
        sys.exit(3)
    """)
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "HOME": str(tmp_path), "PYTHONPATH": str(_REPO_ROOT)}
    with subprocess.Popen(
        [sys.executable, "-c", child_code, str(int(signum)), variant],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        stdout, stderr = child.communicate(timeout=60)

    assert (child.returncode, stdout) == (-signum, ""), stderr
    lines = [line for line in stderr.splitlines() if "ACP adapter received" in line]
    assert lines == [f"ACP adapter received {signum.name} (pid {child.pid}); turns in flight: s-1"]
