"""An ACP turn reports its outstanding jobs before ending."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from agent.context_compressor import ContextCompressor
from agent.turn_final_response import _nudge_owned_jobs
from agent.turn_owned_jobs import (
    OWNED_JOBS_NUDGE_LIMIT,
    acp_turn_end_jobs,
    owned_jobs_notice,
    owned_jobs_nudge,
    running_owned_jobs,
)
from tools.terminal_tool_background import (
    _ACP_NO_NOTIFY_NOTE,
    _apply_async_support,
    in_acp_turn,
    mark_acp_turn,
)


def test_mark_acp_turn_disables_async_notify_with_acp_note():
    assert in_acp_turn() is False
    proc = SimpleNamespace(id="proc_1")
    result_data = {"notify_on_complete": True}
    unmark = mark_acp_turn()
    try:
        assert in_acp_turn() is True
        with patch("gateway.session_context.async_delivery_supported", return_value=True):
            notify, pats = _apply_async_support(proc, result_data, True, ["DONE"])
        assert (notify, pats) == (False, None)
        assert result_data["notify_on_complete"] is False
        assert result_data["notify_unsupported"] == _ACP_NO_NOTIFY_NOTE
    finally:
        unmark()
    assert in_acp_turn() is False


def test_owned_jobs_nudge_and_synthetic_compression_classification():
    fake_secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    fake_jobs = [
        {"session_id": "proc_42", "status": "running", "owner_task_id": "task-1",
         "command": f"sleep 120 # {fake_secret}", "uptime_seconds": 5},
        {"session_id": "proc_other", "status": "running", "owner_task_id": "task-other",
         "command": "sleep 120", "uptime_seconds": 3},
        {"session_id": "proc_done", "status": "exited", "owner_task_id": "task-1",
         "command": "echo ok", "uptime_seconds": 1},
    ]
    agent = SimpleNamespace(_process_owner_task_ids={"task-1"}, _interrupt_requested=False)
    agent._build_assistant_message = lambda msg, _fr: {"role": "assistant", "content": msg.content}
    agent._emit_interim_assistant_message = lambda _msg: None

    with patch("terminal_backends.process_registry.process_registry.list_sessions", return_value=fake_jobs):
        # Outside ACP turn: empty
        assert acp_turn_end_jobs(agent) == []
        # Running owned jobs ignores other tasks and exited jobs
        owned = running_owned_jobs(agent)
        assert [j["session_id"] for j in owned] == ["proc_42"]

        unmark = mark_acp_turn()
        try:
            assert [j["session_id"] for j in acp_turn_end_jobs(agent)] == ["proc_42"]
            messages = [{"role": "user", "content": "start job"}]
            assistant_msg = SimpleNamespace(content="Done.")
            assert _nudge_owned_jobs(agent, messages, assistant_msg, None, spent=0) is True
            nudge_text = messages[-1]["content"]
            assert "proc_42" in nudge_text
            assert fake_secret not in nudge_text
            assert ContextCompressor._is_synthetic_compression_user_turn({"role": "user", "content": nudge_text})
            # At limit: no more nudges
            assert _nudge_owned_jobs(agent, messages, assistant_msg, None, spent=OWNED_JOBS_NUDGE_LIMIT) is False
            # Interrupted: no nudge
            agent._interrupt_requested = True
            assert _nudge_owned_jobs(agent, messages, assistant_msg, None, spent=0) is False
        finally:
            unmark()


def test_owned_jobs_notice_redacts_and_logs_warning(caplog):
    fake_secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    fake_jobs = [
        {"session_id": "proc_99", "status": "running", "owner_task_id": "t1",
         "command": f"sleep 60 # {fake_secret}", "uptime_seconds": 9},
    ]
    agent = SimpleNamespace(_process_owner_task_ids={"t1"})
    with (
        patch("terminal_backends.process_registry.process_registry.list_sessions", return_value=fake_jobs),
        caplog.at_level(logging.WARNING),
    ):
        notice = owned_jobs_notice(agent, "sess-1")
    assert notice is not None
    assert "Turn ended with 1 background job still running" in notice
    assert "proc_99" in notice
    assert fake_secret not in notice
    assert any("proc_99" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_acp_finish_turn_emits_owned_jobs_notice_only_when_not_interrupted(tmp_path):
    fake_jobs = [
        {"session_id": "proc_77", "status": "running", "owner_task_id": "t77",
         "command": "sleep 99", "uptime_seconds": 4},
    ]
    agent = MagicMock(_process_owner_task_ids={"t77"})
    manager = SessionManager(agent_factory=lambda: agent, db=None)
    server = HermesACPAgent(session_manager=manager)
    conn = MagicMock()
    conn.session_update = AsyncMock()
    server._conn = conn
    state = manager.create_session(cwd=str(tmp_path))

    with patch("terminal_backends.process_registry.process_registry.list_sessions", return_value=fake_jobs):
        await server._finish_turn(state, state.session_id, conn, {"final_response": "done", "messages": []}, None, True)
    updates = [c.args[1] if len(c.args) > 1 else c.kwargs.get("update") for c in conn.session_update.await_args_list]
    texts = [u.content.text for u in updates if hasattr(u, "content") and hasattr(u.content, "text")]
    assert any("proc_77" in t and "background job still running" in t for t in texts)
