"""Invalid arguments and expired turns cannot request edit approval."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from acp_adapter.edit_approval import (
    EditApprovalTurnEnded,
    EditArgumentError,
    EditProposal,
    TURN_ENDED_MESSAGE,
    build_acp_edit_tool_call,
    make_acp_edit_approval_requester,
    maybe_require_edit_approval,
    reset_edit_approval_requester,
    set_edit_approval_requester,
)
from acp_adapter.permissions import (
    PermissionTurnEnded,
    make_approval_callback,
    make_turn_scoped_request_permission,
)


def test_argument_errors_block_without_asking_requester(tmp_path):
    asked = []
    token = set_edit_approval_requester(lambda p: asked.append(p) or True)
    try:
        # Missing path / content on write_file
        err1 = json.loads(maybe_require_edit_approval("write_file", {}))
        assert "missing required field 'path'" in err1["error"]
        assert "no approval was requested" in err1["error"]

        err2 = json.loads(maybe_require_edit_approval("write_file", {"path": str(tmp_path / "a.txt")}))
        assert "missing required field 'content'" in err2["error"]

        err3 = json.loads(maybe_require_edit_approval("write_file", {"path": str(tmp_path / "a.txt"), "content": 123}))
        assert "'content' must be a string" in err3["error"]

        # Directory target
        err4 = json.loads(maybe_require_edit_approval("write_file", {"path": str(tmp_path), "content": "x"}))
        assert "cannot edit non-file path" in err4["error"]

        # Missing file / bad old_string on patch replace
        err5 = json.loads(maybe_require_edit_approval("patch", {"path": str(tmp_path / "missing.txt"), "old_string": "a", "new_string": "b"}))
        assert "file not found" in err5["error"]

        # A patch call of neither shape / a headerless V4A patch
        err6 = json.loads(maybe_require_edit_approval("patch", {"mode": "patch", "patch": ""}))
        assert "patch takes one of two shapes" in err6["error"]
        assert "no approval was requested" in err6["error"]

        err7 = json.loads(maybe_require_edit_approval("patch", {"mode": "patch", "patch": "not a v4a header"}))
        assert "no file paths found" in err7["error"]

        assert asked == []
    finally:
        reset_edit_approval_requester(token)


def test_build_acp_edit_tool_call_includes_locations():
    proposal = EditProposal("patch", "a.py, b.py", None, "diff", {}, ("a.py", "b.py"))
    tc = build_acp_edit_tool_call(proposal)
    assert [loc.path for loc in tc.locations] == ["a.py", "b.py"]


def test_turn_ended_refuses_without_calling_client_for_edit_and_command(tmp_path):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        client_perm = AsyncMock()
        turn_ended = threading.Event()
        turn_ended.set()
        scoped = make_turn_scoped_request_permission(client_perm, lambda: not turn_ended.is_set())

        # Edit approval requester raises EditApprovalTurnEnded -> maybe_require_edit_approval returns TURN_ENDED_MESSAGE
        requester = make_acp_edit_approval_requester(scoped, loop, "sess-1")
        token = set_edit_approval_requester(requester)
        try:
            res = json.loads(maybe_require_edit_approval("write_file", {"path": str(tmp_path / "x.txt"), "content": "hi"}))
            assert res["error"] == TURN_ENDED_MESSAGE
        finally:
            reset_edit_approval_requester(token)

        # Command approval callback returns "deny"
        cmd_cb = make_approval_callback(scoped, loop, "sess-1")
        assert cmd_cb("rm -rf /tmp/foo", "delete") == "deny"

        client_perm.assert_not_awaited()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
