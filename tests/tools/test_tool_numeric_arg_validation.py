"""Tool arguments reject invalid numeric values."""

from __future__ import annotations

import json

import pytest

from tools.arg_coercion import ToolArgError, numeric_arg
from tools.builtin.files.tool import search_tool
from terminal_backends.process_registry import ProcessRegistry
from terminal_backends.process_registry_wsl import _is_wsl_launcher_command
from tools.react_to_message_tool import react_to_message_tool
from tools.terminal_tool import terminal_tool
from tools.tts_tool import text_to_speech_tool


def test_wsl_launcher_helper_already_split_in_v0234():
    assert _is_wsl_launcher_command("wsl.exe -e bash -lc ls") is True
    assert _is_wsl_launcher_command("echo hi") is False


def test_numeric_arg_accepts_valid_and_rejects_malformed():
    assert numeric_arg(None, "timeout") is None
    assert numeric_arg("30", "timeout", positive=True, unit="seconds") == 30
    assert numeric_arg(" 1e3 ", "timeout", positive=True) == 1000
    assert numeric_arg("1.5", "speed", integer=False) == 1.5

    for bad in ("30s", "30.5", "", True, False, float("inf"), float("nan"), 0, -5):
        with pytest.raises(ToolArgError, match="timeout"):
            numeric_arg(bad, "timeout", positive=True, unit="seconds")


def test_tool_handlers_return_structured_errors_on_bad_numeric_args(tmp_path):
    res_search = json.loads(search_tool(pattern="foo", path=str(tmp_path), context="3x"))
    assert "error" in res_search and "context" in res_search["error"]

    reg = ProcessRegistry()
    assert reg.read_log("proc_x", offset="bad")["status"] == "error"
    assert reg.wait("proc_x", timeout="30s")["status"] == "error"

    res_react = json.loads(react_to_message_tool("👍", messages_back="2x"))
    assert "error" in res_react and "messages_back" in res_react["error"]

    res_term = json.loads(terminal_tool("echo hi", timeout="30s"))
    assert "error" in res_term and "timeout" in res_term["error"]

    res_tts = json.loads(text_to_speech_tool("hello", speed="fast"))
    assert res_tts["success"] is False and "speed" in res_tts["error"]
