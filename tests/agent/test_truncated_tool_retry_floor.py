"""Truncated tool calls retry at or above the observed output-token count."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from run_agent import AIAgent

ABSENT = "absent"
REASONING = 303
BODY = "complete synthetic body"


class FakeProvider:
    """Effective limit = the request's own, else ``default_limit``. A tool call needing more
    than the limit is cut; ``limit_counts_reasoning`` picks whether reasoning spends it."""

    def __init__(self, path, needed, resample_needed=None, *, default_limit=32768,
                 limit_counts_reasoning=False, usage=True):
        self.path = path
        self.needed = needed
        self.resample_needed = needed if resample_needed is None else resample_needed
        self.default_limit = default_limit
        self.limit_counts_reasoning = limit_counts_reasoning
        self.usage = usage
        self.sent_limits = []
        self.requests = []
        self.done = False

    def reply(self, req):
        sent = next((req[k] for k in ("max_completion_tokens", "max_tokens") if req.get(k) is not None), None)
        self.sent_limits.append(ABSENT if sent is None else sent)
        self.requests.append(req)
        if self.done:
            return {"content": "Report written."}, "stop", 10
        limit = self.default_limit if sent is None else sent
        needed = self.needed if len(self.sent_limits) == 1 else self.resample_needed
        if limit >= needed:
            self.done = True
            args = json.dumps({"path": self.path, "content": BODY})
            return {"content": "", "tool_calls": [_tool_call("ok", args)]}, "tool_calls", needed
        cut = f'{{"path": "{self.path}", "content": "synthetic partial'
        return {"content": "", "tool_calls": [_tool_call("cut", cut)]}, "length", limit

    def usage_for(self, counted):
        if not self.usage:
            return None
        completion = counted if self.limit_counts_reasoning else counted + REASONING
        return {"prompt_tokens": 900, "completion_tokens": completion, "total_tokens": 900 + completion,
                "completion_tokens_details": {"reasoning_tokens": REASONING}}


def _tool_call(call_id, arguments):
    return {"id": call_id, "type": "function", "function": {"name": "write_file", "arguments": arguments}}


class _Handler(BaseHTTPRequestHandler):
    provider: FakeProvider

    def do_POST(self):  # http.server API
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.path.endswith("/chat/completions"):  # e.g. local context-length probes
            self._send(404, "application/json", b"{}")
            return
        message, finish, counted = self.server.provider.reply(req)
        usage = self.server.provider.usage_for(counted)
        if req.get("stream") is True:
            self._stream(message, finish, usage)
            return
        body = {"id": "r", "object": "chat.completion", "created": 0, "model": req.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}]}
        if usage:
            body["usage"] = usage
        self._send(200, "application/json", json.dumps(body).encode())

    def _stream(self, message, finish, usage):
        delta = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(message["tool_calls"])]
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
        if usage:
            chunks.append({"choices": [], "usage": usage})
        frames = b"".join(
            b"data: " + json.dumps({"id": "r", "object": "chat.completion.chunk", "created": 0, **c}).encode() + b"\n\n"
            for c in chunks
        )
        self._send(200, "text/event-stream", frames + b"data: [DONE]\n\n")

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def run_turn(tmp_path):
    """Run one real turn against a FakeProvider; returns (result, provider, target file)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    target = tmp_path / "report.md"

    def run(client_limit, **provider_kwargs):
        server.provider = FakeProvider(str(target), **provider_kwargs)
        agent = AIAgent(
            api_key="synthetic-key-0000000000", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            provider="custom", api_mode="chat_completions", model="synthetic-reasoner",
            max_tokens=client_limit, enabled_toolsets=["file"], max_iterations=10, cwd=str(tmp_path),
            quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
        )
        result = agent.run_conversation("write the report", conversation_history=[], task_id="t")
        print(f"sent_limits={server.provider.sent_limits} completed={result.get('completed')} "
              f"failure_reason={result.get('failure_reason')} file_exists={target.exists()}")
        return result, server.provider, target

    yield run
    server.shutdown()
    server.server_close()


def _assert_written_once(result, target):
    assert result["completed"] is True
    assert result["final_response"] == "Report written."
    assert target.read_text() == BODY


def test_retry_after_a_sent_cap_never_asks_for_less_than_that_cap(run_turn):
    """An explicit client cap of 32768 truncates; upstream doubles it, then the follow-up turn sends the cap again."""
    result, provider, target = run_turn(32768, needed=40000)
    assert provider.sent_limits == [32768, 65536, 32768]
    _assert_written_once(result, target)


def test_retry_without_a_sent_cap_seeds_boost_from_observed_output_tokens(run_turn):
    """No cap was sent and the provider cut at its own 20000 default: seeding ``boosted_output_cap``
    from observed ``output_tokens`` (20000) asks for 40000 on the first retry (never below the
    budget that truncated), then escalates again if still truncated."""
    result, provider, target = run_turn(None, needed=40000, resample_needed=30000,
                                        default_limit=20000, limit_counts_reasoning=True)
    assert provider.sent_limits == [ABSENT, 40000, ABSENT]
    _assert_written_once(result, target)


def test_no_usage_keeps_the_existing_ladder(run_turn):
    """Without usage there is no observed budget, so the pre-existing ladder is unchanged."""
    result, provider, target = run_turn(None, needed=40000, resample_needed=24000, usage=False)
    assert provider.sent_limits == [ABSENT, 8192, 32768, ABSENT]
    _assert_written_once(result, target)


def test_retries_escalate_past_the_original_ceiling(run_turn):
    """An omitted limit may require more than one fixed retry increment."""
    result, provider, target = run_turn(None, needed=90000, default_limit=65536)
    assert provider.sent_limits == [ABSENT, 131678, ABSENT]
    _assert_written_once(result, target)
