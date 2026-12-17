"""A quiet manager reviews worker results as the real child processes finish."""
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading


def test_quiet_manager_reviews_fast_worker_before_slow_worker_can_finish(tmp_path):
    home = tmp_path / "manager-profile"
    worker = home / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "profile.yaml").write_text("ui_meta: {hermes-bots: {shape: cloud}}\n")
    (home / "config.yaml").write_text(
        "agent: {bot_mode_manager: true}\n"
        "terminal: {oneshot_completion_wait_seconds: 4}\n"
        "auxiliary: {title_generation: {enabled: false}}\n"
    )
    fast = tmp_path / "allow-fast"
    slow = tmp_path / "allow-slow"
    reviewed = []

    class Provider(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not request.get("messages"):
                self.send_error(404)
                return
            latest = str([m.get("content", "") for m in request["messages"] if m["role"] == "user"][-1])
            if "slow-proof" in latest:
                reviewed.append("slow")
                reply = "Both worker results reviewed."
            elif "fast-proof" in latest:
                reviewed.append("fast")
                slow.touch()
                reply = "Fast worker result reviewed."
            else:
                fast.touch()
                reply = "Workers started."
            response = {
                "id": "chatcmpl-local", "object": "chat.completion", "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }
            content_type = "application/json"
            if request.get("stream"):
                response["object"] = "chat.completion.chunk"
                choice = response["choices"][0]
                choice["delta"] = choice.pop("message")
                body = ("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode()
                content_type = "text/event-stream"
            else:
                body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    program = """
import sys, subprocess
from pathlib import Path
from hermes_cli.cli_process_notifications import CLIProcessNotificationsMixin
from hermes_cli.cli_single_query import _run_quiet_single_query
from gateway.session_context import set_current_session_id
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from terminal_backends.process_registry import process_registry

class QuietSession(CLIProcessNotificationsMixin):
    session_id = "manager-conversation"
    conversation_history = []

cli = QuietSession()
cli._session_db = open_persistence(profile_scope(), eager=True)
cli._session_db.sessions.create(NewSession(session_id=cli.session_id, source="cli"))
cli._session_db.sessions.set_title(cli.session_id, "Bot Chat")
cli.agent = AIAgent(model="test-model", provider="custom", api_mode="chat_completions",
                    api_key="synthetic", base_url=sys.argv[1], session_id=cli.session_id,
                    persistence=cli._session_db, quiet_mode=True, skip_memory=True,
                    enabled_toolsets=[], skip_context_files=True, max_iterations=2)
set_current_session_id(cli.session_id)
code = '''
import pathlib, sys, time
deadline = time.monotonic() + 12
while not pathlib.Path(sys.argv[1]).is_file():
    if time.monotonic() >= deadline:
        raise SystemExit(3)
    time.sleep(0.02)
print(sys.argv[2])
'''
children = []
try:
    for path, label in zip(sys.argv[2:], ("fast-proof", "slow-proof")):
        child = subprocess.Popen([sys.executable, "-B", "-c", code, path, label],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        children.append(child)
        process_registry.adopt_local(child, command="check worker", cwd=str(Path.cwd()),
                                     session_key="separate-tool-turn-id", notify_on_complete=True)
    _run_quiet_single_query(cli, "Check the background workers.")
finally:
    for child in children:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
"""
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [sys.executable, "-B", "-c", program, f"http://127.0.0.1:{server.server_port}/v1", str(fast), str(slow)],
                check=False,
                cwd=Path(__file__).resolve().parents[2], timeout=25, capture_output=True, text=True,
                env={**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home)},
            )
        finally:
            server.shutdown()
            thread.join()
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert reviewed == ["fast", "slow"]
    assert result.stdout.strip() == "Both worker results reviewed."


def test_quiet_manager_drains_worker_that_finishes_during_final_review(tmp_path):
    from hermes_cli.quiet_single_query import continue_quiet_notify_completions
    from terminal_backends.process_registry import process_registry

    def worker(code):
        proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)
        return proc, process_registry.adopt_local(proc, command="worker", cwd=str(tmp_path),
                                                  session_key="final-review")

    first, ready = worker("print('first response')")
    second, pending = worker("import sys; sys.stdin.read(); print('last response')")
    try:
        assert ready._completion_event.wait(10)

        def review(text):
            if "first response" in text:
                second.stdin.close()
                assert pending._completion_event.wait(10)
                return "first reviewed"
            assert "last response" in text
            return "both reviewed"

        result = continue_quiet_notify_completions(
            "final-review", review, owns_event=lambda event: event["session_key"] == "final-review",
            manager_review=True, linger_budget=0)
        assert result == "both reviewed"
    finally:
        for child in (first, second):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
