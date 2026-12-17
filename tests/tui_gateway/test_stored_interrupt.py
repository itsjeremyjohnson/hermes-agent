"""Exercise the legacy request shape through the JSON-RPC dispatcher."""
import os
import subprocess
import sys
from pathlib import Path


def test_stored_interrupt_is_profile_bound_and_never_resumes_a_closed_session(tmp_path):
    home = tmp_path / ".hermes"
    worker = home / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "profile.yaml").write_text("description: Worker\n")
    code = """
from tui_gateway.server import handle_request

def request(method, **params):
    return handle_request({"id": 1, "jsonrpc": "2.0", "method": method, "params": params})

created = request("session.create", profile="worker", source="desktop")["result"]
stored = created["stored_session_id"]
sid = created["session_id"]
assert request("session.interrupt", stored_session_id=stored)["error"]["code"] == 4002
assert request("session.interrupt", profile="default", stored_session_id=stored)["error"]["code"] == 4001
assert request("session.interrupt", profile="worker", stored_session_id=stored, session_id=sid)["error"]["code"] == 4002
assert request("session.interrupt", profile="worker", stored_session_id=stored)["result"] == {"status": "interrupted"}
assert request("session.interrupt", session_id=sid)["result"] == {"status": "interrupted"}
assert "result" in request("session.close", session_id=sid)
assert request("session.interrupt", profile="worker", stored_session_id=stored)["error"]["code"] == 4001
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=30,
        check=False,
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home)},
    )
    assert result.returncode == 0, result.stderr
