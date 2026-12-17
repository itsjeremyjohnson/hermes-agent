"""A real non-push sender can exit before its actual local runner produces a reply."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from persistence.conversation.messages import TranscriptRead
from persistence_assembly import open_persistence, profile_scope


def test_non_push_reply_lands_once_after_sender_exits(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    released = tmp_path / "release-worker"
    program = """
import json, os, shlex, sys
from pathlib import Path
from types import SimpleNamespace

from gateway.session_context import declare_stateless_channel
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from bots.dm_delivery import _spawn_delivery

home = Path(os.environ["HERMES_HOME"])
store = open_persistence(profile_scope(home=home), eager=True)
store.sessions.create(NewSession(session_id="sender-conversation", source="cli"))
agent = SimpleNamespace(session_id="sender-conversation", persistence=store)
declare_stateless_channel()
worker = '''
import pathlib, sys, time
deadline = time.monotonic() + 12
while not pathlib.Path(sys.argv[1]).is_file():
    if time.monotonic() >= deadline:
        raise SystemExit(3)
    time.sleep(0.02)
print("late worker result")
'''
command = shlex.join([sys.executable, "-c", worker, sys.argv[1]])
result = _spawn_delivery(command, "worker", task_id=None, agent=agent)
print(result)
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", program, str(released)],
        check=False,
        cwd=Path(__file__).resolve().parents[2], timeout=20, capture_output=True, text=True,
        env={**os.environ, "HERMES_HOME": str(home), "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
    )
    assert run.returncode == 0, run.stderr
    receipt = json.loads(run.stdout.splitlines()[-1])
    assert (receipt.get("status"), receipt.get("reply_delivery")) == ("queued", "poll"), receipt
    with open_persistence(profile_scope(home=home)) as store:
        assert not store.messages.read_transcript("sender-conversation", TranscriptRead())
        released.touch()
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            rows = store.messages.read_transcript("sender-conversation", TranscriptRead())
            if rows:
                break
            time.sleep(0.05)
        observed = [row.as_wire_row() for row in rows]
    assert [row["display_kind"] for row in observed] == ["process_complete"]
    assert "late worker result" in observed[0]["content"]


def test_live_sender_can_read_its_vault_redacted_reply(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    program = """
import json, shlex, sys
from types import SimpleNamespace

from agent.redact_vault_values import register_vault_redaction_value
from gateway.session_context import declare_stateless_channel
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from bots.dm_delivery import _spawn_delivery
from tools import process_manage_tool  # noqa: F401 -- registers process_manage outside tool discovery
from tools.registry import registry

store = open_persistence(profile_scope(), eager=True)
store.sessions.create(NewSession(session_id="sender-conversation", source="cli"))
agent = SimpleNamespace(session_id="sender-conversation", persistence=store)
declare_stateless_channel()
value = "synthetic vault canary"
register_vault_redaction_value(value)
# Pass the synthetic fixture through subprocess stdout, the same path the local runner uses.
worker = "import time; time.sleep(.3); print('useful reply with ' + " + repr(value) + ")"
command = shlex.join([sys.executable, "-c", worker])
receipt = json.loads(_spawn_delivery(command, "worker", task_id="vault-proof", agent=agent))
assert receipt.get("reply_delivery") == "poll", receipt
raw = registry.dispatch("process_manage", {
    "action": "wait", "session_id": receipt["process_id"], "timeout": 8,
}, task_id="vault-proof")
result = json.loads(raw) if isinstance(raw, str) else raw
assert result.get("status") == "exited", result.get("status")
output = result.get("output", "")
assert "useful reply with " in output
assert "redacted-vault-secret" in output
assert value not in output
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", program],
        check=False,
        cwd=Path(__file__).resolve().parents[2], timeout=20, capture_output=True, text=True,
        env={**os.environ, "HERMES_HOME": str(home), "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
    )
    assert run.returncode == 0, run.stderr


_SENDER_RECORD = """
import json, os, subprocess, sys
from pathlib import Path

from persistence.conversation.messages import TranscriptRead
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope, store_location
from terminal_backends.process_registry import process_registry
from tools import bot_mode_dm_reply as reply

home = Path(os.environ["HERMES_HOME"])
store = open_persistence(profile_scope(home=home), eager=True)
store.sessions.create(NewSession(session_id="sender-conversation", source="cli"))
popen = subprocess.Popen([sys.executable, "-c", "import sys; print(sys.argv[1])", sys.argv[1]],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
proc = process_registry.adopt_local(popen, command="message_agent worker", cwd=str(home), notify_on_complete=False)
assert proc._completion_event.wait(10)
path = reply.new_record_path(home)
assert reply.arm(path, proc, db_path=str(store_location(store.scope)), session_id="sender-conversation", label="worker")
# The runner never recorded (killed, or done before arm), so the sender settles from its registry.
assert reply.settle(path, proc, exiting=False)
stored = json.loads(Path(path).read_text())["output"]
"""


def _run_sender(tmp_path, program, reply_text):
    home = tmp_path / "home"
    home.mkdir()
    run = subprocess.run(
        [sys.executable, "-B", "-c", _SENDER_RECORD + program, reply_text],
        check=False,
        cwd=Path(__file__).resolve().parents[2], timeout=30, capture_output=True, text=True,
        env={**os.environ, "HERMES_HOME": str(home), "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.splitlines()[-1])


def test_a_reply_read_by_wait_is_not_appended_to_the_transcript_again(tmp_path):
    rows = _run_sender(tmp_path, """
assert process_registry.wait(proc.id, timeout=5)["status"] == "exited"
assert reply.deliver(path)
print(json.dumps(len(store.messages.read_transcript("sender-conversation", TranscriptRead()))))
""", "teammate reply")
    assert rows == 0


def test_the_senders_fallback_record_holds_no_secret(tmp_path):
    token = "ghp_" + "F" * 29
    stored = _run_sender(tmp_path, "print(json.dumps(stored))\n", f"reply with {token}")
    assert "reply with" in stored
    assert token not in stored
