"""Relay targets retain their Desktop identity, including across roster replacement."""
import json
import time
import uuid

import pytest

from bots import relay as bot_relay
from tui_gateway.server import handle_request


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def rpc(method, **params):
    return handle_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


def test_roster_takeover_cannot_redirect_a_previously_selected_target(home, monkeypatch):
    row = {"profile": "default", "handle": "alice", "connection_id": "remote"}
    assert rpc("bot_relay.roster.sync", agents=[row], relay_id="desktop-A")["result"]["count"] == 1
    target = bot_relay.resolve_remote_target("alice", bot_relay.read_remote_roster(home))

    later = time.time() + bot_relay.RELAY_LEASE_STALE_SECONDS + 1
    monkeypatch.setattr(bot_relay.time, "time", lambda: later)
    assert rpc("bot_relay.roster.sync", agents=[{**row, "handle": "bob"}],
               relay_id="desktop-B")["result"]["count"] == 1
    envelope = bot_relay.enqueue_envelope(home, target=target, message="for Alice only",
                                         sender_profile="work", sender_handle="work")
    drained = rpc("bot_relay.outbox.drain", relay_id="desktop-B")["result"]["envelopes"]
    assert drained == [], "Desktop B must not deliver Alice's message using Bob's connection map"
    reply = json.loads((bot_relay.relay_root(home) / bot_relay.REPLIES_DIR / f"{envelope['id']}.json").read_text())
    assert reply["reason"] == "runtime_offline"


def test_claimed_replay_is_refused_after_another_desktop_takes_over(home, monkeypatch):
    row = {"profile": "default", "handle": "alice", "connection_id": "remote"}
    assert rpc("bot_relay.roster.sync", agents=[row], relay_id="desktop-A")["result"]["count"] == 1
    target = bot_relay.resolve_remote_target("alice", bot_relay.read_remote_roster(home))
    envelope = bot_relay.enqueue_envelope(home, target=target, message="in flight on A",
                                         sender_profile="work", sender_handle="work")
    # Desktop A drains (moves envelope to claimed/) but disconnects before posting a reply.
    drained_a = rpc("bot_relay.outbox.drain", relay_id="desktop-A")["result"]["envelopes"]
    assert [e["id"] for e in drained_a] == [envelope["id"]]

    # Lease expires; Desktop B takes over and drains — must NOT replay A's claimed envelope.
    later = time.time() + bot_relay.RELAY_LEASE_STALE_SECONDS + 1
    monkeypatch.setattr(bot_relay.time, "time", lambda: later)
    drained_b = rpc("bot_relay.outbox.drain", relay_id="desktop-B")["result"]["envelopes"]
    assert drained_b == []
    reply = json.loads((bot_relay.relay_root(home) / bot_relay.REPLIES_DIR / f"{envelope['id']}.json").read_text())
    assert reply["reason"] == "unknown"
    assert "may or may not have been delivered" in reply["error"]
    assert "check with the recipient before resending" in reply["error"]
    assert "NOT delivered" not in reply["error"]


def test_bom_encoded_lease_still_fences_other_desktops(home):
    assert rpc("bot_relay.roster.sync", relay_id="desktop-A", agents=[])["result"]["count"] == 0
    lease = bot_relay.relay_root(home) / bot_relay.LEASE_FILE
    # Windows editors may add a BOM without otherwise changing the persisted lease.
    lease.write_text(lease.read_text(encoding="utf-8-sig"), encoding="utf-8-sig")
    refused = rpc("bot_relay.outbox.drain", relay_id="desktop-B")
    assert "error" in refused, refused
    assert refused["error"]["data"]["reason"] == "relay_not_owner"


@pytest.mark.parametrize("method", ["bot_relay.roster.sync", "bot_relay.outbox.drain"])
@pytest.mark.parametrize("relay_id", ["a" * 128 + "1", "a" * 128 + "2", " desk-a ", "bad\nowner"])
def test_rpc_rejects_unsupported_relay_ids_before_claiming_a_lease(home, method, relay_id):
    params = {"relay_id": relay_id}
    if method == "bot_relay.roster.sync":
        params["agents"] = []
    response = rpc(method, **params)
    assert "error" in response, response
    assert response["error"]["code"] == 4000
    assert "relay_id" in response["error"]["message"]
    # Rejected input must not take a lease or block a normal Desktop.
    owner = str(uuid.uuid4())
    assert rpc("bot_relay.roster.sync", relay_id=owner, agents=[])["result"]["count"] == 0
    assert rpc("bot_relay.outbox.drain", relay_id=owner)["result"]["envelopes"] == []
