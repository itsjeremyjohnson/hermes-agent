"""Gateway turns belong to their submitting adapter, not to every viewer of a session."""
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import signal
import subprocess
import sys

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayClientError
from tests.acp_adapter.test_gateway_replay_gap import ask, frame, rig


async def _viewer(mode):
    from acp_adapter.entry import _install_shutdown_signal_logging

    class Transport:
        async def rpc(self, method, **params):
            if method == "prompt.submit":
                if mode == "pending":
                    signal.raise_signal(signal.SIGTERM)
                    await asyncio.sleep(0)
                return {"admission_id": "mine"}
            print(json.dumps([method, params]), flush=True)
            return {}

    agent = GatewayACPAgent()
    agent._gateway = Transport()
    agent._snapshots.update(first={}, second={"pending": [{"admission_id": "other", "status": "started"}]})
    _install_shutdown_signal_logging(agent, logging.getLogger(__name__))
    turn = asyncio.create_task(agent.prompt([acp.text_block("hello")], "first"))
    await asyncio.sleep(0)
    if mode != "pending":
        signal.raise_signal(signal.SIGTERM if mode == "stop" else signal.SIGHUP)
    await asyncio.wait_for(turn, 4)


if __name__ == "__main__":
    asyncio.run(_viewer(sys.argv[1]))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", ["stop", "pending", "hangup"])
def test_termination_only_cancels_the_submitted_turn(mode):
    child = subprocess.run([sys.executable, "-m", "tests.acp_adapter.test_gateway_stop", mode],
                           capture_output=True, text=True, timeout=12, check=False)
    assert child.returncode == -(signal.SIGHUP if mode == "hangup" else signal.SIGTERM), child.stderr
    assert [json.loads(line) for line in child.stdout.splitlines()] == ([] if mode == "hangup" else [
        ["prompt.cancel", {"session_id": "first", "admission_id": "mine"}]])


@pytest.mark.asyncio
async def test_reconnect_does_not_cancel_another_viewers_turn(monkeypatch):
    running = set()
    started = asyncio.Event()

    class Transport:
        def __init__(self):
            self.events = asyncio.Queue()

        async def rpc(self, method, **params):
            if method == "runtime.describe":
                return {"profile_id": str(first._home)}
            if method == "session.resume":
                return {"messages": [], "prompts": [], "pending": [
                    {"admission_id": aid, "status": "started"} for aid in running]}
            if method == "prompt.submit":
                aid = params["session_id"]
                running.add(aid)
                if len(running) == 2:
                    started.set()
                return {"admission_id": aid}
            if method == "prompt.cancel":
                aid = params["admission_id"]
                running.remove(aid)
                await self.events.put(frame("message.complete", {"outcome": "cancelled"},
                                            session=aid, admission=aid, seq=1))
            return {}

    @asynccontextmanager
    async def connect():
        yield Transport()

    monkeypatch.setattr("acp_adapter.gateway_server.connect_gateway", connect)
    first, second = GatewayACPAgent(), GatewayACPAgent()
    try:
        for agent in (first, second):
            agent._snapshots.update(s={}, t={})
        stopped = asyncio.create_task(first.prompt([acp.text_block("first")], "s"))
        other = asyncio.create_task(second.prompt([acp.text_block("second")], "t"))
        await asyncio.wait_for(started.wait(), 5)
        await first.cancel("s")
        assert (await asyncio.wait_for(stopped, 5)).stop_reason == "cancelled"
        assert running == {"t"} and not other.done()
        await first.aclose()
        await asyncio.wait_for(first.load_session(cwd="/", session_id="t"), 4)
        await first.cancel("t")
        assert running == {"t"} and not other.done()
        await second.cancel("t")
        assert (await asyncio.wait_for(other, 5)).stop_reason == "cancelled"
    finally:
        await first.aclose()
        await second.aclose()


@pytest.mark.asyncio
async def test_failed_turn_does_not_expose_credentials_or_block_retry(rig):
    admissions = iter(["one", "two"])

    async def rpc(method, **params):
        return {"admission_id": next(admissions)}

    agent = rig(rpc)
    failed = ask(agent)
    reason = ("Provider unavailable\nAuthorization: Bearer synthetic-private-value\n"
              "https://provider.invalid/?access_token=synthetic-private-value")
    await agent._gateway.events.put(frame("message.complete", {"outcome": "failed", "text": reason},
                                          admission="one", seq=1))
    with pytest.raises(acp.RequestError, match="Provider unavailable") as error:
        await asyncio.wait_for(failed, 5)
    assert error.value.code == -32603 and error.value.data is None
    assert "\n" not in str(error.value) and "synthetic-private-value" not in str(error.value)
    for update in agent._conn.session_update.await_args_list:
        assert "synthetic-private-value" not in str(update.kwargs["update"])
    retry = ask(agent)
    await agent._gateway.events.put(frame("message.complete", {"outcome": "completed", "text": "ready"},
                                          admission="two", seq=2))
    assert (await asyncio.wait_for(retry, 5)).stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_refusal_names_the_cause_without_echoing_untrusted_model_input(rig):
    async def rpc(method, **params):
        if method == "session.resume":
            return {"execution_generation": 1, "revision": 1}
        raise GatewayClientError("model_resolution_failed")

    agent = rig(rpc)
    with pytest.raises(acp.RequestError) as error:
        await asyncio.wait_for(agent.set_session_model("untrusted-target", "s"), 4)
    assert error.value.code == -32602
    assert str(error.value) == "Model switch refused: model_resolution_failed"
    assert error.value.data == {"details": "model_resolution_failed"}


@pytest.mark.asyncio
async def test_stop_while_slash_is_pending_never_submits_the_returned_message(rig):
    entered, resume = asyncio.Event(), asyncio.Event()
    submitted = []

    async def rpc(method, **params):
        if method == "slash.exec":
            entered.set()
            await resume.wait()
            return {"type": "send", "message": "prepared text"}
        assert method == "prompt.submit"
        submitted.append(params["text"])
        return {"voice_stopped": True}

    agent = rig(rpc)
    turn = asyncio.create_task(agent.prompt([acp.text_block("/plan sample")], "s"))
    agent.asked.append(turn)
    await asyncio.wait_for(entered.wait(), 5)
    await agent.cancel("s")
    resume.set()

    result = await asyncio.wait_for(turn, 5)
    assert (submitted, result.stop_reason) == ([], "cancelled")


@pytest.mark.asyncio
async def test_stop_during_reconnect_cancels_the_original_unacknowledged_input(monkeypatch):
    reconnecting, resume = asyncio.Event(), asyncio.Event()
    submissions, cancelled = [], []

    class Transport:
        def __init__(self):
            self.reader = asyncio.get_running_loop().create_future()
            self.events = asyncio.Queue()

        async def rpc(self, method, **params):
            if method == "runtime.describe":
                if submissions:
                    reconnecting.set()
                    await resume.wait()
                return {"profile_id": str(agent._home)}
            if method == "session.resume":
                return {"messages": [], "prompts": [], "pending": []}
            if method == "prompt.submit":
                submissions.append(params["input_id"])
                if len(submissions) == 1:
                    self.reader.set_result(None)
                    raise GatewayClientError("acknowledgement lost")
                return {"admission_id": "original" if submissions[1] == submissions[0] else "duplicate"}
            if method == "prompt.cancel":
                cancelled.append(params["admission_id"])
                await self.events.put(frame("message.complete", {"outcome": "cancelled"},
                                            admission=params["admission_id"], seq=1))
            return {}

    @asynccontextmanager
    async def connect():
        yield Transport()

    monkeypatch.setattr("acp_adapter.gateway_server.connect_gateway", connect)
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {}
    try:
        with pytest.raises(acp.RequestError, match="acknowledgement lost"):
            await agent.prompt([acp.text_block("sample")], "s")
        retry = asyncio.create_task(agent.prompt([acp.text_block("sample")], "s"))
        await asyncio.wait_for(reconnecting.wait(), 5)
        await agent.cancel("s")
        resume.set()
        assert (await asyncio.wait_for(retry, 5)).stop_reason == "cancelled"
        assert cancelled == ["original"]
        assert submissions == [submissions[0]] * 2
    finally:
        resume.set()
        await agent.aclose()
