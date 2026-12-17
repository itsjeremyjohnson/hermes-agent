"""No process with the synthetic command marker may survive the timeout."""

import os
import sys
import textwrap
import time
import uuid

import pytest

pytestmark = pytest.mark.platforms("posix")

psutil = pytest.importorskip("psutil")

from hermes_cli import process_identity
from terminal_backends.local import LocalEnvironment

# A background child that leaves the command's group (setpgid, as GNU `timeout` does) or its
# session (setsid, as a daemonizer does), then forks a child that sleeps past the timeout every
# 50 ms. It ignores SIGTERM in "stubborn" mode, so only the KILL stops it.
_FORKER = textwrap.dedent(
    """
    import os, signal, sys, time
    mode = sys.argv[1]
    if mode == "setsid":
        os.setsid()
    elif mode in ("setpgid", "stubborn"):
        os.setpgid(0, 0)
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        if os.fork() == 0:
            time.sleep(120)
            os._exit(0)
        time.sleep(0.05)
    """
).strip()


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs").mkdir(exist_ok=True)


def _marked(marker: str) -> list:
    live = []
    for process in psutil.process_iter():
        try:
            if process.status() != psutil.STATUS_ZOMBIE and marker in process.environ():
                live.append(process)
        except (psutil.Error, OSError):
            continue
    return live


def _reap(marker: str) -> None:
    for process in _marked(marker):
        try:
            process.kill()
        except psutil.Error:
            pass


def _command(marker: str, tmp_path, mode: str) -> str:
    script = tmp_path / "forker.py"
    script.write_text(_FORKER)
    return f"export {marker}=1; {sys.executable} {script} {mode} & sleep 120"


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("timeout", [1, 2, 4])
@pytest.mark.parametrize("mode", ["plain", "setpgid", "setsid", "stubborn"])
def test_timeout_leaves_no_live_descendant(tmp_path, mode, timeout):
    marker = f"HERMES_TEST_0068_{uuid.uuid4().hex}"
    env = LocalEnvironment(cwd=str(tmp_path), timeout=timeout)
    try:
        started = time.monotonic()
        result = env.execute(_command(marker, tmp_path, mode), timeout=timeout)
        elapsed = time.monotonic() - started
        survivors = [(p.pid, p.name()) for p in _marked(marker)]
    finally:
        _reap(marker)
        env.cleanup()

    assert result["returncode"] == 124
    assert result.get("hermes_timed_out") is True
    assert survivors == []
    assert elapsed < timeout + 10


@pytest.mark.live_system_guard_bypass
def test_backstop_before_the_spawn_returns_kills_the_command_at_once(tmp_path, monkeypatch):
    """The hard deadline fired while the spawn was still in progress: the call returns the timeout,
    and the command is killed as soon as it exists rather than after its own timeout."""
    from terminal_backends import environment as base

    monkeypatch.setattr(base, "_EXECUTE_WAIT_BOUND_GRACE_S", 0.5)
    marker = f"HERMES_TEST_0068_{uuid.uuid4().hex}"
    env = LocalEnvironment(cwd=str(tmp_path), timeout=6)
    real_run_bash = env._run_bash
    spawned_at: list = []
    spawned: list = []

    def slow_run_bash(*args, **kwargs):
        time.sleep(8)  # past the 6 s timeout plus the 0.5 s backstop grace
        proc = real_run_bash(*args, **kwargs)
        spawned.append(proc)
        spawned_at.append(time.monotonic())
        return proc

    monkeypatch.setattr(env, "_run_bash", slow_run_bash)
    try:
        started = time.monotonic()
        result = env.execute(_command(marker, tmp_path, "setsid"), timeout=6)
        returned = time.monotonic() - started
        deadline = time.monotonic() + 15
        while not spawned_at and time.monotonic() < deadline:
            time.sleep(0.05)
        assert spawned_at, "the worker never spawned the command"
        # Without the fix the command runs its own 6 s timeout after the spawn.
        time.sleep(max(0.0, spawned_at[0] + 3.0 - time.monotonic()))
        survivors = [(p.pid, p.name()) for p in _marked(marker)]
        # The owner-death supervisor no longer covers the killed command's group: a stale entry
        # would have it signal that PGID number at Hermes's death, after the number is recycled.
        still_supervised = spawned[0].pid in process_identity._supervised_pgids
    finally:
        _reap(marker)
        env.cleanup()

    assert result["returncode"] == 124
    assert result.get("hermes_timed_out") is True
    assert returned < 8
    assert survivors == []
    assert still_supervised is False
