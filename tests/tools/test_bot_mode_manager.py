"""Manager opt-in and batch admission through the real inline tool boundary."""
import json
import os
from pathlib import Path
import shlex
import sys

import pytest

from tests.waiting import wait_until

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from tests.tools.test_bot_mode_dm import _FakeAgent, _canonical_target, _capture_spawn, _managed_home
import tools.message_agent_tool as message_agent_module
from bots import dm_delivery as bot_mode_dm, roster_probe as bot_mode_probe
from tools.message_agent_tool import ensure_message_agent_tool


def _cleanup_launched_dm_files(commands) -> None:
    for command in commands:
        parts = shlex.split(command)
        for mode in ("query-file", "stdin"):
            if mode in parts:
                dm_path = Path(parts[parts.index(mode) + 1])
                dm_path.unlink(missing_ok=True)
                Path(f"{dm_path}.live.json").unlink(missing_ok=True)
                break


@pytest.mark.parametrize(('receipt_status', 'batch_status', 'sent'), [
    ('queued', 'sent', 1),
    ('claimed', 'sent', 1),
    ('settled', 'sent', 1),
    ('ambiguous', 'unknown', 0),
    ('cancelled', 'failed', 0),
])
def test_batch_counts_accepted_live_delivery_receipts(tmp_path, monkeypatch, receipt_status, batch_status, sent):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = _managed_home(tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    bot_mode_probe._reset_cache_for_tests()
    _canonical_target(monkeypatch, home / 'profiles' / 'researcher', initial_status=receipt_status)
    launched = _capture_spawn(monkeypatch)
    manager = _FakeAgent(home)
    manager._bot_mode_manager = True
    try:
        batch = json.loads(INLINE_TOOL_EXECUTORS['message_agent'](
            manager, {'assignments': [{'target': 'researcher', 'message': 'Review the report'}]},
            InlineToolContext(effective_task_id='receipt-test'),
        ))
        assert (batch['status'], batch['sent'], batch['results'][0]['result']['status']) == (
            batch_status, sent, receipt_status,
        )
    finally:
        _cleanup_launched_dm_files(call['command'] for call in launched)
        bot_mode_probe._reset_cache_for_tests()


def test_manager_config_schema_protocol_and_batch_containment(tmp_path, monkeypatch):
    from agent.agent_init import _apply_agent_section
    from agent.system_prompt import _bot_mode_parts
    from hermes_cli.config import load_config_readonly

    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = _managed_home(tmp_path, teammates=('researcher', 'coder'))
    monkeypatch.setenv('HERMES_HOME', str(home))
    bot_mode_probe._reset_cache_for_tests()
    _canonical_target(monkeypatch, home / 'profiles' / 'researcher', home / 'profiles' / 'coder')
    agent = _FakeAgent(home, title='Bot Chat')
    agent.persistence.read_only = False
    agent._session_db = object()
    agent.run_budget_seconds = None
    config = home / 'config.yaml'
    config.write_text('agent:\n  environment_probe: false\n')
    _apply_agent_section(agent, load_config_readonly())
    assert agent._bot_mode_manager is False
    assert ensure_message_agent_tool(agent)
    ordinary_schema = json.dumps(agent.tools)
    ordinary_protocol = _bot_mode_parts(agent)
    fingerprint = bot_mode_probe.capability_fingerprint(home)
    config.write_text('agent:\n  environment_probe: false\n  bot_mode_manager: true\n')
    # Existing objects retain their session snapshot; no config reload in dispatch.
    assert ensure_message_agent_tool(agent)
    assert json.dumps(agent.tools) == ordinary_schema
    manager = _FakeAgent(home, title='Bot Chat')
    manager.persistence.read_only = False
    manager._session_db = object()
    manager.run_budget_seconds = None
    _apply_agent_section(manager, load_config_readonly())
    assert manager._bot_mode_manager is True
    assert ensure_message_agent_tool(manager)
    assert 'assignments' in manager.tools[0]['function']['parameters']['properties']
    assert 'assignments' not in agent.tools[0]['function']['parameters']['properties']
    manager_protocol = _bot_mode_parts(manager)
    assert 'assignments=' in manager_protocol[0]
    assert 'assignments=' not in ordinary_protocol[0]
    assert _bot_mode_parts(manager) == manager_protocol
    assert bot_mode_probe.capability_fingerprint(home) != fingerprint

    launched = []

    def spawn(command, **kwargs):
        launched.append((command, kwargs))
        return json.dumps({'session_id': f'proc-{len(launched)}'})

    monkeypatch.setattr('tools.terminal_tool.terminal_tool', spawn)
    call = INLINE_TOOL_EXECUTORS['message_agent']
    ctx = InlineToolContext(effective_task_id='manager-test')
    assignment = {'target': 'researcher', 'message': 'Read only'}
    group_agent = _FakeAgent(home, title='Group: Team')
    group_agent._bot_mode_manager = True
    for candidate in (agent, group_agent):
        assert 'error' in json.loads(call(candidate, {'assignments': [assignment]}, ctx))
    for args in (
        {'assignments': None},
        {'assignments': None, 'target': 'researcher', 'message': 'no'},
        {'assignments': [assignment], 'target': '', 'message': ''},
        {'assignments': [assignment], 'cancel': 'a' * 32},
        {'assignments': [assignment], 'expects_reply': False},
        {'assignments': []},
        {'assignments': [assignment] * 9},
        {'assignments': [assignment, {'target': 'coder'}]},
        {'assignments': [assignment], 'target': 'coder', 'message': 'mixed'},
    ):
        assert 'error' in json.loads(call(manager, args, ctx))
    assert not launched
    try:
        result = json.loads(call(manager, {'assignments': [assignment, {'target': 'missing', 'message': 'no'}]}, ctx))
        assert result['status'] == 'partial' and result['sent'] == 1
        assert result['results'][0]['result']['status'] == 'queued'
        assert 'error' in result['results'][1]['result']
        assert 'before ending' in result['results'][0]['result']['detail']
        assert len(launched) == 1
        limit = json.loads(call(manager, {'assignments': [assignment] * 8}, ctx))
        assert limit['status'] == 'sent' and limit['sent'] == 8
        assert [entry['index'] for entry in limit['results']] == list(range(8))
        assert len(launched) == 9
    finally:
        # Captured launches never ran their cleanup-owning runner.
        _cleanup_launched_dm_files(command for command, _ in launched)
        bot_mode_probe._reset_cache_for_tests()


@pytest.mark.platforms("linux")
def test_batch_workers_overlap_through_real_delivery_runners(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = _managed_home(tmp_path, teammates=('researcher', 'coder'), peers=('spark',))
    monkeypatch.setenv('HERMES_HOME', str(home))
    bot_mode_probe._reset_cache_for_tests()
    agent = _FakeAgent(home, title='Bot Chat')
    agent._bot_mode_manager = True
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    worker = bin_dir / 'hermes'
    worker.write_text(f'''#!{sys.executable}
import os, sys, time
from pathlib import Path
root = Path(os.environ['BATCH_TEST_DIR'])
target = sys.argv[sys.argv.index('dm') + 1]
name = target.split('/')[-1]
query = sys.stdin.read()
(root / (name + '.started')).write_text(query)
deadline = time.monotonic() + 180
while not (root / 'release').exists():
    if time.monotonic() > deadline: raise SystemExit(2)
    time.sleep(0.02)
print(name + ' completed')
''')
    worker.chmod(0o755)
    # The resolver prefers an interpreter-sibling CLI over PATH. Give this
    # isolated interpreter the synthetic external worker, not the venv's Hermes.
    python = bin_dir / 'python'
    python.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
    python.chmod(0o755)
    monkeypatch.setattr(sys, 'executable', str(python))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('SHELL', '/bin/bash')
    # Recreate the installed CLI/import environment inside this isolated shell home.
    (tmp_path / '.bash_profile').write_text(
        f'export PATH={shlex.quote(str(bin_dir))}:$PATH\n'
        f'export PYTHONPATH={shlex.quote(str(Path.cwd()))}\n'
    )
    monkeypatch.setenv('PATH', str(bin_dir) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('BATCH_TEST_DIR', str(tmp_path))
    monkeypatch.setenv('PYTHONPATH', str(Path.cwd()))
    from terminal_backends.process_registry import ProcessRegistry
    registry = ProcessRegistry()
    monkeypatch.setattr('terminal_backends.process_registry.process_registry', registry)
    monkeypatch.setenv('HERMES_SESSION_KEY', 'manager-overlap')
    processes = []
    try:
        result = json.loads(INLINE_TOOL_EXECUTORS['message_agent'](agent, {'assignments': [
            {'target': 'spark/researcher', 'message': 'research payload'},
            {'target': 'spark/coder', 'message': 'code payload'},
        ]}, InlineToolContext(effective_task_id='overlap-test')))
        assert result['sent'] == 2, result
        processes = [registry.get(entry['result']['process_id']) for entry in result['results']]
        wait_until(lambda: all((tmp_path / f'{name}.started').exists() for name in ('researcher', 'coder')),
                   timeout=120, what='both external workers to start before either is released')
        assert all(p is not None and p.notify_on_complete and not p.exited for p in processes)
        assert 'research payload' in (tmp_path / 'researcher.started').read_text()
        assert 'code payload' in (tmp_path / 'coder.started').read_text()
        (tmp_path / 'release').touch()
        wait_until(lambda: registry.completion_queue.qsize() >= 2, timeout=120,
                   what='both workers to produce completion notifications')
        assert registry.drain_notifications('other-manager') == []
        notifications = registry.drain_notifications('manager-overlap')
        assert len(notifications) == 2
        assert {event['session_id'] for event, _ in notifications} == {p.id for p in processes}
        text = '\n'.join(text for _, text in notifications)
        assert 'researcher completed' in text and 'coder completed' in text
        assert registry.drain_notifications('manager-overlap') == []
    finally:
        (tmp_path / 'release').touch()
        for process in processes:
            if process is not None and not process.exited:
                registry.kill_process(process.id)
        bot_mode_probe._reset_cache_for_tests()


def test_batch_containment_and_failure_continuation(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = _managed_home(tmp_path, teammates=('researcher', 'coder'), peers=('spark',))
    monkeypatch.setenv('HERMES_HOME', str(home))
    bot_mode_probe._reset_cache_for_tests()
    _canonical_target(monkeypatch, home / 'profiles' / 'researcher', home / 'profiles' / 'coder')
    db = open_persistence(profile_scope(home=home), eager=True)
    manager = _FakeAgent(home)
    manager.persistence = db
    manager._bot_mode_manager = True
    seed_session(db, manager.session_id, 'cli')
    call = INLINE_TOOL_EXECUTORS['message_agent']
    ctx = InlineToolContext(effective_task_id='failure-test')
    valid = {'target': 'researcher', 'message': 'review'}
    launched = []

    def spawn(command, **kwargs):
        launched.append(command)
        # Fail the middle peer admission; the last must still be attempted exactly once.
        if len(launched) == 2:
            return json.dumps({'error': 'test startup failure'})
        return json.dumps({'session_id': f'proc-{len(launched)}'})

    monkeypatch.setattr('tools.terminal_tool.terminal_tool', spawn)
    try:
        for title in ('Group: Team', 'ordinary chat'):
            db.sessions.set_title(manager.session_id, title)
            assert 'error' in json.loads(call(manager, {'assignments': [valid]}, ctx))
        db.sessions.set_title(manager.session_id, 'Bot Chat')
        for bad in (None, 'wrong', {}, {'target': 1, 'message': 'x'},
                    {'target': 'coder', 'message': ' '},
                    {'target': 'coder', 'message': 'x' * (bot_mode_dm.MESSAGE_MAX_CHARS + 1)},
                    {**valid, 'extra': True}):
            assert 'error' in json.loads(call(manager, {'assignments': [valid, bad]}, ctx))
        assert not launched
        assignments = [valid, {'target': 'spark/coder', 'message': 'review'}, valid]
        result = json.loads(call(manager, {'assignments': assignments}, ctx))
        assert result['status'] == 'partial' and result['sent'] == 2
        assert [entry['index'] for entry in result['results']] == [0, 1, 2]
        assert [entry['target'] for entry in result['results']] == ['researcher', 'spark/coder', 'researcher']
        assert 'failed to start' in result['results'][1]['result']['error']
        assert len(launched) == 3

        # An adapter can fail after side effects; preserve ambiguity and continue,
        # without retrying either the uncertain or successful entry.
        attempted = []
        real_delivery = message_agent_module.message_agent_tool

        def uncertain_delivery(**kwargs):
            if 'assignments' in kwargs:
                return real_delivery(**kwargs)
            target = kwargs['target']
            attempted.append(target)
            if len(attempted) == 1:
                raise RuntimeError('private assignment content')
            return json.dumps({'status': 'queued'})

        monkeypatch.setattr(message_agent_module, 'message_agent_tool', uncertain_delivery)
        result = json.loads(call(manager, {'assignments': assignments[:2]}, ctx))
        assert attempted == ['researcher', 'spark/coder']
        assert 'Batch acknowledgement unavailable at index 0 (RuntimeError)' in caplog.text
        assert 'private assignment content' not in caplog.text
        assert result['results'][0]['result']['status'] == 'unknown'
        assert result['results'][1]['result']['status'] == 'queued'
    finally:
        _cleanup_launched_dm_files(launched)
        db.close()
        bot_mode_probe._reset_cache_for_tests()


def test_batch_counts_recipient_refusals_in_comma_targets(tmp_path, monkeypatch):
    from agent.bot_chain import admit_send, on_turn_start
    from agent.turn_author import bot_author_id

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = _managed_home(tmp_path, teammates=("researcher", "coder"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = _FakeAgent(home)
    manager.session_id = "batch-duplicate"
    manager._bot_mode_manager = True
    on_turn_start(manager, {"id": "bot:coordinator", "is_bot": True}, None)
    body = "Summarize the sample."
    admit_send(manager, [bot_author_id("researcher"), bot_author_id("coder")], body)
    launched = _capture_spawn(monkeypatch)
    try:
        receipt = json.loads(INLINE_TOOL_EXECUTORS["message_agent"](
            manager, {"assignments": [{"target": "researcher,coder", "message": body}]},
            InlineToolContext(effective_task_id="batch-duplicate"),
        ))
        outcomes = receipt["results"][0]["result"]["fan_out"]
        assert not launched and len(outcomes) == 2 and all(row.get("error") for row in outcomes)
        assert (receipt["status"], receipt["sent"]) == ("failed", 0)
    finally:
        on_turn_start(manager, None, None)
        bot_mode_probe._reset_cache_for_tests()
