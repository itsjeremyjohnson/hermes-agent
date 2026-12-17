"""Batch receipts distinguish uncertainty and missing reply notifications."""
import json

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from tests.tools.test_bot_mode_dm import _FakeAgent, _canonical_target, _managed_home
import tools.message_agent_tool as message_agent_module
from bots import dm_delivery as bot_mode_dm, roster_probe as bot_mode_probe


@pytest.mark.parametrize('outcomes, expected', [
    ([{'status': 'ambiguous'}, {'status': 'unknown'}], 'unknown'),
    ([{'status': 'ambiguous'}, {'error': 'not admitted'}], 'unknown'),
    ([{'error': 'not admitted'}, {'error': 'not admitted'}], 'failed'),
    ([{'status': 'queued', 'notification_error': 'waiter unavailable'}], 'sent'),
])
def test_batch_preserves_admission_uncertainty_and_reply_obligations(tmp_path, monkeypatch, outcomes, expected):
    home = _managed_home(tmp_path)
    manager = _FakeAgent(home)
    manager._bot_mode_manager = True
    delivered = []

    def deliver(**kwargs):
        delivered.append(kwargs)
        return json.dumps(outcomes[len(delivered) - 1])

    monkeypatch.setattr(message_agent_module, 'message_agent_tool', deliver)
    from tools.bot_mode_batch import dispatch_batch
    assignments = [{'target': 'researcher', 'message': 'read only'}] * len(outcomes)
    result = json.loads(dispatch_batch(assignments, mixed_form=False, task_id='receipts', agent=manager))
    assert len(delivered) == len(outcomes)
    assert result['status'] == expected
    assert [entry['result'] for entry in result['results']] == outcomes
    if any('notification_error' in outcome for outcome in outcomes):
        assert 'will not wake you' in result['detail']
        assert 'without resending' in result['detail']


def test_batch_keeps_earlier_receipts_when_a_later_entry_raises(tmp_path, monkeypatch):
    home = _managed_home(tmp_path)
    manager = _FakeAgent(home)
    manager._bot_mode_manager = True

    def deliver(**kwargs):
        if kwargs['target'] == 'coder':
            raise KeyError('private assignment content')
        return json.dumps({'status': 'queued'})

    monkeypatch.setattr(message_agent_module, 'message_agent_tool', deliver)
    from tools.bot_mode_batch import dispatch_batch
    assignments = [{'target': 'researcher', 'message': 'read only'}, {'target': 'coder', 'message': 'read only'}]
    result = json.loads(dispatch_batch(assignments, mixed_form=False, task_id='receipts', agent=manager))
    assert (result['status'], result['sent']) == ('partial', 1)
    assert [entry['result']['status'] for entry in result['results']] == ['queued', 'unknown']
    assert 'private assignment content' not in json.dumps(result)


@pytest.mark.parametrize('manager_mode, guidance', [
    (False, 'Finish your turn now'),
    (True, 'Dispatch any remaining ready independent assignments before ending your turn'),
])
@pytest.mark.parametrize('spawned', [{'session_id': 'waiter'}, {'error': 'waiter unavailable'}])
def test_live_owner_receipt_keeps_manager_dispatch_guidance(tmp_path, monkeypatch, manager_mode, guidance, spawned):
    """Fakes stop at the two boundaries this process does not own: the live Bot Chat authority
    (another process's canonical owner) and the background waiter process."""
    from bots import live_delivery as live
    import tools.terminal_tool as terminal

    home = _managed_home(tmp_path)
    target = home / 'profiles' / 'researcher'
    _canonical_target(monkeypatch, target)
    monkeypatch.setattr(bot_mode_dm, '_dm_dir', lambda: tmp_path)
    monkeypatch.setattr(terminal, 'terminal_tool', lambda *args, **kwargs: json.dumps(spawned))
    agent = _FakeAgent(home)
    agent._bot_mode_manager = manager_mode
    bot_mode_probe._reset_cache_for_tests()
    try:
        result = json.loads(INLINE_TOOL_EXECUTORS['message_agent'](agent, {
            'target': 'researcher', 'message': 'read only',
        }, InlineToolContext(effective_task_id='live-owner')))
        assert result['status'] == 'queued'
        assert live.read_delivery_result(target, result['delivery_id'])['status'] == 'queued'
        if 'error' in spawned:
            assert result['notification_error'].endswith('failed to start: waiter unavailable')
            assert 'will not wake you' in result['detail']
            assert guidance not in result['detail']
        else:
            assert result['process_id'] == 'waiter'
            assert guidance in result['detail']
            if manager_mode:
                assert 'finish your turn' not in result['detail'].lower()
    finally:
        bot_mode_probe._reset_cache_for_tests()
