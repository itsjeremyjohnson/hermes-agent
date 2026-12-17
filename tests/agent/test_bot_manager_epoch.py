"""Manager snapshots stay consistent across compaction and persisted continuation."""
from types import SimpleNamespace
from pathlib import Path

import pytest

from agent.agent_init import _apply_agent_section
from agent.conversation_compression import _rebuild_system_prompt_at_boundary
from agent.conversation_loop import _persist_system_prompt, _restore_or_build_system_prompt
from agent.system_prompt import _bot_mode_parts
from agent.tool_snapshot import persist_agent_tool_names
from bots import roster_probe
from hermes_cli.config import load_config_readonly
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.tools.test_bot_mode_dm import _managed_home
from tools.message_agent_tool import ensure_message_agent_tool


@pytest.mark.parametrize('before', [False, True])
def test_manager_epoch_uses_agent_snapshot_across_persisted_restore(tmp_path, monkeypatch, before):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    home = _managed_home(tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    roster_probe._reset_cache_for_tests()
    db = open_persistence(profile_scope(home=home), eager=True)
    sid = 'canonical-bot-chat'
    seed_session(db, sid, 'cli', title='Bot Chat')
    history = [{'role': 'user', 'content': 'existing history'}]

    def configure(mode):
        (home / 'config.yaml').write_text(
            f'agent:\n  bot_mode_manager: {str(mode).lower()}\n  environment_probe: false\n'
        )

    def new_agent():
        agent = SimpleNamespace(
            run_budget_seconds=None,
            _session_db=db,
            persistence=db,
            session_id=sid,
            tools=[],
            valid_tool_names=set(),
            _cached_system_prompt=None,
        )
        _apply_agent_section(agent, load_config_readonly())
        agent.build_count = 0

        def build(_):
            agent.build_count += 1
            return '\n'.join(_bot_mode_parts(agent))

        agent._build_system_prompt = build
        agent._invalidate_system_prompt = lambda: setattr(agent, '_cached_system_prompt', None)
        assert ensure_message_agent_tool(agent)
        return agent

    try:
        configure(before)
        old = new_agent()
        old._cached_system_prompt = old._build_system_prompt('')
        original = old._cached_system_prompt
        persist_agent_tool_names(old)
        configure(not before)
        # Exclude unrelated tool discovery; retain actual refresh/reinjection and persistence.
        monkeypatch.setattr('tools.schemas.get_tool_definitions', lambda **_: [])
        rebuilt = _rebuild_system_prompt_at_boundary(old, '')
        assert rebuilt == original
        assert ('assignments' in old.tools[0]['function']['parameters']['properties']) is before
        assert session_row(db, sid)['tool_names'] is not None
        _persist_system_prompt(old, 'persist failed: %s %s')
        fresh = new_agent()
        _restore_or_build_system_prompt(fresh, '', history)
        assert fresh.build_count == 1
        assert ('assignments=' in fresh._cached_system_prompt) is (not before)
        assert ('assignments' in fresh.tools[0]['function']['parameters']['properties']) is (not before)
        assert session_row(db, sid)['system_prompt'] == fresh._cached_system_prompt
        continued = new_agent()
        # Disk changing after construction must not change the intended schema/protocol.
        configure(before)
        _restore_or_build_system_prompt(continued, '', history)
        assert continued.build_count == 0
        assert continued._cached_system_prompt == fresh._cached_system_prompt
        assert continued.tools == fresh.tools
        assert continued.valid_tool_names == fresh.valid_tool_names
        assert history == [{'role': 'user', 'content': 'existing history'}]
        assert db.sessions.get_title(sid) == 'Bot Chat'
    finally:
        db.close()
        roster_probe._reset_cache_for_tests()
