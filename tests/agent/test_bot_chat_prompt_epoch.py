"""A restored Bot Chat must not silently keep a stale capability prompt."""

from types import SimpleNamespace

from agent.conversation_loop import _bot_chat_prompt_stale
from tests.tools.test_bot_mode_dm import _managed_home
from tools.bot_mode_probe import epoch_line


def test_bot_chat_rechecks_changed_and_unstamped_prompts(tmp_path, monkeypatch):
    home = _managed_home(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    agent = SimpleNamespace(_session_title_hint="Bot Chat", _bot_mode_manager=False)
    config = home / "config.yaml"
    config.write_text("model: {supports_vision: false}", encoding="utf-8")
    stored = epoch_line(home, manager=False)
    assert not _bot_chat_prompt_stale(agent, stored)

    config.write_text("model: {supports_vision: true}", encoding="utf-8")
    changed = _bot_chat_prompt_stale(agent, stored)
    legacy = _bot_chat_prompt_stale(agent, "A saved prompt without a capability stamp.")
    assert (changed, legacy) == (True, True)
    assert not _bot_chat_prompt_stale(agent, epoch_line(home, manager=False))
