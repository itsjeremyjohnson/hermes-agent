"""Manager instructions must allow the non-notifying transport's polling fallback."""
from tests.tools.test_bot_mode_dm import _FakeAgent, _managed_home
from bots import roster_probe as bot_mode_probe
from tools.message_agent_tool import ensure_message_agent_tool


def test_manager_schema_allows_waiting_when_receipt_requires_polling(tmp_path):
    home = _managed_home(tmp_path)
    manager = _FakeAgent(home)
    manager._bot_mode_manager = True
    bot_mode_probe._reset_cache_for_tests()
    try:
        assert ensure_message_agent_tool(manager)
        description = manager.tools[0]["function"]["description"]
        assert 'unless the ack returns reply_delivery="poll"' in description
        assert 'follow its process(action="wait") instruction' in description
    finally:
        bot_mode_probe._reset_cache_for_tests()
