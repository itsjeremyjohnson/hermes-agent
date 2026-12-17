from __future__ import annotations

import pytest

from agent.agent_runtime_helpers_progress import looks_like_progress_line
from agent.conversation_loop import _PROGRESS_LINE_FINAL_NUDGE
from tests.agent import test_progress_line_final as _plf
from tests.agent.test_progress_line_final import DELIVERABLE, _final, _run, _tool_round, _user_rows_sent

loop_agent = _plf.loop_agent
STEP_LINE = "Step 2 done — 300 bytes written."
FINAL_STEP_LINE = "Step 3 done (final step) — 600 bytes."
VERDICTS = [(STEP_LINE, True, "midway"), (FINAL_STEP_LINE, False, "complete")]
ANSWERS = {"report": DELIVERABLE, "result": "The output contains 4 rows."}


class TestStepStatusDetector:
    @pytest.mark.parametrize(
        ("text", "expected", "source"), VERDICTS, ids=[f"row{i}" for i in range(1, len(VERDICTS) + 1)]
    )
    def test_verdict(self, text, expected, source):
        assert looks_like_progress_line(text) is expected, source

    @pytest.mark.parametrize("text", list(ANSWERS.values()), ids=list(ANSWERS))
    def test_final_answers_are_not_progress(self, text):
        assert looks_like_progress_line(text) is False


class TestStepStatusAfterToolWork:
    def test_step_status_final_after_tool_work_reprompts_and_the_answer_is_delivered(self, loop_agent):
        result = _run(loop_agent, [_tool_round("call_1"), _final(STEP_LINE), _final(DELIVERABLE)])

        assert loop_agent.client.chat.completions.create.call_count == 3
        assert _user_rows_sent(loop_agent, 2)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == DELIVERABLE
        assert "progress_line_final" not in result

    def test_third_step_status_final_ends_the_turn_flagged(self, loop_agent):
        result = _run(loop_agent, [
            _tool_round("call_1"), _final(STEP_LINE),
            _tool_round("call_2"), _final(STEP_LINE),
            _tool_round("call_3"), _final(STEP_LINE),
        ])

        assert loop_agent.client.chat.completions.create.call_count == 6
        assert _user_rows_sent(loop_agent, 2)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert _user_rows_sent(loop_agent, 4)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == STEP_LINE
        assert result["progress_line_final"] == 2

    def test_closing_step_final_after_tool_work_is_the_answer(self, loop_agent):
        result = _run(loop_agent, [_tool_round("call_1"), _final(FINAL_STEP_LINE)])

        assert loop_agent.client.chat.completions.create.call_count == 2
        assert result["final_response"] == FINAL_STEP_LINE
        assert "progress_line_final" not in result
