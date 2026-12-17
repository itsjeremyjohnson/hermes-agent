from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.agent_runtime_helpers_progress import looks_like_progress_line
from agent.conversation_loop import _PROGRESS_LINE_FINAL_NUDGE

OBSERVED = [
    "Checking the sample documents now.",
    "Reading the next input now.",
    "Building the candidate now.",
    "Reviewing the generated table now.",
    "Writing the finished summary of the sample report and validating its output against the supplied records now.",
    "Gathering the remaining files now.",
]
DELIVERABLE = "Report complete. Three records matched, two were excluded. No unresolved entries."

@pytest.fixture()
def loop_agent():
    """AIAgent on a chat_completions route with one real tool and a mocked client (mirrors
    test_degenerate_final_recovery). ``intent_ack_continuation`` is left at its default, which is
    off on this route.
    """
    from run_agent import AIAgent
    from tests.agent.test_run_agent import _make_tool_defs
    with (
        patch("model_tools.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.tool_delay = 0
        agent.compression_enabled = False
        agent.save_trajectories = False
        return agent


REQUEST = "Count the paper samples and write REPORT.md."


def _run(agent, stages, conversation_history=None, tool_output="ok"):
    agent.client.chat.completions.create.side_effect = stages
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("model_tools.handle_function_call", return_value=tool_output),
    ):
        return agent.run_conversation(REQUEST, conversation_history=conversation_history)


def _tool_round(*call_ids):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call
    return _mock_response(
        content="", finish_reason="tool_calls",
        tool_calls=[
            _mock_tool_call(name="web_search", arguments=json.dumps({"q": call_id}), call_id=call_id)
            for call_id in call_ids
        ],
    )


def _final(text):
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(content=text, finish_reason="stop")


def _user_rows_sent(agent, call_index):
    kwargs = agent.client.chat.completions.create.call_args_list[call_index].kwargs
    return [m["content"] for m in kwargs["messages"] if m.get("role") == "user"]


class TestProgressLineAfterToolWork:
    def test_progress_line_after_tool_work_reprompts_and_the_answer_is_delivered(self, loop_agent):
        line = OBSERVED[4]
        result = _run(loop_agent, [_tool_round("call_1"), _final(line), _final(DELIVERABLE)])

        assert loop_agent.client.chat.completions.create.call_count == 3
        assert _user_rows_sent(loop_agent, 2)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == DELIVERABLE
        assert "progress_line_final" not in result
        contents = [m.get("content") for m in result["messages"]]
        assert contents.index(line) + 1 == contents.index(_PROGRESS_LINE_FINAL_NUDGE)

    def test_third_progress_line_after_tool_work_ends_the_turn_flagged(self, loop_agent):
        result = _run(loop_agent, [
            _tool_round("call_1"), _final(OBSERVED[0]),
            _tool_round("call_2"), _final(OBSERVED[1]),
            _tool_round("call_3"), _final(OBSERVED[5]),
        ])

        assert loop_agent.client.chat.completions.create.call_count == 6
        assert _user_rows_sent(loop_agent, 2)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert _user_rows_sent(loop_agent, 4)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == OBSERVED[5]
        assert result["progress_line_final"] == 2

    @pytest.mark.parametrize("follow_up", [OBSERVED[2], "Building the candidate now."], ids=["repeat", "new-line"])
    def test_progress_lines_without_tool_call_after_the_nudge_get_both_prompts_then_the_flag(
        self, loop_agent, follow_up,
    ):
        """Tool work counts over the whole turn: a re-prompted model that answers with a progress
        line and no tool call, whether a verbatim repeat or a new line, gets the second
        continuation, and the third line is delivered (a real answer is never lost) and flagged.
        A false positive therefore costs two extra calls and ends with the notice."""
        result = _run(loop_agent, [
            _tool_round("call_1"), _final(OBSERVED[2]), _final(follow_up), _final(follow_up),
        ])

        assert loop_agent.client.chat.completions.create.call_count == 4
        assert _user_rows_sent(loop_agent, 2)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert _user_rows_sent(loop_agent, 3)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == follow_up
        assert result["progress_line_final"] == 2

    def test_plugin_transform_that_delivers_the_answer_clears_the_flag(self, loop_agent, monkeypatch):
        """The flag is checked on the delivered text, after ``transform_llm_output``."""
        def invoke_hook(hook_name, **kwargs):
            if hook_name == "transform_llm_output" and looks_like_progress_line(kwargs["response_text"]):
                return [DELIVERABLE]
            return []
        monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", invoke_hook)
        line = OBSERVED[4]
        result = _run(loop_agent, [_tool_round("call_1"), _final(line), _final(line), _final(line)])

        assert loop_agent.client.chat.completions.create.call_count == 4
        assert result["final_response"] == DELIVERABLE
        assert "progress_line_final" not in result

    def test_compaction_between_the_nudge_and_the_next_progress_line_keeps_the_request(self, loop_agent):
        """Compaction runs after the nudge, before the next call. The real compressor treats the
        nudge as scaffolding, so the request stays the protected user turn and the turn's anchor,
        the tool work before the nudge still counts, and the next progress line is re-prompted.
        Only ``_compress_context``'s session/lock wrapper is replaced, by a direct call to the
        real ``ContextCompressor.compress``."""
        from agent.context_compressor import ContextCompressor, user_originated_turn_view
        from agent.turn_context import reanchor_current_turn_user_idx

        compressor = loop_agent.context_compressor
        compressor.protect_first_n, compressor.protect_last_n, compressor.tail_token_budget = 0, 2, 400
        compacted = []

        def _after_nudge(*_args, **_kwargs):
            session = getattr(loop_agent, "_session_messages", None) or [{}]
            return not compacted and session[-1].get("content") == _PROGRESS_LINE_FINAL_NUDGE

        def _compress(messages, system_message, **kwargs):
            out = compressor.compress(messages, current_tokens=kwargs.get("approx_tokens"))
            compacted.append([dict(m) for m in out])  # the loop keeps appending to ``out``
            return out, system_message

        loop_agent.compression_enabled = True
        history = [
            {"role": "user", "content": "Earlier: list the open TODOs."},
            {"role": "assistant", "content": "Three TODOs open: paper, glue, scissors."},
        ]
        with (
            patch.object(compressor, "should_compress", side_effect=_after_nudge),
            patch.object(ContextCompressor, "_generate_summary", return_value="## Goal\nEarlier TODO review."),
            patch.object(loop_agent, "_compress_context", side_effect=_compress),
        ):
            result = _run(loop_agent, [
                *(_tool_round(f"call_{n}") for n in range(1, 5)), _final(OBSERVED[4]),
                _final("Writing REPORT.md now."), _final(DELIVERABLE),
            ], conversation_history=history, tool_output="x" * 400)

        assert len(compacted) == 1
        anchor = reanchor_current_turn_user_idx(compacted[0], REQUEST)
        assert user_originated_turn_view(compacted[0][anchor])["content"] == REQUEST
        assert compacted[0][-1]["content"] == _PROGRESS_LINE_FINAL_NUDGE
        assert loop_agent.client.chat.completions.create.call_count == 7
        assert _user_rows_sent(loop_agent, 6)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == DELIVERABLE

    def test_compaction_that_keeps_no_tool_row_of_the_turn_still_continues_then_flags(self, loop_agent):
        """Round 3's residual case: an 80-token tail keeps none of this turn's tool rows, so no
        scan of ``messages`` can see the turn's tool work. The tool rounds counted it as they
        ran, so the next progress line is still re-prompted and the third is flagged. Only
        ``_compress_context``'s session/lock wrapper is replaced, by a direct call to the real
        ``ContextCompressor.compress``."""
        from agent.context_compressor import ContextCompressor

        compressor = loop_agent.context_compressor
        compressor.protect_first_n, compressor.protect_last_n, compressor.tail_token_budget = 0, 2, 80
        compacted = []

        def _after_nudge(*_args, **_kwargs):
            session = getattr(loop_agent, "_session_messages", None) or [{}]
            return not compacted and session[-1].get("content") == _PROGRESS_LINE_FINAL_NUDGE

        def _compress(messages, system_message, **kwargs):
            out = compressor.compress(messages, current_tokens=kwargs.get("approx_tokens"))
            compacted.append([dict(m) for m in out])  # the loop keeps appending to ``out``
            return out, system_message

        loop_agent.compression_enabled = True
        history = [
            {"role": "user", "content": "Earlier: list the open TODOs."},
            {"role": "assistant", "content": "Three TODOs open: paper, glue, scissors."},
        ]
        with (
            patch.object(compressor, "should_compress", side_effect=_after_nudge),
            patch.object(ContextCompressor, "_generate_summary", return_value="## Goal\nEarlier TODO review."),
            patch.object(loop_agent, "_compress_context", side_effect=_compress),
        ):
            result = _run(loop_agent, [
                *(_tool_round(f"call_{n}") for n in range(1, 5)), _final(OBSERVED[4]),
                _final("Writing REPORT.md now."), _final("Writing REPORT.md now."),
            ], conversation_history=history, tool_output="x" * 400)

        assert len(compacted) == 1
        assert [m for m in compacted[0] if m.get("role") == "tool"] == []
        # The summary is folded into the one surviving user row, the nudge.
        assert compacted[0][-1]["content"].endswith(_PROGRESS_LINE_FINAL_NUDGE)
        assert loop_agent.client.chat.completions.create.call_count == 7
        assert _user_rows_sent(loop_agent, 6)[-1] == _PROGRESS_LINE_FINAL_NUDGE
        assert result["final_response"] == "Writing REPORT.md now."
        assert result["progress_line_final"] == 2

    def test_parallel_calls_in_one_round_each_count(self, loop_agent, caplog):
        with caplog.at_level("WARNING", logger="agent.conversation_loop"):
            result = _run(loop_agent, [_tool_round("call_1", "call_2"), _final(OBSERVED[4]), _final(DELIVERABLE)])

        assert result["final_response"] == DELIVERABLE
        assert "ended the turn after 2 tool result(s) — re-prompting (1/2)" in caplog.text

    def test_progress_line_after_an_exhausted_budget_and_a_verification_nudge_is_flagged(
        self, loop_agent, monkeypatch,
    ):
        """Mirrors test_verification_continuation_budget: the progress budget runs out, the
        verify-on-stop gate appends its synthetic user row, and the model answers with another
        progress line and no tool call. That row sits inside the turn, so the tool work before it
        still counts and the line that finally ends the turn is flagged."""
        monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "1")
        verify_nudges = iter(["verify it"])
        with patch(
            "agent.verification_stop.build_verify_on_stop_nudge",
            side_effect=lambda **_kw: next(verify_nudges, None),
        ):
            result = _run(loop_agent, [
                _tool_round("call_1"), _final(OBSERVED[0]),
                _tool_round("call_2"), _final(OBSERVED[1]),
                _tool_round("call_3"), _final(OBSERVED[5]),  # budget spent: the gate re-prompts
                _final(OBSERVED[4]), _final(OBSERVED[4]), _final(OBSERVED[4]),
            ])

        assert result["final_response"] == OBSERVED[4]
        assert result.get("progress_line_final") == 2
        assert _user_rows_sent(loop_agent, 6)[-1] == "verify it"
        assert loop_agent.client.chat.completions.create.call_count == 9

    def test_progress_line_without_tool_work_is_a_plain_answer(self, loop_agent):
        result = _run(loop_agent, [_final(OBSERVED[4])])

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == OBSERVED[4]
        assert "progress_line_final" not in result

    def test_tool_work_in_a_prior_turn_does_not_count(self, loop_agent):
        """Two turns on one agent: the first does tool work and answers, the second does none and
        ends on a progress-shaped line, which is its plain answer (the count starts at 0 per turn)."""
        first = _run(loop_agent, [_tool_round("old_1"), _final(DELIVERABLE)])
        assert first["final_response"] == DELIVERABLE
        assert any(m.get("role") == "tool" for m in first["messages"])
        loop_agent.client.chat.completions.create.reset_mock()

        result = _run(loop_agent, [_final(OBSERVED[4])], conversation_history=first["messages"])

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == OBSERVED[4]
        assert "progress_line_final" not in result

    def test_stall_guards_off_disables_the_guard(self, loop_agent):
        loop_agent._stall_guards = False
        result = _run(loop_agent, [_tool_round("call_1"), _final(OBSERVED[4])])

        assert loop_agent.client.chat.completions.create.call_count == 2
        assert result["final_response"] == OBSERVED[4]
        assert "progress_line_final" not in result


class TestTurnStart:
    def test_progress_nudge_is_compression_scaffolding(self):
        from agent.context_compressor import ContextCompressor
        nudge = {"role": "user", "content": _PROGRESS_LINE_FINAL_NUDGE}
        assert ContextCompressor._is_synthetic_compression_user_turn(nudge) is True
        assert ContextCompressor._transcript_has_real_user_turn([nudge]) is False

    def test_the_nudge_never_authorizes_a_gated_step(self):
        assert "If you are waiting on the user, or that message WAS your complete answer, send it " \
            "again exactly as before." in _PROGRESS_LINE_FINAL_NUDGE
        assert _PROGRESS_LINE_FINAL_NUDGE.endswith("Do not take any step that needs approval.]")
        assert _PROGRESS_LINE_FINAL_NUDGE.startswith("[System: ")


class TestLooksLikeProgressLine:
    @pytest.mark.parametrize("text", OBSERVED)
    def test_observed_progress_lines(self, text):
        assert looks_like_progress_line(text)

    @pytest.mark.parametrize("text", [
        DELIVERABLE,
        "Done. REPORT.md written to /x/REPORT.md (500 bytes).",
        "42",
        "Yes.",
        "Should I send the draft to the editor now, or hold it until Monday?",
        "Checking " + "the records " * 30 + "now.",  # past the 240-char bound
        "Testing complete: 12 passed, 0 failed.",
        "Reading is a skill.",
        "Ran lint, then tests.",
        "I fixed the parser, then I reran the suite.",
        "Step 3: done.",
        "Nothing pending.",
        "Tests pass, confirming the fix.",
        "Write #4 done.",
        "Mid-range plan chosen.",
        "Report sent — mid-November review booked.",
        "Waiting on your go-ahead before sending the draft to the client.",
        "Awaiting review.",
        "Done — logging enabled.",
        "Caching disabled for this route.",
        "Write #4 done. Task #5: comment posted and due date updated.",
        "",
    ])
    def test_answers_are_not_progress_lines(self, text):
        assert not looks_like_progress_line(text)
