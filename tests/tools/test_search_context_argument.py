import json

import pytest

from tools.builtin.files.tool import search_tool


@pytest.mark.parametrize("context", ["several", 1.5, True, float("inf")])
def test_search_rejects_non_integer_context_with_actionable_error(tmp_path, context):
    result = json.loads(search_tool("plum", path=str(tmp_path), context=context))
    assert "context must be an integer number of lines" in result["error"]


def test_numeric_string_requests_one_line_on_each_side(tmp_path):
    (tmp_path / "colors.txt").write_text("red\nblue\nplum\nlime\ngold\n", encoding="utf-8")
    result = json.loads(search_tool("plum", path=str(tmp_path), context="1"))
    assert "error" not in result, result
    assert [hit["content"] for hit in result["matches"]] == ["blue", "plum", "lime"]


def test_numeric_arg_accepts_fractional_positive_numbers_but_not_zero_or_infinity():
    from tools.arg_coercion import ToolArgError, numeric_arg

    assert numeric_arg("1.25", "duration", integer=False, positive=True) == 1.25
    for invalid in (0, "inf"):
        with pytest.raises(ToolArgError, match="duration must be a positive number"):
            numeric_arg(invalid, "duration", integer=False, positive=True)
