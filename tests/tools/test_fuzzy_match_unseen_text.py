"""A similar span cannot replace a sentence the caller never saw."""

import hashlib
import json
from types import SimpleNamespace

from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.builtin.files.v4a import apply_v4a_operations, parse_v4a_patch

LIST_LINE = "Arrange the tiles from light to dark."
LOST = "Violet tiles belong in the triangular tray."
SEQUENCE_LINE = " ".join([
    "Choose the paper first. Append a label to every swatch.",
    *(f"Sample {i} shows a circle with {i} thin rings on a square of linen." for i in range(1, 12)),
    LOST,
    *(f"Drawing {i} shows a kite with {i} white dots on a circle of card." for i in range(12, 23)),
    "The gold star appears exactly once.",
])
CONTENT = f"# Colours\n\n{LIST_LINE}\n\n{SEQUENCE_LINE}\n\nStore the tiles in a box.\n"
RECALLED = SEQUENCE_LINE.replace(" " + LOST, "", 1)
RULE = " Keep the blue swatches separate."


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _changed_lines(before, after):
    a, b = before.split("\n"), after.split("\n")
    assert len(a) == len(b)
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


class TestMissingSentenceIsRefused:
    def test_recalled_paragraph_missing_a_sentence(self):
        assert len(SEQUENCE_LINE.encode()) > 1024
        assert LOST in SEQUENCE_LINE and RECALLED not in CONTENT
        before = _sha(CONTENT)
        new, count, strategy, err = fuzzy_find_and_replace(CONTENT, RECALLED, RECALLED + RULE)
        assert (count, strategy) == (0, None)
        assert _sha(new) == before
        assert "L5 (via the 'context_aware' strategy)" in err
        assert "'Violet tiles belong in the triangular tray." in err
        assert "where old_string has '(nothing)'" in err
        assert "short old_string copied exactly" in err

    def test_old_string_with_extra_words_is_refused(self):
        """Text the file lacks (a hallucinated clause) is refused too, not inserted."""
        old = SEQUENCE_LINE.replace("first. Append", "first and log it. Append", 1)
        new, count, _strategy, err = fuzzy_find_and_replace(CONTENT, old, old + RULE)
        assert count == 0
        assert "'first.' where old_string has 'first and log it.'" in err
        assert new == CONTENT

    def test_whitespace_and_typography_do_not_hide_the_missing_sentence(self):
        content = CONTENT.replace("Choose", "Guide — Choose")
        old = RECALLED.replace("Choose", "Guide -- Choose")
        new, count, _, error = fuzzy_find_and_replace(content, old, old + RULE)
        assert count == 0
        assert new == content
        assert LOST in error

    def test_merged_words_are_refused(self):
        """Whitespace drift is ignored only within a token boundary: "foo bar" -> "foobar"
        changes the literal, so the similarity match must not apply."""
        content = 'value = "foo bar"\n'
        new, count, _strategy, err = fuzzy_find_and_replace(
            content, 'value = "foobar"', 'value = "foobar!"')
        assert count == 0
        assert "The file has '\"foo bar\"' where old_string has '\"foobar\"'" in err
        assert new.encode() == content.encode()

    def test_word_moved_across_a_line_break_is_refused(self):
        """Keys that differ only in where a line breaks still yield a diagnostic."""
        first = "the quick brown fox jumps over the lazy dog again and"
        second = "again the slow cat sleeps under the warm blanket today"
        content = f"{first}\n{second}\n"
        new, count, _strategy, err = fuzzy_find_and_replace(
            content, f"{first} again\n{second[6:]}", "X")
        assert count == 0
        assert "where old_string has 'again'" in err
        assert new == content


class TestExactAnchorsStillApply:
    def test_short_exact_anchor(self):
        anchor = "Arrange the tiles from light to dark."
        new, count, strategy, err = fuzzy_find_and_replace(CONTENT, anchor, "X. " + anchor)
        assert (count, strategy, err) == (1, "exact", None)
        assert _changed_lines(CONTENT, new) == [2]
        assert new.split("\n")[2] == "X. " + LIST_LINE

    def test_short_exact_anchor_keeps_the_sentence(self):
        anchor = "gold star appears exactly once."
        new, count, strategy, err = fuzzy_find_and_replace(CONTENT, anchor, anchor + RULE)
        assert (count, strategy, err) == (1, "exact", None)
        assert LOST in new
        assert new == CONTENT.replace(anchor, anchor + RULE)


class TestNormalizingMatchesStillApply:
    def test_trailing_whitespace_drift(self):
        content = "alpha  \nbeta\t\ngamma\n"
        new, count, strategy, err = fuzzy_find_and_replace(content, "alpha\nbeta", "alpha\nBETA")
        assert (count, strategy, err) == (1, "line_trimmed", None)
        assert new == "alpha\nBETA\ngamma\n"

    def test_unicode_and_inner_whitespace_drift_through_similarity(self):
        """Mixed drift no precise strategy handles reaches context_aware and still applies:
        the span differs from old_string only in an em dash, a doubled space, indentation
        and trailing whitespace."""
        content = "intro\n    keep \u2014 this  line \t\n    next line here\n"
        old = "keep -- this line\nnext line here"
        new, count, strategy, err = fuzzy_find_and_replace(content, old, "kept\nnext line here")
        assert (count, strategy, err) == (1, "context_aware", None)
        assert new == "intro\n    kept\n    next line here\n"


class _FakeFileOps:
    def __init__(self, files):
        self.files = dict(files)
        self.writes = []

    def read_file_raw(self, path):
        return SimpleNamespace(content=self.files[path], error=None)

    def write_file(self, path, content):
        self.writes.append(path)
        self.files[path] = content
        return SimpleNamespace(error=None)


class TestV4AHunkRefusedAtValidate:
    def test_hunk_is_refused_without_a_write(self):
        patch = ("*** Begin Patch\n*** Update File: SKILL.md\n@@ Colours @@\n"
                 f"-{RECALLED}\n+{RECALLED}{RULE}\n*** End Patch")
        ops, perr = parse_v4a_patch(patch)
        assert perr is None
        file_ops = _FakeFileOps({"SKILL.md": CONTENT})
        result = apply_v4a_operations(ops, file_ops)
        assert result.success is False
        assert result.error.startswith("Patch validation failed (no files were modified)")
        assert "'context_aware' strategy" in result.error
        assert file_ops.writes == []
        assert _sha(file_ops.files["SKILL.md"]) == _sha(CONTENT)


class TestSkillManagePatchRefused:
    def test_through_skill_manage_leaves_skill_byte_identical(self, tmp_path, monkeypatch):
        from tools.calls import handle_function_call
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        skill = tmp_path / ".hermes" / "skills" / "paper-colours" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("---\nname: paper-colours\ndescription: Sort paper tiles.\n---\n\n" + CONTENT)
        before = _sha(skill.read_text())
        result = json.loads(handle_function_call("skill_manage", {
            "action": "patch", "name": "paper-colours", "old_string": RECALLED, "new_string": RECALLED + RULE,
        }, task_id="unseen-text"))
        assert result["success"] is False
        assert "'context_aware' strategy" in result["error"]
        assert _sha(skill.read_text()) == before
