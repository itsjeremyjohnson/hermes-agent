"""Progress-line final detector: whether a short text stop after tool work reads as
a progress/next-action line rather than the result.

Split out of ``agent/agent_runtime_helpers.py`` (code-health size ratchet); a leaf module, read by
``agent.turn_final_response``.
"""

from __future__ import annotations

import re
from typing import Optional

_PROGRESS_LINE_MAX_CHARS = 240
_PROGRESS_SENTENCE_END_RE = re.compile(r"[.!…]+(?=\s)|\n+")
_PROGRESS_CLAUSE_SPLIT_RE = re.compile(r"\s[—–-]\s|\s*[—;]\s*")
_PROGRESS_GERUND_LEAD_RE = re.compile(
    r"^(?:(?:now|next|and)[,:]?\s+)?(?P<word>(?:re-)?[a-z]{2,}ing)\b(?:\s+(?P<after>[a-z]+))?",
)
_PROGRESS_NOT_GERUNDS = frozenset({
    "nothing", "something", "anything", "everything", "pending", "remaining", "outstanding",
    "missing", "during", "including", "according", "regarding", "following", "morning", "evening",
    "string", "thing", "spring", "bring", "ceiling", "warning",
    # A wait on someone else is a terminal state, not work in progress ("Awaiting review.").
    "waiting", "awaiting",
})
_PROGRESS_FINISHED_WORDS = frozenset({
    "is", "was", "are", "were", "has", "had", "complete", "completed", "done", "finished",
    "passed", "failed", "succeeded", "works", "worked", "showed", "shows", "confirmed", "ok",
})
_PROGRESS_THEN_I_RE = re.compile(
    r"(?:^|[\s,—–;])then\s+i(?:\s+will|['’]ll)?\s+(?P<verb>[a-z]+)\b"
)
_PROGRESS_IRREGULAR_PAST = frozenset({
    "built", "ran", "reran", "wrote", "made", "sent", "found", "got", "did", "took", "put", "kept",
    "left", "began", "saw", "gave", "told", "brought", "caught", "thought", "chose", "drew", "fed",
    "written", "done",
})


def _finished(word: Optional[str]) -> bool:
    """Whether ``word`` reports finished work ("enabled", "written", "complete").

    One test for all three rules that look for one: the gerund lead ("Logging enabled."), the
    "then I" verb ("then I reran the suite") and the step label ("Task #5: comment posted")."""
    return bool(word) and (
        word in _PROGRESS_FINISHED_WORDS or word.endswith("ed") or word in _PROGRESS_IRREGULAR_PAST
    )


_PROGRESS_STEP_LABEL_RE = re.compile(r"^(?:task|step|item|part|phase|stage)\s*#?\d+\s*:\s*\S")
_PROGRESS_UP_NEXT_RE = re.compile(r"\b(?:up next|next up|(?:is|are) next)\b")
_PROGRESS_MID_STAGE_RE = re.compile(r"^mid-(?P<stage>[a-z]+)\b")
_PROGRESS_MID_ADJECTIVES = frozenset({
    "size", "sized", "range", "level", "tier", "grade", "term", "point", "way", "century", "season",
    "market", "day", "week", "month", "year", "morning", "afternoon", "evening", "night",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
})
_PROGRESS_STEP_STATUS_RE = re.compile(
    r"^(?:step|task|item|part|phase|stage)\s*#?(?P<n>\d{1,2})(?!\d)"
    r"(?:\s*/\s*(?P<of>\d+)|\s+of\s+(?P<of_words>\d+))?"
    r"\s*(?::|[—–]|-(?=\s))?\s*(?:is\s+)?"
    r"(?:done|complete|completed|finished|captured|saved|written|recorded)"
    r"\s*(?P<sep>[—–(,;:]|-\s)\s*(?P<detail>\S.*)"
)
_PROGRESS_LAST_STEP_RE = re.compile(r"^(?:last|final)\s+step\s*\)")
_PROGRESS_STEPS_LEFT_RE = re.compile(r"^[1-9]\d?\s+(?:more\s+)?steps?\s+(?:left|remaining|to\s+go)$")


def _closing_deliverable(status: re.Match) -> bool:
    """Whether a rule-6 step status is the final step (rule 6's two-form exception)."""
    total = status.group("of") or status.group("of_words")
    if total is not None and int(total) == int(status.group("n")):
        return True
    detail = status.group("detail")
    if status.group("sep") != "(":
        if not detail.startswith("("):
            return False
        detail = detail[1:].lstrip()
    return bool(_PROGRESS_LAST_STEP_RE.match(detail))


def looks_like_progress_line(text: str) -> bool:
    """Whether a short text stop reads as a progress/next-action line rather than the result.

    Callers gate it on real tool work this turn: without tool results a short line is an answer.
    """
    t = (text or "").strip()
    if not t or len(t) > _PROGRESS_LINE_MAX_CHARS or "?" in t:
        return False
    t = t.lower().rstrip(".!… ")
    sentence = _PROGRESS_SENTENCE_END_RE.split(t)[-1].strip()
    if not sentence:
        return False
    clause = _PROGRESS_CLAUSE_SPLIT_RE.split(sentence)[-1].strip()
    lead = _PROGRESS_GERUND_LEAD_RE.match(clause)
    if (
        lead
        and lead.group("word") not in _PROGRESS_NOT_GERUNDS
        and not _finished(lead.group("after"))
    ):
        return True
    then_i = _PROGRESS_THEN_I_RE.search(sentence)
    if then_i and not _finished(then_i.group("verb")):
        return True
    if _PROGRESS_STEP_LABEL_RE.match(sentence) and not any(
        _finished(word) for word in re.findall(r"[a-z]+", sentence)
    ):
        return True
    mid = _PROGRESS_MID_STAGE_RE.match(clause)
    if mid and mid.group("stage") not in _PROGRESS_MID_ADJECTIVES:
        return True
    status = _PROGRESS_STEP_STATUS_RE.match(sentence)
    if status and not _closing_deliverable(status):
        return True
    if _PROGRESS_STEPS_LEFT_RE.match(clause):
        return True
    return bool(_PROGRESS_UP_NEXT_RE.search(sentence))
