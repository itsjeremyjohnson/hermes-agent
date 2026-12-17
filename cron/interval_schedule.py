"""Opt-in elapsed interval timing and durable manual occurrence ownership.

The anchor is an integer UTC epoch millisecond, never a wall-clock phase. A normal
completed run uses its durable execution start; missed starts use the future lattice.
"""
from datetime import datetime, timedelta, UTC
from decimal import Decimal, InvalidOperation

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def validate(schedule):
    """Validate only opted-in schedules; absent anchors preserve legacy semantics."""
    if not isinstance(schedule, dict) or "anchor_ms" not in schedule:
        return None
    anchor = schedule["anchor_ms"]
    if schedule.get("kind") != "interval" or type(anchor) is not int or not 0 <= anchor < 253402300800000:
        raise ValueError("schedule.anchor_ms must be a nonnegative epoch millisecond within datetime range, for intervals only.")
    try:
        raw = schedule.get("minutes")
        if type(raw) not in (int, float):
            raise ValueError
        period = Decimal(str(raw)) * 60000
        if not period.is_finite() or period <= 0 or period != period.to_integral_value():
            raise ValueError
        period = int(period)
        if anchor + period >= 253402300800000:
            raise ValueError
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Anchored interval minutes must yield a positive whole-millisecond period within datetime range.") from None
    return anchor, period


def _milliseconds(instant):
    delta = instant.astimezone(UTC) - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000


def next_run(schedule, now, started_at=None):
    """Start plus period when future, otherwise strictly later anchor lattice."""
    anchor, period = validate(schedule)
    current = _milliseconds(now)
    start = started_at
    start_ms = _milliseconds(start) if start is not None else None
    if start_ms is not None and anchor <= start_ms <= current and start_ms + period > current:
        following = start_ms + period
    else:
        following = anchor if anchor > current else anchor + ((current - anchor) // period + 1) * period
    return (_EPOCH + timedelta(milliseconds=following)).astimezone(now.tzinfo).isoformat()
