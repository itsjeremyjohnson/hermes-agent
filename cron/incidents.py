"""Durable cron failure incidents with signature dedup and ack.

The executions ledger records every attempt; this module groups the *failures* into incidents keyed
by ``(job_id, error signature)`` so the same job failing with the same error does not re-ping the
operator every run once acknowledged. Lifecycle: ``detected`` → ``alerted`` → ``closed``. The same
job + same normalized error resolves to the SAME incident id, so a closed incident stays closed
until the error text changes and mints a new one. ``alerted`` means a failure ping actually reached
the operator (``alerted_at`` = when the latest one did; the scheduler withholds repeats until
``cron.failure_repeat_alert_hours`` have passed). ``undelivered_at`` means the latest failure ping
provably did not arrive (send error, or a deferred Bot Chat notice that ended ``ambiguous``); a
recovery that resolves such an incident sends one "never delivered" digest instead of closing it
silently. Incidents share ``cron/executions.db`` with ``cron.executions`` (one ledger file).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from cron import executions as _executions
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

# Optional test override (mirrors ``cron.executions.EXECUTIONS_FILE``).
EXECUTIONS_FILE: Optional[Path] = None

# ``resolved``: the job ran OK after the failure (auto); ``closed``: the operator acked the signature
# and wants it silent. Only ``closed`` is terminal; a repeat of a resolved error re-opens it.
INCIDENT_STATES = ("detected", "alerted", "resolved", "closed")
_FAILURE_TYPE_ORDER = (
    ("rate_limit", (r"\b429\b", "rate limit", "usage limit", "quota")),
    ("timeout", ("timeout", "timed out")),
    ("auth", (r"\b401\b", "unauthorized", "authentication", "auth")),
    ("delivery", ("delivery", "deliver", "delivering")),
    ("config", ("config", "configuration", "validation")),
    ("script", ("script", "no_agent")),
    ("agent", ("agent", "model", "provider", "inference")),
)
MAX_ERROR_CHARS = 500
_MAX_SIGNATURE_ERROR_CHARS = 200
# Measured durations ("idle for 603s", "retry in 12.5 seconds") differ run to run for the same
# failure, so they are masked out of the signature. Status codes and other numbers still count.
_DURATION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?)\b"
)

_lock = threading.RLock()


def _db_path() -> Path:
    """Shared cron DB path. The ``cron.executions`` override wins when installed so redirecting the
    executions ledger also redirects the incident table (they must stay in the SAME database); then
    this module's own override, then the canonical profile home."""
    for override in (_executions.EXECUTIONS_FILE, EXECUTIONS_FILE):
        if override is not None:
            return Path(override)
    return get_hermes_home().resolve() / "cron" / "executions.db"


def _connect() -> sqlite3.Connection:
    # Late imports: a scheduler daemon that outlives an on-disk upgrade already has the OLD
    # ``hermes_cli.sqlite_util`` / ``cron.jobs`` cached, so new names must be resolved at call time,
    # not at import time (the guarantee cron/ledger.py used to carry, see e24c8499).
    from cron.jobs import _ensure_cron_dir
    from hermes_cli.sqlite_util import open_db

    path = _db_path()
    _ensure_cron_dir(path.parent)
    return open_db(path, db_label="cron/executions.db", synchronous_full=True, initialize=_initialize_schema)


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    conn.execute(
        """CREATE TABLE IF NOT EXISTS cron_incidents (
             id            TEXT PRIMARY KEY,
             job_id        TEXT NOT NULL,
             error_sig     TEXT NOT NULL,
             state         TEXT NOT NULL,
             failure_type  TEXT NOT NULL DEFAULT 'unknown',
             first_seen_at TEXT NOT NULL,
             last_seen_at  TEXT NOT NULL,
             acked_at      TEXT,
             alerted_at    TEXT,
             closed_at     TEXT,
             error         TEXT NOT NULL,
             output_file   TEXT
           )"""
    )
    # Ledgers created before the alert-once gate lack ``alerted_at``; add it in place.
    add_column_if_missing(conn, "cron_incidents", "alerted_at", "alerted_at TEXT")
    add_column_if_missing(conn, "cron_incidents", "undelivered_at", "undelivered_at TEXT")
    add_column_if_missing(conn, "cron_incidents", "alert_attempt_id", "alert_attempt_id TEXT")
    add_column_if_missing(conn, "cron_incidents", "alert_outcome", "alert_outcome TEXT")
    conn.execute("""CREATE TABLE IF NOT EXISTS cron_incident_recoveries (
        id TEXT PRIMARY KEY, job_id TEXT NOT NULL, job_json TEXT NOT NULL, reports_json TEXT NOT NULL
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cron_incident_recoveries_job ON cron_incident_recoveries(job_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cron_incidents_job "
        "ON cron_incidents(job_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cron_incidents_state "
        "ON cron_incidents(state)"
    )


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    from hermes_cli.sqlite_util import transaction

    with _lock, transaction(_connect()) as conn:
        yield conn


def _normalize_error(error: str) -> str:
    """Strip whitespace and lowercase before signing (dedup normalization)."""
    return re.sub(r"\s+", " ", str(error or "")).strip().lower()


def _redact_error(error: str) -> str:
    """Redact secrets (best-effort; the scheduler path never fails on it) then bound the length."""
    text = str(error or "")
    try:
        from agent.redact import redact_sensitive_text

        text = redact_sensitive_text(text, force=True)  # persisted to disk: always scrub
    except Exception:
        pass
    return text[:MAX_ERROR_CHARS]


def _error_signature(job_id: str, error: str) -> str:
    """Dedup key: stable for same job + same normalized error prefix."""
    normalized = _DURATION_RE.sub("#s", _normalize_error(error))[:_MAX_SIGNATURE_ERROR_CHARS]
    return hashlib.sha256(job_id.encode() + normalized.encode()).hexdigest()[:12]


def _incident_id(job_id: str, error_sig: str) -> str:
    return f"{job_id[:6]}_{error_sig}"


def _classify_failure_type(error: str) -> str:
    """Classify a failure from error-text keywords; ``unknown`` is the default."""
    text = _normalize_error(error)
    if not text:
        return "unknown"
    for kind, patterns in _FAILURE_TYPE_ORDER:
        for pattern in patterns:
            if pattern.startswith("\\b") and pattern.endswith("\\b"):
                if re.search(pattern, text):
                    return kind
            elif pattern in text:
                return kind
    return "unknown"


def upsert_incident(
    job_id: str, error: str, *, job_name: Optional[str] = None, failure_type: Optional[str] = None,
    output_file: Optional[str] = None,
) -> tuple[str, bool]:
    """Record (or refresh) the incident for ``job_id`` + ``error``; returns ``(incident_id,
    is_new)``. An existing row for the signature refreshes
    ``last_seen_at``/``error``/``failure_type``/``output_file`` and keeps its state — a ``closed`` incident stays
    closed, while a ``resolved`` one (job recovered, then broke the same way again) re-opens as
    ``detected`` so the operator is alerted once more. A changed error text mints a new incident."""
    job_id = str(job_id or "")
    sig = _error_signature(job_id, error)
    stored_error = _redact_error(error)
    incident_id = _incident_id(job_id, sig)
    now = _hermes_now().isoformat()
    failure_type = failure_type or _classify_failure_type(error)
    output_file = str(output_file) if output_file is not None else None

    with _transaction() as conn:
        row = conn.execute(
            "SELECT id, state FROM cron_incidents WHERE id=?", (incident_id,)
        ).fetchone()
        if row is not None:
            reopen = row["state"] == "resolved"
            conn.execute(
                """UPDATE cron_incidents
                   SET last_seen_at=?, error=?, failure_type=?, output_file=?,
                       state=CASE WHEN state='resolved' THEN 'detected' ELSE state END,
                       alerted_at=CASE WHEN state='resolved' THEN NULL ELSE alerted_at END,
                       undelivered_at=CASE WHEN state='resolved' THEN NULL ELSE undelivered_at END,
                       alert_attempt_id=CASE WHEN state='resolved' THEN NULL ELSE alert_attempt_id END,
                       alert_outcome=CASE WHEN state='resolved' THEN NULL ELSE alert_outcome END,
                       closed_at=CASE WHEN state='resolved' THEN NULL ELSE closed_at END
                   WHERE id=?""",
                (now, stored_error, failure_type, output_file, incident_id),
            )
            return incident_id, reopen
        conn.execute(
            """INSERT INTO cron_incidents
               (id, job_id, error_sig, state, failure_type,
                first_seen_at, last_seen_at, error, output_file)
               VALUES (?, ?, ?, 'detected', ?, ?, ?, ?, ?)""",
            (incident_id, job_id, sig, failure_type, now, now,
             stored_error, output_file),
        )
        return incident_id, True


def set_incident_state(incident_id: str, state: str) -> bool:
    """Transition an incident's lifecycle state; return whether it changed. ``closed`` is terminal
    for that signature (re-open happens by a changed error minting a NEW incident). Unknown states
    are rejected (no-op, ``False``). ``alerted`` also stamps ``alerted_at`` — every time, so the
    cooldown reminder (see ``cron.scheduler._upsert_incident_for_failure``) restarts its window."""
    if state not in INCIDENT_STATES:
        return False
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        row = conn.execute(
            "SELECT state FROM cron_incidents WHERE id=?", (incident_id,)
        ).fetchone()
        if row is None or row["state"] == "closed":
            return False
        if state == "alerted":
            conn.execute(
                "UPDATE cron_incidents SET state='alerted', alerted_at=?, undelivered_at=NULL WHERE id=?",
                (now, incident_id),
            )
            return True
        if row["state"] == state:
            return False
        if state == "closed":
            conn.execute(
                """UPDATE cron_incidents
                   SET state='closed', closed_at=?, acked_at=?
                   WHERE id=? AND state != 'closed'""",
                (now, now, incident_id),
            )
        else:
            conn.execute(
                "UPDATE cron_incidents SET state=? WHERE id=?",
                (state, incident_id),
            )
        return True


def ack_incident(incident_id: str) -> bool:
    """Acknowledge (close) an incident; ``False`` when missing or already closed."""
    return set_incident_state(incident_id, "closed")


DELIVERY_FAILURE_TYPE = "delivery_failed"
"""``failure_type`` of a lane-keyed incident for a run whose result the platform refused
(``cron.delivery_outcome``). The run itself may have succeeded, so a successful run does not
resolve it; only a later clean send does (``resolve_delivery_incidents``)."""


_UNCONFIRMED = {"failed", "unknown", "unverified", "not_configured"}


def bind_alert_attempt(job_id: str, incident_id: str, attempt_id: str) -> None:
    """Identify the latest requested alert within an open incident occurrence."""
    with _transaction() as conn:
        conn.execute("""UPDATE cron_incidents SET alert_attempt_id=?, alert_outcome='pending'
            WHERE id=? AND job_id=? AND state IN ('detected','alerted')
              AND alert_attempt_id IS NOT ?""",
            (attempt_id, incident_id, job_id, attempt_id))


def settle_alert_attempt(job_id: str, incident_id: str, attempt_id: str, outcome: str) -> None:
    """Settle the exact request, including its old recovery snapshot if the job is healthy."""
    now = _hermes_now().isoformat()
    confirmed = outcome == "delivered"
    unconfirmed = outcome in _UNCONFIRMED
    with _transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""UPDATE cron_incidents SET alert_outcome=?,
            state=CASE WHEN ? AND state='detected' THEN 'alerted' ELSE state END,
            alerted_at=CASE WHEN ? THEN ? ELSE alerted_at END,
            undelivered_at=CASE WHEN ? THEN NULL WHEN ? THEN ? ELSE undelivered_at END
            WHERE id=? AND job_id=? AND alert_attempt_id=? AND alert_outcome='pending'
              AND state != 'closed'""",
            (outcome, confirmed, confirmed, now, confirmed, unconfirmed, now,
             incident_id, job_id, attempt_id))
        for row in conn.execute(
            "SELECT id,reports_json FROM cron_incident_recoveries WHERE job_id=?", (job_id,)
        ).fetchall():
            reports = json.loads(row["reports_json"])
            for report in reports:
                if report["id"] == incident_id and report["pending"] == attempt_id:
                    report["pending"] = None
                    report["unconfirmed"] = unconfirmed or (report["unconfirmed"] and not confirmed)
                    conn.execute("UPDATE cron_incident_recoveries SET reports_json=? WHERE id=?",
                                 (json.dumps(reports), row["id"]))
                    break


def stage_incident_recovery(job: dict) -> None:
    """Save the outcome obligations and close the source incidents in one transaction.

    Delivery incidents stay open, as in ``close_incidents_for_recovered_job``: only a later
    clean send resolves them."""
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("""SELECT * FROM cron_incidents
            WHERE job_id=? AND state IN ('detected','alerted') AND failure_type != ? AND
              (undelivered_at IS NOT NULL OR alert_outcome='pending')
            ORDER BY first_seen_at, id""", (job["id"], DELIVERY_FAILURE_TYPE)).fetchall()
        if rows:
            reports = [{
                "id": row["id"], "last_seen_at": row["last_seen_at"], "error": row["error"],
                "pending": row["alert_attempt_id"] if row["alert_outcome"] == "pending" else None,
                "unconfirmed": row["undelivered_at"] is not None,
            } for row in rows]
            conn.execute("INSERT INTO cron_incident_recoveries VALUES (?,?,?,?)",
                         ("cron-recovery:" + uuid.uuid4().hex, job["id"], json.dumps(job), json.dumps(reports)))
        conn.execute("""UPDATE cron_incidents SET state='resolved', closed_at=?
            WHERE job_id=? AND state IN ('detected','alerted') AND failure_type != ?""",
                     (now, job["id"], DELIVERY_FAILURE_TYPE))


def pending_alert_attempts() -> set[tuple[str, str, str]]:
    """Read current and recovered obligations, each tied to one durable execution."""
    if not _db_path().is_file():
        return set()
    with _transaction() as conn:
        pending = {tuple(row) for row in conn.execute("""SELECT job_id,id,alert_attempt_id
            FROM cron_incidents WHERE alert_outcome='pending' AND state != 'closed'""")}
        for row in conn.execute("SELECT job_id,reports_json FROM cron_incident_recoveries"):
            pending.update((row["job_id"], report["id"], report["pending"])
                           for report in json.loads(row["reports_json"]) if report["pending"])
        return pending


def ready_recovery_digests() -> list[tuple[str, dict, list[dict]]]:
    """Return recovery snapshots whose earlier alerts all have a disposition."""
    if not _db_path().is_file():
        return []
    ready = []
    with _transaction() as conn:
        for row in conn.execute("SELECT id,job_json,reports_json FROM cron_incident_recoveries"):
            reports = json.loads(row["reports_json"])
            if not any(report["pending"] for report in reports):
                ready.append((row["id"], json.loads(row["job_json"]), reports))
    return ready


def acknowledge_recovery_digest(recovery_id: str) -> None:
    with _transaction() as conn:
        conn.execute("DELETE FROM cron_incident_recoveries WHERE id=?", (recovery_id,))


def close_incidents_for_recovered_job(job_id: str) -> int:
    """Mark every open incident for ``job_id`` ``resolved`` after a successful run; returns how many.
    Without this the ledger only ever grows: a one-off failure (a config drift skip, a provider
    outage) stayed ``detected``/``alerted`` forever after the job recovered, so ``hermes cron
    incidents`` showed dozens of "open" incidents for jobs that had been green for weeks (32 of 32 on
    one install). ``resolved`` is distinct from the operator's ``closed`` on purpose: a repeat of the
    same error re-opens a resolved incident and alerts again (see ``upsert_incident``), whereas
    ``closed`` keeps that signature silent."""
    return _resolve_open(job_id, "failure_type != ?")


def resolve_delivery_incidents(job_id: str) -> int:
    """Resolve the job's open delivery incidents after a clean send. A successful run resolves
    every other incident before its own send is known, so it must not touch these: otherwise a
    lane that refuses every run would re-open (and re-notify) on every tick."""
    return _resolve_open(job_id, "failure_type = ?")


def _resolve_open(job_id: str, type_clause: str) -> int:
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        cursor = conn.execute(
            "UPDATE cron_incidents SET state='resolved', closed_at=?"
            " WHERE job_id=? AND state IN ('detected', 'alerted') AND " + type_clause,
            (now, str(job_id or ""), DELIVERY_FAILURE_TYPE),
        )
        return int(cursor.rowcount or 0)


def _state_filter(state: Optional[str]) -> tuple[str, tuple]:
    return ("", ()) if state is None else (" WHERE state=?", (state,))


def list_incidents(state: Optional[str] = None) -> list[dict[str, Any]]:
    """Return incidents, newest-activity first, optionally filtered by state."""
    if state is not None and state not in INCIDENT_STATES:
        return []
    where, params = _state_filter(state)
    with _transaction() as conn:
        # last_seen_at carries a DST-varying offset: order by instant, not text.
        rows = conn.execute(
            "SELECT * FROM cron_incidents" + where
            + " ORDER BY julianday(last_seen_at) DESC, last_seen_at DESC, id DESC",
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def get_incident(incident_id: str) -> Optional[dict[str, Any]]:
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM cron_incidents WHERE id=?", (incident_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def count_incidents(state: Optional[str] = None) -> int:
    if state is not None and state not in INCIDENT_STATES:
        return 0
    where, params = _state_filter(state)
    with _transaction() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM cron_incidents" + where, params).fetchone()
    return int(row["n"]) if row is not None else 0
