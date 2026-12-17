"""Profile-local durable handoff for cron delivery through live gateway adapters.

A restart-safe cron worker executes outside the gateway cgroup.  It cannot own
relay/E2EE adapter objects, so it queues the final send here.  A gateway claims
each row at most once.  If that gateway dies after claiming, the outcome is
marked unknown and never retried: losing a delivery is safer than duplicating a
possibly-completed send.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from agent.deadline import poll_until
from agent.redact import redact_sensitive_text
from cron.executions import _owner_is_live, _process_start_time, touch_execution_progress
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

logger = logging.getLogger(__name__)

DELIVERY_DB: Optional[Path] = None
_PROCESS_ID = uuid.uuid4().hex
_lock = threading.RLock()
_ACTIVE_DELIVERIES: set[str] = set()
_current_delivery: ContextVar[tuple[dict, str] | None] = ContextVar("cron_queued_delivery", default=None)
_TERMINAL = ("delivered", "failed", "unknown", "suppressed")
MAX_TERMINAL_DELIVERIES = 1000
DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS = 300.0


def _prune_terminal_unlocked(conn: sqlite3.Connection) -> None:
    """Redact terminal payloads and retain only bounded outcome metadata."""
    conn.execute(
        """UPDATE deliveries SET job_json='{}', content=''
           WHERE status IN ('delivered','failed','unknown','suppressed')
             AND (job_json != '{}' OR content != '')"""
    )
    keep = max(0, int(MAX_TERMINAL_DELIVERIES))
    terminal_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM deliveries "
            "WHERE status IN ('delivered','failed','unknown','suppressed')"
        ).fetchone()[0]
    )
    excess = terminal_count - keep
    if excess > 0:
        conn.execute(
            """INSERT OR IGNORE INTO delivery_tombstones
               (execution_id, terminal_status, finished_at)
               SELECT execution_id, status, finished_at FROM deliveries
               WHERE status IN ('delivered','failed','unknown','suppressed')
               ORDER BY julianday(finished_at), finished_at,
                        julianday(created_at), created_at, execution_id
               LIMIT ?""",
            (excess,),
        )
        conn.execute(
            """DELETE FROM deliveries WHERE execution_id IN (
                 SELECT execution_id FROM deliveries
                 WHERE status IN ('delivered','failed','unknown','suppressed')
                 ORDER BY julianday(finished_at), finished_at,
                          julianday(created_at), created_at, execution_id
                 LIMIT ?
               )""",
            (excess,),
        )


def current_delivery_id(job: dict) -> str | None:
    """The durable identity of this queue send, excluding nested unrelated sends."""
    current = _current_delivery.get()
    return current[1] if current is not None and current[0] is job else None


def queue_path(home: Optional[Path] = None) -> Path:
    """The queue file of ``home`` (the active home when None); a test override wins."""
    if DELIVERY_DB is not None:
        return DELIVERY_DB
    root = Path(home) if home is not None else get_hermes_home()
    return root.resolve() / "cron" / "deliveries.db"


def _path() -> Path:
    return queue_path()


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    # SQLite cannot widen a CHECK in place. Preserve all old rows atomically,
    # including claimed sends, while admitting a distinct never-sent disposition.
    for table in ("deliveries", "delivery_tombstones"):
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if row and "'suppressed'" not in row[0]:
            conn.execute("SAVEPOINT notification_disposition")
            try:
                conn.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
                conn.execute(row[0].replace("'unknown'", "'unknown','suppressed'"))
                conn.execute(f"INSERT INTO {table} SELECT * FROM {table}_old")
                conn.execute(f"DROP TABLE {table}_old")
                conn.execute("RELEASE notification_disposition")
            except BaseException:
                conn.execute("ROLLBACK TO notification_disposition")
                conn.execute("RELEASE notification_disposition")
                raise

    conn.execute(
        """CREATE TABLE IF NOT EXISTS deliveries (
             execution_id TEXT PRIMARY KEY,
             job_json TEXT NOT NULL,
             content TEXT NOT NULL,
             for_failure INTEGER NOT NULL DEFAULT 0,
             status TEXT NOT NULL CHECK(status IN
               ('pending','delivering','delivered','failed','unknown','suppressed')),
             owner_process_id TEXT,
             owner_pid INTEGER,
             owner_started_at INTEGER,
             created_at TEXT NOT NULL,
             finished_at TEXT,
             error TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_tombstones (
             execution_id TEXT PRIMARY KEY,
             terminal_status TEXT NOT NULL CHECK(terminal_status IN
               ('delivered','failed','unknown','suppressed')),
             finished_at TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS deferred_bot_chat (
             execution_id TEXT PRIMARY KEY, manifest TEXT NOT NULL
           )"""
    )
    conn.execute("""CREATE TABLE IF NOT EXISTS failure_alert_results (
        execution_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, incident_id TEXT,
        outcome TEXT NOT NULL, confirmed INTEGER NOT NULL
    )""")
    add_column_if_missing(
        conn, "deliveries", "for_failure",
        "for_failure INTEGER NOT NULL DEFAULT 0",
    )


def _connect() -> sqlite3.Connection:
    # Late imports: a scheduler daemon that outlives an on-disk upgrade already has the OLD
    # ``hermes_cli.sqlite_util`` / ``cron.jobs`` cached, so new names must be resolved at call time,
    # not at import time (the guarantee cron/ledger.py used to carry, see e24c8499).
    from hermes_cli.sqlite_util import open_db

    path = _path()
    conn = open_db(path, db_label="cron/deliveries.db", synchronous_full=True, initialize=_initialize_schema)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return conn


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    # Pruning is done explicitly by the paths that create terminal
    # rows (_finish / recover_abandoned / _terminalize_wait_timeout);
    # read-only polls must not pay for a full-table UPDATE + COUNT.
    from hermes_cli.sqlite_util import transaction

    with _lock, transaction(_connect()) as conn:
        yield conn


def enqueue(
    execution_id: str,
    job: dict,
    content: str,
    *,
    for_failure: bool = False,
) -> dict:
    """Persist one idempotent delivery request before the worker waits."""
    with _transaction() as conn:
        # Serialize the tombstone check and insert with retention in other
        # processes, which can move a terminal delivery into the tombstone table.
        conn.execute("BEGIN IMMEDIATE")
        tombstone = conn.execute(
            "SELECT terminal_status, finished_at FROM delivery_tombstones "
            "WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
        if tombstone is not None:
            return {
                "execution_id": str(execution_id),
                "status": tombstone["terminal_status"],
                "finished_at": tombstone["finished_at"],
            }
        conn.execute(
            """INSERT OR IGNORE INTO deliveries
               (execution_id, job_json, content, for_failure, status, created_at)
               VALUES (?, ?, ?, ?, 'pending', ?)""",
            (
                str(execution_id),
                json.dumps(job, ensure_ascii=False, sort_keys=True),
                str(content),
                int(bool(for_failure)),
                _hermes_now().isoformat(),
            ),
        )
        row = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
        ).fetchone()
    return dict(row)


def get_status(execution_id: str) -> Optional[dict]:
    with _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
        ).fetchone()
        if row is not None:
            return dict(row)
        tombstone = conn.execute(
            "SELECT execution_id, terminal_status, finished_at "
            "FROM delivery_tombstones WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
    if tombstone is None:
        return None
    return {
        "execution_id": tombstone["execution_id"],
        "status": tombstone["terminal_status"],
        "finished_at": tombstone["finished_at"],
        "error": None,
    }


def claim_next(*, execution_id: Optional[str] = None) -> Optional[dict]:
    """Atomically claim one pending send before touching the transport."""
    pid = os.getpid()
    started = _process_start_time(pid)
    with _transaction() as conn:
        # created_at carries a DST-varying offset: order by instant, not text.
        row = conn.execute(
            "SELECT execution_id FROM deliveries WHERE status='pending' "
            "AND (? IS NULL OR execution_id=?) "
            "ORDER BY julianday(created_at), created_at, execution_id LIMIT 1",
            (execution_id, execution_id),
        ).fetchone()
        if row is None:
            return None
        cur = conn.execute(
            """UPDATE deliveries SET status='delivering', owner_process_id=?,
               owner_pid=?, owner_started_at=?
               WHERE execution_id=? AND status='pending'""",
            (_PROCESS_ID, pid, started, row["execution_id"]),
        )
        if cur.rowcount != 1:
            return None
        claimed = conn.execute(
            "SELECT * FROM deliveries WHERE execution_id=?", (row["execution_id"],)
        ).fetchone()
        _ACTIVE_DELIVERIES.add(row["execution_id"])
    result = dict(claimed)
    result["job"] = json.loads(result.pop("job_json"))
    return result


def _stage_alert_result(conn, execution_id, row, outcome, confirmed=False) -> None:
    """Persist transport evidence with the terminal queue write, before payload redaction."""
    if row is None or not row["for_failure"]:
        return
    job = json.loads(row["job_json"])
    if job.get("_failure_incident_id") or job.get("failure_alert_cooldown_seconds") is not None:
        conn.execute("INSERT OR IGNORE INTO failure_alert_results VALUES (?,?,?,?,?)",
                     (execution_id, job["id"], job.get("_failure_incident_id"), outcome, confirmed))


def project_failure_alerts() -> None:
    """Retry cross-store alert writeback until both projections acknowledge it."""
    if not _path().is_file():
        return
    from cron.incident_delivery import record_terminal_alert

    with _transaction() as conn:
        rows = conn.execute("SELECT * FROM failure_alert_results").fetchall()
    for row in rows:
        if record_terminal_alert(row["job_id"], row["execution_id"], row["incident_id"], row["outcome"],
                                 confirmed=bool(row["confirmed"])):
            with _transaction() as conn:
                conn.execute("DELETE FROM failure_alert_results WHERE execution_id=?", (row["execution_id"],))


def interrupted_alert_outcome(execution_id: str) -> str | None:
    """Return a fallback disposition only when the queue has no active or richer evidence."""
    if not _path().is_file():
        return "unknown"
    with _transaction() as conn:
        row = conn.execute(
            """SELECT COALESCE(
                 (SELECT status FROM deliveries WHERE execution_id=:id),
                 (SELECT terminal_status FROM delivery_tombstones WHERE execution_id=:id),
                 'unknown') AS status,
               EXISTS(SELECT 1 FROM failure_alert_results WHERE execution_id=:id)
               OR EXISTS(SELECT 1 FROM deferred_bot_chat WHERE execution_id=:id) AS pending_evidence""",
            {"id": execution_id},
        ).fetchone()
    if row["pending_evidence"] or row["status"] not in _TERMINAL:
        return None
    return row["status"]


def _stage_legacy_deferred_alert_result(conn, execution_id, status, confirmed) -> None:
    """Recover evidence from a surviving manifest after its queue row was finalized."""
    row = conn.execute(
        """SELECT json_extract(manifest, '$.job_id') AS job_id,
                  json_extract(manifest, '$.incident') AS incident_id
           FROM deferred_bot_chat
           WHERE execution_id=:id AND json_extract(manifest, '$.for_failure')
             AND COALESCE(
                 (SELECT status FROM deliveries WHERE execution_id=:id),
                 (SELECT terminal_status FROM delivery_tombstones WHERE execution_id=:id))
                 IN (:status, CASE WHEN :confirmed THEN 'unknown' END)""",
        {"id": execution_id, "status": status, "confirmed": confirmed},
    ).fetchone()
    if row is None:
        return
    job_id, incident_id = row

    # The queue write transaction prevents a concurrent projector from retiring
    # its result while we check whether the incident or recovery still needs it.
    if incident_id is not None:
        from cron.incidents import pending_alert_attempts

        pending = (job_id, incident_id, execution_id) in pending_alert_attempts()
    else:
        from cron.jobs import get_job

        audit = (get_job(job_id) or {}).get("failure_alert_state")
        pending = (isinstance(audit, dict)
                   and (audit.get("request_id") or audit.get("queue_execution_id")) == execution_id
                   and audit.get("request_outcome") in ("requested", "queued"))
    if pending:
        conn.execute("INSERT OR IGNORE INTO failure_alert_results VALUES (?,?,?,?,?)",
                     (execution_id, job_id, incident_id, status, confirmed))


def _finish(
    execution_id: str, *, error: Optional[str], suppressed: bool = False,
    deferred: bool = False, confirmed: bool = False,
) -> bool:
    status = "failed" if error else "suppressed" if suppressed else "delivered"
    safe_error = (
        redact_sensitive_text(str(error), force=True, redact_url_credentials=True)
        if error
        else None
    )
    with _transaction() as conn:
        row = conn.execute(
            """UPDATE deliveries SET status=?, finished_at=?, error=?
               WHERE execution_id=? AND status='delivering'
                 AND ((? = 1 AND EXISTS (
                        SELECT 1 FROM deferred_bot_chat WHERE execution_id=deliveries.execution_id))
                      OR (? = 0 AND owner_process_id=? AND owner_pid=? AND NOT EXISTS (
                        SELECT 1 FROM deferred_bot_chat WHERE execution_id=deliveries.execution_id)))
               RETURNING job_json, for_failure""",
            (status, _hermes_now().isoformat(), safe_error, execution_id,
             deferred, deferred, _PROCESS_ID, os.getpid()),
        ).fetchone()
        _stage_alert_result(conn, execution_id, row, status, confirmed)
        if deferred and row is None:
            _stage_legacy_deferred_alert_result(conn, execution_id, status, confirmed)
        _prune_terminal_unlocked(conn)
    return row is not None


def finish_deferred(execution_id: str, *, error: Optional[str], suppressed: bool, confirmed: bool) -> bool:
    """Finalize a previously claimed queue item using its Bot Chat manifest as the fence."""
    return _finish(execution_id, error=error, suppressed=suppressed, deferred=True, confirmed=confirmed)


def recover_abandoned() -> int:
    """Fence dead delivery owners as unknown; never replay uncertain sends.

    The firer settled long ago against a ``queued`` row, so each fenced row's outcome is written
    back here (job ``delivery_failed`` + error, ledger ``failed``) instead of leaving the run at
    ``delivery_queued`` forever."""
    fenced: list[tuple[dict, str, str, bool]] = []
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT execution_id, job_json, for_failure, owner_process_id, owner_pid, owner_started_at "
            "FROM deliveries WHERE status='delivering' AND NOT EXISTS "
            "(SELECT 1 FROM deferred_bot_chat WHERE execution_id=deliveries.execution_id)"
        ).fetchall()
        for row in rows:
            same_process = row["owner_process_id"] == _PROCESS_ID
            if same_process:
                with _lock:
                    if row["execution_id"] in _ACTIVE_DELIVERIES:
                        continue
            elif _owner_is_live(int(row["owner_pid"]), row["owner_started_at"]):
                continue
            error = (
                "Gateway finished delivery but could not persist its outcome; "
                "send was not retried."
                if same_process
                else "Gateway exited during delivery; send outcome is unknown and was not retried."
            )
            updated = conn.execute(
                """UPDATE deliveries SET status='unknown', finished_at=?, error=?
                   WHERE execution_id=? AND status='delivering' AND NOT EXISTS (
                     SELECT 1 FROM deferred_bot_chat WHERE execution_id=deliveries.execution_id)
                   RETURNING job_json, for_failure""",
                (
                    _hermes_now().isoformat(),
                    error,
                    row["execution_id"],
                ),
            ).fetchone()
            if updated is not None:
                # Stage alert evidence and keep routing for the failure notice now: the prune
                # below redacts the private queue payload.
                _stage_alert_result(conn, row["execution_id"], updated, "unknown")
                fenced.append((json.loads(updated["job_json"] or "{}"), row["execution_id"],
                               error, bool(updated["for_failure"])))
        _prune_terminal_unlocked(conn)
    from cron.delivery_outcome import record_delivery_result, settle_quietly

    for job, execution_id, error, for_failure in fenced:
        record_delivery_result(job, execution_id, error, for_failure=for_failure, uncertain=True)
        settle_quietly(job.get("id"), execution_id)
    project_failure_alerts()
    return len(fenced)


def drain(
    send: Callable[[dict, str, bool], Optional[str]], *, limit: int = 20,
    execution_id: Optional[str] = None
) -> int:
    """Deliver pending rows through *send*, terminalizing every claimed row."""
    recover_abandoned()
    processed = 0
    for _ in range(max(0, limit)):
        row = claim_next(execution_id=execution_id)
        if row is None:
            break
        with _lock:
            _ACTIVE_DELIVERIES.add(row["execution_id"])
        token = _current_delivery.set((row["job"], row["execution_id"]))
        try:
            try:
                error = send(
                    row["job"], row["content"], bool(row["for_failure"])
                )
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
            if _finish(row["execution_id"], error=error,
                       suppressed=bool(row["job"].get("_notification_all_targets_suppressed")),
                       confirmed=bool(row["job"].get("_delivery_any_confirmed"))):
                from cron.delivery_outcome import record_delivery_result, settle_quietly

                project_failure_alerts()
                if error or not row["job"].get("_notification_all_targets_suppressed"):
                    record_delivery_result(row["job"], row["execution_id"], error,
                                           for_failure=bool(row["for_failure"]))
                settle_quietly(row["job"].get("id"), row["execution_id"])
        finally:
            _current_delivery.reset(token)
            with _lock:
                _ACTIVE_DELIVERIES.discard(row["execution_id"])
        processed += 1
    return processed


def _terminalize_wait_timeout(execution_id: str) -> str:
    """Fence a delivery whose worker can no longer wait for confirmation.

    A row still ``pending`` was provably never attempted, so it is left queued
    for whichever gateway comes up next (a restart that includes an update can
    easily exceed the worker's wait budget).  That is a deferral, not a
    failure: report success so the job is not recorded ``delivery_failed`` for
    a message the drain will still send.  Only a row caught mid-send is
    uncertain and gets fenced ``unknown``.
    """
    now = _hermes_now().isoformat()
    uncertain_error = (
        "timed out while gateway delivery was in progress; outcome is unknown and "
        "was not retried"
    )
    with _transaction() as conn:
        row = conn.execute(
            "SELECT status FROM deliveries WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
        if conn.execute("SELECT 1 FROM deferred_bot_chat WHERE execution_id=?", (str(execution_id),)).fetchone():
            return ""
        if row is not None and row["status"] == "pending":
            logger.warning(
                "Cron delivery %s: no live gateway within the wait budget; "
                "left queued for the next gateway",
                execution_id,
            )
            return ""
        updated = conn.execute(
            """UPDATE deliveries SET status='unknown', finished_at=?, error=?
               WHERE execution_id=? AND status='delivering' AND NOT EXISTS (
                 SELECT 1 FROM deferred_bot_chat WHERE execution_id=deliveries.execution_id)
               RETURNING job_json, for_failure""",
            (now, uncertain_error, str(execution_id)),
        ).fetchone()
        _stage_alert_result(conn, execution_id, updated, "unknown")
        row = conn.execute(
            "SELECT status, error FROM deliveries WHERE execution_id=?",
            (str(execution_id),),
        ).fetchone()
        _prune_terminal_unlocked(conn)
    if row is None:
        return "timed out waiting for live gateway delivery"
    if row["status"] in {"delivered", "suppressed", "delivering"}:
        return ""
    return str(row["error"] or f"delivery {row['status']}")


def enqueue_worker_delivery(execution_id: str, job: dict, content: str, *, for_failure: bool,
                            target_count: int) -> Optional[str]:
    # Keep the queue pickup budget separate from sequential per-target attachment sends.
    from cron.scheduler_script import _media_send_timeout_for
    from gateway.platforms.base import BasePlatformAdapter

    media, _ = BasePlatformAdapter.extract_media(content)
    if not media:
        return enqueue_and_wait(execution_id, job, content, for_failure=for_failure)
    uploads = sum(_media_send_timeout_for(path) for path, _ in BasePlatformAdapter.filter_media_delivery_paths(media))
    return enqueue_and_wait(execution_id, job, content, for_failure=for_failure,
                            upload_timeout=target_count * uploads)


def enqueue_and_wait(
    execution_id: str,
    job: dict,
    content: str,
    *,
    for_failure: bool = False,
    timeout: Optional[float] = None,
    upload_timeout: float = 0.0,
) -> Optional[str]:
    """Queue delivery and wait for a gateway's terminal at-most-once outcome."""
    queued = enqueue(execution_id, job, content, for_failure=for_failure)
    if queued["status"] in _TERMINAL:
        return None if queued["status"] in {"delivered", "suppressed"} else str(
            queued.get("error") or f"delivery {queued['status']}"
        )
    wait_timeout = (
        DEFAULT_DELIVERY_WAIT_TIMEOUT_SECONDS if timeout is None else max(0.0, timeout)
    )
    next_stamp = 0.0

    def _terminal_row() -> Optional[dict]:
        nonlocal next_stamp
        row = get_status(execution_id)
        # Only the owning worker can stamp the execution. Keep it live during a bounded
        # multi-upload wait; the gateway's claim and the job heartbeat do not refresh it.
        if row and row["status"] == "delivering" and time.monotonic() >= next_stamp:
            next_stamp = time.monotonic() + 60
            try:
                touch_execution_progress(execution_id)
            except Exception:
                logger.debug("Cron delivery %s: progress stamp failed", execution_id, exc_info=True)
        return row if row and row["status"] in _TERMINAL else None

    row = poll_until(_terminal_row, wait_timeout, 1.0)
    if row is None and upload_timeout > 0:
        # An offline gateway still gets only the normal pickup window. A pending row
        # stays queued; never fence a claim racing this last read.
        current = get_status(execution_id)
        if current and current["status"] == "pending":
            return None
        row = poll_until(_terminal_row, upload_timeout, 1.0)
    if row is None:
        return _terminalize_wait_timeout(execution_id) or None
    return None if row["status"] in {"delivered", "suppressed"} else str(
        row.get("error") or f"delivery {row['status']}"
    )
