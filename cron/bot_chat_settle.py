"""Reconcile the complete target set of a cron send with Bot Chat owner receipts."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from cron import delivery_queue

logger = logging.getLogger(__name__)
_PENDING = {"queued", "claimed", "transferred", "canonical"}
_DELIVERED = {"settled", "delivered"}
_FAILED = {"failed", "cancelled", "ambiguous", "unknown"}


def remember(
    job: dict, *, inline_delivered: int, inline_confirmed: int, errors: list[str], for_failure: bool,
) -> None:
    """Persist the whole fan-out once the sender has finished admitting its targets."""
    targets = job.get("_bot_chat_delivery_receipts") or {}
    if not any(r["status"] in _PENDING for r in targets.values()):
        return
    queue_id = delivery_queue.current_delivery_id(job)
    identity = queue_id or job.get("execution_id")
    if not identity:
        return
    from cron.jobs_error_text import sanitize_persisted_error

    manifest = {
        "job_id": job["id"], "targets": targets, "inline_delivered": inline_delivered,
        "inline_confirmed": inline_confirmed,
        "error": sanitize_persisted_error("; ".join(errors)), "for_failure": for_failure,
        "incident": job.get("_failure_incident_id"),
        "queued": bool(queue_id),
    }
    with delivery_queue._transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO deferred_bot_chat (execution_id, manifest) VALUES (?, ?)",
            (identity, json.dumps(manifest)),
        )
    job["_bot_chat_manifest_saved"] = True


def target_status(receipt: dict) -> str:
    """Read only the named target and delivery id; a missing receipt supplies no evidence."""
    status = receipt["status"]
    if status not in _PENDING:
        return status
    from cron.bot_chat_legacy import read_pending
    from bots.live_delivery import read_delivery_result

    delivery_id = receipt["delivery_id"]
    legacy = read_pending(delivery_id)
    if legacy and legacy.get("status") in _DELIVERED | _FAILED | {"suppressed"}:
        return legacy["status"]
    home = receipt.get("home") or (legacy or {}).get("home")
    if not home or not Path(home).is_dir():
        return "queued"
    owner = read_delivery_result(home, delivery_id)
    if not owner or owner.get("delivery_id", owner.get("id")) != delivery_id:
        return "queued"
    return owner["status"]


def _outcome(manifest: dict) -> tuple[str, str | None, bool] | None:
    statuses = {name: target_status(receipt) for name, receipt in manifest["targets"].items()}
    if any(status not in (_DELIVERED | _FAILED | {"suppressed"}) for status in statuses.values()):
        return None
    bot_confirmed = any(s in _DELIVERED for s in statuses.values())
    delivered = bool(manifest["inline_delivered"]) or bot_confirmed
    confirmed = bool(manifest.get("inline_confirmed")) or bot_confirmed
    failures = [f"{target} {s}" for target, s in statuses.items() if s in _FAILED]
    if manifest["error"]:
        failures.insert(0, manifest["error"])
    if failures:
        return "failed", "; ".join(failures), confirmed
    return ("delivered" if delivered else "suppressed"), None, confirmed


def reconcile() -> None:
    """Poll durable receipts and project terminal results without repeating any send."""
    if not delivery_queue.queue_path().is_file():
        _reconcile_legacy()
        return
    from cron.delivery_outcome import settle_queued_delivery
    from cron.executions import get_execution
    from cron.incident_delivery import record_terminal_alert

    with delivery_queue._transaction() as conn:
        records = conn.execute("SELECT execution_id, manifest FROM deferred_bot_chat").fetchall()
    for record in records:
        identity = record["execution_id"]
        try:
            manifest = json.loads(record["manifest"])
            terminal = _outcome(manifest)
            if terminal is None:
                continue
            outcome, error, confirmed = terminal
            from cron.delivery_receipts import settle_bot_chat

            if not settle_bot_chat(identity, outcome):
                continue
            if manifest["queued"]:
                if (delivery_queue.finish_deferred(identity, error=error, suppressed=outcome == "suppressed",
                                                   confirmed=confirmed)
                        and not manifest["for_failure"] and outcome != "suppressed"):
                    _record_send_result(manifest["job_id"], identity, error)
                delivery_queue.project_failure_alerts()
            elif manifest["for_failure"] and not record_terminal_alert(
                    manifest["job_id"], identity, manifest["incident"], outcome, confirmed=confirmed):
                continue
            settle_queued_delivery(manifest["job_id"], identity, terminal=(outcome, error))
            execution = get_execution(identity)
            if execution is not None and (not execution["finished_at"] or execution["delivery_outcome"] == "queued"):
                continue
            with delivery_queue._transaction() as conn:
                conn.execute("DELETE FROM deferred_bot_chat WHERE execution_id=?", (identity,))
        except Exception:
            logger.warning("Deferred Bot Chat delivery %s could not be reconciled", identity, exc_info=True)
    _reconcile_legacy()


def _record_send_result(job_id: str, execution_id: str, error: str | None) -> None:
    """The drain's delivery-incident hand-off, deferred until the Bot Chat result is terminal."""
    from cron.delivery_outcome import record_delivery_result
    from cron.jobs import get_job

    job = get_job(job_id)
    if job is not None:
        record_delivery_result(job, execution_id, error)


def _reconcile_legacy() -> None:
    """Use the pre-upgrade manifest when available. An incomplete target set stays pending."""
    from cron.executions import queued_legacy_deliveries

    for row in queued_legacy_deliveries():
        try:
            _reconcile_legacy_row(row)
        except Exception:
            logger.warning("Legacy Bot Chat delivery %s could not be reconciled", row["id"], exc_info=True)


def _reconcile_legacy_row(row: dict) -> None:
    from cron.bot_chat_legacy import read_pending
    from cron.delivery_outcome import settle_quietly
    from cron.jobs import get_job

    ids = json.loads(row["deferred_delivery_ids"])
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
        return
    job = get_job(row["job_id"]) or {}
    current = job.get("last_delivery_queued") or {}
    receipts = {receipt.get("delivery_id"): receipt for receipt in current.values() if isinstance(receipt, dict)}
    targets = {}
    for delivery_id in ids:
        legacy = read_pending(delivery_id)
        receipt = receipts.get(delivery_id) or legacy
        if not receipt:
            break
        targets[delivery_id] = {**receipt, "delivery_id": delivery_id,
                                "home": (legacy or {}).get("home") or receipt.get("home")}
    if len(targets) == len(ids):
        terminal = _outcome({"targets": targets, "inline_delivered": 0, "error": None})
        if terminal:
            settle_quietly(row["job_id"], row["id"], terminal=terminal[:2])
