"""Project confirmed alerts and publish the durable digests produced by recovery."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def begin_alert(job_id: str, identity: str | None, incident_id: str | None) -> None:
    """Bind the attempted alert before the transport can publish a result."""
    if not identity or not incident_id:
        return
    from cron.incidents import bind_alert_attempt

    bind_alert_attempt(job_id, incident_id, identity)


def record_terminal_alert(
    job_id: str, identity: str | None, incident_id: str | None,
    outcome: str, *, confirmed: bool = False,
) -> bool:
    """Keep transport confirmation separate from a job's execution result."""
    if outcome == "queued":
        return True
    audit = "unverified" if outcome == "delivered" and not confirmed else outcome
    fate = "delivered" if confirmed else audit
    try:
        from cron.incidents import settle_alert_attempt
        from cron.jobs import record_failure_alert_outcome

        record_failure_alert_outcome(job_id, identity, audit)
        if incident_id and identity:
            settle_alert_attempt(job_id, incident_id, identity, fate)
            publish_recovery_digests()
        return True
    except Exception:
        logger.warning("Cron job %s could not record failure-alert delivery", job_id, exc_info=True)
        return False


def resolve_after_recovery(job: dict) -> None:
    """Capture pending and unconfirmed alert obligations before resolving the incidents."""
    from cron.incidents import close_incidents_for_recovered_job, stage_incident_recovery
    from cron.scheduler_delivery import _resolve_delivery_targets

    if _resolve_delivery_targets(job, for_failure=True):
        route = {k: job[k] for k in ("id", "name", "deliver", "failure_deliver", "origin", "wrap_response") if k in job}
        stage_incident_recovery(route)
        publish_recovery_digests()
    else:
        close_incidents_for_recovered_job(job["id"])


def publish_recovery_digests() -> None:
    """Queue each complete recovery snapshot under a stable, independent delivery identity."""
    from cron.delivery_queue import enqueue
    from cron.incidents import acknowledge_recovery_digest, ready_recovery_digests

    for key, job, reports in ready_recovery_digests():
        missing = [report for report in reports if report["unconfirmed"]]
        if missing:
            name = job.get("name") or job["id"]
            lines = [f"Cron job '{name}' ({job['id']}) has recovered. Delivery of these earlier failure alerts was not confirmed:"]
            for row in missing:
                lines.append(f"- {row['last_seen_at']}: {row['error'] or 'unknown error'}")
            lines.append("Run `hermes cron runs` for the saved output.")
            enqueue(key, {**job, "execution_id": key, "_cron_recovery_digest": True},
                    "\n".join(lines), for_failure=True)
        acknowledge_recovery_digest(key)


def reconcile_interrupted_alerts() -> None:
    """Settle requests left pending after their firer and delivery have ended."""
    from cron.delivery_queue import interrupted_alert_outcome, project_failure_alerts
    from cron.executions import FIRER_FINISHED_STATES, get_execution
    from cron.incidents import pending_alert_attempts
    from cron.jobs import get_job

    project_failure_alerts()
    fallbacks = {}
    for attempt in pending_alert_attempts():
        _, _, attempt_id = attempt
        execution = get_execution(attempt_id)
        if execution is not None and execution["status"] not in FIRER_FINISHED_STATES | {"unknown"}:
            continue
        # The firer publishes delivery evidence before completing its execution.
        if (outcome := interrupted_alert_outcome(attempt_id)) is not None:
            fallbacks[attempt] = outcome
    if not fallbacks:
        return

    # A concurrent projector may have just written the authoritative result and
    # retired its queue evidence between the first snapshot and the queue read.
    for job_id, incident_id, attempt_id in fallbacks.keys() & pending_alert_attempts():
        outcome = fallbacks[job_id, incident_id, attempt_id]
        audit = (get_job(job_id) or {}).get("failure_alert_state")
        confirmed = False
        if isinstance(audit, dict) and (audit.get("request_id") or audit.get("queue_execution_id")) == attempt_id:
            prior = audit.get("request_outcome")
            if prior in ("delivered", "failed", "unknown", "unverified", "not_configured", "suppressed"):
                outcome = prior
                confirmed = prior == "delivered"
        # A legacy queue status alone cannot certify transport delivery.
        record_terminal_alert(job_id, attempt_id, incident_id, outcome, confirmed=confirmed)
