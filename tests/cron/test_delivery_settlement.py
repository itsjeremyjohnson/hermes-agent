"""Cron delivery projections follow the durable recipient receipt."""
import hashlib
import json
import sqlite3
from datetime import UTC, datetime

import pytest

from cron import delivery_queue, executions, incidents, jobs, scheduler
from cron.scheduler_delivery import bot_chat_message
from tools.bot_live_delivery import DELIVERY_DIR_NAME


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("cron: {wrap_response: false}\n")
    return tmp_path


def owner_receipt(home, target, job, execution_id, message, status, *, diagnostic=False):
    """Publish a synthetic result at the other process's durable mailbox boundary."""
    mailbox = target / "runtime" / DELIVERY_DIR_NAME
    mailbox.mkdir(parents=True, exist_ok=True, mode=0o700)
    binding = [str(home), job["id"], execution_id, str(target)]
    ident = hashlib.sha256(json.dumps(binding, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    record = {"id": ident, "delivery_id": ident, "status": status,
              "message": message, "notification_category": "diagnostic" if diagnostic else "result"}
    (mailbox / f"{ident}.json").write_text(json.dumps(record))
    return ident


def begin(job):
    attempt = executions.create_execution(job["id"], source="direct")
    assert executions.mark_execution_running(attempt["id"])
    return attempt["id"]


@pytest.mark.parametrize("terminal", ["settled", "ambiguous"])
def test_deferred_result_settles_job_and_execution_after_recipient_finishes(home, terminal):
    job = jobs.create_job("Check status", "every 1h", deliver="bot-chat")
    eid = begin(job)
    owner_receipt(home, home, job, eid, bot_chat_message(job, "report"), "queued")
    delivery_queue.enqueue(eid, {**job, "execution_id": eid}, "report")
    jobs.mark_job_run(job["id"], True, execution_id=eid, status="delivery_queued")
    executions.finish_execution(eid, success=True, delivery_outcome="queued")
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert executions.get_execution(eid)["delivery_outcome"] == "queued"
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"

    owner_receipt(home, home, job, eid, bot_chat_message(job, "report"), terminal)
    scheduler.tick(verbose=False, headless=True)
    saved = jobs.get_job(job["id"])
    if terminal == "settled":
        assert (saved["last_status"], saved["last_delivery_error"]) == ("ok", None)
        assert executions.get_execution(eid)["delivery_outcome"] == "delivered"
    else:
        assert (saved["last_status"], saved["last_delivery_error"]) == ("delivery_failed", "bot-chat:(own) ambiguous")
        assert executions.get_execution(eid)["delivery_outcome"] == "failed"
    assert saved["last_delivery_queued"] is None
    assert scheduler.drain_delivery_queue({}, None) == 0


def test_deferred_failure_settles_suppressed_only_after_all_targets_are_suppressed(home):
    muted = home / "profiles" / "muted"
    muted.mkdir(parents=True)
    (muted / "config.yaml").write_text("display: {suppress_warning_notifications: true}\n")
    job = jobs.create_job("Check status", "every 1h", deliver="bot-chat,bot-chat:muted")
    eid = begin(job)
    jobs.mark_job_run(job["id"], False, "script failed", execution_id=eid)
    executions.finish_execution(eid, success=False, delivery_outcome="queued")
    ident = owner_receipt(home, home, job, eid, bot_chat_message(job, "failure"), "queued", diagnostic=True)
    delivery_queue.enqueue(eid, {**job, "execution_id": eid}, "failure", for_failure=True)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert executions.get_execution(eid)["delivery_outcome"] == "queued"

    # A target can be muted while the sender waits to hand that notice to its owner.
    (home / "runtime" / DELIVERY_DIR_NAME / f"{ident}.json").unlink()
    pending = home / "cron" / "bot_chat_pending"
    pending.mkdir()
    (pending / f"{ident}.json").write_text(json.dumps({"id": ident, "status": "suppressed", "home": str(home)}))
    scheduler.tick(verbose=False, headless=True)
    assert executions.get_execution(eid)["delivery_outcome"] == "suppressed"
    assert delivery_queue.get_status(eid)["status"] == "suppressed"
    assert jobs.get_job(job["id"])["last_status"] == "error"


def test_failed_alert_audit_and_single_recovery_digest(home):
    scripts = home / "scripts"
    scripts.mkdir()
    script = scripts / "sweep.py"
    script.write_text("raise SystemExit('sweep could not read source')\n")
    job = jobs.create_job(None, "every 1h", name="Sweep", script=script.name,
                          no_agent=True, deliver="local", failure_deliver="bot-chat",
                          failure_alert_cooldown_seconds=3600)
    key = job["id"]
    # The target published a definite refusal for this failure notice, independent of run status.
    eid = executions.create_execution(key, source="direct")["id"]
    assert jobs.reserve_failure_alert(key, expected_fire_owner=None, queue_execution_id=eid)
    text = "failure alert"
    owner_receipt(home, home, job, eid, bot_chat_message(job, text), "failed", diagnostic=True)
    incident_id, _ = incidents.upsert_incident(job_id=key, job_name="Sweep", error="sweep could not read source")
    from cron.incident_delivery import begin_alert

    begin_alert(key, eid, incident_id)
    delivery_queue.enqueue(eid, {**job, "execution_id": eid, "_failure_incident_id": incident_id},
                           text, for_failure=True)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert jobs.get_job(key)["failure_alert_state"]["outcome"] == "failed"
    assert incidents.get_incident(incident_id)["undelivered_at"] is not None

    script.write_text("print('sweep is healthy')\n")
    for _ in range(2):
        assert scheduler.run_one_job(jobs.get_job(key))
    assert incidents.get_incident(incident_id)["state"] == "resolved"
    digest = delivery_queue.claim_next()
    assert digest["for_failure"] == 1
    assert digest["job"]["failure_deliver"] == "bot-chat"
    assert "has recovered. Delivery of these earlier failure alerts was not confirmed:" in digest["content"]
    assert "sweep could not read source" in digest["content"]
    assert delivery_queue.claim_next() is None


def test_prepared_binding_waits_for_bot_chat_and_rejects_replay(home):
    from cron import delivery_receipts

    job = jobs.create_job("Report", "every 1h", deliver="bot-chat")
    eid = begin(job)
    job["execution_id"] = eid
    delivery_receipts.prepare(job, "bound report", metadata={"version": 1})
    owner_receipt(home, home, job, eid, bot_chat_message(job, "bound report"), "queued")
    delivery_queue.enqueue(eid, job, "bound report")
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert delivery_receipts.history(job["id"])["records"][0]["outcome"] == "awaiting_bot_chat"
    owner_receipt(home, home, job, eid, bot_chat_message(job, "bound report"), "settled")
    scheduler.tick(verbose=False, headless=True)
    saved = delivery_receipts.history(job["id"])["records"][0]
    assert (saved["outcome"], saved["metadata_json"]) == ("delivered", '{"version":1}')
    with pytest.raises(ValueError, match="no replay"):
        scheduler._deliver_result(job, "bound report")


@pytest.mark.parametrize("mode", ["command", "agent"])
def test_opt_in_policy_backs_off_and_disables_after_ten_failures(home, monkeypatch, mode):
    now = datetime(2026, 11, 27, 12, 5, tzinfo=UTC)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    opts = {"no_agent": True, "script": "sweep.py"} if mode == "command" else {}
    job = jobs.create_job("Sweep", "0 * * * *", timezone="UTC",
                          schedule_error_policy=f"openclaw-v2026.9.1-{mode}",
                          schedule_auto_disable_profile="default", **opts)
    eid = job["id"]
    assert jobs.mark_job_run(eid, False, "HTTP 503")
    assert jobs.get_job(eid)["next_run_at"] == "2026-11-27T12:05:30+00:00"
    for _ in range(9):
        assert jobs.mark_job_run(eid, False, "HTTP 503")
    saved = jobs.get_job(eid)
    assert (saved["enabled"], saved["state"], saved["next_run_at"]) == (False, "paused", None)
    notice = delivery_queue.claim_next()
    assert notice["job"]["deliver"] == "bot-chat:default"
    assert 'was auto-disabled after 10 consecutive run failures.' in notice["content"]
    assert delivery_queue.claim_next() is None


@pytest.mark.parametrize("outcome", ["settled", "ambiguous"])
def test_late_alert_cannot_alert_reopened_incident_and_failure_queues_recovery(home, outcome):
    script = home / "scripts" / "check.py"
    script.parent.mkdir()
    script.write_text("print('healthy')\n")
    job = jobs.create_job(None, "every 1h", name="Probe", script=script.name,
                          no_agent=True, deliver="local", failure_deliver="bot-chat")
    eid = begin(job)
    incident, _ = incidents.upsert_incident(job["id"], "source unavailable")
    from cron.incident_delivery import begin_alert

    begin_alert(job["id"], eid, incident)
    message = bot_chat_message(job, "failure notice")
    owner_receipt(home, home, job, eid, message, "queued", diagnostic=True)
    delivery_queue.enqueue(eid, {**job, "execution_id": eid, "_failure_incident_id": incident},
                           "failure notice", for_failure=True)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert executions.finish_execution(eid, success=False, delivery_outcome="queued")
    assert scheduler.run_one_job(jobs.get_job(job["id"]))
    assert incidents.get_incident(incident)["state"] == "resolved"
    assert delivery_queue.claim_next() is None

    assert incidents.upsert_incident(job["id"], "source unavailable") == (incident, True)
    second = begin(job)
    begin_alert(job["id"], second, incident)
    owner_receipt(home, home, job, eid, message, outcome, diagnostic=True)
    scheduler.tick(verbose=False, headless=True)
    current = incidents.get_incident(incident)
    assert (current["state"], current["alert_attempt_id"], current["alerted_at"], current["undelivered_at"]) == (
        "detected", second, None, None)
    notice = delivery_queue.claim_next()
    if outcome == "ambiguous":
        assert "has recovered." in notice["content"]
        assert "source unavailable" in notice["content"]
    else:
        assert notice is None
    assert delivery_queue.claim_next() is None


def test_bound_receipt_stays_reconcilable_until_sender_finishes_publishing(home):
    from concurrent.futures import ThreadPoolExecutor

    from agent.deadline import poll_until
    from cron import bot_chat_settle, delivery_receipts

    job = jobs.create_job("Report", "every 1h", deliver="bot-chat")
    eid = begin(job)
    job["execution_id"] = eid
    delivery_receipts.prepare(job, "bound report", metadata={"version": 1})
    message = bot_chat_message(job, "bound report")
    owner_receipt(home, home, job, eid, message, "queued")
    jobs.mark_job_run(job["id"], True, status="delivery_queued", execution_id=eid)
    executions.finish_execution(eid, success=True, delivery_outcome="queued")

    with ThreadPoolExecutor(max_workers=1) as executor:
        with jobs._jobs_lock():
            # Delivery publishes its target set before its job JSON write completes.
            sender = executor.submit(scheduler._deliver_result, job, "bound report")
            assert poll_until(lambda: job.get("last_delivery_queued"), 5, 0.02)
            assert delivery_receipts.history(job["id"])["records"][0]["outcome"] == "sending"
            owner_receipt(home, home, job, eid, message, "settled")
            bot_chat_settle.reconcile()
        assert sender.result(timeout=5) is None
    scheduler.tick(verbose=False, headless=True)
    assert delivery_receipts.history(job["id"])["records"][0]["outcome"] == "delivered"
    assert executions.get_execution(eid)["delivery_outcome"] == "delivered"


def test_transport_ack_without_evidence_is_not_an_incident_alert(home, monkeypatch):
    (home / "config.yaml").write_text(
        "cron: {wrap_response: false}\nplatforms: {telegram: {enabled: true}}\n")

    async def transport_ack(*args, **kwargs):
        # An external sender returns success, but supplies no independent evidence.
        return {"success": True}

    monkeypatch.setattr("gateway.outbound.send._send_to_platform", transport_ack)
    job = jobs.create_job(None, "every 1h", name="Probe", script="check.py", no_agent=True,
                          deliver="local", failure_deliver="telegram:fixture",
                          failure_alert_cooldown_seconds=3600)
    eid = begin(job)
    assert jobs.reserve_failure_alert(job["id"], expected_fire_owner=None, queue_execution_id=eid)
    incident, _ = incidents.upsert_incident(job["id"], "missing inputs")
    from cron.incident_delivery import begin_alert

    begin_alert(job["id"], eid, incident)
    delivery_queue.enqueue(eid, {**job, "execution_id": eid, "_failure_incident_id": incident},
                           "failure notice", for_failure=True)
    assert scheduler.drain_delivery_queue({}, None) == 1
    row = incidents.get_incident(incident)
    assert (row["state"], row["alerted_at"], row["alert_outcome"]) == ("detected", None, "unverified")
    assert row["undelivered_at"] is not None
    assert jobs.get_job(job["id"])["failure_alert_state"]["outcome"] == "unverified"


def test_firer_cannot_overwrite_confirmed_queued_alert_during_writeback(home):
    from cron.incident_delivery import begin_alert
    from cron.scheduler_bookkeeping import finish_completed_run

    job = jobs.create_job("Probe", "every 1h", deliver="bot-chat", failure_alert_cooldown_seconds=3600)
    eid = begin(job)
    assert jobs.reserve_failure_alert(job["id"], expected_fire_owner=None, queue_execution_id=eid)
    incident, _ = incidents.upsert_incident(job["id"], "probe failed")
    begin_alert(job["id"], eid, incident)
    queued = {**job, "execution_id": eid, "_failure_incident_id": incident}
    delivery_queue.enqueue(eid, queued, "alert", for_failure=True)
    assert delivery_queue.claim_next()["execution_id"] == eid

    # Power loss can occur after the gateway's durable transport write and before
    # incident or cooldown writeback. The firer can finish in that interval.
    assert delivery_queue._finish(eid, error=None, confirmed=True)
    observed = {**job, "execution_id": eid, "_canonical_delivery_id": eid,
                "last_delivery_queued": {"canonical": {"status": "pending", "execution_id": eid}}}
    run = scheduler._RunDelivery(job=observed, success=False, error="probe failed",
                                 delivery_attempted=True, should_deliver=True, failure_incident_id=incident)
    assert finish_completed_run(run, None, eid)
    assert incidents.get_incident(incident)["alert_outcome"] == "pending"

    scheduler.tick(verbose=False, headless=True)
    alert = incidents.get_incident(incident)
    assert (alert["state"], alert["alert_outcome"], alert["undelivered_at"]) == ("alerted", "delivered", None)
    assert jobs.get_job(job["id"])["failure_alert_state"]["request_outcome"] == "delivered"


def test_alert_interrupted_before_queue_write_cannot_strand_recovery_digest(home):
    from cron.incident_delivery import begin_alert

    script = home / "scripts" / "check.py"
    script.parent.mkdir()
    script.write_text("print('healthy')\n")
    job = jobs.create_job(None, "every 1h", name="Probe", script=script.name,
                          no_agent=True, deliver="local", failure_deliver="bot-chat")
    eid = begin(job)
    incident, _ = incidents.upsert_incident(job["id"], "probe failed before sending")
    begin_alert(job["id"], eid, incident)
    assert executions.give_up_execution(eid, reason="Firer interrupted before queue publication")

    assert scheduler.run_one_job(jobs.get_job(job["id"]))
    assert incidents.get_incident(incident)["state"] == "resolved"
    assert delivery_queue.claim_next() is None
    scheduler.tick(verbose=False, headless=True)
    notice = delivery_queue.claim_next()
    assert "probe failed before sending" in notice["content"]
    assert "Delivery of these earlier failure alerts was not confirmed:" in notice["content"]
    assert delivery_queue.claim_next() is None


@pytest.mark.parametrize("prior_record", [
    "retained", "pruned", "deferred", "deferred-timeout", "projected-timeout", "projected-tombstone",
])
def test_terminal_alert_recovery_preserves_the_best_unsettled_evidence(home, monkeypatch, prior_record):
    from cron.incident_delivery import begin_alert

    script = home / "scripts" / "check.py"
    script.parent.mkdir()
    script.write_text("print('healthy')\n")
    job = jobs.create_job(None, "every 1h", name="Probe", script=script.name,
                          no_agent=True, deliver="local", failure_deliver="bot-chat",
                          failure_alert_cooldown_seconds=3600)
    eid = begin(job)
    assert jobs.reserve_failure_alert(job["id"], expected_fire_owner=None, queue_execution_id=eid)
    incident, _ = incidents.upsert_incident(job["id"], "probe failed during legacy delivery")
    begin_alert(job["id"], eid, incident)
    delivery_queue.enqueue(eid, {**job, "execution_id": eid, "_failure_incident_id": incident},
                           "alert", for_failure=True)
    projected = prior_record in {"projected-timeout", "projected-tombstone"}
    has_receipt = projected or prior_record in {"deferred", "deferred-timeout"}
    if has_receipt:
        message = bot_chat_message(job, "alert")
        owner_receipt(home, home, job, eid, message, "queued", diagnostic=True)
        assert scheduler.drain_delivery_queue({}, None) == 1
        owner_receipt(home, home, job, eid, message, "settled", diagnostic=True)

    # A release before the atomic alert writeback could commit this terminal
    # record (or prune it) and die before projecting the attempt into incidents.
    # The wait can also time out just before the sender publishes its manifest.
    queue_status = "unknown" if projected or prior_record == "deferred-timeout" else "delivered"
    finished = "2026-11-28T00:00:00+00:00"
    with sqlite3.connect(delivery_queue.queue_path()) as conn:
        if prior_record == "pruned":
            conn.execute("DELETE FROM deliveries WHERE execution_id=?", (eid,))
            conn.execute("""INSERT INTO delivery_tombstones (execution_id, terminal_status, finished_at)
                            VALUES (?, 'delivered', ?)""", (eid, finished))
        else:
            conn.execute("""UPDATE deliveries SET status=?, job_json='{}', content='', finished_at=?
                            WHERE execution_id=?""", (queue_status, finished, eid))
        if projected:
            conn.execute("""INSERT INTO failure_alert_results VALUES (?, ?, ?, 'unknown', 0)""",
                         (eid, job["id"], incident))
    assert executions.finish_execution(eid, success=False, delivery_outcome=queue_status)
    assert scheduler.run_one_job(jobs.get_job(job["id"]))
    assert incidents.get_incident(incident)["alert_outcome"] == "pending"

    if projected:
        delivery_queue.project_failure_alerts()
        assert incidents.get_incident(incident)["alert_outcome"] == "unknown"
        if prior_record == "projected-tombstone":
            monkeypatch.setattr(delivery_queue, "MAX_TERMINAL_DELIVERIES", 0)
            delivery_queue.recover_abandoned()
    scheduler.tick(verbose=False, headless=True)
    alert = incidents.get_incident(incident)
    audit = jobs.get_job(job["id"])["failure_alert_state"]
    assert delivery_queue.get_status(eid)["status"] == queue_status
    if has_receipt and not projected:
        assert (alert["alert_outcome"], audit["request_outcome"]) == ("delivered", "delivered")
    else:
        expected = "unknown" if projected else "unverified"
        assert (alert["alert_outcome"], audit["request_outcome"]) == (expected, expected)
        digest = delivery_queue.claim_next()
        assert "probe failed during legacy delivery" in digest["content"]
    scheduler.tick(verbose=False, headless=True)
    assert delivery_queue.claim_next() is None


@pytest.mark.parametrize("damage", ["pending", "owner", "missing_status"])
def test_bad_legacy_receipt_leaves_only_its_execution_pending(home, damage, caplog):
    from cron.bot_chat_settle import reconcile

    job = jobs.create_job("Sample", "every 1h", deliver="local")
    pending = home / "cron" / "bot_chat_pending"
    pending.mkdir(exist_ok=True)
    bad_id, good_id = "a" * 32, "b" * 32
    attempts = []
    for key in (bad_id, good_id):
        eid = begin(job)
        attempts.append(eid)
        executions.finish_execution(eid, success=True, delivery_outcome="queued")
        # Recreate the old on-disk format, which the current scheduler no longer writes.
        with executions._transaction() as conn:
            conn.execute("UPDATE executions SET deferred_delivery_ids=? WHERE id=?", (json.dumps([key]), eid))
    (pending / f"{good_id}.json").write_text(json.dumps({"id": good_id, "status": "settled"}))
    broken = pending / f"{bad_id}.json"
    if damage == "pending":
        broken.write_text("{")
    elif damage == "owner":
        broken.write_text(json.dumps({"id": bad_id, "status": "queued", "home": str(home)}))
        broken = home / "runtime" / DELIVERY_DIR_NAME / f"{bad_id}.json"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_text("[]")
    else:
        broken.write_text(json.dumps({"id": bad_id}))
    evidence = broken.read_bytes()

    reconcile()

    assert [executions.get_execution(eid)["delivery_outcome"] for eid in attempts] == ["queued", "delivered"]
    assert broken.read_bytes() == evidence
    assert attempts[0] in caplog.text


def test_auto_disable_notice_preserves_run_verification_and_uses_event_identity(home):
    from cron.scheduler_delivery import _record_delivery_verification

    job = jobs.create_job("Sample", "0 * * * *", timezone="UTC",
                          schedule_error_policy="openclaw-v2026.9.1-agent",
                          schedule_auto_disable_profile="default")
    for _ in range(10):
        assert jobs.mark_job_run(job["id"], False, "temporary error")
    jobs.update_job(job["id"], {"last_delivery_unverified": ["sample:run"]})
    notice = delivery_queue.claim_next()
    _record_delivery_verification(notice["job"], ["sample:notice"])

    saved = jobs.get_job(job["id"])
    assert (saved["last_delivery_unverified"], notice["job"].get("execution_id")) == (
        ["sample:run"], saved["auto_disabled"]["notification_id"])
