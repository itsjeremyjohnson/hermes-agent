"""Read and run legacy job settings through the normal cron entry points."""
import json

from cron import jobs, scheduler


def test_jobs_load_legacy_schedule_timezone(tmp_path):
    store = tmp_path / "cron"
    store.mkdir()
    (store / "jobs.json").write_text(json.dumps({"jobs": [{
        "id": "brief",
        "prompt": "summarize",
        "schedule": {"kind": "cron", "expr": "0 9 * * *", "timezone": "America/Chicago"},
    }]}), encoding="utf-8")
    with jobs.use_cron_store(tmp_path):
        job = jobs.get_job("brief")
        assert job["timezone"] == "America/Chicago"
        assert job["schedule"] == {"kind": "cron", "expr": "0 9 * * *"}
        jobs.update_job("brief", {"timezone": None})
        assert jobs.get_job("brief").get("timezone") is None


def test_stored_script_byte_limit_retains_output_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "report.py").write_text(
        "print('x' * 100000 + ' report done', end='')\n",
        encoding="utf-8",
    )
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(None, "every 1h", no_agent=True, script="report.py",
                              script_max_output_bytes=11, script_timeout_seconds=10)
        success, _, response, error = scheduler.run_job(jobs.get_job(job["id"]))
    assert (success, response, error) == (True, "report done", None)


def test_saved_anchored_interval_preserves_elapsed_cadence(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    now = datetime(2026, 11, 27, 12, 5, tzinfo=UTC)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    # An anchor at exactly noon and a previous start at 12:03.
    assert jobs.compute_next_run(
        {"kind": "interval", "minutes": 10, "anchor_ms": 1795780800000},
        "2026-11-27T12:05:00+00:00",
    ) == "2026-11-27T12:10:00+00:00"
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("test", "every 10m")
        jobs.update_job(job["id"], {"schedule": {
            "kind": "interval", "minutes": 10, "anchor_ms": 1795780800000,
        }})
        assert jobs.mark_job_run(job["id"], True, started_at="2026-11-27T12:03:00+00:00")
        assert jobs.get_job(job["id"])["next_run_at"] == "2026-11-27T12:13:00+00:00"


def test_failure_alert_cooldown_reopens_after_a_successful_run(tmp_path):
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("test", "every 10m", failure_alert_cooldown_seconds=3600)
        key = job["id"]
        assert jobs.reserve_failure_alert(key, expected_fire_owner=None, queue_execution_id="attempt-one") is True
        assert jobs.reserve_failure_alert(key, expected_fire_owner=None, queue_execution_id="attempt-one") is True
        assert jobs.reserve_failure_alert(key, expected_fire_owner=None, queue_execution_id="attempt-two") is False
        assert jobs.mark_job_run(key, True)
        assert jobs.reserve_failure_alert(key, expected_fire_owner=None) is True


def test_blocked_anchored_job_uses_failure_cadence(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    monkeypatch.setattr(jobs, "_hermes_now", lambda: datetime(2026, 11, 27, 12, 5, tzinfo=UTC))
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job("test", "every 10m")
        jobs.update_job(job["id"], {"schedule": {
            "kind": "interval", "minutes": 10, "anchor_ms": 1795780800000,
        }})
        assert jobs.mark_job_run(job["id"], False, status="blocked_config", started_at="2026-11-27T12:03:00+00:00")
        assert jobs.get_job(job["id"])["next_run_at"] == "2026-11-27T12:15:00+00:00"


def test_first_permanent_failure_uses_command_start_time(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    monkeypatch.setattr(jobs, "_hermes_now", lambda: datetime(2026, 11, 27, 12, 5, tzinfo=UTC))
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(None, "every 10m", no_agent=True, script="report.py")
        jobs.update_job(job["id"], {"schedule": {
            "kind": "interval", "minutes": 10, "anchor_ms": 1795780800000,
            "error_policy": "openclaw-v2026.9.1-command", "auto_disable_profile": "reports",
        }})
        assert jobs.mark_job_run(job["id"], False, error="invalid input",
                                 started_at="2026-11-27T12:03:00+00:00")
        assert jobs.get_job(job["id"])["next_run_at"] == "2026-11-27T12:13:00+00:00"
