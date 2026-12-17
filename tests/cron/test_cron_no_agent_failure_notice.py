"""Script errors keep line boundaries and are truncated only at a complete line."""

from __future__ import annotations

import importlib

import pytest

FIVE_LINES = [
    f"[CRON_FAILURE] line {n}: " + "https://client-site.example/a-long-landing-page-path/ unverified ".ljust(78, "x")
    for n in range(1, 6)
]

# Model a long, multiline diagnostic.
FINALIZER_ERROR = "\n".join(
    ["Script exited with code 1", "stdout:", "[CRON_FAILURE]",
     "Example coverage did not pass on 2000-01-01: 4 coverage attempts, none passed QC and "
     "finalization."]
    + [f"- Client {n:02d} https://client-{n:02d}.example.com/services/page-{n:02d}/: unverified"
       for n in range(1, 28)]
    + ["Next: clear the named URLs or blockers. The first slot tomorrow repeats coverage."]
)
NO_AGENT_JOB = {"id": "000000000abc", "name": "Sample report generator",
                "no_agent": True, "script": "report-build.py"}


def _quiet_ledger(monkeypatch):
    import cron.scheduler as s
    monkeypatch.setattr(s, "_upsert_incident_for_failure", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(s, "load_config", dict)
    monkeypatch.setattr(s, "get_fallback_chain", lambda cfg: [])


def _failure_notice(job, error):
    from cron.scheduler import _compose_run_delivery  # current module: slack_env reloads it
    text, *_ = _compose_run_delivery(
        job, success=False, error=error, final_response="", output_file=None)
    return text


@pytest.fixture
def slack_env(tmp_path, monkeypatch):
    """Real HERMES_HOME, job store, script runner and run_one_job; only the Slack send that would
    leave the process is captured, at the platform-registry sender seam."""
    home = tmp_path / ".hermes"
    (home / "scripts").mkdir(parents=True)
    (home / "cron").mkdir()
    (home / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_constants
    importlib.reload(hermes_constants)
    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.scheduler
    importlib.reload(cron.scheduler)

    sent = []

    async def fake_sender(pconfig, chat_id, message, *, thread_id=None,
                          media_files=None, force_document=False, caption=None):
        sent.append(message)
        return {"success": True, "chat_id": chat_id, "message_id": "1.2"}

    import gateway.platform_registry as reg
    import hermes_cli.plugins as hp

    entry = reg.platform_registry.get("slack")
    if entry is None:
        hp.discover_plugins()
        entry = reg.platform_registry.get("slack")
    if entry is None:
        pytest.skip("slack platform entry not registered")
    monkeypatch.setattr(entry, "standalone_sender_fn", fake_sender)
    monkeypatch.setattr(hp, "discover_plugins", lambda *a, **k: None)
    return home, sent


def test_failed_script_delivers_every_failure_line(slack_env):
    home, sent = slack_env
    from cron.jobs import create_job, get_job
    from cron.scheduler import run_one_job

    (home / "scripts" / "fails.sh").write_text(
        "#!/usr/bin/env bash\n" + "".join(f"echo '{line}'\n" for line in FIVE_LINES) + "exit 1\n")
    job = create_job(prompt=None, schedule="every 5m", script="fails.sh", no_agent=True,
                     deliver="slack:D0MAIN")

    assert run_one_job(get_job(job["id"])) is True

    assert len(sent) == 1
    lines = sent[0][sent[0].index("⚠️ Cron"):].splitlines()
    assert lines[0] == f"⚠️ Cron '{job['name']}' failed:"
    assert lines[1:8] == ["Script exited with code 1", "stdout:", *FIVE_LINES]
    assert f"`hermes cron runs {job['id']}`" in sent[0]
    assert get_job(job["id"])["last_status"] == "error"


def test_finalizer_failure_text_arrives_whole(monkeypatch):
    _quiet_ledger(monkeypatch)
    notice = _failure_notice(NO_AGENT_JOB, FINALIZER_ERROR)
    assert notice.startswith(f"⚠️ Cron 'Sample report generator' failed:\n{FINALIZER_ERROR}\n\n")
    assert "See the full run with `hermes cron runs 000000000abc`" in notice
    assert "shortened" not in notice


def test_runaway_script_text_is_cut_on_a_line_boundary_and_says_so(monkeypatch):
    _quiet_ledger(monkeypatch)
    lines = [f"row {n:04d} " + "y" * 91 for n in range(200)]  # 100 characters each
    notice = _failure_notice(NO_AGENT_JOB, "\n".join(lines))
    body = notice.split("\n\nSee the full run with", 1)[0].splitlines()
    assert body[0] == "⚠️ Cron 'Sample report generator' failed:"
    assert body[1:-1] == lines[:34]
    assert body[-1] == ("… shortened: the first 3433 of 20199 characters are shown; "
                        "the saved run has all of it.")
    assert "`hermes cron runs 000000000abc`" in notice


def test_agent_failure_keeps_the_one_line_summary(monkeypatch):
    _quiet_ledger(monkeypatch)
    job = {"id": "ab12cd34", "name": "Morning brief"}
    notice = _failure_notice(job, "RuntimeError: " + "\n".join(FIVE_LINES))
    summary = notice.split(" See the full run with ", 1)[0]
    assert "\n" not in summary
    assert summary == ("⚠️ Cron 'Morning brief' failed: "
                       + " ".join(FIVE_LINES)[:177].rstrip() + "....")


def test_no_agent_script_timeout_keeps_the_timeout_notice(monkeypatch):
    _quiet_ledger(monkeypatch)
    notice = _failure_notice(NO_AGENT_JOB, "Script timed out after 900s: /x/report-build.py")
    assert notice.startswith(
        "⚠️ Cron 'Sample report generator' failed: its script timed out. "
        "No model was invoked.")
