"""ACP turn end with background jobs still running.

T3 runs each Hermes ACP adapter in a transient systemd scope (KillMode=control-group), and a
background ``terminal`` job lives in the same cgroup. When T3 stops the scope after a delegated
turn ends, every job dies unfinished, including ``persist_on_release`` jobs, and no completion
notice could have reached the agent anyway. So an ACP turn must not end
while jobs the agent started are still running.

``finish_text_response`` re-prompts a text stop that would end an ACP turn with owned jobs running,
at most ``OWNED_JOBS_NUDGE_LIMIT`` times per user turn, asking the agent to wait for each job or
kill it on purpose. The ACP adapter's ``_finish_turn`` appends ``owned_jobs_notice`` to any reply
that still leaves jobs running, and logs one WARNING with their ids.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("agent.conversation_loop")

# Text stops re-prompted per user turn while owned jobs run. A count of text stops, not of waits:
# after one nudge the model may call process_manage wait as many times as it needs (each call is
# capped at TERMINAL_TIMEOUT, 180 s by default), and only a reply that ends the turn again counts.
# 2 matches the stall, degenerate and progress-line guards. It bounds the cost for a session that
# deliberately leaves a server running at two short extra calls per turn.
OWNED_JOBS_NUDGE_LIMIT = 2

# Starts with the background-process prefix the context compressor already classifies as a
# synthetic row (``_BACKGROUND_PROCESS_NOTIFICATION_PREFIX``), so compaction never takes the
# nudge for the user's request.
_NUDGE_HEAD = "[IMPORTANT: Background process check: your reply would end this turn while "


def running_owned_jobs(agent: Any) -> list[dict[str, Any]]:
    """Running ``process_registry`` sessions this agent started, ``persist_on_release`` ones
    included. Ownership is ``owner_task_id`` in ``agent._process_owner_task_ids``, the rule the
    agent-close sweep uses."""
    owners = set(getattr(agent, "_process_owner_task_ids", None) or ())
    if not owners:
        return []
    from terminal_backends.process_registry import process_registry

    return [
        p for p in process_registry.list_sessions()
        if p.get("status") == "running" and p.get("owner_task_id") in owners
    ]


def acp_turn_end_jobs(agent: Any) -> list[dict[str, Any]]:
    """The jobs to re-prompt about, only inside an ACP turn; outside one, ``[]``
    without touching the registry. ``process_manage`` is often absent from ``valid_tool_names``:
    tool_search defers it by default and the model reaches it through ``tool_call``."""
    from tools.terminal_tool_background import in_acp_turn

    if not in_acp_turn():
        return []
    return running_owned_jobs(agent)


def _short_command(command: Any) -> str:
    """The command as the nudge and the ACP notice show it: secrets masked first (the notice leaves
    the process for the ACP client, like ``process_manage`` listings), then one line, 80 chars."""
    from agent.redact import redact_for_egress

    text = " ".join(redact_for_egress(str(command or "")).split())
    return text if len(text) <= 80 else text[:77] + "..."


def _job_lines(jobs: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {j['session_id']}: `{_short_command(j.get('command'))}` (running {j.get('uptime_seconds', 0)}s)"
        for j in jobs
    )


def owned_jobs_nudge(jobs: list[dict[str, Any]]) -> str:
    """The continuation prompt naming each running job."""
    count = f"{len(jobs)} background job{'' if len(jobs) == 1 else 's'} you started"
    return (
        f"{_NUDGE_HEAD}{count} {'is' if len(jobs) == 1 else 'are'} still running:\n{_job_lines(jobs)}\n"
        "This ACP session cannot notify you when they finish, and the client may stop this session, "
        "and every process in it, as soon as your turn ends. Before your final reply, for each job "
        "either wait for it with process_manage(action='wait', session_id=...), repeating the call "
        "while it reports the process still running (each wait is capped), or stop it on purpose "
        "with process_manage(action='kill', session_id=...) and say so in your reply. If "
        "process_manage is not in your tool list, call it through tool_call. Then give your final "
        "reply.]"
    )


def log_owned_jobs_nudge(jobs: list[dict[str, Any]], attempt: int) -> None:
    logger.info(
        "Owned-jobs guard: ACP turn ending with %d running background job(s) %s — re-prompting (%d/%d)",
        len(jobs), ", ".join(j["session_id"] for j in jobs), attempt, OWNED_JOBS_NUDGE_LIMIT,
    )


def owned_jobs_notice(agent: Any, session_id: str) -> Optional[str]:
    """The visible notice for an ACP reply that ends with owned jobs running, else None. Logs one
    WARNING naming the jobs. The adapter calls it from ``_finish_turn`` for every turn that returns
    and was not cancelled or interrupted, not only a text stop past the nudges. A turn that raises
    fails as a JSON-RPC error and gets no notice."""
    jobs = running_owned_jobs(agent)
    if not jobs:
        return None
    logger.warning(
        "ACP turn on session %s ended with %d background job(s) still running; they will be "
        "killed when the T3 session closes: %s",
        session_id, len(jobs), ", ".join(j["session_id"] for j in jobs),
    )
    named = "; ".join(f"{j['session_id']} (`{_short_command(j.get('command'))}`)" for j in jobs)
    return (
        f"\n\n⚠️ Turn ended with {len(jobs)} background job{'' if len(jobs) == 1 else 's'} still "
        f"running; {'it' if len(jobs) == 1 else 'they'} will be killed when the T3 session closes: {named}"
    )
