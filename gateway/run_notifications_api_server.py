"""api_server (stateless) delivery for GatewayRunner: self-post wakes, async-delegation delivery
rows, and the served profile that owns a raw session id.

Split out of ``gateway/run_notifications.py``; bound onto ``GatewayRunner`` through
``GatewayNotificationsMixin``. An async-delegation completion is persisted as a delivery row on the
api_server session, never self-posted as a new turn; while the parent's own turn holds the session
lease that row is refused, and the completion waits for the turn to end without spending its
delivery budget.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import time
from typing import Callable, Optional

from gateway.config import Platform
from gateway.session import SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


class _DelegationPersistFailed(Exception):
    """An api_server async-delegation delivery row could not be written. Raised only to a durable
    caller (``raise_not_accepted``), which settles the claim by ``cause``: ``turn_lease`` (the parent
    turn still owns the session, ) defers without spending an attempt; any other cause releases."""

    def __init__(self, session_id: str, error: BaseException):
        from storage_errors import classify_persistence_error
        super().__init__(f"{session_id}: {error}")
        self.session_id, self.error, self.cause = session_id, error, classify_persistence_error(error)


class GatewayApiServerDeliveryMixin:
    """api_server delivery methods for ``GatewayNotificationsMixin``."""

    async def _self_post_api_server(
        self, adapter, synth_text: str, raw_sid: str, evt: dict, *, raise_failure: bool = False,
    ) -> bool:
        """Deliver to a non-push (api_server) session by raw session id.

        Async-delegation completions are persisted as a durable delivery row — after the parent
        turn's event.complete the CLIENT owns the next turn on this stateless surface, so never
        self-post them as a new role=user prompt. Other watch events wake the session via self-post.
        ``raise_failure`` (the durable delivery path) raises ``_DelegationPersistFailed`` for a failed
        delivery row instead of logging and returning False, so the caller can settle by its cause.
        """
        from gateway.run_notifications import _mark_internal_notification
        from gateway.wake import deliver_wake, persist_delegation_delivery
        scope = contextlib.nullcontext()
        info_level = logging.INFO
        if evt.get("type") == "async_delegation":
            if (did := str(evt.get("delegation_id") or "")) and did in self._lease_deferrals():
                info_level = logging.DEBUG  # one INFO per lease wait, not one per watcher tick
            info = "Async delegation completion — persisting delivery row for api_server session %s (no wake turn)"
            fail = "Async delegation delivery persist failed for session %s: %s"
            deliver = lambda: persist_delegation_delivery(adapter, text=synth_text, session_id=raw_sid, evt=evt)
        else:
            info = "Watch pattern notification — waking api_server session %s via self-post"
            fail = "Watch notification self-post wake failed for session %s: %s"
            from agent.notification_presentation import diagnostic_process_event
            try:
                served = await asyncio.to_thread(self._served_api_server_wake_profile, evt, raw_sid)
            except LookupError as e:
                logger.warning(fail, raw_sid, e)
                return False
            if served:
                # The wake runs in the OWNING profile's scope, in-process (see ``deliver_wake``):
                # the raw event carries no profile, so a completion scope was never installed.
                from gateway.run import _async_profile_runtime_scope
                source = SessionSource(platform=Platform.API_SERVER, chat_id=raw_sid, profile=served)
                scope = _async_profile_runtime_scope(self._resolve_profile_home_for_source(source))
            deliver = lambda: deliver_wake(adapter, text=_mark_internal_notification(synth_text), session_id=raw_sid, profile=served,
                notification_category="diagnostic" if diagnostic_process_event(evt) else "result")
        try:
            logger.log(info_level, info, raw_sid)
            async with scope:
                await deliver()
            return True
        except Exception as e:
            if raise_failure and evt.get("type") == "async_delegation":
                raise _DelegationPersistFailed(raw_sid, e) from e
            logger.warning(fail, raw_sid, e)
            return False

    def _lease_deferrals(self) -> dict:
        """delegation_id -> [deferral count, first deferral time] for api_server completions waiting
        on the parent's turn lease. In memory: it only sets log levels; the durable bound is the
        completion's own age."""
        return vars(self).setdefault("_api_lease_deferrals", {})

    def _served_api_server_wake_profile(self, evt: dict, raw_sid: str) -> Optional[str]:
        """The served (non-primary) profile whose own session store holds *raw_sid*, else ``None``
        (the default profile's HTTP self-post). Blocking: reads served ``state.db`` files.

        A served profile's ``api_server`` turn binds the RAW session id as its session key, so its
        completion event names no profile: the only ownership proof is the served profile's own
        store, exactly the rung the Kanban notifier applies. An event whose source DOES name a
        served profile (structured key / persisted origin) must be owned by that profile or it
        raises ``LookupError`` — never a wake in the default profile's store.
        """
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        from gateway.run import _multiplex_profile_homes
        from gateway.wake import session_owned_by_profile
        primary = getattr(self, "_primary_profile_name", None) or "default"
        hinted = str(getattr(self._build_process_event_source(evt), "profile", None) or "").strip()
        if hinted and hinted != primary:
            if session_owned_by_profile(self.config, hinted, raw_sid):
                return hinted
            raise LookupError(f"session is not in served profile {hinted!r}'s own store")
        return next((name for name, _home in _multiplex_profile_homes(self.config)
                     if name != primary and session_owned_by_profile(self.config, name, raw_sid)), None)

    @contextlib.asynccontextmanager
    async def _served_api_server_event_scope(self, evt: dict, raw_sid: str):
        """Scope of the served profile whose own store holds a raw api_server session (its events name no
        profile), else the launch profile's, as for any unrouted event."""
        from gateway.run import _async_profile_runtime_scope
        from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
        served = await asyncio.to_thread(self._served_api_server_wake_profile, evt, raw_sid)
        if served:
            source = SessionSource(platform=Platform.API_SERVER, chat_id=raw_sid, profile=served)
            scope = _async_profile_runtime_scope(self._resolve_profile_home_for_source(source))
        else:
            scope = async_launch_profile_scope_if_multiplexed()
        async with scope:
            yield

    def _defer_for_turn_lease(
        self, delegation_id: str, session_id: str, evt: dict,
    ) -> tuple[str, Optional[Callable[[], None]]]:
        """Settle a delivery row the parent's live turn lease refused: ``defer`` (the attempt
        is refunded and the next watcher tick retries) until the completion is older than the restart
        replay cap, then ``drop``. The lease refusal clears when the turn ends; a stale or dead
        holder's lease is reclaimed by the write itself, so only a live, refreshing turn waits here.
        A ``drop`` comes with its warning, which the caller logs once the ledger confirms the drop."""
        from agent.subagents.background import _MAX_COMPLETION_REPLAY_AGE_S
        now = time.time()
        # Only a named delegation is tracked: legacy events without an id must not share one entry.
        entry = self._lease_deferrals().setdefault(delegation_id, [0, now]) if delegation_id else [0, now]
        entry[0] += 1
        try:
            age = now - float(evt.get("completed_at") or evt.get("dispatched_at") or entry[1])
        except (TypeError, ValueError):
            age = now - entry[1]
        if age > _MAX_COMPLETION_REPLAY_AGE_S:
            return "drop", functools.partial(
                logger.warning,
                "Async delegation %s for api_server session %s terminally dropped: its active turn lease "
                "(turn_lease) refused the delivery row for %.1fh after completion (cap %.1fh); "
                "result remains queryable.", delegation_id or "<legacy>", session_id, age / 3600.0,
                _MAX_COMPLETION_REPLAY_AGE_S / 3600.0)
        logger.log(logging.INFO if delegation_id and entry[0] == 1 else logging.DEBUG,
                   "Async delegation %s: api_server session %s has an active turn (turn_lease); deferring "
                   "its delivery row until the turn ends, without spending a delivery attempt (deferral %d)",
                   delegation_id or "<legacy>", session_id, entry[0])
        return "defer", None
