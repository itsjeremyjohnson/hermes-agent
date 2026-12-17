"""Google Chat policy and thread routing at the adapter's public boundary."""
import asyncio

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.outbound.targets import resolve_send_target
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_envelope import check_native_route
from gateway.session_ingress_context import native_callback, register_transport_home
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from plugins.platforms.google_chat.adapter import GoogleChatAdapter


def _clear_gchat_authz_env(monkeypatch) -> None:
    for key in (
        "GOOGLE_CHAT_ALLOWED_USERS",
        "GOOGLE_CHAT_ALLOW_ALL_USERS",
        "GOOGLE_CHAT_GROUP_ALLOWED_USERS",
        "GOOGLE_CHAT_GROUP_ALLOWED_CHATS",
        "GOOGLE_CHAT_DM_POLICY",
        "GOOGLE_CHAT_GROUP_POLICY",
        "GATEWAY_ALLOWED_USERS",
        "GATEWAY_ALLOW_ALL_USERS",
    ):
        monkeypatch.delenv(key, raising=False)


def _runner_with_gchat(tmp_path, extra: dict) -> tuple[GatewayRunner, GoogleChatAdapter]:
    platform_cfg = PlatformConfig(enabled=True, extra=extra)
    runner = GatewayRunner(
        GatewayConfig(
            sessions_dir=tmp_path / "sessions",
            platforms={Platform("google_chat"): platform_cfg},
        )
    )
    adapter = GoogleChatAdapter(platform_cfg)
    adapter._thread_count_store._path = tmp_path / "google_chat_thread_counts.json"
    runner.adapters = {Platform("google_chat"): adapter}
    return runner, adapter


def _gchat_source(
    adapter: GoogleChatAdapter,
    chat_id: str,
    user_id: str,
    *,
    chat_type: str = "group",
    user_id_alt: str | None = None,
) -> SessionSource:
    return adapter.build_source(
        chat_id=chat_id,
        chat_type=chat_type,
        user_id=user_id,
        user_id_alt=user_id_alt,
        user_name="Test User",
    )


@pytest.mark.asyncio
async def test_chat_group_policy_only_admits_the_configured_space():
    adapter = GoogleChatAdapter(PlatformConfig(enabled=True, extra={
        "group_policy": "allowlist", "dm_policy": "disabled", "require_mention": False,
        "groups": {"spaces/allowed": {"users": ["users/alice"]}},
    }))
    received = []
    accepted = asyncio.Event()

    async def handler(event):
        received.append((event.source.chat_id, event.source.user_id, event.text))
        if event.text == "accepted":
            accepted.set()

    adapter.set_message_handler(handler)
    for space, user, text in (("other", "alice", "wrong space"), ("allowed", "other", "wrong sender"),
                              ("allowed", "alice", "accepted")):
        await adapter.dispatch_http_event({
            "type": "MESSAGE",
            "space": {"name": f"spaces/{space}", "type": "SPACE"},
            "message": {"name": f"spaces/{space}/messages/{user}", "text": text,
                        "sender": {"name": f"users/{user}", "type": "HUMAN"}},
        })
    await asyncio.wait_for(accepted.wait(), timeout=3)
    assert received == [("spaces/allowed", "users/alice", "accepted")]


def test_chat_thread_target_carries_both_resource_ids():
    assert resolve_send_target("google_chat", "spaces/room/threads/topic") == (
        "spaces/room", "spaces/room/threads/topic", None)
    chat, thread, error = resolve_send_target("google_chat", "spaces/room:spaces/other/threads/topic")
    assert (chat, thread) == (None, None)
    assert error


@pytest.mark.asyncio
async def test_chat_group_policy_admits_durable_native_and_rechecks_replay(tmp_path, monkeypatch):
    """Source-parity Google Chat groups pass durable admission and re-check live membership on replay."""
    _clear_gchat_authz_env(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner, adapter = _runner_with_gchat(tmp_path, {
        "dm_policy": "pairing",
        "group_policy": "allowlist",
        "require_mention": True,
        "groups": {
            "spaces/demo": {
                "enabled": True,
                "users": ["users/alice", "carol@example.com"],
            }
        },
    })
    authority = await initialize_session_authority(
        runner, profile_id="default", instance_id="gchat-policy-test"
    )
    home = get_hermes_home().resolve()
    register_transport_home(runner, None, home)

    async def _admit(source: SessionSource, msg_id: str, text: str = "hello"):
        event = MessageEvent(
            text=text, message_type=MessageType.TEXT, message_id=msg_id, source=source
        )
        with native_callback(runner, event, home):
            return await authority.admit_native(event)

    alice_src = _gchat_source(adapter, "spaces/demo", "users/alice")
    alice_receipt = await _admit(alice_src, "m-alice", "check drive")
    alice_rows = authority.persistence.admissions.list(
        session_id=alice_receipt.ref.session_id, pending_only=False
    )
    alice_payload = alice_rows[-1].payload
    assert alice_payload["text"] == "check drive"
    await check_native_route(
        runner, alice_payload, alice_receipt.ref.session_id, alice_src, adapter
    )

    # Verified email grant on user_id_alt survives admission and replay deserialization.
    carol_src = _gchat_source(
        adapter, "spaces/demo", "users/carol-resource", user_id_alt="CAROL@example.com"
    )
    carol_receipt = await _admit(carol_src, "m-carol", "check hubspot")
    carol_rows = authority.persistence.admissions.list(
        session_id=carol_receipt.ref.session_id, pending_only=False
    )
    await check_native_route(
        runner, carol_rows[-1].payload, carol_receipt.ref.session_id, carol_src, adapter
    )

    # Unlisted sender, unlisted space, and wrong-case space are refused.
    for bad_src, msg_id in (
        (_gchat_source(adapter, "spaces/demo", "users/mallory"), "m-mallory"),
        (_gchat_source(adapter, "spaces/other", "users/alice"), "m-other-space"),
        (_gchat_source(adapter, "spaces/Demo", "users/alice"), "m-wrong-case"),
    ):
        with pytest.raises(AuthorityRefusal) as exc_info:
            await _admit(bad_src, msg_id)
        assert exc_info.value.reason == "permission_denied"
        assert exc_info.value.field == "user_not_authorized"

    # Revoking Alice from the live space allowlist must deny replay of her queued message.
    adapter._groups["spaces/demo"]["allow_from"] = ["carol@example.com"]
    with pytest.raises(AuthorityRefusal) as revoked_exc:
        await check_native_route(
            runner, alice_payload, alice_receipt.ref.session_id, alice_src, adapter
        )
    assert revoked_exc.value.reason == "permission_denied"
    assert revoked_exc.value.field == "user_not_authorized"


def test_chat_own_policy_recheck_enforces_scope_and_dm_allowlist(tmp_path, monkeypatch):
    """Non-delegated checks enforce DM pairing/allowlist, scope intersection, and space policy."""
    _clear_gchat_authz_env(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Pairing DM policy + group allowlist: group member (and stale allow_from) cannot bypass DM pairing or ambiguous scope.
    runner_pair, adapter_pair = _runner_with_gchat(tmp_path / "pair", {
        "dm_policy": "pairing",
        "allow_from": ["users/alice"],
        "group_policy": "allowlist",
        "groups": {
            "spaces/enabled": {"enabled": True, "users": ["users/alice"]},
            "spaces/disabled": {"enabled": False, "users": ["users/alice"]},
        },
    })
    assert runner_pair._is_user_authorized_for_source(
        _gchat_source(adapter_pair, "spaces/enabled", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is True
    assert runner_pair._is_user_authorized_for_source(
        _gchat_source(adapter_pair, "spaces/enabled", "users/mallory", chat_type="group"),
        allow_adapter_delegation=True,
    ) is False
    assert runner_pair._is_user_authorized_for_source(
        _gchat_source(adapter_pair, "spaces/disabled", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is False
    assert runner_pair._is_user_authorized_for_source(
        _gchat_source(adapter_pair, "spaces/dm-1", "users/alice", chat_type="dm"),
        allow_adapter_delegation=False,
    ) is False
    assert runner_pair._is_user_authorized_for_source(
        _gchat_source(adapter_pair, "spaces/enabled", "users/alice", chat_type=""),
        allow_adapter_delegation=False,
    ) is False

    # DM allowlist + group allowlist: exact DM/email matching and blank-scope intersection.
    runner_dm, adapter_dm = _runner_with_gchat(tmp_path / "dm", {
        "dm_policy": "allowlist",
        "allow_from": ["users/alice", "carol@example.com"],
        "group_policy": "allowlist",
        "groups": {"spaces/enabled": {"enabled": True, "users": ["users/alice"]}},
    })
    assert runner_dm._is_user_authorized_for_source(
        _gchat_source(adapter_dm, "spaces/dm-1", "users/alice", chat_type="dm"),
        allow_adapter_delegation=False,
    ) is True
    assert runner_dm._is_user_authorized_for_source(
        _gchat_source(adapter_dm, "spaces/dm-1", "users/carol-id", chat_type="dm", user_id_alt="CAROL@example.com"),
        allow_adapter_delegation=False,
    ) is True
    assert runner_dm._is_user_authorized_for_source(
        _gchat_source(adapter_dm, "spaces/dm-1", "users/mallory", chat_type="dm"),
        allow_adapter_delegation=False,
    ) is False
    # Blank chat_type admits only when BOTH group and DM lists authorize the sender.
    assert runner_dm._is_user_authorized_for_source(
        _gchat_source(adapter_dm, "spaces/enabled", "users/alice", chat_type=""),
        allow_adapter_delegation=False,
    ) is True
    assert runner_dm._is_user_authorized_for_source(
        _gchat_source(adapter_dm, "spaces/enabled", "users/carol-id", chat_type="", user_id_alt="carol@example.com"),
        allow_adapter_delegation=False,
    ) is False

    # group_policy: open fails closed except for an exact-cased space with a sender list.
    runner_open, adapter_open = _runner_with_gchat(tmp_path / "open", {
        "dm_policy": "disabled",
        "group_policy": "open",
        "groups": {"spaces/MixedCase": {"enabled": True, "users": ["users/alice"]}},
    })
    assert runner_open._is_user_authorized_for_source(
        _gchat_source(adapter_open, "spaces/MixedCase", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is True
    assert runner_open._is_user_authorized_for_source(
        _gchat_source(adapter_open, "spaces/MixedCase", "users/mallory", chat_type="group"),
        allow_adapter_delegation=False,
    ) is False
    assert runner_open._is_user_authorized_for_source(
        _gchat_source(adapter_open, "spaces/mixedcase", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is False
    assert runner_open._is_user_authorized_for_source(
        _gchat_source(adapter_open, "spaces/unlisted", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is False

    # group_policy: disabled denies even listed senders.
    runner_dis, adapter_dis = _runner_with_gchat(tmp_path / "dis", {
        "dm_policy": "disabled",
        "group_policy": "disabled",
        "groups": {"spaces/enabled": {"enabled": True, "users": ["users/alice"]}},
    })
    assert runner_dis._is_user_authorized_for_source(
        _gchat_source(adapter_dis, "spaces/enabled", "users/alice", chat_type="group"),
        allow_adapter_delegation=False,
    ) is False


def test_pairing_email_grants_require_the_full_address(tmp_path, monkeypatch):
    _clear_gchat_authz_env(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner, adapter = _runner_with_gchat(tmp_path, {"dm_policy": "pairing"})
    source = _gchat_source(adapter, "spaces/dm", "users/reader", chat_type="dm",
                           user_id_alt="reader7@example.test")
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "reader7")
    assert not runner._is_user_authorized_for_source(source, allow_adapter_delegation=False)
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "reader7@example.test")
    assert runner._is_user_authorized_for_source(source, allow_adapter_delegation=False)


def test_disabled_space_denies_listed_sender_even_with_open_policy_and_global_allow_all(tmp_path, monkeypatch):
    _clear_gchat_authz_env(monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    runner, adapter = _runner_with_gchat(tmp_path, {
        "group_policy": "open",
        "require_mention": False,
        "groups": {"spaces/closed": {"enabled": False, "users": ["users/reader"]}},
    })
    space = {"name": "spaces/closed", "type": "SPACE"}
    message = {"sender": {"name": "users/reader", "type": "HUMAN"}, "text": "Example"}
    source = _gchat_source(adapter, space["name"], "users/reader")

    intake = adapter._should_accept_inbound(message, space)
    live = runner._is_user_authorized_for_source(source, allow_adapter_delegation=True)
    replay = runner._is_user_authorized_for_source(source, allow_adapter_delegation=False)
    assert (intake, live, replay) == (False, False, False)
