"""Google Chat sender identity and access-policy helpers.

Resource ids (``users/{id}``) are compared exactly; only email forms fold case. Pairing and
allowlist checks may also accept the event's verified email. YAML settings under
``platforms.google_chat.extra`` win over the deprecated environment variables.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from gateway.platforms._shared import get_scoped_secret as _get_scoped_secret

logger = logging.getLogger("gateway.platforms.google_chat")
_parity_env_warned: set[str] = set()
# Direct Chat app-url tokens (OpenClaw googlechat auth.ts). Relay-email mode keeps a configured
# service-account email list; app-url mode is opt-in via http_events_app_principal.
_CHAT_ISSUER_EMAIL = "chat@system.gserviceaccount.com"
_ADDON_ISSUER_PATTERN = re.compile(r"^service-\d+@gcp-sa-gsuiteaddons\.iam\.gserviceaccount\.com$")
_TRUTHY_SETTING = {"1", "true", "yes", "on"}


def _truthy_setting(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY_SETTING


def _normalize_reply_to_mode(raw: Any, default: str = "first") -> str:
    """YAML 1.1 parses bare ``off`` as False. Do not use ``or`` (that maps False → first)."""
    if raw is None:
        return default
    if raw is False:
        return "off"
    mode = str(raw).strip().lower()
    return mode if mode in {"off", "first", "all"} else default


def _email_verified(claims: dict[str, Any]) -> bool:
    """OIDC email_verified is a boolean. Accept only True or the JWT string ``true``."""
    verified = claims.get("email_verified")
    return verified is True or verified == "true"


def _normalize_gchat_user_id(raw: Optional[str]) -> str:
    """Bare resource suffix, with the opaque id preserved exactly.

    Only a literal ``users/`` prefix is removed. ``users/AbC`` and ``users/abc``
    stay different. An email is not a resource id.
    """
    value = str(raw or "").strip()
    if "@" in value and not value.startswith("users/"):
        return value
    prefix = "users/"
    value = value.removeprefix(prefix)
    return value


def _gchat_email_key(value: str) -> Optional[str]:
    """Lowercased email, or None when *value* is a resource id.

    Mailbox comparison stays case-insensitive. A ``users/`` resource is never
    folded, including when its suffix contains ``@``.
    """
    if "@" not in value or value.startswith("users/"):
        return None
    return value.lower()


def _gchat_user_forms(raw: Optional[str]) -> set[str]:
    value = str(raw or "").strip()
    if not value:
        return set()
    email = _gchat_email_key(value)
    if email is not None:
        return {email}
    bare = _normalize_gchat_user_id(value)
    if not bare:
        return {value}
    return {value, bare, f"users/{bare}"}


def _gchat_user_matches(candidate: Optional[str], allowed: set[str]) -> bool:
    if not candidate or not allowed:
        return False
    allowed_forms: set[str] = set()
    for entry in allowed:
        allowed_forms.update(_gchat_user_forms(entry))
    return bool(_gchat_user_forms(candidate) & allowed_forms)


def _coerce_id_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = raw.split(",")
    elif isinstance(raw, (list, tuple, set)):
        parts = list(raw)
    else:
        parts = [raw]
    return [str(part).strip() for part in parts if str(part).strip()]


def _dm_allow_entries(extra: Any) -> set[str]:
    """DM allow entries from ``allow_from`` or ``allowFrom``.

    A scalar string is one entry (or a comma-separated list). ``set(scalar)``
    would turn ``users/123`` into individual characters and reject the sender.
    """
    data = extra if isinstance(extra, dict) else {}
    raw = data.get("allow_from")
    if raw is None:
        raw = data.get("allowFrom")
    return set(_coerce_id_list(raw))


def _normalize_gchat_groups(raw: Any) -> dict[str, dict[str, Any]]:
    """Translate config ``groups.<space>.users`` into adapter-owned allow_from for the
    gateway own-policy helper (``authz_mixin._adapter_group_has_sender_allowlist``)."""
    if not isinstance(raw, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for space, cfg in raw.items():
        space_id = str(space or "").strip()
        if not space_id:
            continue
        entry = cfg if isinstance(cfg, dict) else {}
        users = _coerce_id_list(entry.get("users") or entry.get("allow_from") or entry.get("allowFrom"))
        mention = entry.get("require_mention")
        if mention is None:
            mention = entry.get("requireMention")
        normalized[space_id] = {
            "enabled": _truthy_setting(entry.get("enabled"), True),
            "allow_from": users,
            "users": users,
            "require_mention": None if mention is None else _truthy_setting(mention),
            "allow_unmentioned_bot_threads": _truthy_setting(entry.get("allow_unmentioned_bot_threads"), False),
        }
    return normalized


def _http_event_identity_allowed(
    claims: dict[str, Any], *, app_principal: str, configured_emails: set[str],
) -> tuple[bool, str]:
    """App-principal mode accepts only Chat's app-url issuers (chat@system or addon+sub).
    Relay-email matching is used only when app_principal is unset."""
    if not _email_verified(claims):
        return False, "google_email_not_verified"
    email = str(claims.get("email") or "").strip().lower()
    if not email:
        return False, "unexpected_google_bearer_identity"
    if app_principal:
        if email == _CHAT_ISSUER_EMAIL:
            return True, ""
        if _ADDON_ISSUER_PATTERN.match(email):
            token_principal = str(claims.get("sub") or "").strip()
            if token_principal and token_principal == app_principal:
                return True, ""
            return False, "unexpected_google_addon_principal"
        return False, "invalid_google_chat_issuer"
    if configured_emails and email in configured_emails:
        return True, ""
    return False, "unexpected_google_bearer_identity"


def _parity_yaml_or_env(extra: dict[str, Any], key: str, env_name: str) -> Any:
    """Prefer ``platforms.google_chat.extra[key]``. Env is the deprecated fallback.

    A present YAML value wins, including ``require_mention: false``. A blank string
    is treated as unset. ``requireMention`` is the camelCase spelling of the same key.
    """
    data = extra if isinstance(extra, dict) else {}
    if key in data:
        value = data.get(key)
        if not (isinstance(value, str) and not str(value).strip()):
            return value
    if key == "require_mention" and "requireMention" in data:
        return data.get("requireMention")
    raw = _get_scoped_secret(env_name, None)
    if raw is None or not str(raw).strip():
        return None
    if env_name not in _parity_env_warned:
        _parity_env_warned.add(env_name)
        logger.warning(
            "%s is deprecated; set platforms.google_chat.extra.%s in config.yaml. "
            "Using the environment value because that YAML key is absent.",
            env_name, key,
        )
    return raw


class GoogleChatAccessMixin:
    """DM and group intake policy for ``GoogleChatAdapter`` (source-parity access).

    Reads the adapter's parsed settings: ``_dm_policy``, ``_group_policy``, ``_groups``,
    ``_require_mention``, ``_source_parity_access``, ``_bot_user``/``_bot_user_id`` and
    ``_http_events_service_account_email``.
    """

    def _configured_http_emails(self) -> set[str]:
        return {item.strip().lower() for item in self._http_events_service_account_email.split(",") if item.strip()}

    def _mention_targets(self) -> set[str]:
        targets = {"users/app", "app"}
        for raw in (self._bot_user, self._bot_user_id):
            targets.update(_gchat_user_forms(raw))
        return {item for item in targets if item}

    def _space_is_group(self, space: dict[str, Any]) -> bool:
        space_type = str(space.get("type") or space.get("spaceType") or "").upper()
        return space_type not in {"DIRECT_MESSAGE", "DM"}

    def _group_entry(self, space_name: str) -> Optional[dict[str, Any]]:
        # Space resource names are opaque and case-sensitive; no case-fold fallback.
        return self._groups.get(space_name)

    def _is_dm_allowed(self, sender_id: str) -> bool:
        """Strict DM authorization. Pairing does not imply access."""
        if self._dm_policy == "allowlist":
            return _gchat_user_matches(sender_id, _dm_allow_entries(self.config.extra))
        return False

    def _dm_sender_matches(self, sender_name: str, sender_email: str) -> bool:
        if sender_name and self._is_dm_intake_allowed(sender_name):
            return True
        return bool(sender_email) and sender_email != sender_name and self._is_dm_intake_allowed(sender_email)

    def _group_sender_matches(self, chat_id: str, sender_name: str, sender_email: str) -> bool:
        principal = sender_name or sender_email
        if self._is_group_sender_allowed(chat_id, principal):
            return True
        return bool(sender_email) and sender_email != principal and self._is_group_sender_allowed(chat_id, sender_email)

    def _is_dm_intake_allowed(self, sender_id: str) -> bool:
        principal = str(sender_id or "").strip()
        if not principal:
            return False
        if self._dm_policy in {"", "pairing"}:
            return True
        if self._dm_policy == "disabled":
            return False
        return self._is_dm_allowed(principal)

    def _is_group_allowed(self, chat_id: str) -> bool:
        if self._group_policy == "disabled":
            return False
        entry = self._group_entry(chat_id)
        if self._group_policy != "allowlist":
            return entry is None or entry.get("enabled", True)
        return bool(entry and entry.get("enabled"))

    def _is_group_sender_allowed(self, chat_id: str, sender_id: str) -> bool:
        entry = self._group_entry(chat_id)
        if not entry:
            return self._group_policy != "allowlist"
        allowed = set(entry.get("allow_from") or [])
        if not allowed:
            return False
        return _gchat_user_matches(sender_id, allowed)

    def _message_mentions_bot(self, msg: dict[str, Any]) -> bool:
        targets = self._mention_targets()
        for annotation in msg.get("annotations") or []:
            if not isinstance(annotation, dict):
                continue
            if str(annotation.get("type") or "").upper() != "USER_MENTION":
                continue
            mention = annotation.get("userMention") or annotation.get("user_mention") or {}
            user = mention.get("user") or {}
            name = user.get("name") or mention.get("name") or ""
            if _gchat_user_forms(name) & targets:
                return True
        return False

    def _group_requires_mention(self, space_name: str) -> bool:
        entry = self._group_entry(space_name)
        if entry and entry.get("require_mention") is not None:
            return bool(entry.get("require_mention"))
        return self._require_mention

    def _should_accept_inbound(self, msg: dict[str, Any], space: dict[str, Any]) -> bool:
        """Intake gate for source-parity access. Legacy (no dm/group policy) stays open
        so GOOGLE_CHAT_ALLOWED_USERS / gateway pairing keep working unchanged."""
        sender = msg.get("sender") or {}
        sender_name = str(sender.get("name") or "").strip()
        sender_email = str(sender.get("email") or "").strip()
        sender_id = sender_name or sender_email
        space_name = space.get("name") or ""
        is_group = self._space_is_group(space)
        if not self._source_parity_access:
            if is_group and self._group_requires_mention(space_name) and not self._message_mentions_bot(msg):
                return False
            return True
        if is_group:
            if not self._is_group_allowed(space_name):
                logger.debug("[GoogleChat] drop group message (space not allowlisted, space=%s)", space_name)
                return False
            if not self._group_sender_matches(space_name, sender_name, sender_email):
                logger.debug("[GoogleChat] drop group message (sender not allowed, %s)", sender_id)
                return False
            if self._group_requires_mention(space_name) and not self._message_mentions_bot(msg):
                entry = self._group_entry(space_name) or {}
                if not entry.get("allow_unmentioned_bot_threads") or not self._original_thread_context(space_name, msg):
                    logger.debug("[GoogleChat] drop group message (mention required, space=%s)", space_name)
                    return False
            return True
        if not self._dm_sender_matches(sender_name, sender_email):
            logger.debug("[GoogleChat] drop DM (dm_policy=%s, sender=%s)", self._dm_policy, sender_id)
            return False
        return True
