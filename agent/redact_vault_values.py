"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import contextlib
import threading

# ---------------------------------------------------------------------------
# Vault-value redaction registry (profile-scoped, bounded)
# ---------------------------------------------------------------------------
# Exact secret values that transited a server-side vault fill (browser_vault). Generic
# credential-shaped regexes cannot catch an arbitrary user password, so the fill path registers
# the exact bytes and every browser_* tool result (including browser_cdp Runtime.evaluate
# passthrough) is scrubbed against them before it can reach the model. Memory only: never
# persisted or logged. Keyed by profile home so a multiplex gateway never scrubs profile B's
# output with profile A's passwords (which would also confirm to B that the bytes exist), and
# bounded per profile: a fill-heavy session evicts its oldest entries rather than growing forever.
_VAULT_REDACTION_MAX_PER_PROFILE = 64
REDACTED_VAULT_VALUE = "«redacted-vault-secret»"
_VAULT_REDACTION_VALUES: dict = {}  # profile home → ordered {value: escaped forms}
_VAULT_REDACTION_LOCK = threading.Lock()

# Held by a registration from its read of the fence list through its insert, and by a fence
# installer, so a fence installed while a registration is in flight waits for it to finish: a value
# either is registered before the installer returns or enters that fence. Outermost in the lock
# order (lifecycle, then a fence's own locks, then _VAULT_REDACTION_LOCK); nothing that holds a later
# lock takes this one.
_VAULT_LIFECYCLE_LOCK = threading.Lock()


def vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds.
    """
    if not isinstance(value, str) or not value:
        return
    normalized = value.replace("\r", "").replace("\n", "")
    scope = vault_scope()
    with _VAULT_LIFECYCLE_LOCK, contextlib.ExitStack() as fences:
        for fence in _VAULT_REGISTRATION_FENCES:
            fences.enter_context(fence(scope))
        with _VAULT_REDACTION_LOCK:
            bucket = _VAULT_REDACTION_VALUES.setdefault(scope, {})
            for v in (value, normalized):
                if v:
                    bucket.pop(v, None)  # re-registering refreshes recency
                    bucket[v] = frozenset(_vault_value_renderings(v))
            while len(bucket) > _VAULT_REDACTION_MAX_PER_PROFILE:
                del bucket[next(iter(bucket))]


# Context managers ``fence(hermes_home)`` entered around every registration for that profile. A
# party that published that profile's output for another process to deliver uses one to guard it
# before the value exists, so no moment has the value registered and the published output unguarded.
_VAULT_REGISTRATION_FENCES: list = []


def add_vault_registration_fence(fence) -> None:
    """Install ``fence``; returns once no registration that missed it is still in flight."""
    with _VAULT_LIFECYCLE_LOCK:
        if fence not in _VAULT_REGISTRATION_FENCES:
            _VAULT_REGISTRATION_FENCES.append(fence)


def clear_vault_redaction_values() -> None:
    """Drop the current profile's registered values (profile teardown / explicit lock)."""
    with _VAULT_REDACTION_LOCK:
        _VAULT_REDACTION_VALUES.pop(vault_scope(), None)


def vault_values(scope: str) -> tuple[str, ...]:
    """Every rendering (``_vault_value_renderings``) of the vault values registered for the profile
    home *scope*, longest first (a substring never shadows its superstring)."""
    with _VAULT_REDACTION_LOCK:
        bucket = _VAULT_REDACTION_VALUES.get(scope)
        registered = tuple(bucket.values()) if bucket else ()
    renderings = {form for forms in registered for form in forms}
    return tuple(sorted(renderings, key=len, reverse=True))


def has_registered_vault_values(hermes_home: str) -> bool:
    """Whether this process holds vault values for the profile at ``hermes_home``. Another process
    cannot scrub them, so output it publishes for that profile must not carry raw tool output."""
    with _VAULT_REDACTION_LOCK:
        return bool(_VAULT_REDACTION_VALUES.get(str(hermes_home)))


def redact_registered_vault_values(text: str) -> str:
    """Exact-substring scrub of every vault secret value registered for the current profile, in each
    of its escaped renderings (``_vault_value_renderings``)."""
    if not _VAULT_REDACTION_VALUES or not isinstance(text, str) or not text:
        return text
    for value in vault_values(vault_scope()):
        if value in text:
            text = text.replace(value, REDACTED_VAULT_VALUE)
    return text


def _vault_value_renderings(value: str) -> set:
    """``value`` and the forms text carries it in once something escaped or stripped it, which an exact
    match alone misses: provider error text reaches the redactor JSON-encoded, or as an SDK's
    ``str(error)``, and either can wrap JSON text from an upstream error.

    - JSON string bodies: ``ensure_ascii`` on (``json.dumps``) and off (httpx request/response JSON), and
      Go's encoding/json, which also escapes ``<``, ``>`` and ``&`` as ``\\u003c``, ``\\u003e``, ``\\u0026``.
    - Python repr bodies in either quote style: the openai and anthropic SDKs word a JSON error as
      ``f"Error code: {status} - {body}"`` from the decoded body, a dict repr in which each string escapes
      only the quote its whole string is delimited with.
    - Each JSON body once more, as JSON or repr (an upstream JSON error inside a provider message).
    - The value stripped of boundary whitespace: both SDKs strip the response text before using it.
    """
    import json

    def json_bodies(v: str) -> set:
        unicode_body = json.dumps(v, ensure_ascii=False)[1:-1]
        go_body = unicode_body.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        return {json.dumps(v)[1:-1], unicode_body, go_body}

    def repr_bodies(v: str) -> set:
        bodies = {repr("\"'" + v)[4:-1]}  # single-quoted: the enclosing string holds both quotes
        if '"' not in v:
            bodies.add(repr("'" + v)[2:-1])  # double-quoted: Python's choice when the string holds ' but no "
        return bodies

    renderings = set()
    for base in {value, value.strip()} - {""}:
        renderings |= {base, *repr_bodies(base)}
        for body in json_bodies(base):
            renderings |= {body, *json_bodies(body), *repr_bodies(body)}
    return renderings
