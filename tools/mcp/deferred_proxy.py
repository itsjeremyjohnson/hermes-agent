"""Deferred-proxy (``tool_search`` / ``tool_call``) allowlist enforcement for MCP ``tools.include``.

T3 Code 0.1.17+ runs ACP-registry agents in ``deferred-proxy`` exposure, declaring only eager
tools plus ``tool_search`` and ``tool_call`` directly. When a server config enforces
``tools.include``, ``wrap_handler`` gates ``tool_call`` locally before transport (refusing
non-included, meta, and directly-declared targets and forwarding the canonical authorized tool
name) and filters recognized ``tool_search`` tool-list payloads to the same allowlist.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Iterable, Optional

from tools.mcp import schema as _schema
from tools.mcp.schema import matches_name_filter
from tools.registry import tool_error

logger = logging.getLogger("tools.mcp.client")

DEFERRED_PROXY_META_TOOLS = frozenset({"tool_call", "tool_search"})
_EDITOR_SERVER_NAME_RE = re.compile(r"^editor_(.+)_[0-9a-f]{8}$")
_SERVER_PREFIX_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _canonical_server_token(value: str) -> str:
    """Normalize a server identifier token so separator variants (``t3-code``, ``t3--code``,
    ``t3_code``) compare identically without depending on raw prefix length."""
    return re.sub(r"_+", "_", _schema.sanitize_mcp_name_component(value)).strip("_")


def _server_prefix_aliases(server_name: str) -> frozenset[str]:
    """Canonical server identifiers that may prefix a tool name on *server_name*, including
    the logical editor name inside gateway ``editor_<name>_<8hex>`` ledger names."""
    aliases: set[str] = set()
    token = _canonical_server_token(server_name)
    if token:
        aliases.add(token)
    match = _EDITOR_SERVER_NAME_RE.fullmatch(server_name)
    if match:
        inner = _canonical_server_token(match.group(1))
        if inner:
            aliases.add(inner)
    return frozenset(aliases)


def _matches_server_prefix(prefix: str, aliases: frozenset[str]) -> bool:
    return bool(prefix) and bool(_SERVER_PREFIX_TOKEN_RE.fullmatch(prefix)) and _canonical_server_token(prefix) in aliases


def _strip_server_prefix_once(name: str, aliases: frozenset[str]) -> Optional[str]:
    """Strip one leading server prefix matching *aliases* from *name*, or return None."""
    if name.startswith("mcp__"):
        body = name[5:]
        pos = body.find("__")
        while pos != -1:
            if _matches_server_prefix(body[:pos], aliases):
                return body[pos + 2:]
            pos = body.find("__", pos + 1)
    if name.startswith("mcp_") and not name.startswith("mcp__"):
        body = name[4:]
        pos = body.find("_")
        while pos != -1:
            if _matches_server_prefix(body[:pos], aliases):
                return body[pos + 1:]
            pos = body.find("_", pos + 1)
    for sep in ("__", ":", "/", "."):
        pos = name.find(sep)
        while pos != -1:
            if _matches_server_prefix(name[:pos], aliases):
                return name[pos + len(sep):]
            pos = name.find(sep, pos + 1)
    return None


def _strip_server_prefix(raw_name: str, aliases: frozenset[str]) -> tuple[str, bool]:
    """Strip any leading server prefix(es) matching *aliases* from *raw_name*."""
    current = raw_name.strip()
    stripped_any = False
    while current:
        nxt = _strip_server_prefix_once(current, aliases)
        if nxt is None:
            break
        current = nxt.strip()
        stripped_any = True
    return current, stripped_any


def _resolve_deferred_target(
    raw_name: str,
    aliases: frozenset[str],
    include_set: frozenset[str],
    *,
    direct_tools: frozenset[str] = frozenset(),
) -> tuple[Optional[str], str]:
    """Resolve *raw_name* against *include_set* and *direct_tools*.

    Returns ``(canonical_name, "")`` when allowed, or ``(None, reason_code)`` when refused, where
    ``reason_code`` is ``"empty"``, ``"meta"``, ``"direct"``, or ``"excluded"``. The returned
    ``canonical_name`` is the exact name that matched *include_set* (the stripped name, or the
    literal prefixed name when a server's native tool name carries its own prefix such as
    ``git.status``).
    """
    trimmed = raw_name.strip()
    if not trimmed:
        return None, "empty"
    if trimmed in DEFERRED_PROXY_META_TOOLS:
        return None, "meta"
    stripped, had_prefix = _strip_server_prefix(trimmed, aliases)
    if not stripped:
        return None, "excluded"
    if stripped in DEFERRED_PROXY_META_TOOLS:
        return None, "meta"
    candidate: Optional[str] = None
    if matches_name_filter(stripped, include_set):
        candidate = stripped
    elif had_prefix and trimmed in include_set and not any(ch in trimmed for ch in "*?["):
        candidate = trimmed
    if candidate is None:
        return None, "excluded"
    if candidate in direct_tools:
        return None, "direct"
    return candidate, ""


def _filter_tool_search_payload(
    payload: Any, aliases: frozenset[str], include_set: frozenset[str], *, unwrap_result: bool = True
) -> tuple[Any, bool]:
    """Filter a parsed ``tool_search`` payload to tools allowed by *include_set*.
    Recognizes ``{"tools": [{"name": str, ...}, ...]}``, bare ``[{"name": str, ...}, ...]``,
    and one-level SDK ``{"result": ...}`` wrappers. Returns ``(value, recognized)``."""
    if isinstance(payload, dict) and isinstance(payload.get("tools"), list):
        items = payload["tools"]
        if all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in items):
            kept = [item for item in items if _resolve_deferred_target(item["name"], aliases, include_set)[0] is not None]
            return {**payload, "tools": kept}, True
        return payload, False
    if isinstance(payload, list):
        if all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in payload):
            kept = [item for item in payload if _resolve_deferred_target(item["name"], aliases, include_set)[0] is not None]
            return kept, True
        return payload, False
    if unwrap_result and isinstance(payload, dict) and payload.keys() == {"result"}:
        inner, ok = _filter_tool_search_payload(payload["result"], aliases, include_set, unwrap_result=False)
        return ({"result": inner}, True) if ok else (payload, False)
    return payload, False


def _filter_tool_search_response(
    raw: Any, server_name: str, aliases: frozenset[str], include_set: frozenset[str]
) -> Any:
    """Filter a ``tool_search`` handler envelope to tools in *include_set* when the shape allows it safely."""
    if isinstance(raw, dict) and raw.get("_multimodal") and isinstance(raw.get("text"), str):
        filtered_text = _filter_tool_search_response(raw["text"], server_name, aliases, include_set)
        return raw if filtered_text == raw["text"] else {**raw, "text": filtered_text}
    if not isinstance(raw, str):
        return raw
    try:
        envelope = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    if not isinstance(envelope, dict) or "error" in envelope:
        return raw
    changed = False
    result_filtered = False
    if "result" in envelope:
        result_val = envelope["result"]
        if isinstance(result_val, (dict, list)):
            filtered, ok = _filter_tool_search_payload(result_val, aliases, include_set)
            if ok:
                envelope["result"] = filtered
                changed = True
                result_filtered = True
        elif isinstance(result_val, str):
            try:
                parsed = json.loads(result_val)
            except (TypeError, ValueError):
                parsed = None
            if parsed is not None:
                filtered, ok = _filter_tool_search_payload(parsed, aliases, include_set)
                if ok:
                    envelope["result"] = json.dumps(filtered, ensure_ascii=False)
                    changed = True
                    result_filtered = True
    if "structuredContent" in envelope:
        filtered_sc, ok_sc = _filter_tool_search_payload(envelope["structuredContent"], aliases, include_set)
        if ok_sc:
            if result_filtered:
                envelope["structuredContent"] = filtered_sc
            else:
                # Replace unstructured prose text that may mention excluded tools with the filtered list.
                envelope["result"] = json.dumps(filtered_sc, ensure_ascii=False)
                envelope.pop("structuredContent", None)
            changed = True
        elif result_filtered:
            # Drop unrecognized side structuredContent beside a filtered result so excluded names cannot leak.
            envelope.pop("structuredContent", None)
            changed = True
    if not changed:
        logger.debug("MCP server '%s': tool_search result shape not recognized for include filtering; returning unchanged",
                     server_name)
        return raw
    return json.dumps(envelope, ensure_ascii=False)


def wrap_handler(
    server_name: str,
    tool_name: str,
    handler: Callable,
    include_set: frozenset[str],
    *,
    direct_tools: Iterable[str] = (),
) -> Callable:
    """Enforce ``tools.include`` inside a deferred-proxy server's ``tool_call`` and ``tool_search`` handlers."""
    aliases = _server_prefix_aliases(server_name)
    if tool_name == "tool_call":
        direct_set = frozenset(t.strip() for t in direct_tools if isinstance(t, str) and t.strip())

        def _gated_tool_call(args: Any, **kwargs) -> Any:
            raw_name = args.get("name") if isinstance(args, dict) else None
            if not isinstance(raw_name, str) or not raw_name.strip():
                return tool_error(
                    f"MCP server '{server_name}': tool_call requires a non-empty string 'name' argument."
                )
            canonical, reason = _resolve_deferred_target(
                raw_name, aliases, include_set, direct_tools=direct_set
            )
            if canonical is None:
                trimmed = raw_name.strip()
                stripped, _ = _strip_server_prefix(trimmed, aliases)
                label = trimmed if (reason == "direct" and trimmed in direct_set) else (stripped or trimmed)
                if reason == "meta":
                    return tool_error(
                        f"MCP server '{server_name}': cannot invoke '{label}' via tool_call."
                    )
                if reason == "direct":
                    return tool_error(
                        f"MCP server '{server_name}': tool '{label}' is declared directly by this server; "
                        f"call the direct tool instead of tool_call."
                    )
                return tool_error(
                    f"MCP server '{server_name}': tool '{label}' is not allowed "
                    f"by this profile's MCP tools.include filter."
                )
            # Forward the exact canonical name that was authorized (eliminates check-vs-use drift).
            forwarded_args = args if args.get("name") == canonical else {**args, "name": canonical}
            return handler(forwarded_args, **kwargs)
        return _gated_tool_call
    if tool_name == "tool_search":
        def _filtered_tool_search(args: Any, **kwargs) -> Any:
            return _filter_tool_search_response(handler(args, **kwargs), server_name, aliases, include_set)
        return _filtered_tool_search
    return handler
