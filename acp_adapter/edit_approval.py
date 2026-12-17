"""Pre-execution ACP edit approval helpers.

Intentionally isolated from the generic tool registry: ACP binds an edit
approval requester in a ContextVar for the duration of one ACP agent run; CLI,
gateway, and other sessions leave it unset and therefore bypass this guard.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from contextvars import ContextVar, Token
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any, Callable

from tools.builtin.files.v4a import PATCH_SHAPE_ERROR, PatchShape, patch_shape

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EditProposal:
    """A proposed single-file edit that can be shown to an ACP client."""

    tool_name: str
    path: str
    old_text: str | None
    new_text: str
    arguments: dict[str, Any]
    # Every file the edit will actually touch. ``path`` may be a comma-joined
    # display string for multi-file V4A patches; ``paths`` is the authoritative
    # set for auto-approve checks. Empty means "``path`` alone".
    paths: tuple[str, ...] = ()


EditApprovalRequester = Callable[[EditProposal], bool]


class EditArgumentError(ValueError):
    """The call's own arguments cannot describe an edit (missing path, no match, ...).

    Not an approval decision: the guard blocks without asking and returns this text so
    the model can fix the call, as the handler's own validation would off ACP."""


class EditApprovalTurnEnded(Exception):
    """The ACP turn that owns the requester has ended; the client cannot be asked."""


TURN_ENDED_MESSAGE = (
    "Edit not applied: the ACP turn that owned edit approval has ended, so this edit cannot be "
    "approved from background or delegated work. The file was not modified. Do not retry it here: "
    "report the target path and the full content in your final answer so the edit can be made from a "
    "live turn."
)

_EDIT_APPROVAL_REQUESTER: ContextVar[EditApprovalRequester | None] = ContextVar("ACP_EDIT_APPROVAL_REQUESTER", default=None)
_PERMISSION_REQUEST_IDS = count(1)

SENSITIVE_AUTO_APPROVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
AUTO_APPROVE_ASK = "ask"
AUTO_APPROVE_WORKSPACE = "workspace_session"
AUTO_APPROVE_SESSION = "session"

# ``\s*`` after the stars as in tools/builtin/files/v4a.py: a header the parser applies must not escape approval.
_V4A_FILE_RE = re.compile(r'^\*\*\*\s*(?:Update|Add|Delete)\s+File:\s*(.+)$', re.MULTILINE)
_V4A_MOVE_RE = re.compile(r'^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$', re.MULTILINE)


def set_edit_approval_requester(requester: EditApprovalRequester | None) -> Token:
    """Bind an ACP edit approval requester for the current context."""
    return _EDIT_APPROVAL_REQUESTER.set(requester)


def reset_edit_approval_requester(token: Token) -> None:
    """Restore a previous edit approval requester binding."""
    _EDIT_APPROVAL_REQUESTER.reset(token)


def _read_text_if_exists(path: str) -> str | None:
    p = Path(path).expanduser()
    if p.is_file():
        return p.read_text(encoding="utf-8-sig", errors="replace")
    if p.exists():
        raise EditArgumentError(f"cannot edit non-file path: {path}. Give the path of a regular file.")
    return None


def _required_path(arguments: dict[str, Any], tool: str = "edit", fix: str = "") -> str:
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        suffix = f" {fix}" if fix else ""
        raise EditArgumentError(f"{tool}: missing required field 'path'.{suffix}")
    from terminal_backends.workspace_paths import _resolve_path_for_task
    return str(_resolve_path_for_task(path))


def _proposal_for_write_file(arguments: dict[str, Any], local: bool) -> EditProposal:
    # Same wording as tools/builtin/files/tool.py ``_handle_write_file``, which the model sees off ACP.
    path = _required_path(arguments, "write_file", "Re-emit the tool call with both 'path' and 'content' set.")
    if "content" not in arguments:
        raise EditArgumentError(
            "write_file: missing required field 'content'. Re-emit the tool call with the full content payload.")
    content = arguments["content"]
    if not isinstance(content, str):
        raise EditArgumentError(f"write_file: 'content' must be a string, got {type(content).__name__}.")
    old_text = _read_text_if_exists(path) if local else None
    return EditProposal("write_file", path, old_text, content, dict(arguments))


def _proposal_for_patch_replace(arguments: dict[str, Any], local: bool) -> EditProposal:
    path = _required_path(
        arguments, "patch", "Re-emit the tool call with 'path', 'old_string' and 'new_string' set (find-and-replace).")
    old_string, new_string = arguments.get("old_string"), arguments.get("new_string")
    if old_string is None or new_string is None:
        raise EditArgumentError("patch: 'old_string' and 'new_string' are required for a find-and-replace patch.")
    if not local:  # the file lives on another backend: show the requested replacement only
        return EditProposal("patch", path, str(old_string), str(new_string), dict(arguments))
    old_text = _read_text_if_exists(path)
    if old_text is None:
        raise EditArgumentError(f"patch: file not found: {path}. Check the path, or use write_file to create it.")

    from tools.builtin.files.fuzzy import fuzzy_find_and_replace

    new_text, match_count, _strategy, error = fuzzy_find_and_replace(
        old_text, str(old_string), str(new_string), bool(arguments.get("replace_all", False)))
    if error or match_count == 0:
        # fuzzy_find_and_replace errors already say how to fix the call.
        raise EditArgumentError(f"patch ({path}): " + (
            error or "Could not find a match for old_string. Re-read the file and copy old_string exactly."))
    return EditProposal("patch", path, old_text, new_text, dict(arguments))


def _extract_v4a_patch_paths(patch_body: str) -> list[str]:
    paths = [m.group(1).strip() for m in _V4A_FILE_RE.finditer(patch_body)]
    for match in _V4A_MOVE_RE.finditer(patch_body):
        paths.extend(match.group(i).strip() for i in (1, 2))
    return [p for p in paths if p]


def _proposal_for_patch_v4a(arguments: dict[str, Any], local: bool) -> EditProposal:
    patch_body = arguments.get("patch")
    if not isinstance(patch_body, str) or not patch_body:
        raise EditArgumentError("patch: missing required field 'patch' for a V4A patch. Re-emit it with the V4A patch text.")
    paths = [_required_path({"path": path}, "patch") for path in _extract_v4a_patch_paths(patch_body)]
    if not paths:
        raise EditArgumentError(
            "patch: no file paths found in the V4A patch. Each file needs a '*** Update File: <path>', "
            "'*** Add File: <path>' or '*** Delete File: <path>' header.")
    single = len(paths) == 1
    # ACP only supports a single diff payload: surface the exact V4A patch as new_text so
    # patch-mode calls are permissioned and denied patches cannot mutate.
    return EditProposal(
        "patch", paths[0] if single else ", ".join(paths),
        _read_text_if_exists(paths[0]) if single and local else None, patch_body, dict(arguments),
        tuple(paths),
    )


# (tool_name, patch shape or None) -> proposal builder.
_PROPOSAL_BUILDERS = {
    ("write_file", None): _proposal_for_write_file, ("patch", PatchShape.REPLACE): _proposal_for_patch_replace,
    ("patch", PatchShape.V4A): _proposal_for_patch_v4a,
}


def build_edit_proposal(tool_name: str, arguments: dict[str, Any], task_id: str = "default") -> EditProposal | None:
    """Return an edit proposal for supported file mutation calls.

    *task_id* is the key the call's terminal backend resolves by. Unless that backend is
    positively this host's local one, the proposal carries no host file content. Paths
    resolve as before, so Accept-Edits matching does not depend on *task_id*."""
    shape = None
    if tool_name == "patch" and (shape := patch_shape(arguments)) is None:
        raise EditArgumentError(PATCH_SHAPE_ERROR)
    builder = _PROPOSAL_BUILDERS.get((tool_name, shape))
    if builder is None:
        return None
    from agent.display import edit_runs_on_local_backend
    return builder(arguments, edit_runs_on_local_backend(arguments, task_id))


def _path_is_sensitive(candidate: Path) -> bool:
    lowered = {part.lower() for part in candidate.parts}
    return bool(lowered & {".git", ".ssh"}) or candidate.name.lower() in SENSITIVE_AUTO_APPROVE_NAMES


def _is_sensitive_auto_approve_path(path: str) -> bool:
    """Whether *path* as written OR its symlink-resolved target is sensitive.

    The literal name alone lets ``notes.txt -> ~/.ssh/authorized_keys`` (or a
    symlinked parent dir) through; the target alone loses a literal ``.git``
    component whose link points at an innocuously named directory. Unresolvable
    paths fail closed: they ask."""
    expanded = Path(path).expanduser()
    if _path_is_sensitive(expanded):
        return True
    try:
        return _path_is_sensitive(expanded.resolve(strict=False))
    except (OSError, RuntimeError):
        return True


def _literal_paths(proposal: EditProposal) -> tuple[str, ...]:
    """Target paths exactly as the model wrote them.

    ``path`` is always included and V4A targets only for a V4A call (``patch_shape``, the
    handler's own reading), so a stray ``patch`` string cannot shadow the real ``path``."""
    args = proposal.arguments
    literal = [str(args["path"])] if args.get("path") else []
    if proposal.tool_name == "patch" and patch_shape(args) is PatchShape.V4A:
        literal.extend(_extract_v4a_patch_paths(args["patch"]))
    return tuple(literal)


def should_auto_approve_edit(proposal: EditProposal, policy: str, cwd: str | None = None) -> bool:
    """Return whether an ACP edit proposal may bypass the prompt for this session.

    Session-scoped and conservative: sensitive paths still ask under autonomous policies."""
    policy = str(policy or AUTO_APPROVE_ASK).strip()
    # Multi-file V4A proposals join paths into one display string; the checks
    # must run per real target or a sensitive/escaped file hides in the join.
    paths = proposal.paths or (proposal.path,)
    if policy == AUTO_APPROVE_ASK or any(_is_sensitive_auto_approve_path(p) for p in paths):
        return False
    # Builders canonicalize the target (symlinks followed), so a literal ``.git``
    # link to an innocuously named directory survives only in the raw arguments.
    # Lexical only: a relative literal has no trustworthy base here.
    if any(_path_is_sensitive(Path(p).expanduser()) for p in _literal_paths(proposal)):
        return False
    resolved = [Path(p).expanduser().resolve(strict=False) for p in paths]
    if policy == AUTO_APPROVE_SESSION:
        return True
    if policy == AUTO_APPROVE_WORKSPACE:
        # tempfile.gettempdir() is the real temp root on every platform
        # (``/private/tmp`` on macOS since resolve() follows the symlink).
        tmp = Path(tempfile.gettempdir()).resolve(strict=False)
        ws = Path(cwd).expanduser().resolve(strict=False) if cwd else None
        return all(
            path.is_relative_to(tmp) or (ws is not None and path.is_relative_to(ws))
            for path in resolved)
    return False


def _denied(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


_NOT_ASKED = "The file was not modified and no approval was requested."


def maybe_require_edit_approval(tool_name: str, arguments: dict[str, Any], task_id: str = "default") -> str | None:
    """Run ACP edit approval if bound.

    Returns a JSON tool-error string when the edit must be blocked, otherwise
    ``None`` so dispatch can continue.  Requester exceptions deny by default;
    a call whose arguments cannot describe an edit is blocked without asking."""
    requester = _EDIT_APPROVAL_REQUESTER.get()
    if requester is None:
        return None
    try:
        proposal = build_edit_proposal(tool_name, arguments, task_id)
    except EditArgumentError as exc:
        logger.warning("ACP edit guard blocked %s on an argument error (no approval requested): %s", tool_name, exc)
        return _denied(f"{str(exc).rstrip('.')}. {_NOT_ASKED}")
    except Exception as exc:
        logger.warning("ACP edit guard could not prepare the diff for %s (no approval requested): %s", tool_name, exc)
        return _denied(f"Edit blocked: could not prepare the diff for approval ({exc}). {_NOT_ASKED}")
    if proposal is None:
        return None
    try:
        approved = bool(requester(proposal))
    except EditApprovalTurnEnded:
        logger.warning("ACP edit approval for %s refused: its turn has ended (client not asked)", proposal.path)
        return _denied(TURN_ENDED_MESSAGE)
    except Exception as exc:
        logger.warning("ACP edit approval requester failed: %s", exc)
        approved = False
    return None if approved else _denied("Edit approval denied by ACP client; file was not modified.")


def build_acp_edit_tool_call(proposal: EditProposal):
    """Build the ToolCallUpdate payload for ACP request_permission."""
    import acp
    from acp.schema import ToolCallLocation
    from agent.redact import redact_approval_display

    # The title is display text; the diff keeps the raw path the client opens.
    return acp.update_tool_call(
        f"edit-approval-{next(_PERMISSION_REQUEST_IDS)}", title=f"Approve edit: {redact_approval_display(proposal.path)}",
        kind="edit",
        status="pending",
        content=[acp.tool_diff_content(path=proposal.path, old_text=proposal.old_text, new_text=proposal.new_text)],
        locations=[ToolCallLocation(path=path) for path in proposal.paths or (proposal.path,)],
        raw_input={"tool": proposal.tool_name, "arguments": proposal.arguments},
    )


def make_acp_edit_approval_requester(
    request_permission_fn: Callable, loop: asyncio.AbstractEventLoop, session_id: str,
    timeout: float | None = None, auto_approve_getter: Callable[[], tuple[str, str | None]] | None = None,
    send_update: Callable[[object], None] | None = None,
) -> EditApprovalRequester:
    """Return a sync requester that bridges edit proposals to ACP permissions.

    Async delegated children and background reviews inherit the requester through copied
    contextvars and can outlive its turn. With a turn-scoped ``request_permission_fn``
    (:func:`acp_adapter.permissions.make_turn_scoped_request_permission`), an edit the session
    policy does not auto-approve raises :class:`EditApprovalTurnEnded` once that turn is over."""

    def _requester(proposal: EditProposal) -> bool:
        from acp.schema import PermissionOption
        from acp_adapter.permissions import PermissionTurnEnded, await_permission, resolve_permission_timeout

        if auto_approve_getter is not None:
            try:
                policy, cwd = auto_approve_getter()
                if should_auto_approve_edit(proposal, policy, cwd):
                    logger.info("Auto-approved ACP edit under policy %s: %s", policy, proposal.path)
                    return True
            except Exception:
                logger.debug("ACP edit auto-approval policy check failed", exc_info=True)

        try:
            response, _timed_out = await_permission(
                request_permission_fn, loop, session_id, tool_call=build_acp_edit_tool_call(proposal),
                options=[PermissionOption(option_id="allow_once", kind="allow_once", name="Allow edit"),
                         PermissionOption(option_id="deny", kind="reject_once", name="Deny")],
                timeout=resolve_permission_timeout(timeout), what="Edit approval request", send_update=send_update,
            )
        except PermissionTurnEnded:
            raise EditApprovalTurnEnded() from None
        outcome = getattr(response, "outcome", None)
        return getattr(outcome, "outcome", None) == "selected" and getattr(outcome, "option_id", None) == "allow_once"

    return _requester
