"""CLI entry point for the hermes-agent ACP adapter.

Loads ``~/.hermes/.env``, routes logging to stderr (stdout is reserved for ACP
JSON-RPC), and starts the ACP agent server.

Usage::

    python -m acp_adapter.entry   # or: hermes acp / hermes-acp
"""

# IMPORTANT: hermes_bootstrap must be the very first import — UTF-8 stdio
# on Windows.  No-op on POSIX.  See hermes_bootstrap.py for full rationale.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    # Partial ``hermes update`` (git-reset landed, ``uv pip install -e .`` did not).
    if exc.name != "hermes_bootstrap" and not "hermes_bootstrap".startswith(f"{exc.name}."):
        raise  # the bootstrap exists but cannot load: skipping it would skip PM activation
else:
    # Stop a ``utils/``/``proxy/``/``ui/`` package in the launch cwd from shadowing Hermes modules.
    hermes_bootstrap.harden_import_path()

# `hermes-acp` runs without hermes_cli.main: repair a `hermes update` killed mid-pull here, before
# importing anything else from the checkout (a no-op under `hermes acp`, which already did).
from hermes_cli import _early_recovery

if _early_recovery.restore_interrupted_pull():
    _early_recovery.relaunch_after_restore()

import argparse
import asyncio
import logging
import os
import sys
from typing import Any, Callable
from hermes_constants import get_hermes_home
from hermes_cli._startup_fast import project_root_str


# Liveness-probe methods outside the ACP schema. The router correctly answers JSON-RPC -32601
# (clients treat that as "agent alive"), but the dispatching supervisor task also logs
# ``"Background task failed"`` with a traceback every probe. Keep the response; silence the noise.
_BENIGN_PROBE_METHODS = frozenset({"ping", "health", "healthcheck"})

# A declined guarded model pick is the client's own answer, not an adapter fault. An editor's
# provider probe tries every picker model and declines each confirmation, so without this every
# probe logged one traceback per guarded model. ``set_session_model`` logs the decline at
# INFO and marks the original exception before raising a ``RequestError``,
# which keeps it as ``__context__``. A peer's own error reply cannot carry the mark.
_DECLINED_PICK_MARK = "logged_as_declined_pick"


class _BenignProbeMethodFilter(logging.Filter):
    """Suppress acp 'Background task failed' tracebacks caused by unknown liveness-probe methods
    (e.g. ``ping``) and by a client declining a guarded model pick; every other background-task
    error, incl. method_not_found for non-probe methods, stays visible."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage() != "Background task failed" or not record.exc_info:
            return True
        # Lazy import keeps this module importable without ``agent-client-protocol``.
        try:
            from acp.exceptions import RequestError
        except ImportError:
            return True
        exc = record.exc_info[1]
        if not isinstance(exc, RequestError):
            return True
        if getattr(exc.__context__, _DECLINED_PICK_MARK, False) is True:
            return False
        data = getattr(exc, "data", None)
        if getattr(exc, "code", None) != -32601 or not isinstance(data, dict):
            return True
        # Error data is JSON and may be a list or an object; only an exact string is a probe. A raise
        # here would drop the record before any handler.
        method = data.get("method")
        return not (isinstance(method, str) and method in _BENIGN_PROBE_METHODS)


def _setup_logging() -> None:
    """Route console logging to stderr so stdout stays clean for ACP stdio.

    Keeps hermes_logging's queue handler (agent.log / errors.log), which ``hermes acp``
    installs before this runs: hermes_logging never re-attaches it, so dropping it left ACP
    processes with no profile file logs at all."""
    from agent.redact import RedactingFormatter

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                                            datefmt="%Y-%m-%d %H:%M:%S"))
    root = logging.getLogger()
    root.handlers[:] = [handler, *(h for h in root.handlers if getattr(h, "_hermes_queue", False))]
    # On the logger, not a handler: acp logs these on root, and agent.log's queue handler must
    # drop them too.
    if not any(isinstance(f, _BenignProbeMethodFilter) for f in root.filters):
        root.addFilter(_BenignProbeMethodFilter())
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_env() -> None:
    """Load .env from HERMES_HOME (default ``~/.hermes``)."""
    from hermes_cli.env_loader import load_hermes_dotenv

    hermes_home = get_hermes_home()
    loaded = load_hermes_dotenv(hermes_home=hermes_home)
    log = logging.getLogger(__name__)
    for env_file in loaded or ():
        log.info("Loaded env from %s", env_file)
    if not loaded:
        log.info("No .env found at %s, using system env", hermes_home / ".env")


def _require_stdio_streams() -> None:
    """Exit 2 with one ERROR line unless stdin and stdout are pipes, sockets or terminals.

    acp opens them with asyncio's pipe transports, which refuse anything else: a probe started
    with ``> file`` died inside ``acp.run_agent`` as "ACP agent crashed" with a ValueError
    traceback. Windows uses acp's thread feeder instead, so it is not checked there."""
    if sys.platform == "win32":
        return
    import stat

    kinds = ((stat.S_ISREG, "a regular file"), (stat.S_ISDIR, "a directory"), (stat.S_ISBLK, "a block device"))
    for fd, name, fix in ((0, "stdin", "cat FILE | hermes acp"), (1, "stdout", "hermes acp ... | cat")):
        try:
            mode = os.fstat(fd).st_mode
        except OSError as exc:
            got = f"an unusable descriptor ({exc.strerror or exc})"
        else:
            if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode) or stat.S_ISCHR(mode):
                continue
            got = next((label for is_kind, label in kinds if is_kind(mode)), f"file mode {stat.filemode(mode)}")
        logging.getLogger(__name__).error(
            "hermes acp: %s must be a pipe, socket or terminal (ACP speaks JSON-RPC over stdio); got %s. "
            "Run it from an ACP client, or pipe it: %s", name, got, fix)
        sys.exit(2)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="hermes-acp", description="Run Hermes Agent as an ACP stdio server.")
    parser.add_argument("--version", action="store_true", help="Print Hermes version and exit")
    parser.add_argument("--check", action="store_true", help="Verify ACP dependencies and adapter imports, then exit")
    parser.add_argument("--setup", action="store_true",
                        help="Run interactive Hermes provider/model setup for ACP terminal auth")
    parser.add_argument("--setup-browser", action="store_true",
                        help="Prepare PM's pinned Chromium for browser_exec.")
    parser.add_argument("--yes", "-y", action="store_true", dest="assume_yes",
                        help="Accept setup prompts.")
    return parser.parse_args(argv)


def _print_version() -> None:
    from hermes_cli.version_info import get_version_info

    print(get_version_info().derived_version)


def _run_check() -> None:
    import acp
    from acp_adapter.server import HermesACPAgent

    print("Hermes ACP check OK")


def _run_setup() -> None:
    from hermes_cli.main import main as hermes_main

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0] if old_argv else "hermes", "model"]
        hermes_main()
    finally:
        sys.argv = old_argv

    # Terminal auth is the first-run UX for registry installs, so offer the browser-tools
    # install here. Skip silently without a TTY.
    if not sys.stdin.isatty():
        return
    try:
        reply = input("\nInstall browser tools? Downloads the pinned "
                      "Chromium through PM. [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if reply in {"y", "yes"}:
        _run_setup_browser(assume_yes=False)


def _run_setup_browser(assume_yes: bool = False) -> int:
    """The setup command is an explicit request for PM's Chromium (browser_exec's local browser)."""
    import pm

    try:
        pm.ensure("chromium", explicit=True)
    except (pm.InstallError, OSError) as exc:
        print(f"Browser setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _warm_memory_provider_import(logger: logging.Logger) -> None:
    """Import ``memory.provider``'s module + numpy (no provider instance) before the ACP threads start."""
    from plugins.memory import import_memory_provider_module

    if not import_memory_provider_module():
        logger.debug("memory provider not warmed (none configured or import failed; agent init reports that)")


def _running_session_ids(agent: Any) -> list[str]:
    """Best-effort, lock-free list of sessions with a turn in flight for either
    ``HermesACPAgent`` (``session_manager.running_session_ids``) or ``GatewayACPAgent``."""
    mgr = getattr(agent, "session_manager", None)
    if mgr is not None and hasattr(mgr, "running_session_ids"):
        try:
            return list(mgr.running_session_ids())
        except Exception:
            return []
    admissions = getattr(agent, "_admissions", None)
    if isinstance(admissions, dict):
        try:
            return list(admissions.keys())
        except RuntimeError:
            return []
    return []


def _install_shutdown_signal_logging(agent: Any, logger: logging.Logger) -> Callable[[], None]:
    """Log one WARNING when SIGTERM/SIGHUP ends the adapter, then die from that signal.

    A reboot or client restart otherwise kills in-flight turns without a line in any log; the
    client only sees the pipe close. The handler names the signal, pid and running
    sessions, drains the file-log queue (bounded), restores the previous disposition and
    re-delivers the signal. SIGTERM first gives a gateway adapter a bounded chance to stop
    the work it submitted; losing the viewer on SIGHUP is not a Stop. Ignored
    signals stay ignored. POSIX only. Returns a callable that uninstalls the handlers."""
    if sys.platform == "win32":
        return lambda: None
    import signal

    previous: dict[int, Any] = {}
    stopping = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stopping
        in_flight = _running_session_ids(agent)
        logger.warning("ACP adapter received %s (pid %d); turns in flight: %s",
                       signal.Signals(signum).name, os.getpid(), ", ".join(in_flight) or "none")
        stop = getattr(agent, "stop_for_shutdown", None)
        if signum == signal.SIGTERM and not stopping and callable(stop):
            stopping = True
            if stop(lambda: _die(signum)):
                return
        _die(signum)

    def _die(signum: int) -> None:
        try:
            from hermes_logging import drain_log_queue

            drain_log_queue(timeout=0.1 if stopping else 1.0)
        except Exception:
            pass
        restore = previous.get(signum)
        signal.signal(signum, signal.SIG_DFL if restore is None else restore)
        os.kill(os.getpid(), signum)

    for signum in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if signum is None or signal.getsignal(signum) is signal.SIG_IGN:
            continue
        previous[signum] = signal.signal(signum, _on_signal)

    def _uninstall() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)

    return _uninstall


def main(argv: list[str] | None = None) -> None:
    """Entry point: load env, configure logging, run the ACP agent."""
    if argv is None and "hermes_cli.main" not in sys.modules:
        sys.argv = [sys.argv[0] if sys.argv else "hermes-acp", "acp", *sys.argv[1:]]
        from hermes_cli.main import main as hermes_main

        return hermes_main()
    args = _parse_args(argv)
    for flag, action in (("version", _print_version), ("check", _run_check), ("setup", _run_setup)):
        if getattr(args, flag):
            return action()
    if args.setup_browser:
        if rc := _run_setup_browser(assume_yes=args.assume_yes):
            sys.exit(rc)
        return

    _setup_logging()
    _require_stdio_streams()
    _load_env()

    logger = logging.getLogger(__name__)
    logger.info("Starting hermes-agent ACP adapter")

    # Ensure the project root is on sys.path so ``from run_agent import AIAgent`` works
    project_root = project_root_str()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # One TLS authority: trust the OS store before any outbound call (bare
    # requests/urllib included) resolves a CA bundle — see agent/ssl_verify.py.
    # This console script bypasses hermes_cli.main, which does the same.
    from agent.ssl_verify import install_truststore

    install_truststore()

    import acp
    from .server import HermesACPAgent

    # Windows: import the configured memory provider (and numpy) on the main thread before
    # the ACP stdin-reader thread starts. A first-time native-extension import racing another
    # thread's import chain deadlocked in create_module and session/new never answered (#58083).
    if sys.platform == "win32":
        _warm_memory_provider_import(logger)

    # MCP discovery and execution belong to the gateway daemon; this process is a viewer.
    agent = HermesACPAgent()
    uninstall_signal_logging = _install_shutdown_signal_logging(agent, logger)

    async def serve():
        # MCP and execution belong to the daemon. Close only this viewer, while
        # its event loop is still alive, including on protocol/transport errors.
        try:
            await acp.run_agent(agent, use_unstable_protocol=True)
        finally:
            await agent.aclose()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Shutting down (KeyboardInterrupt)")
    except Exception:
        logger.exception("ACP agent crashed")
        sys.exit(1)
    finally:
        if in_flight := _running_session_ids(agent):
            logger.warning("ACP run loop ended with turns in flight: %s", ", ".join(in_flight))
        uninstall_signal_logging()
    # No ended_at stamp here: sessions are daemon-owned and may have other viewers or queued work.
    # The owner ends an ACP session when its last viewer detaches with an idle FIFO, and at gateway
    # stop (gateway/session_acp_lifecycle.py, #118216).


if __name__ == "__main__":
    main()
