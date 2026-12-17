"""Cron: import path of the restart-safe external worker.

The worker is spawned as ``<python> -m cron.scheduler`` (``hermes_child_python``). Its entry module is
``cron.scheduler``, not ``hermes_cli.main``, so nothing bootstraps the gateway's checkout
onto its ``sys.path``; historically it imported ``cron`` only through the implicit ``-m``
cwd entry. That entry is gone under ``PYTHONSAFEPATH`` and useless when the venv's
editable install maps a moved/deleted checkout -- the worker then dies with
"No module named 'cron'" before its ownership ack (#112729, hypothesised cause).

The shared subprocess sanitizer strips Hermes-owned PYTHONPATH entries because user
children must not see our tree. This child IS Hermes, so the pin is applied *after* the
env is built, on the sanitized env. On a self-managed (shell-installer / PM) install the
sanitizer's drop of the runtime site-packages cannot stand this time: the worker inherits
this process's interpreter, which is PM's store Python and owns no third-party
dependencies, so the committed generation's site-packages is restored here too or the
child dies at its first dependency import (``No module named 'ruamel'``, #122222) before
it can publish its ownership acknowledgement.

The same pin serves the Hermes CLI children spawned as ``<python> -m hermes_cli.main`` (the Bot
Chat CLI lane, kanban module workers), and none of these callers need be the store Python. A pre-PM venv
that a no-agent cron script ``execv``s can call Bot Chat delivery in process; its child then ran
that venv's interpreter with the store-built generation on its path, and every compiled
extension failed (``No module named 'pydantic_core._pydantic_core'``, ). The child's
bootstrap would normally relaunch onto the store Python, but not under
``HERMES_DISABLE_LAZY_INSTALLS``, which a cron script's process tree inherits. So
``hermes_child_python`` picks the child's interpreter, and the pin never hands a generation to
an interpreter that cannot load it.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

logger = logging.getLogger(__name__)


def _installed_purelib() -> Path | None:
    try:
        return Path(sysconfig.get_paths()["purelib"]).resolve()
    except (KeyError, OSError):
        return None


def _committed_environment(project_root: Path) -> Path | None:
    """The dependency generation PM committed for this install, or ``None``.

    Asked of PM's own committed selection -- the record ``activate_dependencies`` resolves
    at process boot -- rather than re-derived from this process's ``sys.path``: the record
    belongs to this install (``install_state_dir``, shared by every profile it serves). A
    runner that owns its dependencies (wheel / pipx / developer venv / Nix: no committed
    generation) has nothing to restore, so ``None`` means "pin the tree only" and nothing
    is invented.
    """
    try:
        from pm.environments import committed_venv

        return committed_venv(project_root)
    except (OSError, RuntimeError) as exc:  # PM's unreadable-record error; resolve()'s OSError
        # An unreadable record: pin the tree only. The child's own boot re-reads it and
        # fails with PM's error.
        logger.warning(
            "Hermes child: could not read the committed dependency environment: %s", exc
        )
        return None


def _store_python(project_root: Path) -> Path | None:
    try:
        from hermes_cli._launchers import resolve_store_python

        return resolve_store_python(project_root)
    except (OSError, RuntimeError) as exc:  # store_root(): resolve(), an escaping payload store
        logger.warning("Hermes child: could not resolve the managed Python: %s", exc)
        return None


def _same_interpreter(left: str | Path, right: str | Path) -> bool:
    # Lexical identity, as prepare_launch compares them: never resolve() (#122513).
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _python_version(python: str) -> tuple[int, int] | None:
    """The ``major.minor`` *python* actually runs, or ``None`` when it cannot be asked.

    Asked of the interpreter itself: neither its path nor the store it came from fixes it, because
    ``HERMES_RUNTIME_DIR`` picks the store independently of the committed generation.
    """
    if _same_interpreter(python, sys.executable):
        return (sys.version_info[0], sys.version_info[1])
    try:
        reported = subprocess.run(
            [python, "-I", "-S", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
        major, _, minor = reported.partition(".")
        return int(major), int(minor)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Hermes child: could not read the Python version of %s: %s", python, exc)
        return None


def _loads_generation(python: str, environment: Path) -> bool:
    """Can *python* import the compiled extensions in *environment*?

    It can when the ``major.minor`` it runs is the generation's, read by ``venv_python_version``:
    the same reading ``site_packages`` composes the pinned ``lib/pythonX.Y`` path from, so the
    compared version is the directory a pin would add. Even PM's store Python is asked, not
    trusted by path. A layout that records no version (Windows' ``Lib``) keeps the pin it always had.
    """
    from pm.environments import venv_python_version

    version = venv_python_version(environment)
    return version is None or _python_version(python) == version


def hermes_child_python(repo_root: Path) -> str:
    """The interpreter for a Hermes child this process spawns: ``-m hermes_cli.main`` or this
    worker's ``-m cron.scheduler``.

    This one, unless it cannot load the committed generation; then PM's store Python, the
    interpreter the child's own ``relaunch_command`` would pick if lazy installs allowed it
   , when that one can. Otherwise this one again, and the pin leaves the generation off.
    Store-Python callers, the gateway among them, are unchanged.
    """
    root = Path(repo_root)
    environment = _committed_environment(root)
    if environment is None or _loads_generation(sys.executable, environment):
        return sys.executable
    store = _store_python(root)
    if store is not None and _loads_generation(str(store), environment):
        return str(store)
    return sys.executable


def _committed_dependency_site_packages(project_root: Path, python: str) -> Path | None:
    """The committed generation's ``site-packages`` for a child on *python*, or ``None``.

    ``None`` also when *python* cannot load that generation: pinning it would fail the child at
    its first compiled import instead of at PM's own activation error.
    """
    environment = _committed_environment(project_root)
    if environment is None:
        return None
    if not _loads_generation(python, environment):
        logger.warning(
            "Hermes child: not pinning dependency generation %s for %s, an interpreter it was "
            "not built for", environment, python,
        )
        return None
    from pm.environments import site_packages

    selected = site_packages(environment)
    return selected if selected.is_dir() else None


def pin_hermes_tree_on_pythonpath(
    worker_env: dict, repo_root: Path, python: str | None = None,
) -> dict:
    """Prepend ``repo_root`` -- and, when this runner has one, the committed dependency
    generation's ``site-packages`` -- to the worker env's own PYTHONPATH (never
    ``os.environ``'s).

    *python* is the child's interpreter, this one by default; the generation is pinned only
    when that interpreter can load it.

    Skipped when ``repo_root`` is the interpreter's ``purelib``: under a wheel / pipx /
    uv-tool install ``cron/`` lives in site-packages itself, which is already importable,
    and pinning it would move site-packages ahead of the stdlib on ``sys.path``.

    Order (checkout, generation, sanitizer-kept) mirrors ``activate_dependencies``' own
    ``sys.path``. For the cron worker, its boot (``cron/worker_bootstrap.py``) then re-selects
    and leases the committed generation before any third-party import, and exits the worker
    if it cannot (a generation built for another Python is
    dropped from the path: a venv worker keeps its own packages, PM's store Python refuses).
    """
    root = str(repo_root)
    if _installed_purelib() == Path(root).resolve():
        return worker_env
    existing = [e for e in worker_env.get("PYTHONPATH", "").split(os.pathsep) if e]
    dependency = _committed_dependency_site_packages(Path(root), python or sys.executable)
    pinned = [root, *([str(dependency)] if dependency is not None else [])]
    worker_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([*pinned, *existing]))
    return worker_env


def anchor_pythonpath(worker_env: dict) -> dict:
    """Drop empty PYTHONPATH entries and make relative ones absolute against this process's cwd.

    For a child started in another directory (a Kanban worker runs in its task workspace): an
    empty or relative entry would otherwise resolve against the child's cwd instead of ours.
    """
    entries = [os.path.abspath(e) for e in worker_env.pop("PYTHONPATH", "").split(os.pathsep) if e]
    if entries:
        worker_env["PYTHONPATH"] = os.pathsep.join(entries)
    return worker_env
