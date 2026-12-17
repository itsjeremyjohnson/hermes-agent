"""Only pipes, terminals and the null device are valid ACP streams."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX stdio guard")
def test_acp_stdio_guard_rejects_regular_file_and_accepts_devnull(tmp_path):
    code = "from acp_adapter.entry import _require_stdio_streams; _require_stdio_streams()"
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    reg_out = tmp_path / "out.txt"
    with reg_out.open("wb") as fh:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            timeout=30,
        )
    assert proc.returncode == 2
    assert "stdout must be a pipe, socket or terminal" in proc.stderr

    proc_ok = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        text=True,
        timeout=30,
    )
    assert proc_ok.returncode == 0
