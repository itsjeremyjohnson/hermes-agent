"""Protocol checks independent of the OS socket transport."""

import json
from unittest.mock import patch

import pytest

from tools.browser_harness_dirs import harness_current_target


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize(("settings", "expected"), [
    ({}, {"meta": "current_tab"}),
    ({"BH_OWNER": "sample"}, {"meta": "current_tab", "owner": "sample"}),
])
def test_current_tab_encodes_only_the_callers_owner(tmp_path, settings, expected):
    env = {"BH_RUNTIME_DIR": str(tmp_path), **settings}
    with patch("socket.socket") as transport:
        peer = transport.return_value
        peer.__enter__.return_value = peer
        peer.recv.side_effect = [b'{"target', b'Id":"tab-b"}\n']
        assert harness_current_target(env) == "tab-b"
        message, = peer.sendall.call_args.args
        assert message.endswith(b"\n")
        assert json.loads(message) == expected
