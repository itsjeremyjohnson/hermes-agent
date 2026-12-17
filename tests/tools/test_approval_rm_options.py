"""Classify command strings only. No shell is involved."""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize(
    "command, needs_approval",
    [
        pytest.param("docker run --rm --network none canvas", False, id="run-option"),
        pytest.param("docker build --force-rm --progress plain .", False, id="build-option"),
        pytest.param("docker run --rm /canvas", False, id="option-before-path"),
        pytest.param("docker run --rm canvas -r", False, id="option-before-late-flag"),
        pytest.param("/bin/rm -rf canvas", True, id="absolute-executable"),
        pytest.param("docker run --entrypoint=rm -rf canvas", True, id="option-value"),
        pytest.param("${x:-- }rm -rf canvas", True, id="split-expansion"),
        pytest.param('ssh example.invalid "rm -rf canvas"', True, id="quoted-remote"),
        pytest.param("echo $(rm -rf canvas)", True, id="substitution"),
        pytest.param("echo canvas;rm -rf /", True, id="semicolon"),
        pytest.param("echo canvas|rm -rf /", True, id="pipe"),
        pytest.param("echo --\\\\\nrm -rf canvas", True, id="escaped-backslash-newline"),
        # A preceding escaped apostrophe still triggers conservative approval for this option.
        pytest.param(r"echo 'bird'\''s'; docker run --rm --network none canvas", True, id="apostrophe"),
        pytest.param("docker run --rm --network none canvas; rm -rf tile", True, id="later-command"),
        pytest.param("rm /canvas", True, id="absolute-operand"),
        pytest.param("rm --recursive canvas", True, id="long-flag"),
        pytest.param("rm canvas -rf", True, id="late-flag"),
    ],
)
def test_rm_approval_distinguishes_option_names_from_deletion(command, needs_approval):
    dangerous, _, reason = detect_dangerous_command(command)
    assert dangerous is needs_approval, reason
    if needs_approval:
        assert reason == "delete in root path" or reason.startswith("recursive delete")
    else:
        assert detect_hardline_command(command) == (False, None)
