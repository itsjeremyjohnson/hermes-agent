import pytest

from approval.detection.patterns import detect_dangerous_command


@pytest.mark.parametrize(
    "command, expected",
    [
        pytest.param(
            r"""echo 'bird'\''s' && python3 -c "..." && echo 'kite'\''s'""",
            "script execution via -e/-c flag",
            id="script-between-apostrophes",
        ),
        pytest.param(
            r"""echo 'bird'\''s' && echo "python3 -c" && echo 'kite'\''s'""",
            None,
            id="quoted-prose",
        ),
        pytest.param(
            r"""echo 'bird'\''s' && rg --pre formatter pattern && echo 'kite'\''s'""",
            "arbitrary program execution via rg --pre",
            id="read-tool-between-apostrophes",
        ),
    ],
)
def test_execution_approval_preserves_paired_apostrophe_boundaries(command, expected):
    dangerous, _, reason = detect_dangerous_command(command)
    assert (dangerous, reason) == (expected is not None, expected)
