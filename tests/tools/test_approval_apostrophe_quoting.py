"""A quoted apostrophe in a module argument does not change command classification."""
import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

MALFORMED = "command parser limit or malformed executable payload"


@pytest.mark.parametrize(
    "command",
    [
        # A venv interpreter running a read-only module with an apostrophe argument.
        "/opt/example/venv/bin/python -m pkg.readonly_probe source"
        " --cache-path /tmp/cache --client 'Sample'\\''s Bookshop' --action read --config-fingerprint abc123",
        "python3 -m pkg.mod --name 'O'\\''Brien'",
        "python3 -m pkg.mod --name 'it'\\''s' --other 'Sample'\\''s Bookshop'",
        "rg -n 'Sample'\\''s Bookshop' notes.txt",
        "python3 -m pkg.mod --name \"Sample's Bookshop\"",
    ],
)
def test_valid_apostrophe_quoting_is_not_refused(command):
    assert detect_dangerous_command(command) == (False, None, None)
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize(
    "command",
    [
        "python3 -c 'print(1)' --name 'it'\\''s'",
        "python3 -c 'print('\\''hi'\\'')'",
        "p\\ython3 -c 'print('\\''hi'\\'')'",
        "p''ython3 -c 'x' 'it'\\''s'",
        "node -e 'console.log('\\''x'\\'')'",
        # One escaped apostrophe leaves the normalized form unbalanced, so these reach the quoted-form scan.
        "python3${IFS}-c 'x' --n 'it'\\''s'",
        "python3$IFS-c 'x' --n 'it'\\''s'",
        "node${IFS}-e 'x' --n 'it'\\''s'",
    ],
)
def test_execution_flags_still_refuse_with_apostrophe_quoting(command):
    dangerous, _, description = detect_dangerous_command(command)
    assert dangerous is True
    assert description == "script execution via -e/-c flag"


@pytest.mark.parametrize("command", ["rg --pre=sh 'a'\\''b' f", "rg${IFS}--pre=sh 'a'\\''b' f"])
def test_read_tool_program_options_still_refuse_with_apostrophe_quoting(command):
    dangerous, _, description = detect_dangerous_command(command)
    assert dangerous is True
    assert description == "arbitrary program execution via rg --pre"


@pytest.mark.parametrize(
    "command",
    [
        "python3 -m pkg.mod --name 'unterminated",
        "rg --pre=\"bash -lc 'unterminated pattern files",
    ],
)
def test_truly_malformed_quoting_still_fails_closed(command):
    dangerous, _, description = detect_dangerous_command(command)
    assert dangerous is True
    assert description == MALFORMED
