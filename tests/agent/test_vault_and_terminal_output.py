import json

import pytest

from agent.redact import (
    clear_vault_redaction_values,
    redact_registered_vault_values,
    redact_terminal_output,
    register_vault_redaction_value,
)


@pytest.mark.parametrize(
    "value, rendered",
    [
        ("mint<&>lake", r"mint\u003c\u0026\u003elake"),
        ("mint<&>lake", r"mint\\u003c\\u0026\\u003elake"),
        ('crème "pie"', json.dumps('crème "pie"')[1:-1]),
        ('crème "pie"', json.dumps('crème "pie"', ensure_ascii=False)[1:-1]),
        ("bird's nest", r"bird\'s nest"),
        ("bird's\x07nest", r"bird's\x07nest"),
        ("  tiny pebble  ", "tiny pebble"),
    ],
)
def test_vault_masks_encoded_values_without_losing_surrounding_text(value, rendered):
    register_vault_redaction_value(value)
    try:
        assert redact_registered_vault_values(f"left:{rendered}:right") == "left:«redacted-vault-secret»:right"
    finally:
        clear_vault_redaction_values()


@pytest.mark.parametrize(
    "command, template, expected",
    [
        ("printenv", "PALETTE=Bearer {}", "PALETTE=Bearer [redacted]"),
        ("printenv", 'PALETTE="bEaReR {}"', 'PALETTE="Bearer [redacted]"'),
        ("cat palette.py", 'shade = "BEARER {}"', 'shade = "Bearer [redacted]"'),
        ("echo result", "Bearer {}", "Bearer [redacted]"),
    ],
)
def test_terminal_masks_opaque_bearers_in_env_and_source_output(command, template, expected):
    output = template.format("papercut.snowflake.apricot") + "\nthe bearer of tidings"
    cleaned = redact_terminal_output(output, command=command)
    assert cleaned == expected + "\nthe bearer of tidings"
