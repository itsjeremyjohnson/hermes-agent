from types import SimpleNamespace

import pytest

from agent.api_error_summary import ApiErrorSummaryMixin
from agent.redact import clear_vault_redaction_values, register_vault_redaction_value

MASK = "«redacted-vault-secret»"


class GeminiAPIError(Exception):
    """The Google provider's error, matched by type name in the summary."""

@pytest.fixture
def phrase():
    value = "violet glass over a paper moon"
    register_vault_redaction_value(value)
    try:
        yield value
    finally:
        clear_vault_redaction_values()


@pytest.mark.parametrize(
    "error_type, lead, limit, label",
    [
        (ValueError, "expected value at line 8: ", 300, "Malformed provider streaming response: "),
        (GeminiAPIError, "bad input: ", 1000, ""),
        (RuntimeError, "refused: ", 500, ""),
    ],
)
def test_summary_masks_values_crossing_the_excerpt_boundary(phrase, error_type, lead, limit, label):
    prefix = lead.ljust(limit - 24, ".")
    summary = ApiErrorSummaryMixin._summarize_api_error(error_type(prefix + phrase))
    assert summary == label + prefix + MASK


def test_html_title_and_ray_are_safe_before_extraction(phrase):
    register_vault_redaction_value(" copper<arch> ")
    error = RuntimeError(
        f"<html><title>retry: copper<arch> </title>Cloudflare Ray ID: "
        f"<strong>{phrase}</strong></html>"
    )
    error.status_code = 503
    assert ApiErrorSummaryMixin._summarize_api_error(error) == f"HTTP 503 — retry:{MASK} — Ray {MASK}"


def test_sdk_body_redacts_nested_keys_and_values_before_serializing(phrase):
    error = RuntimeError("ignored")
    error.status_code = 400
    error.body = {"error": {"message": ["invalid", {phrase: (phrase,)}]}}
    summary = ApiErrorSummaryMixin._summarize_api_error(error)
    assert summary == f'HTTP 400: invalid; {{"{MASK}": ["{MASK}"]}}'


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            '{"error":{"message":"' + "x" * 276 + r'\u0076iolet glass over a paper moon"}}',
            "x" * 276 + MASK,
        ),
        (
            '{"message":"' + "y" * 276 + r'\u0076iolet glass over a paper moon"}',
            "y" * 276 + MASK,
        ),
        (r'[{"\u0076iolet glass over a paper moon":42}]', f'[{{"{MASK}": 42}}]'),
        ("  quiet reeds returned", f"{MASK}returned"),
    ],
)
def test_response_text_masks_decoded_json_and_untrimmed_text(phrase, text, expected):
    register_vault_redaction_value("  quiet reeds ")
    error = RuntimeError("ignored")
    error.status_code = 422
    error.response = SimpleNamespace(text=text)
    assert ApiErrorSummaryMixin._summarize_api_error(error) == f"HTTP 422: {expected}"


def test_display_error_masks_before_whitespace_normalization_and_truncation(phrase):
    register_vault_redaction_value("aqua\tstripe across an amber sky")
    prefix = "retry " + "." * 94
    raw = prefix + "aqua\tstripe across an amber sky " + phrase
    assert len(raw) > 150
    cleaned = ApiErrorSummaryMixin()._clean_error_message(raw)
    assert cleaned == f"{prefix}{MASK} {MASK}"
