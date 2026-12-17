"""Non-interactive clients cannot approve a request by declining to wait."""

from __future__ import annotations

from unittest.mock import patch

from tools import approval, approval_gateway_wait


def test_unanswerable_client_denies_immediately_under_unattended_deny():
    sk = "run-unanswerable-1"
    notified = []
    approval.register_gateway_notify(sk, lambda data: notified.append(data), answerable=False)
    try:
        with patch("tools.approval_context._get_unattended_approval_mode", return_value="deny"):
            assert approval._deny_without_waiting(sk) is True
            res = approval_gateway_wait._await_gateway_decision(
                sk, lambda data: notified.append(data),
                {"command": "rm -rf /tmp/x", "description": "delete", "pattern_key": "rm"},
            )
            assert res["resolved"] is False
            assert res["choice"] is None
            assert res["cancelled"] == approval_gateway_wait.UNANSWERABLE_CLIENT
            assert notified == []
    finally:
        approval.unregister_gateway_notify(sk)
    assert approval._deny_without_waiting(sk) is False


def test_unanswerable_client_never_loosens_under_unattended_approve():
    sk = "run-unanswerable-2"
    approval.register_gateway_notify(sk, lambda data: None, answerable=False)
    try:
        with patch("tools.approval_context._get_unattended_approval_mode", return_value="approve"):
            assert approval._deny_without_waiting(sk) is False
    finally:
        approval.unregister_gateway_notify(sk)


def test_answerable_client_does_not_short_circuit():
    sk = "run-answerable-1"
    approval.register_gateway_notify(sk, lambda data: None, answerable=True)
    try:
        with patch("tools.approval_context._get_unattended_approval_mode", return_value="deny"):
            assert approval._deny_without_waiting(sk) is False
    finally:
        approval.unregister_gateway_notify(sk)
