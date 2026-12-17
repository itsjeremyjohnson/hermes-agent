"""Bare custom identities recover only one endpoint and credential source."""

import pytest
import hermes_yaml as yaml

from hermes_cli.runtime_provider import recover_custom_account


@pytest.mark.parametrize("providers, endpoint, expected", [
    ({"tenant-a": {"base_url": "https://EXAMPLE.invalid/TenantA/v1", "key_env": "TENANT_A_KEY"},
      "tenant-b": {"base_url": "https://example.invalid/tenanta/v1", "key_env": "TENANT_B_KEY"}},
     "https://example.invalid/TenantA/v1/", ("custom:tenant-a", "https://example.invalid/TenantA/v1")),
    ({"first": {"base_url": "https://example.invalid/v1", "key_env": "FIRST_KEY"},
      "second": {"base_url": "https://example.invalid/v1", "key_env": "SECOND_KEY"}},
     "https://example.invalid/v1", None),
    ({"first": {"base_url": "https://example.invalid/v1", "key_env": "SHARED_KEY"},
      "second": {"base_url": "https://example.invalid/v1", "key_env": "SHARED_KEY"}},
     "https://example.invalid/v1", ("custom:first", "https://example.invalid/v1")),
])
def test_recovery_requires_a_unique_account(tmp_path, monkeypatch, providers, endpoint, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"providers": providers}, sort_keys=False))
    assert recover_custom_account(base_url=endpoint) == expected


def test_model_only_recovery_refuses_two_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"providers": {
        "first": {"base_url": "https://first.invalid/v1", "models": ["shared-model"], "key_env": "FIRST_KEY"},
        "second": {"base_url": "https://second.invalid/v1", "models": ["shared-model"], "key_env": "SECOND_KEY"},
    }}))
    assert recover_custom_account(model="shared-model") is None
