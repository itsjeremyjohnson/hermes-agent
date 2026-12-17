"""An edited fallback chain takes effect without resetting the primary cooldown."""

from __future__ import annotations

import logging
import re
import time
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

from agent.error_classifier import FailoverReason
from hermes_time import deadline_clock

PRIMARY_URL = "https://primary.example.invalid/v1"
SONNET = {"provider": "openrouter", "model": "anthropic/claude-sonnet-5.5"}
SOL = {"provider": "openrouter", "model": "openai/gpt-4o-mini"}
LUNA = {"provider": "openrouter", "model": "openai/gpt-4o"}
EMBER = {"provider": "openrouter", "model": "google/gemini-ember"}
RESET_IN_SECONDS = 30 * 3600


def _client(provider, model=None, **_kwargs):
    client = MagicMock(api_key=f"{provider}-key-1234", base_url=f"https://{provider}.example.invalid/v1")
    client._custom_headers = {}
    return client, None


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def _no_plugin_discovery(monkeypatch):
    # A cooldown test needs no plugins. Building an ``AIAgent`` runs real plugin discovery, and the
    # loader state it leaves in this process made a later ``tests/gateway`` test's gateway startup
    # wait for minutes.
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda *a, **k: None)


PRIMARY = {"provider": "custom", "model": "primary-model", "base_url": PRIMARY_URL}


def _write_chain(home, chain, primary=PRIMARY):
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"default": primary["model"], "provider": primary["provider"]},
        "fallback_providers": [dict(entry) for entry in chain],
    }))


def _agent(home, chain, primary=PRIMARY):
    from run_agent import AIAgent

    _write_chain(home, chain, primary)
    tool_defs = [{"type": "function", "function": {
        "name": "web_search", "description": "x", "parameters": {"type": "object", "properties": {}}}}]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-12345678", base_url=primary["base_url"], provider=primary["provider"],
            model=primary["model"], quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[dict(entry) for entry in chain],
        )
    agent.client = MagicMock()
    return agent


def _rate_limited(agent, reset_in=RESET_IN_SECONDS, resolved=None):
    """The current route answers 429; the retry loop asks for the next fallback. ``reset_in=None``
    is a 429 that declares no provider reset. ``resolved`` collects each ``(provider, model)`` the
    walk asked ``resolve_provider_client`` for: the last step before a request leaves."""
    with (
        patch("agent.auxiliary_client.resolve_provider_client", side_effect=_client) as resolve,
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        activated = agent._try_activate_fallback(
            reason=FailoverReason.rate_limit, reset_at=None if reset_in is None else time.time() + reset_in)
    if resolved is not None:
        resolved.extend((call.args[0], call.kwargs.get("model")) for call in resolve.call_args_list)
    return activated


def _turn_start(agent):
    """What a kept session does before its next turn: sync the chain, then try to restore."""
    from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin

    CLIChatTurnMixin()._sync_fallback_chain_with_config(agent)
    with (
        patch("agent.auxiliary_client.resolve_provider_client", side_effect=_client),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        agent._restore_primary_runtime()


def _route(agent):
    return agent.provider, agent.model


def test_building_an_agent_runs_no_plugin_discovery(home, monkeypatch):
    from hermes_cli.plugins import PluginManager

    sweeps = []
    monkeypatch.setattr(PluginManager, "discover_and_load", lambda self, force=False: sweeps.append(force))
    _agent(home, [SONNET])
    assert sweeps == []


@pytest.mark.parametrize("edited", [[SONNET, SOL], [SOL, SONNET]], ids=["appended", "prepended"])
def test_model_added_during_cooldown_is_used_at_the_next_rate_limit(home, edited):
    """the session sits on sonnet in a 30 h cooldown when sol is added to the chain.
    Sonnet's next 429 must go to sol, not end the turn."""
    agent = _agent(home, [SONNET])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])

    _write_chain(home, edited)
    _turn_start(agent)
    # The cooldown still holds: the turn starts on sonnet, not on the rate-limited primary.
    assert _route(agent) == ("openrouter", SONNET["model"])

    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SOL["model"])


def test_unchanged_chain_keeps_the_active_fallback_and_its_place_in_the_chain(home):
    """No edit: the turn starts on the active fallback, and its next 429 moves on down the
    chain instead of back to an entry the session already left."""
    agent = _agent(home, [SONNET, LUNA, EMBER])
    assert _rate_limited(agent) is True  # primary -> sonnet
    assert _rate_limited(agent) is True  # sonnet -> luna
    assert _route(agent) == ("openrouter", LUNA["model"])

    _turn_start(agent)
    assert _route(agent) == ("openrouter", LUNA["model"])

    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", EMBER["model"])


def test_removing_the_active_fallback_keeps_it_until_it_fails_then_walks_the_new_chain(home):
    """The edit drops the entry the session is on. The session is not moved in the refresh and is
    never sent to the rate-limited primary; at its next failure it walks the new chain from the
    top."""
    agent = _agent(home, [SONNET, LUNA])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])

    _write_chain(home, [EMBER, LUNA])
    _turn_start(agent)
    assert _route(agent) == ("openrouter", SONNET["model"])

    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", EMBER["model"])


def test_after_the_cooldown_the_primary_comes_back_and_its_next_429_uses_the_edited_chain(home):
    """Behaviour outside a cooldown is unchanged: the turn start restores the primary, and the
    primary's next 429 walks the chain as edited."""
    agent = _agent(home, [SONNET])
    assert _rate_limited(agent) is True
    agent._rate_limited_until = deadline_clock() - 1  # the provider's reset time has passed

    _write_chain(home, [SOL, SONNET])
    _turn_start(agent)
    assert _route(agent) == ("custom", "primary-model")

    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SOL["model"])


# A chain entry that copies the primary (the agent's own provider, model and base_url).
PRIMARY_COPY = {"provider": "custom", "model": "primary-model", "base_url": PRIMARY_URL}


def test_edit_during_cooldown_never_binds_the_primary_listed_in_the_chain(home):
    """The round-1 regression of the chain lists the primary first. The edit restarts the
    walk from the top, but sonnet's next 429 must go to sol, and nothing to the primary."""
    agent = _agent(home, [PRIMARY_COPY, SONNET])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])
    cooldown_until = agent._rate_limited_until

    _write_chain(home, [PRIMARY_COPY, SONNET, SOL])
    _turn_start(agent)

    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [("openrouter", SOL["model"])]
    assert _route(agent) == ("openrouter", SOL["model"])
    assert agent._rate_limited_until == cooldown_until


@pytest.mark.parametrize(("cooldown_live", "expected"), [
    (True, ("openrouter", LUNA["model"])),
    (False, ("custom", "primary-model")),
], ids=["skipped-in-the-cooldown", "bindable-after-the-cooldown"])
def test_a_primary_copy_added_at_the_top_is_skipped_only_while_the_cooldown_lasts(home, cooldown_live, expected):
    """A copy of the primary is added at index 0 during the cooldown. While the cooldown lasts the
    walk skips it; once the cooldown has ended (here mid-turn, before the next turn-start restore)
    the same entry is an ordinary fallback again."""
    agent = _agent(home, [SONNET, LUNA])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])

    _write_chain(home, [PRIMARY_COPY, SONNET, LUNA])
    _turn_start(agent)
    assert _route(agent) == ("openrouter", SONNET["model"])
    if not cooldown_live:
        agent._rate_limited_until = deadline_clock() - 1

    assert _rate_limited(agent) is True
    assert _route(agent) == expected


def test_an_edit_while_past_the_top_retries_earlier_entries_and_the_current_one(home):
    """The agent is on luna, its second fallback, when ember is appended. The restarted walk skips
    only the backend the agent is on at each step: luna's 429 goes back to sonnet, sonnet's back to
    luna, and luna's next one reaches ember. This pins that cost (k + 1 extra requests for an agent
    at position k), so a change that makes it worse shows up."""
    agent = _agent(home, [SONNET, LUNA])
    assert _rate_limited(agent) is True  # primary -> sonnet
    assert _rate_limited(agent) is True  # sonnet -> luna
    assert _route(agent) == ("openrouter", LUNA["model"])

    _write_chain(home, [SONNET, LUNA, EMBER])
    _turn_start(agent)
    assert _route(agent) == ("openrouter", LUNA["model"])

    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", LUNA["model"])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", EMBER["model"])


# A chain entry on the primary's provider and base_url with another model: a different deployment,
# so neither skip covers it, but its 429 re-arms the primary cooldown.
PRIMARY_MINI = {"provider": "custom", "model": "primary-model-mini", "base_url": PRIMARY_URL}


def test_an_edit_added_entry_on_the_primary_provider_keeps_the_later_cooldown_deadline(home):
    """The entry reaches the walk only through an edit made during the
    cooldown. Its 429 with no provider reset re-arms the cooldown at the 120 s backoff, and the
    30 h deadline the primary's 429 set must stand."""
    agent = _agent(home, [SONNET])
    assert _rate_limited(agent) is True
    cooldown_until = agent._rate_limited_until

    _write_chain(home, [PRIMARY_MINI, SONNET])
    _turn_start(agent)
    assert _rate_limited(agent) is True
    assert _route(agent) == ("custom", PRIMARY_MINI["model"])

    assert _rate_limited(agent, reset_in=None) is True
    assert _route(agent) == ("openrouter", SONNET["model"])
    assert agent._rate_limited_until == cooldown_until


def test_a_same_provider_entry_that_429s_without_a_reset_keeps_the_later_cooldown_deadline(home):
    """A second 429 without a reset must not shorten the existing cooldown."""
    agent = _agent(home, [PRIMARY_MINI, SONNET])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("custom", PRIMARY_MINI["model"])
    cooldown_until = agent._rate_limited_until

    assert _rate_limited(agent, reset_in=None) is True
    assert _route(agent) == ("openrouter", SONNET["model"])
    assert agent._rate_limited_until == cooldown_until


def test_a_re_arm_that_keeps_the_later_deadline_logs_the_cooldown_that_remains(home, caplog):
    """A re-arm on the primary route without a provider reset keeps a later 30 h deadline already
    armed, and the backoff log line reports the cooldown that remains rather than the 120 s backoff
    that was not applied. (On v0.23.4+, ``_on_primary_route`` also stops a different same-provider
    model like PRIMARY_MINI from re-arming the primary cooldown at all.)"""
    from agent.fallback_cooldown import _arm_rate_limit_cooldown

    agent = _agent(home, [SONNET])
    assert _rate_limited(agent) is True
    cooldown_until = agent._rate_limited_until
    # Simulate re-arming while back on the primary route before the 30 h deadline expires.
    agent._fallback_activated = False
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _arm_rate_limit_cooldown(agent, FailoverReason.rate_limit, reset_at=None)
    assert agent._rate_limited_until == cooldown_until
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Rate-limit backoff level")]
    assert len(lines) == 1
    assert "the later deadline already set stands" in lines[0]
    logged = int(re.search(r"cooldown (\d+) s", lines[0]).group(1))
    assert RESET_IN_SECONDS - 60 <= logged <= RESET_IN_SECONDS


# The primary written another way. Each pair is (primary, chain entry): the binder turns the entry
# into the primary's model on the primary's provider (normalize_model_for_provider), so it is a
# copy of the primary even though its spelling differs (round 2 of ).
VARIANT_SPELLINGS = {
    "custom-prefix": (PRIMARY, {"provider": "custom", "model": "custom:primary-model", "base_url": PRIMARY_URL}),
    # opencode-zen sends claude ids with hyphens; agent init already turned the primary's dots.
    "dots-for-hyphens": ({"provider": "opencode-zen", "model": "claude-sonnet-5.5", "base_url": "https://opencode.ai/zen/v1"},
                         {"provider": "opencode-zen", "model": "claude-sonnet-5.5"}),
    "vendor-prefix": ({"provider": "openrouter", "model": "anthropic/claude-sonnet-5.5", "base_url": "https://openrouter.ai/api/v1"},
                      {"provider": "openrouter", "model": "claude-sonnet-5.5"}),
    # Reversed: agent init leaves an aggregator primary as written, so the primary's side is the one
    # the comparison has to normalize.
    "vendor-prefix-on-the-entry": ({"provider": "openrouter", "model": "claude-sonnet-5.5", "base_url": "https://openrouter.ai/api/v1"},
                                   {"provider": "openrouter", "model": "anthropic/claude-sonnet-5.5"}),
}


@pytest.mark.parametrize("spelling", sorted(VARIANT_SPELLINGS))
def test_a_variant_spelling_of_the_primary_is_skipped_while_the_cooldown_lasts(home, spelling):
    """An edit during the cooldown adds the primary at the top, spelled another way. Luna's 429
    restarts the walk: the copy is skipped, luna is the route the agent is on, so ember is next.
    Nothing is resolved for the copy."""
    primary, copy = VARIANT_SPELLINGS[spelling]
    agent = _agent(home, [LUNA], primary)
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", LUNA["model"])

    _write_chain(home, [copy, LUNA, EMBER], primary)
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [("openrouter", EMBER["model"])]
    assert _route(agent) == ("openrouter", EMBER["model"])


# Sonnet written without the vendor prefix that the binder adds for openrouter.
SONNET_BARE = {"provider": "openrouter", "model": "claude-sonnet-5.5"}


def test_a_variant_spelling_of_the_current_route_is_skipped_as_the_same_backend(home):
    """The agent is on sonnet, bound from an entry written without its vendor prefix, when ember is
    appended. Sonnet's 429 restarts the walk at that same entry; it is the backend that just failed,
    so the walk moves on to luna instead of sending sonnet another request."""
    agent = _agent(home, [SONNET_BARE, LUNA])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", SONNET["model"])

    _write_chain(home, [SONNET_BARE, LUNA, EMBER])
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [("openrouter", LUNA["model"])]
    assert _route(agent) == ("openrouter", LUNA["model"])


# A route already in bound form, and a chain entry for a different model that a second pass of the
# normalizer would turn the bound model into (``custom/x`` loses its prefix again and becomes ``x``).
# Each case is (primary, the chain the agent starts with, the chain entry).
DOUBLE_PREFIX_PRIMARY = {"provider": "custom", "model": "custom:custom/primary-model", "base_url": PRIMARY_URL}
DOUBLE_PREFIX_FALLBACK = {"provider": "custom", "model": "custom:custom/fallback-model"}
BOUND_ROUTES = {
    # Agent init binds the primary as custom/primary-model; the entry is primary-model on its URL.
    "primary": (DOUBLE_PREFIX_PRIMARY, [LUNA], {"provider": "custom", "model": "primary-model", "base_url": PRIMARY_URL}),
    # The binder puts the agent on custom/fallback-model; the entry is fallback-model.
    "current-route": (PRIMARY, [DOUBLE_PREFIX_FALLBACK, LUNA], {"provider": "custom", "model": "fallback-model"}),
}


@pytest.mark.parametrize("case", sorted(BOUND_ROUTES))
def test_a_bound_route_is_not_normalized_a_second_time(home, case):
    """An edit during the cooldown adds, at the top, a different model on the same backend. The walk
    compares it with the route as bound and tries it; it is neither the primary nor the route the
    agent is on."""
    primary, chain, entry = BOUND_ROUTES[case]
    agent = _agent(home, chain, primary)
    bound = _route(agent)  # the primary, as agent init bound it
    assert _rate_limited(agent) is True
    if case == "current-route":
        bound = _route(agent)  # the fallback, as the binder bound it
    assert bound == ("custom", f"custom/{entry['model']}")
    _write_chain(home, [entry, *chain, EMBER], primary)
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [(entry["provider"], entry["model"])]


# The provider axis (round 3 of ). The walk compares provider labels as written. The label
# the request path picks a backend by comes from ``_normalize_aux_provider`` and then a lookup of
# named custom providers in config, so no comparison without a config read can tell when two
# labels are one backend. These pin both sides of that limit.
XAI_PRIMARY = {"provider": "xai", "model": "grok-5", "base_url": "https://api.x.ai/v1"}
OPENROUTER_PRIMARY = VARIANT_SPELLINGS["vendor-prefix"][0]

# The primary named by another provider label, with no base_url. ``grok`` stands in for ``claude``
# for ``anthropic``, the same alias-table path, because the lane venv lacks the anthropic SDK.
OTHER_LABELS = {
    "alias": {"provider": "grok", "model": "grok-5"},
    "main": {"provider": "main", "model": "grok-5"},
}


@pytest.mark.parametrize("label", sorted(OTHER_LABELS))
def test_a_primary_named_by_another_provider_label_is_still_resolved_a_stated_limit(home, label):
    """The stated limit: an edit adds the primary at the top under another provider label. The
    walk does not recognize it and resolves it while the cooldown lasts."""
    copy = OTHER_LABELS[label]
    agent = _agent(home, [LUNA], XAI_PRIMARY)
    assert _rate_limited(agent) is True
    assert _route(agent) == ("openrouter", LUNA["model"])

    _write_chain(home, [copy, LUNA, EMBER], XAI_PRIMARY)
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [(copy["provider"], copy["model"])]


# Entries an alias table or the ``custom`` fallback could join with the primary, which the walk must
# not skip as the primary.
DISTINCT_FROM_PRIMARY = {
    # A different backend: hermes_cli.providers maps openai to openrouter; the client resolver does not.
    "openai-vs-openrouter": (OPENROUTER_PRIMARY, {"provider": "openai", "model": "anthropic/claude-sonnet-5.5"}),
    # Cannot tell, so don't skip: with no base_url, only a config read could show whether the named
    # provider beta is the primary's endpoint.
    "custom-name-vs-custom": (PRIMARY, {"provider": "custom:beta", "model": "primary-model"}),
}


@pytest.mark.parametrize("case", sorted(DISTINCT_FROM_PRIMARY))
def test_another_provider_with_the_primary_model_is_not_skipped_as_the_primary(home, case):
    primary, entry = DISTINCT_FROM_PRIMARY[case]
    agent = _agent(home, [LUNA], primary)
    assert _rate_limited(agent) is True
    _write_chain(home, [entry, LUNA, EMBER], primary)
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [(entry["provider"], entry["model"])]


def test_two_named_custom_providers_without_a_base_url_are_not_skipped_as_one(home):
    """The agent is on ``custom:alpha`` when ``custom:beta`` with the same model is added at the
    top. Both carry no base_url, so nothing shows they are one backend: alpha's 429 goes to beta."""
    alpha = {"provider": "custom:alpha", "model": "shared-model"}
    beta = {"provider": "custom:beta", "model": "shared-model"}
    agent = _agent(home, [alpha, LUNA])
    assert _rate_limited(agent) is True
    assert _route(agent) == ("custom:alpha", "shared-model")

    _write_chain(home, [beta, alpha, LUNA])
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [("custom:beta", "shared-model")]


GROK_PROXY = "https://grok-proxy.example.invalid/v1"
GROK_PROXY_CONFIG = {
    "model": {"default": "grok-5", "provider": "xai"},
    "custom_providers": [{"name": "grok", "base_url": GROK_PROXY, "api_key": "test-key-not-secret"}],
}


def test_a_custom_provider_named_like_an_alias_takes_its_entries_to_its_own_endpoint(home):
    """Why the walk cannot join labels through ``_normalize_aux_provider`` alone: it turns ``grok``
    into ``xai``, but the resolver sends a ``grok`` entry to a custom provider named ``grok`` when
    one is configured. This checks the resolver boundary,
    so a re-port of the patch onto a resolver that changed fails here first."""
    (home / "config.yaml").write_text(yaml.safe_dump(GROK_PROXY_CONFIG))
    from agent.auxiliary_client import _normalize_aux_provider, resolve_provider_client

    with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        client, _ = resolve_provider_client("grok", model="grok-5", raw_codex=True)
    assert _normalize_aux_provider("grok") == "xai"
    assert str(client.base_url).rstrip("/") == GROK_PROXY


def test_an_alias_entry_with_its_own_custom_provider_is_not_skipped_as_the_primary(home):
    """An xai primary in a cooldown, and a ``grok`` entry that the custom provider named ``grok``
    sends to its own endpoint. It is a working fallback, not the primary, so it is tried."""
    agent = _agent(home, [LUNA], XAI_PRIMARY)
    assert _rate_limited(agent) is True
    entry = {"provider": "grok", "model": "grok-5"}
    (home / "config.yaml").write_text(yaml.safe_dump({**GROK_PROXY_CONFIG, "fallback_providers": [entry, LUNA, EMBER]}))
    _turn_start(agent)
    resolved = []
    assert _rate_limited(agent, resolved=resolved) is True
    assert resolved == [("grok", "grok-5")]
