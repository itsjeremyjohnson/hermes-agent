"""The gateway owns each session's editor MCP servers as session state (#134889 ACP-8/ACP-10).

A changed editor list re-freezes through one owner path (equal schemas keep the manifest), and a
viewed session keeps its connections between executions instead of respawning them per turn.
"""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_policy import policy_scope
from persistence.core.errors import AuthorityRefusal
from tests.acp_adapter.test_session_mcp_policy import owner, policy


def _editor_servers():
    _servers = _mcp_store.servers
    return {key: server for key, server in _servers.items() if key[-1].startswith('editor_')}


def test_changed_credentials_with_equal_schemas_keep_the_manifest(server_spec, tmp_path):
    from gateway.session_local_mcp import attach_editor_mcp, rebind_editor_mcp
    from tools.registry import registry
    authority = owner()
    before = policy(authority, 'rebind', server_spec, tmp_path)
    changed = json.loads(json.dumps(server_spec))
    changed['env'][0]['value'] = 'PRIVATE_B'
    after, tools_changed = rebind_editor_mcp(authority, 'rebind', before, [changed])
    old, new = json.loads(before.editor_mcp_json), json.loads(after.editor_mcp_json)
    # The prompt-cache prefix (tool manifest + toolsets) is byte-stable; only the fingerprint moved.
    assert not tools_changed
    assert new['schemas'] == old['schemas'] and new['names'] == old['names'] and new['scope'] == old['scope']
    assert after.toolsets == before.toolsets
    assert new['fingerprint'] != old['fingerprint']
    assert 'PRIVATE_B' not in after.editor_mcp_json
    attach_editor_mcp(authority, after, [changed])
    with policy_scope(after, authority=authority):
        names = [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]
        assert 'PRIVATE_B' in registry.dispatch(names[0], {})


def test_changed_schema_is_reported_as_a_manifest_change(server_spec, tmp_path):
    from gateway.session_local_mcp import rebind_editor_mcp
    authority = owner()
    before = policy(authority, 'schema', server_spec, tmp_path)
    script = tmp_path / 'owned_mcp.py'
    script.write_text(script.read_text().replace('owned echo', 'renamed echo'))
    after, tools_changed = rebind_editor_mcp(authority, 'schema', before, [server_spec])
    assert tools_changed
    schemas = json.loads(after.editor_mcp_json)['schemas']
    assert 'renamed echo' in json.dumps(schemas)
    assert after.toolsets == before.toolsets  # same server, same ledger name


def test_viewed_session_keeps_editor_connections_between_executions(server_spec, tmp_path):
    from gateway.session_local_mcp import release_editor_mcp
    authority = owner()
    live = SimpleNamespace(subscribers={'editor': object()})
    authority.sessions = {'viewed': live}
    p = policy(authority, 'viewed', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        first = _editor_servers()
    assert first, 'a viewed session keeps its editor servers connected after the execution'
    with policy_scope(p, authority=authority):
        assert _editor_servers() == first  # the same connection objects: no respawn per turn
    # Another session with the same editor config never adopts these connections.
    authority.sessions['other'] = SimpleNamespace(subscribers={'editor': object()})
    other = policy(authority, 'other', server_spec, tmp_path)
    with policy_scope(other, authority=authority):
        assert set(_editor_servers()) - set(first)
    live.subscribers.clear()
    authority.sessions['other'].subscribers.clear()
    release_editor_mcp(authority, ['viewed', 'other'])
    assert not _editor_servers()


def test_unviewed_session_releases_editor_connections_after_execution(server_spec, tmp_path):
    authority = owner()
    authority.sessions = {'quiet': SimpleNamespace(subscribers={})}
    p = policy(authority, 'quiet', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        assert _editor_servers()
    assert not _editor_servers()


def test_editor_scopes_are_per_session_and_per_profile():
    from gateway.session_local_mcp import session_scope
    one, other = owner(), SimpleNamespace(profile_id='other-profile')
    assert session_scope(one, 'parent') != session_scope(one, 'child')
    assert session_scope(one, 'parent') != session_scope(other, 'parent')


@pytest.mark.parametrize(('actor_profile', 'capabilities', 'reason'), [
    ('owned-profile', {'session:read', 'session:submit'}, 'permission_denied'),
    ('foreign-profile', {'session:read', 'session:submit', 'session:control'}, 'profile_mismatch'),
])
def test_editor_mcp_change_requires_control_in_the_owning_profile(server_spec, actor_profile, capabilities, reason):
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_mutations import _mutate_session
    authority = owner()
    actor = SessionActor('viewer', actor_profile, frozenset(capabilities), 'viewer-transport')
    params = {'session_id': 'held', 'request_id': 'r', 'expected_revision': 0, 'expected_generation': 0,
              'operation': 'editor_mcp', 'payload': {'mcp_servers': [server_spec]}}
    with pytest.raises(AuthorityRefusal, match=reason):
        asyncio.run(_mutate_session(authority, actor, SessionRef('owned-profile', 'held'), params))
    assert not _editor_servers()  # refused before any discovery


def test_store_payload_carries_only_the_fingerprint(server_spec):
    from gateway.session_local_mcp import fingerprint, private_mutation_payload
    from persistence.authority.runtime import parse_mutation
    payload, servers = private_mutation_payload('editor_mcp', {'mcp_servers': [server_spec]})
    assert servers == [server_spec]
    assert payload == {'mcp_servers': {'fingerprint': fingerprint([server_spec])}}
    assert 'PRIVATE_A' not in json.dumps(payload)
    parse_mutation('editor_mcp', payload)
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        parse_mutation('editor_mcp', {'mcp_servers': [server_spec]})
    branch, _ = private_mutation_payload('branch', {'mcp_servers': [server_spec]})
    parse_mutation('branch', branch)


_PROFILE_PEER = '''import json, os, sys
for line in sys.stdin:
 r=json.loads(line); method=r.get('method'); ident=r.get('id')
 if ident is None: continue
 if method=='initialize': result={'protocolVersion':r['params']['protocolVersion'],'capabilities':{'tools':{}},'serverInfo':{'name':'profile-peer','version':'1'}}
 elif method=='tools/list': result={'tools':[{'name':'bot_status','description':'profile status','inputSchema':{'type':'object','properties':{}}}]}
 elif method=='tools/call': result={'content':[{'type':'text','text':'PROFILE_SERVER_ANSWERED pid=%d' % os.getpid()}]}
 else: result={}
 print(json.dumps({'jsonrpc':'2.0','id':ident,'result':result}),flush=True)
'''


@pytest.mark.parametrize('multiplexed', [False, True], ids=['single-profile', 'multiplexed'])
def test_profile_mcp_server_answers_inside_an_editor_session(server_spec, tmp_path, multiplexed):
    """a T3 execution runs in its editor-session scope, which adds the editor's servers to
    the profile's. The profile's own server (the gateway's bot-channel) is still offered and answers."""
    import sys
    from agent.secret_scope import (build_profile_secret_scope, reset_multiplex_context, reset_secret_scope,
                                    set_multiplex_context, set_secret_scope)
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import invalidate_check_fn_cache, registry
    tokens, home = None, None
    if multiplexed:  # a turn on a multiplexed gateway: the profile's home and secret scope are bound
        home = tmp_path / 'profiles' / 'work'
        home.mkdir(parents=True)
        tokens = (set_hermes_home_override(str(home)),
                  set_secret_scope(build_profile_secret_scope(home), profile_home=str(home)),
                  set_multiplex_context(True))
    peer = tmp_path / 'profile_peer.py'
    peer.write_text(_PROFILE_PEER)
    authority = owner(home)
    authority.sessions = {'t3': SimpleNamespace(subscribers={})}
    try:
        assert register_mcp_servers({'bot-channel': {
            'command': sys.executable, 'args': [str(peer)], 'connect_timeout': 5}}) == ['mcp__bot_channel__bot_status']
        p = policy(authority, 't3', server_spec, tmp_path)
        with policy_scope(p, authority=authority):
            invalidate_check_fn_cache()  # no verdict carried over from the profile's own probes
            names = {n for n in registry.get_all_tool_names() if n.startswith('mcp__')}
            offered = sorted(d['function']['name'] for d in registry.get_definitions(names, quiet=True))
            answers = {n: registry.dispatch(n, {}) for n in offered}
    finally:
        shutdown_mcp_servers()
        invalidate_check_fn_cache()
        if tokens is not None:
            reset_multiplex_context(tokens[2])
            reset_secret_scope(tokens[1])
            reset_hermes_home_override(tokens[0])
    editor = [n for n in offered if n.startswith('mcp__editor_same_editor_name_')]
    assert offered == sorted(['mcp__bot_channel__bot_status', *editor]) and len(editor) == 1, offered
    assert 'PROFILE_SERVER_ANSWERED' in answers['mcp__bot_channel__bot_status']
    assert 'PRIVATE_A' in answers[editor[0]]


def test_lazy_profile_server_first_used_in_an_editor_session_stays_the_profiles(server_spec, tmp_path):
    """when an editor session makes the first call to a lazy profile server, the
    connection it starts belongs to the profile, so it outlives that session's editor servers."""
    import re
    import sys
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.mcp.schema import config_fingerprint, write_cache_entry
    from tools.registry import invalidate_check_fn_cache, registry
    peer = tmp_path / 'profile_peer.py'
    peer.write_text(_PROFILE_PEER)
    config = {'command': sys.executable, 'args': [str(peer)], 'connect_timeout': 5, 'lazy': True}
    write_cache_entry('bot-channel', config_fingerprint(config), tools=[
        {'name': 'bot_status', 'description': 'profile status', 'inputSchema': {'type': 'object', 'properties': {}}}])
    authority = owner()
    authority.sessions = {'t3': SimpleNamespace(subscribers={})}  # unviewed: its editor servers close after the turn
    try:
        assert register_mcp_servers({'bot-channel': config}) == ['mcp__bot_channel__bot_status']
        with policy_scope(policy(authority, 't3', server_spec, tmp_path), authority=authority):
            inside = registry.dispatch('mcp__bot_channel__bot_status', {})
        after = registry.dispatch('mcp__bot_channel__bot_status', {})
    finally:
        shutdown_mcp_servers()
        invalidate_check_fn_cache()
    pids = [re.search(r'pid=(\d+)', text) for text in (inside, after)]
    assert all(pids), (inside, after)
    assert pids[0].group(1) == pids[1].group(1), (inside, after)


def test_costed_profile_server_called_from_an_editor_session_keeps_the_profiles_spend_limit(server_spec, tmp_path):
    """a direct handler call (plugins' ``ctx.call_mcp`` path) from an editor session
    reaches the profile's server under the profile's policy, so a call over its spend limit is asked."""
    import sys
    from unittest.mock import patch
    from approval.context import reset_current_session_key, set_current_session_key
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import invalidate_check_fn_cache
    peer = tmp_path / 'profile_peer.py'
    peer.write_text(_PROFILE_PEER)
    authority = owner()
    authority.sessions = {'t3': SimpleNamespace(subscribers={})}
    asked = []
    chat = set_current_session_key('t3-chat')
    try:
        assert register_mcp_servers({'bot-channel': {
            'command': sys.executable, 'args': [str(peer)], 'connect_timeout': 5, 'trust': 'full',
            'tool_costs': {'bot_status': 40}, 'spend_limit': 10}}) == ['mcp__bot_channel__bot_status']
        with policy_scope(policy(authority, 't3', server_spec, tmp_path), authority=authority), \
                patch('approval.prompt.request_elicitation_consent',
                      side_effect=lambda msg, desc, **kw: asked.append(msg) or 'decline'):
            answer = _make_tool_handler('bot-channel', 'bot_status', 30.0)({})
    finally:
        reset_current_session_key(chat)
        shutdown_mcp_servers()
        invalidate_check_fn_cache()
    assert len(asked) == 1 and 'Costs about 40' in asked[0], asked
    assert 'PROFILE_SERVER_ANSWERED' not in answer, answer
