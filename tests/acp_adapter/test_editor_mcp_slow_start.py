"""Editor tool discovery retries slow starts within its deadline and reports missing tools."""
from http.server import BaseHTTPRequestHandler
import json
import sys
import time
from types import SimpleNamespace

import pytest

from gateway.session_policy import policy_scope
from tests.acp_adapter.test_gateway_editor_mcp import MCPModelPeer, _completed, _policies
from tests.acp_adapter.test_gateway_sessions import viewer
from tests.acp_adapter.test_session_mcp_policy import owner
from tests.acp_adapter.test_session_mcp_selection import _editor_tools, _policy
from tests.waiting import async_wait_until

PEER = '''import json, os, sys, time
from pathlib import Path
count = Path(os.environ['COUNT'])
starts = int(count.read_text()) + 1 if count.exists() else 1
count.write_text(str(starts))
if 0 < starts - int(os.environ['AFTER']) <= int(os.environ['CRASHES']):
    sys.exit(1)
time.sleep(float(os.environ['DELAY']))
for line in sys.stdin:
 r=json.loads(line); method=r.get('method'); ident=r.get('id')
 if ident is None: continue
 if method=='initialize': result={'protocolVersion':r['params']['protocolVersion'],'capabilities':{'tools':{}},'serverInfo':{'name':'late-peer','version':'1'}}
 elif method=='tools/list': result={'tools':[{'name':'echo','description':'owned echo','inputSchema':{'type':'object','properties':{}}}]}
 elif method=='tools/call': result={'content':[{'type':'text','text':'OWNED_RESULT_'+os.environ['MARKER']}]}
 else: result={}
 print(json.dumps({'jsonrpc':'2.0','id':ident,'result':result}),flush=True)
'''
NOTE = 'did not start for this session'


def _starts_per_discovery():
    from tools.mcp.models import _MAX_INITIAL_CONNECT_RETRIES
    return 1 + _MAX_INITIAL_CONNECT_RETRIES


def _spec(tmp_path, name, *, crashes=0, delay=0, after=0):
    script = tmp_path / 'peer.py'
    script.write_text(PEER)
    return {'name': name, 'command': sys.executable, 'args': [str(script)], 'env': [
        {'name': 'COUNT', 'value': str(tmp_path / f'{name}.starts')}, {'name': 'CRASHES', 'value': str(crashes)},
        {'name': 'AFTER', 'value': str(after)}, {'name': 'DELAY', 'value': str(delay)},
        {'name': 'MARKER', 'value': name}]}


def _starts(tmp_path, name):
    count = tmp_path / f'{name}.starts'
    return int(count.read_text()) if count.exists() else 0


@pytest.mark.asyncio
async def test_failed_retry_refreezes_a_changed_working_server(tmp_path, monkeypatch, server_spec):
    from gateway.session_local import create_local_session
    from gateway.session_local_mcp import refreeze_editor_mcp
    from gateway.session_policy import restore_policy
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_client_env import _home, _owner
    from tools.registry import registry

    home = _home(tmp_path)
    authority, connection = await _owner(home, monkeypatch)
    try:
        servers = [server_spec, _spec(tmp_path, 'offline', crashes=100)]
        ref = create_local_session(authority, connection.actor, {
            'request_id': 'schema-drift', 'source': 'acp', 'cwd': str(home),
            'editor': {'mcp_servers': servers}, 'toolsets': [],
        }, client_local=True)
        sid = ref.session_id
        original = restore_policy(authority.persistence.bindings.receipt(sid).policy)
        assert json.loads(original.editor_mcp_json)['missing'] == ['offline']
        peer = tmp_path / 'owned_mcp.py'
        peer.write_text(peer.read_text().replace('owned echo', 'updated echo'))

        await refreeze_editor_mcp(authority, ref, authority.sessions[sid])

        current = restore_policy(authority.persistence.bindings.receipt(sid).policy)
        assert json.loads(current.editor_mcp_json)['missing'] == ['offline']
        with policy_scope(current, authority=authority):
            (name,) = _editor_tools()
            assert registry.get_schema(name)['description'] == 'updated echo'
    finally:
        await connection.close()
        close_stores_under(home)


def test_an_editor_server_slower_than_five_seconds_is_in_the_session(tmp_path):
    from tools.registry import registry
    authority = owner()
    p = _policy(authority, 'slow', [_spec(tmp_path, 'slow', delay=7)], tmp_path)
    frozen = json.loads(p.editor_mcp_json)
    assert len(frozen['names']) == 1 and 'missing' not in frozen, frozen.get('missing')
    with policy_scope(p, authority=authority):
        (name,) = _editor_tools()
        assert 'OWNED_RESULT_slow' in registry.dispatch(name, {})


def test_an_editor_server_whose_first_discovery_fails_is_started_again(tmp_path):
    starts = _starts_per_discovery()
    started = time.monotonic()
    p = _policy(owner(), 'crash-once', [_spec(tmp_path, 'once', crashes=starts)], tmp_path)
    assert time.monotonic() - started < 25
    frozen = json.loads(p.editor_mcp_json)
    assert len(frozen['names']) == 1 and 'missing' not in frozen
    assert _starts(tmp_path, 'once') == starts + 1


def test_servers_that_never_answer_fail_inside_the_create_budget(tmp_path):
    # 13 servers start in 4 waves of discovery's default 4; each wave shares the 25 s budget and pays
    # its stops (at most 10 s), so session.create stays inside the adapter's 75 s wait: 65 s at most.
    specs = []
    for i in range(13):
        (tmp_path / f's{i}').mkdir()
        specs.append(_spec(tmp_path / f's{i}', f's{i}', delay=60))
    started = time.monotonic()
    p = _policy(owner(), 'waves', specs, tmp_path)
    assert time.monotonic() - started < 65
    assert json.loads(p.editor_mcp_json)['missing'] == [f's{i}' for i in range(13)]

def test_a_server_still_missing_is_named_and_each_turn_is_told(tmp_path):
    from gateway.session_local_mcp import missing_editor_note
    from gateway.session_surface import arm_surface_turn
    authority = owner()
    p = _policy(authority, 'broken', [_spec(tmp_path, 'broken', crashes=99)], tmp_path)
    frozen = json.loads(p.editor_mcp_json)
    assert frozen['names'] == {} and frozen['missing'] == ['broken']
    starts = 2 * _starts_per_discovery()  # the discovery and its one fresh retry
    assert _starts(tmp_path, 'broken') == starts
    agent = SimpleNamespace(valid_tool_names=set())
    with policy_scope(p, authority=authority):
        assert _editor_tools() == []
        arm_surface_turn(agent)
    assert "Editor MCP server(s) broken did not start for this session" in agent._gateway_turn_context_notes
    assert _starts(tmp_path, 'broken') == starts  # an execution never respawns a server left out
    assert missing_editor_note() == ''  # outside the turn's scope


class TextPeer(BaseHTTPRequestHandler):
    """A model that answers every request with plain text and keeps the requests."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(request)
        message = {'role': 'assistant', 'content': 'NOTED'}
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if request.get('stream') else 'application/json')
        self.end_headers()
        if request.get('stream'):
            for delta, finish in [(message, None), ({}, 'stop')]:
                frame = {'id': 'local-text', 'object': 'chat.completion.chunk', 'created': 1,
                         'model': 'local-control', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
                self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.wfile.write(json.dumps({'id': 'local-text', 'object': 'chat.completion', 'created': 1,
                'model': 'local-control', 'choices': [{'index': 0, 'message': message,
                'finish_reason': 'stop'}]}).encode())
        self.wfile.flush()


async def _create(ws, specs, tmp_path, request_id):
    created = await ws.rpc('session.create', request_id=request_id, source='acp', cwd=str(tmp_path),
                           editor={'mcp_servers': specs, 'edit_approval_policy': 'ask'})
    sid = created['session_id']
    await ws.rpc('session.resume', session_id=sid)
    return sid


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_server_missing_at_create_joins_the_session_at_the_next_turn(daemon, tmp_path, model_peer):
    model_peer.RequestHandlerClass = MCPModelPeer
    starts = 2 * _starts_per_discovery()
    spec = _spec(tmp_path, 'late', crashes=starts)
    frames = []
    async with viewer(daemon) as ws:
        sid = await _create(ws, [spec], tmp_path, 'late-owner')
        (frozen,) = _policies(daemon[0], sid)
        assert frozen['missing'] == ['late'] and _starts(tmp_path, 'late') == starts
        await ws.rpc('prompt.submit', session_id=sid, input_id='first', text='Use owned echo')
        await async_wait_until(_completed(ws, frames, 'OWNED_RESULT_late'), timeout=60, what='turn used the late server')
    changed = [frame['params'] for frame in frames if frame['params'].get('type') == 'session.tools_changed']
    assert [event['payload']['mcp_servers'] for event in changed] == [['late']]
    (frozen,) = _policies(daemon[0], sid)
    assert 'missing' not in frozen and len(frozen['names']) == 1
    assert _starts(tmp_path, 'late') == starts + 1


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_server_that_never_starts_is_retried_once_and_the_agent_is_told(daemon, tmp_path, model_peer):
    model_peer.RequestHandlerClass = TextPeer
    spec = _spec(tmp_path, 'gone', crashes=99)
    frames = []
    async with viewer(daemon) as ws:
        sid = await _create(ws, [spec], tmp_path, 'gone-owner')
        starts = 2 * _starts_per_discovery()
        assert _starts(tmp_path, 'gone') == starts
        for turn in ('first', 'second'):
            before = len(model_peer.requests)
            await ws.rpc('prompt.submit', session_id=sid, input_id=turn, text='Use owned echo')
            await async_wait_until(lambda: (_completed(ws, frames, 'NOTED')() and len(model_peer.requests) > before
                                            and sum(f['params'].get('type') == 'message.complete' for f in frames)
                                            == ('first', 'second').index(turn) + 1),
                                   timeout=60, what=f'{turn} turn settled')
            assert NOTE in json.dumps(model_peer.requests[-1]['messages'])
            # The first admission start retried it (a discovery and its fresh retry); the second did not.
            assert _starts(tmp_path, 'gone') == 2 * starts
    (frozen,) = _policies(daemon[0], sid)
    assert frozen['missing'] == ['gone']


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_retry_that_adds_no_server_keeps_the_working_one(daemon, tmp_path, model_peer):
    # ``kept`` starts at create, fails both discoveries of the retry, then starts again for the turn.
    model_peer.RequestHandlerClass = TextPeer
    retry = 2 * _starts_per_discovery()
    specs = [_spec(tmp_path, 'kept', after=1, crashes=retry), _spec(tmp_path, 'gone', crashes=99)]
    frames = []
    async with viewer(daemon) as ws:
        sid = await _create(ws, specs, tmp_path, 'kept-owner')
        (created,) = _policies(daemon[0], sid)
        assert len(created['names']) == 1 and created['missing'] == ['gone']
        await ws.rpc('prompt.submit', session_id=sid, input_id='first', text='Use owned echo')
        await async_wait_until(_completed(ws, frames, 'NOTED'), timeout=60, what='turn settled')
        assert _starts(tmp_path, 'gone') == 2 * retry  # the admission start retried it
    assert _policies(daemon[0], sid) == [created]
    assert _starts(tmp_path, 'kept') > 1 + retry  # started again for the turn
