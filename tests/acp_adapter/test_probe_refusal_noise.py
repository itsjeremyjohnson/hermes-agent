"""An editor's provider probe (T3 Code's ``AcpRegistryProbe.discoverModelOptions``) starts ``hermes acp``,
opens a session and sets every model the picker offers. The picker must offer no model the switch
refuses; a declined guarded pick stays a refusal with its warning shown and the model unchanged, and
logs no traceback; genuine failures keep theirs in ``agent.log``. Real gateway, real stdio wire,
providers from the profile's config file with discovery off, so nothing is fetched."""
import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager

import pytest
from acp.exceptions import RequestError

from acp_adapter import entry
from tests.acp_adapter.test_gateway_sessions import ACPPeer, viewer
from tests.waiting import async_wait_until

_PEER = {'api_key': 'loopback-only', 'discover_models': False}
_PROVIDERS = {'providers': {
    'relay': {'name': 'relay', 'base_url': 'http://127.0.0.1:9/v1', **_PEER,
              'models': {'chat-a': {}, 'grok-imagine-image': {}, 'muse-spark-1.3-contributor': {}}},
    # Generation models only, on its own endpoint: the inventory keeps a row for it.
    'imagine': {'name': 'imagine', 'base_url': 'http://127.0.0.1:9/imagine/v1', **_PEER,
                'models': {'grok-imagine-video': {}}},
}}
_GUARDED = 'custom:relay:muse-spark-1.3-contributor'


@asynccontextmanager
async def hermes_acp(daemon, tmp_path):
    """``hermes acp`` as an editor starts it; the CLI entry installs agent.log's handler first."""
    _, _, env, root = daemon
    with (tmp_path / 'acp.log').open('w') as log:
        process = await asyncio.create_subprocess_exec(sys.executable, '-m', 'hermes_cli.main', 'acp',
            cwd=root, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log)
        peer = ACPPeer(process)
        try:
            yield peer
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()
            await peer.reader


async def _new_session(acp, tmp_path):
    assert 'result' in await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
    created = await acp.rpc('session/new', cwd=str(tmp_path), mcpServers=[])
    return created['result']


async def _pick_answering_the_ask(acp, sid, value, answer):
    start = len(acp.frames)
    reply = asyncio.create_task(acp.rpc('session/set_config_option', sessionId=sid, configId='model', value=value))
    await async_wait_until(lambda: any(f.get('method') == 'session/request_permission' for f in acp.frames[start:]),
                           timeout=20, what='the guarded pick asked through ACP')
    ask = next(f for f in acp.frames[start:] if f.get('method') == 'session/request_permission')
    acp.process.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': ask['id'], **answer}).encode() + b'\n')
    await acp.process.stdin.drain()
    return ask['params']['toolCall']['title'], (await reply)['error']


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
@pytest.mark.parametrize('daemon', [_PROVIDERS], indirect=True)
async def test_new_session_picker_drops_declared_generation_models(daemon, tmp_path):
    async with hermes_acp(daemon, tmp_path) as acp:
        session = await _new_session(acp, tmp_path)

    picker = next(option for option in session['configOptions'] if option['id'] == 'model')
    assert [choice['value'] for choice in picker['options']] == [
        'default', 'openai-api:local-wire-stub', 'custom:local-wire-stub', 'custom:relay:chat-a', _GUARDED]


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
@pytest.mark.parametrize('daemon', [_PROVIDERS], indirect=True)
async def test_probe_pass_logs_genuine_failures_only(daemon, tmp_path):
    home = daemon[0]
    async with viewer(daemon) as ws, hermes_acp(daemon, tmp_path) as acp:
        sid = (await _new_session(acp, tmp_path))['sessionId']
        ping = (await acp.rpc('ping'))['error']
        unknown = (await acp.rpc('session/unknown'))['error']
        declined_title, declined = await _pick_answering_the_ask(
            acp, sid, _GUARDED, {'result': {'outcome': {'outcome': 'cancelled'}}})
        refused = (await acp.rpc('session/set_config_option', sessionId=sid, configId='model',
                                 value='custom:relay:grok-imagine-image'))['error']
        _, editor_failed = await _pick_answering_the_ask(acp, sid, _GUARDED, {'error': {
            'code': -32603, 'message': 'Internal error', 'data': {'details': ['editor', 'closed']}}})
        # An editor's own error that reuses the decline's wording is still the editor's failure.
        _, editor_forged = await _pick_answering_the_ask(acp, sid, _GUARDED, {'error': {
            'code': -32603, 'message': 'Internal error', 'data': {'details': 'model_switch_cancelled'}}})
        info = await ws.rpc('session.info', session_id=sid)

    assert ping == {'code': -32601, 'message': 'Method not found', 'data': {'method': 'ping'}}
    assert unknown == {'code': -32601, 'message': 'Method not found', 'data': {'method': 'session/unknown'}}
    assert declined_title == 'Data-Training Tier Warning: muse-spark-1.3-contributor'
    assert declined == {'code': -32602, 'message': 'Model switch refused: model_switch_cancelled',
                        'data': {'details': 'model_switch_cancelled'}}
    assert refused == {'code': -32602, 'message': 'Model switch refused: model_resolution_failed',
                       'data': {'details': 'model_resolution_failed'}}
    assert editor_failed == {'code': -32603, 'message': 'Internal error', 'data': {'details': ['editor', 'closed']}}
    assert editor_forged == {'code': -32603, 'message': 'Internal error', 'data': {'details': 'model_switch_cancelled'}}
    assert (info['provider'], info['model']) == ('custom', 'local-wire-stub')
    log = (home / 'logs' / 'agent.log').read_text()
    # In call order: the unknown method, the decline, the resolution refusal, the editor's two errors.
    assert [line.split(' ', 2)[2] for line in log.splitlines()
            if 'Background task failed' in line or 'Model pick' in line] == [
        'ERROR root: Background task failed',
        f'INFO acp_adapter.gateway_server: Model pick {_GUARDED} declined for session {sid}; the model is unchanged',
        'ERROR root: Background task failed',
        'ERROR root: Background task failed',
        'ERROR root: Background task failed',
    ]


class _Capture(logging.Handler):
    _hermes_queue = True  # kept by _setup_logging, like agent.log's queue handler

    def __init__(self):
        super().__init__()
        self.data = []

    def emit(self, record):
        self.data.append(record.exc_info[1].data)


@pytest.fixture
def root_capture():
    root = logging.getLogger()
    saved = root.handlers[:], root.filters[:], root.level
    capture = _Capture()
    root.handlers[:] = [capture]
    try:
        yield capture
    finally:
        root.handlers[:], root.filters[:] = saved[0], saved[1]
        root.setLevel(saved[2])


def test_structured_error_data_reaches_the_log(root_capture):
    """Error data is JSON from either peer; a list or object where a probe has a string still logs."""
    entry._setup_logging()
    for exc in (RequestError.method_not_found(['ping']), RequestError.internal_error({'details': {'why': 'x'}})):
        try:
            raise exc
        except RequestError as raised:
            logging.exception('Background task failed', exc_info=raised)

    assert root_capture.data == [{'method': ['ping']}, {'details': {'why': 'x'}}]
