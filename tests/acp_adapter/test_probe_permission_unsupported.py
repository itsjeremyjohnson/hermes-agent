"""T3 Code's provider probe (``AcpRegistryProbe.probeConfiguration``) registers no permission handler,
so its ACP client answers the adapter's guarded-model ``session/request_permission`` with JSON-RPC
-32601 ``Method not found: session/request_permission``. An editor that cannot confirm has not
confirmed: the pick is declined, the model stays, and ``agent.log`` gets the INFO decline line, not
a "Background task failed" traceback. Any other editor error still logs. Real gateway, real
stdio wire, as in ``test_probe_refusal_noise``."""
import pytest

from tests.acp_adapter.test_gateway_sessions import viewer
from tests.acp_adapter.test_probe_refusal_noise import (
    _GUARDED, _PROVIDERS, _new_session, _pick_answering_the_ask, hermes_acp,
)

# The exact reply T3's effect-acp client sends for a request it has no handler for.
_T3_NO_HANDLER = {'error': {'code': -32601, 'message': 'Method not found: session/request_permission'}}


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
@pytest.mark.parametrize('daemon', [_PROVIDERS], indirect=True)
async def test_editor_without_permission_handler_declines_the_pick(daemon, tmp_path):
    home = daemon[0]
    async with viewer(daemon) as ws, hermes_acp(daemon, tmp_path) as acp:
        sid = (await _new_session(acp, tmp_path))['sessionId']
        title, unsupported = await _pick_answering_the_ask(acp, sid, _GUARDED, _T3_NO_HANDLER)
        # Any other error from the editor is still the editor's failure and keeps its traceback.
        _, editor_failed = await _pick_answering_the_ask(acp, sid, _GUARDED, {'error': {
            'code': -32603, 'message': 'Internal error', 'data': {'details': 'editor closed'}}})
        info = await ws.rpc('session.info', session_id=sid)

    assert title == 'Data-Training Tier Warning: muse-spark-1.3-contributor'
    assert unsupported == {'code': -32602, 'message': 'Model switch refused: model_switch_cancelled',
                           'data': {'details': 'model_switch_cancelled'}}
    assert editor_failed == {'code': -32603, 'message': 'Internal error', 'data': {'details': 'editor closed'}}
    assert (info['provider'], info['model']) == ('custom', 'local-wire-stub')
    log = (home / 'logs' / 'agent.log').read_text()
    # In call order: the unsupported confirmation is a decline; the editor's error keeps its traceback.
    assert [line.split(' ', 2)[2] for line in log.splitlines()
            if 'Background task failed' in line or 'Model pick' in line] == [
        f'INFO acp_adapter.gateway_server: Model pick {_GUARDED} declined for session {sid}; the model is unchanged',
        'ERROR root: Background task failed',
    ]
    assert 'Method not found' not in log
