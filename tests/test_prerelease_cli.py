"""Public setup diagnostics do not require game files or a model."""
import json

import pytest

from release_tools import content_db


def test_content_dry_run_has_no_side_effects(monkeypatch, tmp_path, capsys):
    out = tmp_path/'output'
    monkeypatch.setattr('sys.argv', ['content_db','--game-dir',str(tmp_path/'game'),'--alpha',str(tmp_path/'alpha'),'--sdk',str(tmp_path/'sdk'),'--out',str(out),'--dry-run'])
    content_db.main()
    result = json.loads(capsys.readouterr().out)
    assert result['dry_run'] and result['status'] == 'requires_local_inputs'
    assert len(result['missing']) == 3
    assert not out.exists()


def test_new_game_explains_missing_install(monkeypatch, tmp_path):
    pytest.importorskip('mcp')
    import httpx
    from eval.room_env.server import application
    monkeypatch.setenv('STS2_NATIVE_ROOT',str(tmp_path/'native'))
    import asyncio
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),base_url='http://127.0.0.1') as client:
            return await client.post('/admin/new',json={'character':'DEFECT','ascension':0,'seed':'example'})
    response = asyncio.run(request())
    assert response.status_code == 400
    assert 'Game files required' in response.json()['error']
    assert 'out/game/sts2.dll' in response.json()['missing']
