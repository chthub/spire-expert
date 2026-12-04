"""房间重开驱动的完整落盘与模型计量，不启动模型或游戏。"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
pytest.importorskip('mcp')
from eval.room_env import room_driver as driver


@pytest.mark.parametrize('with_provider', [False, True])
def test_driver_saves_terminal_viewer_and_usage(monkeypatch, tmp_path, with_provider):
    action = dict(name='选择', arguments={'选项':[1]})
    opening = dict(room=[0,[0,0]], terminal=False, snapshot={}, text='公开局面: 合成选择', legal_calls=[action])
    terminal = dict(room=opening['room'], terminal=True, room_ended=True)
    calls = []

    async def admin(http, base, op, **args):
        if op == 'new':
            return dict(session_id='fixture', room_url='/room/fixture/mcp', page=opening)
        if op == 'next':
            return dict(session_id='fixture', room_url=None, page=terminal, events=[dict(name='strategic_choose', arguments=action['arguments'])])
        assert op == 'end'
        return dict(complete=True, win=False, character='DEFECT', ascension=0, seed='fixture', floor=1, steps=1)

    @asynccontextmanager
    async def transport(url):
        yield None, None, None

    class Client:
        def __init__(self, *args):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def initialize(self):
            pass
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name='strategic_choose', description='合成工具', inputSchema={})])
        async def call_tool(self, name, arguments):
            calls.append(name)
            return SimpleNamespace(content=[SimpleNamespace(text='本房间已结束' if name == 'strategic_inspect' else '本局结束')])

    class Provider:
        protocol = 'chat'
        model = 'fixture'
        def __init__(self, **kwargs):
            pass
        def complete(self, messages, tools):
            assert len(messages) == 2 and messages[0]['content'] == driver.SYSTEM
            return dict(message=dict(role='assistant', tool_calls=[dict(id='c1', function=dict(name='选择', arguments='{"选项":[1]}'))]), usage=dict(prompt_tokens=12, completion_tokens=3))
        def close(self):
            pass

    monkeypatch.setattr(driver, 'admin', admin)
    monkeypatch.setattr(driver, 'streamable_http_client', transport)
    monkeypatch.setattr(driver, 'ClientSession', Client)
    monkeypatch.setattr(driver, 'Provider', Provider)
    config = tmp_path/'provider.json'
    config.write_text('{}')
    out = tmp_path/'game'
    args = argparse.Namespace(out=str(out), config=str(config) if with_provider else None, base='http://127.0.0.1', character='DEFECT', ascension=0, seed='fixture', max_rooms=5, max_calls=5)
    result = asyncio.run(driver.run(args))
    assert result['complete'] and result['tool_calls'] == 1
    assert result['model_requests'] == int(with_provider)
    assert result['usage']['prompt_tokens'] == 12*with_provider
    assert result['usage']['completion_tokens'] == 3*with_provider
    viewer = json.loads((out/'viewer.json').read_text())
    assert viewer['meta']['key'] == 'game' and len(viewer['rooms']) == 1
    assert calls == ['strategic_choose', 'strategic_inspect']
