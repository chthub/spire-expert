"""官方MCP SDK经ASGI HTTP测试干净返回与房间关闭，不启动宿主。"""
import pytest
pytest.importorskip('mcp')
from eval.room_env import boot  # noqa: F401
import unittest
from contextlib import AsyncExitStack
from unittest.mock import AsyncMock, patch

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from eval.room_env import server


class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_health_identifies_service_process(self):
        import os
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.application), base_url='http://127.0.0.1') as http:
            response = await http.post('/admin/health', json={})
            self.assertEqual(response.json(), dict(service='spire-expert-room-env', pid=os.getpid()))

    async def test_manager_closed_from_lifespan_task(self):
        import asyncio
        server.rooms.clear()
        server.games.clear()
        server.stack = AsyncExitStack()
        page = dict(room=[0,[0,0]], text='公开局面: 合成测试', terminal=False)
        server.games['fixture'] = dict(page=page, room_url=None, events=[])
        async with server.stack:
            await asyncio.create_task(server.bind('fixture', page))

    async def check(self, end, arguments, hint=None):
        server.rooms.clear()
        server.games.clear()
        server.stack=AsyncExitStack()
        page=dict(room=[0,[0,0]],text='公开局面: 第一页',terminal=False)
        value=dict(room=[0,[1,0]] if end else page['room'],room_ended=end,terminal=False,text='公开局面: 下一页' if end else '局面更新: 当前决定',tool_result='{停点: 房间结束, 已执行: 1}' if end else '{停点: 下一项不合法, 已执行: 0}')
        if hint is False:
            value['room_ended']=False
            value['tool_result']='{停点: 需要选择, 已执行: 1}'
        server.games['fixture']=dict(page=page,room_url=None,events=[])
        async with server.stack:
            url=await server.bind('fixture',page)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.application)) as http:
                with patch.object(server.backend,'rpc',new=AsyncMock(return_value=value)) as rpc:
                    async with streamable_http_client('http://127.0.0.1'+url,http_client=http) as (r,w,_),ClientSession(r,w) as client:
                        await client.initialize()
                        self.assertEqual(len((await client.list_tools()).tools),8)
                        result=await client.call_tool('strategic_choose',arguments)
                        self.assertFalse(result.isError)
                        self.assertEqual(getattr(result.content[0], 'text', ''),server.clean_text(value))
                        self.assertEqual(rpc.call_args.args[1]['arguments'],arguments)
                        if end:
                            for _ in range(2):
                                result=await client.call_tool('strategic_choose',{'选项':'非法类型也返回房间结束'})
                                self.assertEqual(getattr(result.content[0], 'text', ''),'本房间已结束')
                            self.assertEqual(rpc.await_count,1)

    async def test_closed_room(self):
        await self.check(True,{'选项':[1]})

    async def test_coordinate_change(self):
        await self.check(True,{'选项':[1]},hint=False)
        self.assertTrue(server.games['fixture']['page']['room_ended'])

    async def test_native_validation(self):
        await self.check(False,{'选项':'非法类型'})


if __name__=='__main__':
    unittest.main(verbosity=2)
