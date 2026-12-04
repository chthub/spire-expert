"""本机HTTP MCP：房间URL绑定会话，默认只暴露八工具及中文文本。"""
from . import boot
import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route, Mount
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import Tool, TextContent
from . import debug_server as backend
from .names import NAMES, REVERSE

rooms = {}
games = {}
stack = AsyncExitStack()
DEBUG = False


def definitions():
    return [Tool(name='strategic_' + NAMES[t['function']['name']], description=t['function']['description'], inputSchema=t['function']['parameters']) for t in backend.TOOLS]


def clean_text(value):
    return value['tool_result'] + ('\n' + value['text'] if value['text'] else '')


@asynccontextmanager
async def manager_lifetime(manager):
    """SDK取消作用域由独立任务成对进入/退出，避免跨HTTP请求任务关闭。"""
    started = asyncio.get_running_loop().create_future()
    stop = asyncio.Event()
    async def serve():
        try:
            async with manager.run():
                if not started.done():
                    started.set_result(None)
                await stop.wait()
        except BaseException as error:
            if not started.done():
                started.set_exception(error)
            raise
    task = asyncio.create_task(serve())
    try:
        await started
        yield manager
    finally:
        stop.set()
        await task


async def bind(sid, page):
    token = uuid.uuid4().hex
    state: dict[str, Any] = dict(sid=sid, page=page, ended=False, lock=asyncio.Lock())
    app = Server('sts2-room')
    @app.list_tools()
    async def tools():
        return definitions()
    @app.call_tool(validate_input=False)
    async def call(name, arguments):
        async with state['lock']:
            if state['ended']:
                return [TextContent(type='text', text='本房间已结束')]
            before = state['page']
            value = await backend.rpc(sid, dict(op='call', name=REVERSE[name.removeprefix('strategic_')], arguments=arguments))
            state['page'] = value
            ended = value.get('room_ended') or value['room'] != before['room']
            value['room_ended'] = bool(ended)
            state['ended'] = bool(ended)
            games[sid]['page'] = value
            if ended:
                games[sid]['room_url'] = None
            text = clean_text(value)
            games[sid]['events'].append(dict(token=token, name=name, arguments=arguments, tool_result=value['tool_result'], text=value['text'], ended=bool(ended)))
            return [TextContent(type='text', text=json.dumps(value, ensure_ascii=False) if DEBUG else text)]
    manager = StreamableHTTPSessionManager(app, json_response=True, stateless=True)
    await stack.enter_async_context(manager_lifetime(manager))
    state['manager'] = manager
    rooms[token] = state
    games[sid]['room_url'] = '/room/' + token + '/mcp'
    return games[sid]['room_url']


async def admin(request):
    op = request.path_params['op']
    if op == 'health':
        return JSONResponse(dict(service='spire-expert-room-env', pid=os.getpid()))
    if op == 'new':
        from release_config import path as release_path
        native = release_path('NATIVE_ROOT', 'local/native')
        profile = os.environ.get('LIVE_PROFILE', 'native')
        required = [native / 'out/game/sts2.dll', native / f'out/strategic-host-v8/{profile}/Sts2Headless.dll']
        if any(not file.is_file() for file in required):
            return JSONResponse(dict(error='Game files required. Supply your owned Slay the Spire 2 installation and build the local host with release_tools.content_db, native_prepare and native_build; see README.md.', missing=[str(file.relative_to(native)) for file in required if not file.is_file()]), status_code=400)
        args = await request.json()
        result = await backend.call_tool('new_game', args)
        page = json.loads(result[0].text)
        sid = page.pop('session_id')
        games[sid] = dict(page=page, room_url=None, events=[])
        await bind(sid, page)
        return JSONResponse(dict(session_id=sid, **games[sid]))
    args = await request.json()
    sid = args['session_id']
    if op in {'checkpoint','restore'}:
        path=Path(args['path']).resolve()
        if not path.is_relative_to(boot.ROOT/'outputs'):
            raise ValueError('检查点必须位于outputs')
        if op=='checkpoint':
            await backend.rpc(sid,dict(op='checkpoint',path=str(path)))
            path.with_suffix('.control.json').write_text(json.dumps(games[sid],ensure_ascii=False))
            return JSONResponse(dict(ok=True))
        value=await backend.rpc(sid,dict(op='restore',path=str(path)))
        for state in rooms.values():
            if state['sid']==sid:
                state['ended']=True
        saved=json.loads(path.with_suffix('.control.json').read_text())
        games[sid]=dict(page=value,room_url=None,events=saved['events'])
        await bind(sid,value)
        return JSONResponse(dict(session_id=sid,**games[sid]))
    if op == 'end':
        result = await backend.call_tool('end_game', args)
        for state in rooms.values():
            if state['sid'] == sid:
                state['ended'] = True
        return JSONResponse(json.loads(result[0].text))
    if op == 'next':
        game = games[sid]
        if not game['page']['terminal'] and not game['room_url']:
            await bind(sid, game['page'])
        return JSONResponse(dict(session_id=sid, **game))
    return PlainTextResponse('未知控制命令', status_code=404)


async def mcp(scope, receive, send):
    token = scope['path'].removeprefix(scope.get('root_path', '')).strip('/').split('/')[0]
    state = rooms.get(token)
    if state is None:
        await PlainTextResponse('未知房间', status_code=404)(scope, receive, send)
        return
    await state['manager'].handle_request(scope, receive, send)


@asynccontextmanager
async def lifespan(app):
    async with stack, backend.lifespan(None):
        yield


application = Starlette(routes=[Route('/admin/{op}', admin, methods=['POST']), Mount('/room', app=mcp)], lifespan=lifespan)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=18765)
    p.add_argument('--debug-rich', action='store_true')
    a = p.parse_args()
    DEBUG = a.debug_rich
    uvicorn.run(application, host='127.0.0.1', port=a.port, log_level='warning')
