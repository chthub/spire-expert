"""官方MCP SDK stdio服务；最多两局同时存在，每局独占宿主。"""
from . import boot
import asyncio
import json
import os
import sys
import uuid
from contextlib import asynccontextmanager

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from .names import NAMES, REVERSE

from sim.strategic_tools import TOOLS

sessions = {}
locks = {}
creation_lock = asyncio.Lock()


async def rpc(sid, cmd):
    async with locks[sid]:
        p = sessions[sid]
        p.stdin.write((json.dumps(cmd, ensure_ascii=False) + '\n').encode())
        await p.stdin.drain()
        line = await asyncio.wait_for(p.stdout.readline(), 300)
        if not line:
            raise RuntimeError('会话进程退出')
        value = json.loads(line)
        if 'error' in value:
            raise RuntimeError(value['error'])
        return value


@asynccontextmanager
async def lifespan(server):
    try:
        yield {}
    finally:
        for p in sessions.values():
            if p.returncode is None:
                p.stdin.write(b'{"op":"end"}\n')
                await p.stdin.drain()
        for p in sessions.values():
            await p.wait()


app = Server('sts2-room-evaluation', lifespan=lifespan)


@app.list_tools()
async def list_tools():
    result = [Tool(name='new_game', description='独立无界面游戏；返回session_id。战斗默认AlphaDefect CPU代打。', inputSchema=dict(type='object', properties=dict(character=dict(type='string', enum=['DEFECT','REGENT','SILENT','IRONCLAD','NECROBINDER']), ascension=dict(type='integer', minimum=0, maximum=10), seed=dict(type='string', minLength=1), combat=dict(type='string', enum=['alphadefect','tools'])), required=['character','ascension','seed'])),
              Tool(name='current_page', description='中文公开页面、工具对话和当前合法调用。', inputSchema=dict(type='object', properties=dict(session_id=dict(type='string')), required=['session_id'])),
              Tool(name='end_game', description='关闭宿主；提前结束时complete=false。', inputSchema=dict(type='object', properties=dict(session_id=dict(type='string')), required=['session_id']))]
    for t in TOOLS:
        f = t['function']
        schema = json.loads(json.dumps(f['parameters']))
        schema['properties']['session_id'] = dict(type='string')
        schema['required'] = ['session_id'] + schema.get('required', [])
        result.append(Tool(name='strategic_' + NAMES[f['name']], description=f.get('description','局外动作'), inputSchema=schema))
    for name in ['出牌','药水','选择','结束回合','查看','百科']:
        result.append(Tool(name='combat_' + NAMES[name], description='战斗工具接口保留；当前宿主桥接只提供AlphaDefect代打，tools模式拒绝开局。', inputSchema=dict(type='object', properties=dict(session_id=dict(type='string'), arguments=dict(type='object')), required=['session_id','arguments'])))
    return result


async def call_tool(name, arguments) -> list[TextContent]:
    args = dict(arguments)
    if name == 'new_game':
        if args.get('combat', 'alphadefect') != 'alphadefect':
            raise ValueError('本服务只提供AlphaDefect CPU战斗代打')
        async with creation_lock:
            if len(sessions) >= int(os.environ.get('EVAL_MAX_GAMES','1')):
                raise ValueError('已达到配置的并发上限；请先结束一个会话')
            sid = uuid.uuid4().hex
            env = {**os.environ, 'LIVE_PROFILE': 'native'}
            logdir = boot.ROOT
            logdir.mkdir(exist_ok=True)
            with (logdir / (sid + '.stderr')).open('wb') as err:
                p = await asyncio.create_subprocess_exec(sys.executable, '-B', '-m', 'eval.room_env.worker', stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=err, env=env, limit=16 * 1024 * 1024)
            sessions[sid], locks[sid] = p, asyncio.Lock()
        try:
            value = await rpc(sid, dict(id=sid, **args))
        except Exception:
            if p.returncode is None:
                p.terminate()
            await p.wait()
            del sessions[sid], locks[sid]
            raise
        value['session_id'] = sid
    else:
        sid = args.pop('session_id')
        if name == 'end_game':
            value = await rpc(sid, dict(op='end'))
            await sessions[sid].wait()
            del sessions[sid], locks[sid]
        elif name == 'current_page':
            value = await rpc(sid, dict(op='page'))
        elif name.startswith('strategic_'):
            value = await rpc(sid, dict(op='call', name=REVERSE[name.removeprefix('strategic_')], arguments=args))
        else:
            raise ValueError('当前会话战斗由AlphaDefect代打')
    return [TextContent(type='text', text=json.dumps(value, ensure_ascii=False))]


app.call_tool()(call_tool)


async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


if __name__ == '__main__':
    asyncio.run(main())
