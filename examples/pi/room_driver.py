"""每房一个全新pi RPC会话，连接绑定的HTTP MCP八工具。"""
from eval.room_env import boot
import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from eval.room_env.transcript_io import read_jsonl

SYSTEM = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


async def admin(http, base, op, **args):
    r = await http.post(base + '/admin/' + op, json=args, timeout=400)
    r.raise_for_status()
    return r.json()


async def pi_room(folder, url, text, level, model, evidence, room_closed=None):
    if '/' in model:
        provider,model=model.split('/',1)
        if provider!='openai-codex':
            raise ValueError('房间玩家只允许openai-codex订阅模型')
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / 'config'
    config.mkdir(mode=0o700,exist_ok=True)
    # 独立配置避免任何全局MCP、扩展、技能进入玩家；只复制订阅凭据，不打印。
    fd=os.open(config/'auth.json',os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    with open(os.environ['PI_EXAMPLE_AUTH_FILE'],'rb') as source,os.fdopen(fd,'wb') as target:
        shutil.copyfileobj(source,target)
    (config / 'auth.json').chmod(0o600)
    dump(config / 'mcp.json', dict(mcpServers=dict(game=dict(url=url, exposure='direct', timeout=400)), autoEnableCodemode=False))
    dump(config / 'settings.json', dict(cacheWarming='off', retry=dict(enabled=False), compaction=dict(enabled=False)))
    temp = boot.ROOT/'outputs/room-driver/tmp'
    cache = boot.ROOT/'outputs/room-driver/cache'
    temp.mkdir(parents=True,exist_ok=True)
    cache.mkdir(parents=True,exist_ok=True)
    env = {**os.environ, 'PI_CODING_AGENT_DIR':str(config), 'ROOM_EVIDENCE':str(evidence), 'PI_OFFLINE':'1', 'PI_TELEMETRY':'0', 'TMPDIR':str(temp), 'XDG_CACHE_HOME':str(cache)}
    for k in list(env):
        if k.endswith('_API_KEY') or k in ('OPENAI_AUTH_TOKEN',):
            env.pop(k)
    command = ['pi', '--mode','rpc','--provider','openai-codex','--model',model,'--thinking',level,
               '--no-builtin-tools','--no-extensions','-e','builtin:mcp','-e',str(Path(__file__).with_name('clean_pi.ts')),
               '--no-skills','--no-context-files','--no-prompt-templates','--no-themes',
               '--tools','mcp__game__*','--system-prompt',SYSTEM,'--session-dir',str(folder/'sessions')]
    with (folder/'stderr.log').open('wb') as err:
        p = await asyncio.create_subprocess_exec(*command, cwd=folder, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=err, limit=16*1024*1024)
    assert p.stdin is not None and p.stdout is not None
    (folder/'pi.pid').write_text(str(p.pid))
    p.stdin.write((json.dumps(dict(type='prompt',message=text),ensure_ascii=False)+'\n').encode())
    await p.stdin.drain()
    ended = False
    with (folder/'events.jsonl').open('wb') as log:
        while True:
            line = await asyncio.wait_for(p.stdout.readline(), 600)
            if not line:
                break
            await asyncio.to_thread(log.write,line)
            await asyncio.to_thread(log.flush)
            event = json.loads(line)
            if event.get('type') == 'message_end':
                m = event.get('message',{})
                if m.get('role') == 'toolResult':
                    content = '\n'.join(c.get('text','') for c in m.get('content',[]))
                    if '停点: 房间结束' in content or '本局结束' in content or content == '本房间已结束' or (room_closed and await room_closed()):
                        ended = True
                        p.stdin.write(b'{"type":"abort"}\n')
                        await p.stdin.drain()
            if event.get('type') == 'agent_settled':
                break
    p.stdin.close()
    await asyncio.wait_for(p.wait(), 60)
    (config / 'auth.json').unlink(missing_ok=True)
    sessions = list((folder/'sessions').glob('*.jsonl'))
    # CLI按cwd可能再分子目录，统一使用递归收集。
    sessions = sessions or list((folder/'sessions').rglob('*.jsonl'))
    requests, invalid, retries, tool_errors = [], 0, 0, 0
    for e in read_jsonl(folder/'events.jsonl'):
        if e.get('type') == 'message_end':
            m = e.get('message',{})
            if m.get('role') == 'assistant' and m.get('usage'):
                requests.append(dict(usage=m['usage'], stopReason=m.get('stopReason'), error=m.get('errorMessage')))
            if m.get('role') == 'toolResult':
                if any('下一项不合法' in c.get('text','') for c in m.get('content',[])):
                    invalid += 1
                elif m.get('isError'):
                    tool_errors += 1
        if e.get('type') == 'auto_retry_start':
            retries += 1
    info = dict(sessions=[str(p) for p in sessions],requests=requests,invalid=invalid,tool_errors=tool_errors,retries=retries,ended=ended,exit=p.returncode)
    dump(folder/'summary.json',info)
    return info


async def run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    evidence = boot.ROOT/'outputs/room-driver'
    evidence.mkdir(parents=True, exist_ok=True)
    ref: Any = None
    expected: Any = None
    compared = 0
    async def reference(cmd):
        ref.stdin.write((json.dumps(cmd,ensure_ascii=False)+'\n').encode())
        await ref.stdin.drain()
        value=json.loads(await ref.stdout.readline())
        assert 'error' not in value,value
        return value
    if a.reference:
        with (out/'reference.stderr').open('wb') as err:
            ref=await asyncio.create_subprocess_exec(os.environ['STS2_REFERENCE_PYTHON'],'-B',os.environ['STS2_REFERENCE_WORKER'],stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=err,limit=16*1024*1024)
        expected=await reference(dict(id='reference-'+a.seed,character=a.character,ascension=a.ascension,seed=a.seed))
    async with httpx.AsyncClient() as http:
        state = await admin(http,a.base,'new',character=a.character,ascension=a.ascension,seed=a.seed)
        sid = state['session_id']
        if ref:
            assert state['page']['text']==expected['text']
        records = []
        while not state['page']['terminal']:
            number = len(records)+1
            folder = out/f'room-{number:03d}'
            page = state['page']
            assert page['text'].startswith('公开局面:'), '房间首页必须是完整公开局面'
            folder.mkdir(parents=True,exist_ok=True)
            dump(folder/'opening.json',dict(text=page['text'],room=page.get('room'),snapshot=page['snapshot']))
            url = a.base + state['room_url']
            if a.policy == 'pi':
                bound=state['room_url']
                async def room_closed():
                    latest=await admin(http,a.base,'next',session_id=sid)
                    return latest['page']['terminal'] or latest['room_url']!=bound
                info = await pi_room(folder,url,page['text'],a.thinking,a.model,evidence,room_closed)
            else:
                count=0
                async with streamable_http_client(url) as (r,w,_), ClientSession(r,w) as client:
                    await client.initialize()
                    while True:
                        action = ({'name':'选择','arguments':{'选项':'类型错误'}} if ref and compared==0 else state['page']['legal_calls'][0])
                        result = await client.call_tool('strategic_'+__import__('eval.room_env.names', fromlist=['NAMES']).NAMES[action['name']],action['arguments'])
                        text = '\n'.join(getattr(c, 'text', '') for c in result.content)
                        if ref:
                            expected=await reference(dict(op='call',**action))
                            if text!=expected['tool_result']+'\n'+expected['text']:
                                dump(out/'difference.json',dict(action=action,actual=text,expected=expected))
                                raise AssertionError((a.character,compared,'逐字不相等'))
                            compared+=1
                        count+=1
                        state = await admin(http,a.base,'next',session_id=sid)
                        if state['page'].get('room_ended') or state['page']['terminal']:
                            stale=await client.call_tool('strategic_inspect',{'对象':'牌组'})
                            assert getattr(stale.content[0], 'text', '') == '本房间已结束'
                            break
                info=dict(script_calls=count)
            records.append(dict(number=number,folder=str(folder),**info))
            dump(out/'rooms.json',records)
            state=await admin(http,a.base,'next',session_id=sid)
            if number>300:
                raise RuntimeError('房间会话超过300')
            if a.policy=='pi' and not info['ended']:
                raise RuntimeError('pi未完成房间；会话及状态已保留')
        result=await admin(http,a.base,'end',session_id=sid)
        dump(out/'result.json',result)
        if ref:
            expected=await reference(dict(op='end'))
            ref.stdin.close()
            await ref.wait()
            assert result==expected
            dump(out/'parity.json',dict(character=a.character,seed=a.seed,pages=compared+1,calls=compared,all_equal=True,result=result))
        dump(out/'events.json',state['events'])
        print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='http://127.0.0.1:18765')
    p.add_argument('--policy',choices=['pi','script'],default='script')
    p.add_argument('--reference',action='store_true')
    p.add_argument('--model',default='gpt-6.2-sol')
    p.add_argument('--thinking',default='medium')
    p.add_argument('--character',default='DEFECT')
    p.add_argument('--ascension',type=int,default=0)
    p.add_argument('--seed',default='PIPLAY01')
    p.add_argument('--out',required=True)
    asyncio.run(run(p.parse_args()))
