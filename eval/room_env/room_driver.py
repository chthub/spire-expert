"""每房重开对话；脚本或三协议模型通过相同HTTP MCP八工具行动。"""
import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from .names import NAMES, REVERSE
from .providers import Provider

SYSTEM = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。'


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


async def admin(http, base, op, **args):
    response = await http.post(base + '/admin/' + op, json=args, timeout=400)
    response.raise_for_status()
    return response.json()


async def run(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    provider = None
    if args.config:
        provider = Provider(**json.loads(Path(args.config).read_text()), usage_path=out/'usage.jsonl')
    records, turns = [], []
    model_requests = 0
    usage = dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0, reasoning_tokens=0)
    sid = None
    try:
        async with httpx.AsyncClient() as http:
            state = await admin(http, args.base, 'new', character=args.character, ascension=args.ascension, seed=args.seed)
            sid = state['session_id']
            try:
                while not state['page']['terminal']:
                    number = len(records) + 1
                    if number > args.max_rooms:
                        raise RuntimeError('房间数超过配置上限')
                    folder = out / f'room-{number:03d}'
                    folder.mkdir(parents=True, exist_ok=True)
                    page = state['page']
                    dump(folder/'opening.json', dict(text=page['text'], snapshot=page['snapshot'], room=page['room']))
                    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=page['text'])]
                    room_turns = [dict(role='user', text=page['text'])]
                    count = 0
                    async with streamable_http_client(args.base + state['room_url']) as (read, write, _), ClientSession(read, write) as client:
                        await client.initialize()
                        tools = (await client.list_tools()).tools
                        native_tools = [dict(type='function', function=dict(name=REVERSE[t.name.removeprefix('strategic_')], description=t.description, parameters=t.inputSchema)) for t in tools]
                        while True:
                            count += 1
                            if count > args.max_calls:
                                raise RuntimeError('房内调用超过配置上限')
                            if provider:
                                model_requests += 1
                                with (out/'requests.jsonl').open('a') as log:
                                    log.write(json.dumps(dict(kind='request', id=model_requests, room=number, messages=messages, tools=native_tools), ensure_ascii=False)+'\n')
                                response = await asyncio.to_thread(provider.complete, messages, native_tools)
                                u = response['usage']
                                cached = int(u.get('cache_read_input_tokens', (u.get('prompt_tokens_details') or u.get('input_tokens_details') or {}).get('cached_tokens', 0)))
                                prompt = int(u.get('prompt_tokens', u.get('input_tokens', 0)))
                                if provider.protocol == 'anthropic':
                                    prompt += cached + int(u.get('cache_creation_input_tokens', 0))
                                output = int(u.get('completion_tokens', u.get('output_tokens', 0)))
                                usage['prompt_tokens'] += prompt
                                usage['completion_tokens'] += output
                                usage['cached_tokens'] += cached
                                usage['reasoning_tokens'] += int((u.get('completion_tokens_details') or u.get('output_tokens_details') or {}).get('reasoning_tokens', 0))
                                with (out/'requests.jsonl').open('a') as log:
                                    log.write(json.dumps(dict(kind='response', id=model_requests, raw=dict(usage=dict(prompt_tokens=prompt, completion_tokens=output))), ensure_ascii=False)+'\n')
                                message = response['message']
                                calls = message.get('tool_calls') or []
                                if len(calls) != 1:
                                    raise RuntimeError('模型每次须返回一个工具调用')
                                call = calls[0]
                                assert call is not None
                                action = dict(name=call['function']['name'], arguments=json.loads(call['function']['arguments']))
                                messages.append(message)
                            else:
                                action = state['page']['legal_calls'][0]
                            result = await client.call_tool('strategic_' + NAMES[action['name']], action['arguments'])
                            text = '\n'.join(getattr(c, 'text', '') for c in result.content)
                            if provider:
                                messages.append(dict(role='tool', tool_call_id=call['id'], content=text))
                            room_turns.extend([dict(role='assistant', text=json.dumps(action, ensure_ascii=False), actor=provider.model if provider else '脚本'), dict(role='tool', text=text)])
                            state = await admin(http, args.base, 'next', session_id=sid)
                            if state['page'].get('room_ended') or state['page']['terminal']:
                                stale = await client.call_tool('strategic_inspect', {'对象':'牌组'})
                                assert getattr(stale.content[0], 'text', '') == '本房间已结束'
                                break
                    dump(folder/'turns.json', room_turns)
                    turns.append(dict(room=str(page['room']), turns=room_turns))
                    records.append(dict(number=number, folder=str(folder), calls=count))
                    dump(out/'rooms.json', records)
                    state = await admin(http, args.base, 'next', session_id=sid)
                dump(out/'events.json', state['events'])
            finally:
                result = await admin(http, args.base, 'end', session_id=sid)
                result.update(key=out.name, model_requests=model_requests, tool_calls=sum(r['calls'] for r in records), usage=usage, provider_protocol=provider.protocol if provider else None, model=provider.model if provider else None)
                dump(out/'result.json', result)
                dump(out/'viewer.json', dict(meta=result, rooms=turns))
            if not result['complete']:
                raise RuntimeError('未到真实终局')
            return result
    finally:
        if provider:
            provider.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:18765')
    p.add_argument('--config', help='三协议提供方JSON配置；省略用首项脚本')
    p.add_argument('--character', default='DEFECT')
    p.add_argument('--ascension', type=int, default=0)
    p.add_argument('--seed', default='EXAMPLE01')
    p.add_argument('--out', required=True)
    p.add_argument('--max-rooms', type=int, default=300)
    p.add_argument('--max-calls', type=int, default=3000)
    return p


if __name__ == '__main__':
    print(json.dumps(asyncio.run(run(parser().parse_args())), ensure_ascii=False))
