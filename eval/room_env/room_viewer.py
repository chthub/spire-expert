"""按房间pi会话转换为既有浏览页格式，并汇总逐请求计量。"""
import json
import re
from pathlib import Path

from .names import REVERSE
from .transcript_io import read_jsonl

from release_config import path as release_path
VIEWER = release_path('ROOM_VIEWER', 'outputs/room-viewer')


def empty_usage():
    return dict(input=0,cacheRead=0,output=0,reasoning=0,cost=0.)


def convert(root, key, level):
    root=Path(root)
    if (root/'viewer.json').is_file():
        doc=json.loads((root/'viewer.json').read_text())
        doc['meta']['key']=key
        VIEWER.mkdir(parents=True, exist_ok=True)
        (VIEWER/(key+'.json')).write_text(json.dumps(doc, ensure_ascii=False))
        return doc['meta']
    manifest=json.loads((root/'rooms.json').read_text())
    result=json.loads((root/'result.json').read_text())
    response_parts={e['tool_result']+'\n'+e['text']:(e['tool_result'],e['text']) for e in json.loads((root/'events.json').read_text())}
    rooms=[]
    total=empty_usage()
    counters=dict(requests=0,aborted_placeholders=0,invalid=0,retries=0,inspect=0,encyclopedia=0,closed_room_calls=0,tool_errors=0,repair_requests=0)
    request_rows=[]
    for item in manifest:
        folder=Path(item['folder'])
        opening=json.loads((folder/'opening.json').read_text())
        snapshot=opening['snapshot']
        caption=snapshot.get('当前房间','')
        floor=re.search(r'层数(\d+)',caption)
        act=re.search(r'地图(\d+)',snapshot.get('概要',''))
        room=dict(room=caption.split('|')[0],floor=int(floor[1]) if floor else None,act=int(act[1]) if act else None,turns=[],usage=empty_usage(),session_files=item['sessions'],driver_room=item['number'],invalid=0,tool_errors=0,repair_requests=0)
        counters['retries']+=item['retries']
        needs_repair=False
        for session in item['sessions']:
            for entry in read_jsonl(session):
                m=entry.get('message',{})
                content=m.get('content',[])
                if m.get('role')=='user':
                    text=content if isinstance(content,str) else '\n'.join(c.get('text','') for c in content)
                    if not room['turns']:
                        assert text==opening['text'],(session,'第一条user与开房页不同')
                    room['turns'].append(dict(role='user',text=text))
                elif m.get('role')=='assistant':
                    usage=m.get('usage') or {}
                    metered=sum(usage.get(k,0) for k in ('input','output','cacheRead','cacheWrite'))>0
                    if metered:
                        if needs_repair:
                            counters['repair_requests']+=1
                            room['repair_requests']+=1
                            needs_repair=False
                        counters['requests']+=1
                        request_rows.append(dict(room=item['number'],session=session,usage=usage,stopReason=m.get('stopReason')))
                        for k in ('input','output','cacheRead','reasoning'):
                            room['usage'][k]+=usage.get(k,0)
                        room['usage']['cost']+=(usage.get('cost') or {}).get('total',0)
                    elif m.get('stopReason')=='aborted':
                        counters['aborted_placeholders']+=1
                    think='\n'.join(c.get('thinking','') for c in content if c.get('type')=='thinking')
                    say='\n'.join(c.get('text','') for c in content if c.get('type')=='text')
                    for c in content:
                        if c.get('type')!='toolCall':
                            continue
                        name=c['name'].split('__')[-1].removeprefix('strategic_')
                        if name in ('inspect','encyclopedia'):
                            counters[name]+=1
                        room['turns'].append(dict(role='assistant',label='模型的调用',actor='gpt-6.2-sol · '+level+'思考',reasoning=think,say=say,text=json.dumps(dict(name=REVERSE[name],arguments=c['arguments']),ensure_ascii=False,separators=(',',':'))))
                elif m.get('role')=='toolResult':
                    text='\n'.join(c.get('text','') for c in content)
                    if '下一项不合法' in text:
                        counters['invalid']+=1
                        room['invalid']+=1
                        needs_repair=True
                    elif m.get('isError'):
                        counters['tool_errors']+=1
                        room['tool_errors']+=1
                        needs_repair=True
                    if text=='本房间已结束':
                        counters['closed_room_calls']+=1
                    native,next_page=response_parts.get(text,(text,None))
                    room['turns'].append(dict(role='tool',text=native,is_error=m.get('isError',False)))
                    if next_page:
                        room['turns'].append(dict(role='user',label='工具随附的下一页',text=next_page))
        u=room['usage']
        room['turns'].append(dict(role='auto',text=f'本房间用量：新输入 {u["input"]}，缓存 {u["cacheRead"]}，输出 {u["output"]}，推理 {u["reasoning"]} token；pi折算费用 ${u["cost"]:.6f}。'))
        for k in total:
            total[k]+=room['usage'][k]
        rooms.append(room)
    meta=dict(key=key,character=result['character'].capitalize(),ascension=result['ascension'],outcome='win' if result['win'] else 'loss',final_floor=result['floor'],complete=result['complete'],usage=total,**counters,actor=f'gpt-6.2-sol（订阅额度，经MCP，{level}思考，按房间重开）· 战斗AlphaDefect代打 · 种子{result["seed"]}')
    doc=dict(meta=meta,rooms=rooms)
    VIEWER.mkdir(parents=True,exist_ok=True)
    (VIEWER/(key+'.json')).write_text(json.dumps(doc,ensure_ascii=False))
    (root/'usage.json').write_text(json.dumps(dict(total=total,**counters,rooms=[dict(room=r['driver_room'],usage=r['usage'],sessions=r['session_files'],invalid=r['invalid'],tool_errors=r['tool_errors'],repair_requests=r['repair_requests']) for r in rooms],requests_detail=request_rows),ensure_ascii=False,indent=2))
    return meta


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rooms', required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--level', default='默认')
    a = p.parse_args()
    print(json.dumps(convert(a.rooms, a.key, a.level), ensure_ascii=False))
