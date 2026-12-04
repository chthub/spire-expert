"""浏览器的稳定只读投影；同时支持本地和外部的战斗 JSONL。"""
import json
from pathlib import Path


def read_battle_trace(path: str | Path) -> dict:
    """返回 header、rounds、result。未写到终局的完整 JSONL 行可读，result 为 None。"""
    header, result = None, None
    rounds = {}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n'):
                    break  # 在途文件尾行尚未完整写出。
                raise
            if row['type'] == 'header':
                header = row
                continue
            if row['type'] == 'result':
                result = row
                continue
            if row['type'] != 'request':
                continue
            segment = row['segment']
            messages = row.get('messages', [])
            if segment not in rounds:
                page = next((m['content'] for m in messages if m['role']=='user'), None)
                rounds[segment] = {'segment':segment,'label':row['round'],'page':page,'requests':[]}
            wire = row.get('wire') or {}
            assistant = row.get('assistant') or {}
            call = row.get('call')
            reason = row.get('stop')
            legal = None if row.get('model_error') else reason != '下一项不合法'
            entry = {'number':row['number'],'messages':messages,'tools':row.get('tools',[]),
                     'assistant_text':row.get('assistant_text',wire.get('response_content',assistant.get('content'))),
                     'reasoning_summary':row.get('reasoning_summary'),
                     'tool':{'name':call[0],'arguments':call[1]} if call else None,
                     'native_calls':wire.get('native_calls',assistant.get('tool_calls',[])),
                     'tool_result':row.get('return'),'legal':legal,'stop':reason,
                     'finish_reason':row.get('finish_reason'),'usage':row.get('usage'),
                     'ns':row.get('ns',{}),'model_error':row.get('model_error')}
            rounds[segment]['requests'].append(entry)
    return {'header':header,'rounds':list(rounds.values()),'result':result}
