"""只读浏览 harness 战斗轨迹：uv run python -m harness.viewer --root outputs/combat-tools/external --port 8792"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).parent / 'web'
TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}


def read(path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def find_text(obj, words):
    """在一条请求记录里找名字同时含全部 words 的字符串字段（推理摘要等）。"""
    out = []

    def walk(key, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f'{key}.{k}'.lower(), v)
        elif isinstance(value, list):
            for v in value:
                walk(key, v)
        elif isinstance(value, str) and value.strip() and 'options' not in key and all(w in key for w in words):
            out.append(value.strip())
    for k, v in obj.items():
        if k not in ('messages', 'tools', 'return'):
            walk(k.lower(), v)
    return '\n'.join(dict.fromkeys(out))


CACHE = {}


def summary(root, path):
    stamp = path.stat().st_mtime_ns
    if CACHE.get(path, (None,))[0] == stamp:
        return CACHE[path][1]
    CACHE[path] = (stamp, _summary(root, path))
    return CACHE[path][1]


def _summary(root, path):
    rows = read(path)
    if not rows or rows[0].get('type') != 'header':
        return None
    head = rows[0]
    last = rows[-1] if rows[-1].get('type') == 'result' else {}
    reqs = [r for r in rows if r.get('type') == 'request']
    rel = path.relative_to(root)
    return {'path': str(rel), 'group': str(rel.parent), 'entry': head.get('entry'),
            'character': head.get('character'), 'room': head.get('room'), 'model': head.get('model'),
            'effort': head.get('reasoning_effort'), 'policy': head.get('policy'),
            'world_seed': head.get('world_seed'), 'requests': len(reqs), 'done': bool(last),
            'outcome': last.get('outcome'), 'terminal': last.get('terminal'), 'stop': last.get('stop'),
            'hp_start': last.get('hp_start'), 'hp_end': last.get('hp_end'),
            'enemy_loss': last.get('enemy_loss'), 'self_loss': last.get('self_loss'), 'rounds': last.get('rounds')}


def usage(u):
    u = u or {}
    return {'input': u.get('prompt_tokens'), 'output': u.get('completion_tokens'),
            'cached': (u.get('prompt_tokens_details') or {}).get('cached_tokens'),
            'reasoning': (u.get('completion_tokens_details') or {}).get('reasoning_tokens')}


def detail(path):
    rows = read(path)
    head = rows[0]
    reqs = [r for r in rows if r.get('type') == 'request']
    result = rows[-1] if rows[-1].get('type') == 'result' else None
    turns = []
    for r in reqs:
        msgs = r.get('messages') or []
        if not turns or turns[-1]['segment'] != r.get('segment'):
            page = next((m.get('content') for m in msgs if m.get('role') == 'user'), '')
            turns.append({'segment': r.get('segment'), 'round': r.get('round'), 'page': page, 'steps': []})
        a = r.get('assistant') or {}
        text = a.get('content') or (r.get('wire') or {}).get('response_content') or ''
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        ns = r.get('ns') or {}
        turns[-1]['steps'].append({
            'number': r.get('number'), 'text': text, 'reasoning': find_text(r, ('reason', 'summar')),
            'call': r.get('call'), 'raw_calls': a.get('tool_calls') if not r.get('call') else None,
            'return': r.get('return'), 'stop': r.get('stop'), 'error': r.get('protocol_error'),
            'finish': r.get('finish_reason'), 'usage': usage(r.get('usage')),
            'seconds': round(ns.get('model_io', 0) / 1e9, 2)})
    first = reqs[0] if reqs else {}
    system = next((m.get('content') for m in first.get('messages') or [] if m.get('role') == 'system'), '')
    return {'header': {k: v for k, v in head.items() if k != 'config'}, 'result': result, 'turns': turns,
            'system': system, 'tools': first.get('tools')}


def handler(root):
    class H(BaseHTTPRequestHandler):
        def send(self, body, kind='application/json', code=200):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/api/fights':
                items = [s for p in sorted(root.rglob('*.jsonl')) if (s := summary(root, p))]
                return self.send(items)
            if url.path == '/api/fight':
                rel = parse_qs(url.query).get('p', [''])[0]
                path = (root / rel).resolve()
                if root not in path.parents or path.suffix != '.jsonl' or not path.is_file():
                    return self.send({'error': 'not found'}, code=404)
                return self.send(detail(path))
            name = 'index.html' if url.path == '/' else url.path.lstrip('/')
            file = WEB / name
            if file.parent == WEB and file.is_file():
                return self.send(file.read_bytes(), TYPES.get(file.suffix, 'text/plain'))
            self.send({'error': 'not found'}, code=404)

        def log_message(self, *args):
            pass
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--port', type=int, default=8792)
    p.add_argument('--host', default='127.0.0.1')
    a = p.parse_args()
    root = a.root.resolve()
    print(f'http://{a.host}:{a.port}  ← {root}')
    ThreadingHTTPServer((a.host, a.port), handler(root)).serve_forever()


if __name__ == '__main__':
    main()
