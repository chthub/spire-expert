"""将meta/rooms浏览格式生成为可本地打开的单文件页面。"""
import argparse
import json
from pathlib import Path

PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>局外对局浏览</title><style>body{max-width:1100px;margin:auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:1em}details{border:1px solid #ddd;padding:1em;margin:1em}</style>
<h1>局外对局浏览</h1><pre id="meta"></pre><main id="rooms"></main>
<script type="application/json" id="data">DATA_JSON</script>
<script>const d=JSON.parse(document.getElementById('data').textContent);document.getElementById('meta').textContent=JSON.stringify(d.meta,null,2);for(const [i,r] of d.rooms.entries()){const box=document.createElement('details'),title=document.createElement('summary');title.textContent=(i+1)+' · '+r.room;box.append(title);for(const t of r.turns){const p=document.createElement('pre');p.textContent=t.role+'\\n'+(t.reasoning||'')+'\\n'+(t.text||'');box.append(p)}document.getElementById('rooms').append(box)}</script></html>'''


def build(source: Path, output: Path) -> int:
    value = json.loads(source.read_text())
    if not isinstance(value.get('rooms'), list) or 'meta' not in value:
        raise ValueError('需要meta/rooms浏览格式')
    encoded = json.dumps(value, ensure_ascii=False).replace('<', '\\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace('DATA_JSON', encoded))
    return len(value['rooms'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(dict(rooms=build(a.input, a.out), output=str(a.out))))
