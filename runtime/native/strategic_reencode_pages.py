"""同一公开JSON的无损文本编码；原始执行轨迹独立保留。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text


def convert(document):
    checked=changed=0
    for room in document['rooms']:
        for turn in room['turns']:
            if turn['role']!='user':
                continue
            before=parse_compact_text(turn['text'])
            text=format_compact_text(before)
            assert parse_compact_text(text)==before
            changed+=text!=turn['text']
            turn['text']=text
            checked+=1
    return checked,changed


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    counts={'games':0,'checked':0,'changed':0,'errors':[],'source':str(args.source),'scope':'逐条user解码为公开JSON后重新编码，前后JSON严格相等；工具实际执行原文保留在source'}
    for source in sorted(args.source.glob('*/viewer.json')):
        target=args.output/source.parent.name
        target.mkdir(exist_ok=True)
        document=json.loads(source.read_text())
        checked,changed=convert(document)
        counts['games']+=1
        counts['checked']+=checked
        counts['changed']+=changed
        (target/'viewer.json').write_text(json.dumps(document,ensure_ascii=False,indent=2)+'\n')
        for name in ('result.json','audit.json','source-shop-frames.jsonl'):
            path=source.parent/name
            link=target/name
            if link.is_symlink():
                link.unlink()
            if path.exists() and not link.exists():
                link.symlink_to(path)
    if (args.source/'summary.json').exists():
        (args.output/'summary.json').write_text((args.source/'summary.json').read_text())
    (args.output/'encoding-audit.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(counts,ensure_ascii=False))


if __name__=='__main__':
    main()
