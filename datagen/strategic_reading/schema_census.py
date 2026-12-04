"""遍历全部生产user页的逆解析字段结构，列出实际字段与短例。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datagen.strategic_reading.pages import bad_room
from sim.compact_view import parse_compact_text


def census(source, records) -> dict[str, Any]:
    counts = Counter()
    examples = {}
    errors = []
    page_count = 0
    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                name = '#' if isinstance(key,int) else re.sub(r'卡牌（[0-9]+选一）', '卡牌组',str(key))
                walk(child,path+'.'+name)
        elif isinstance(value,list):
            if not value:
                counts[path+'[]'] += 1
                examples.setdefault(path+'[]','空列表')
            for child in value:
                walk(child,path+'[]')
        else:
            counts[path] += 1
            examples.setdefault(path,str(value).replace('\n',' ')[:120])
    for record in records:
        file = source/'runs'/record['character']/record['key'].split('-')[2]/record['seed']/'dialogue.json'
        if not file.exists():
            continue
        viewer = json.loads(file.read_text())
        for room in viewer['rooms']:
            if bad_room(record['key'],room):
                continue
            for turn in room['turns']:
                if turn['role']!='user':
                    continue
                try:
                    page = parse_compact_text(turn['text'])
                    walk(next(iter(page.values())),'页面')
                    page_count += 1
                except (ValueError,KeyError,TypeError) as exc:
                    errors.append([record['key'],room['room'],str(exc)])
    return {'pages':page_count,'fields':dict(sorted(counts.items())),'examples':examples,'errors':errors}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--release',type=Path,required=True)
    args=p.parse_args()
    records=json.loads((args.release/'summary.json').read_text())['sources']
    result=census(args.source,records)
    (args.release/'schema-census.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'pages':result['pages'],'field_paths':len(result['fields']),'errors':len(result['errors'])}))


if __name__=='__main__':
    main()
