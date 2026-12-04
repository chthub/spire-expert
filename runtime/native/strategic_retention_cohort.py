"""固定补测范围：同房子页曾临时移除普通路线候选的全部来源。"""
import argparse
import json
from pathlib import Path

from sim.compact_view import parse_compact_text

TITLES={'路线候选','路线候选（本幕完整地图）','路线候选（从当前位置可达）'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    keys=[]
    reasons=[]
    for path in sorted(args.source.glob('source-*/viewer.json')):
        viewer=json.loads(path.read_text())
        for room_index,room in enumerate(viewer['rooms']):
            for turn_index,turn in enumerate(room['turns']):
                if turn['role']!='user':
                    continue
                payload=parse_compact_text(turn['text'])
                removed=sorted(TITLES&set(payload.get('移除公开字段',[])))
                if removed:
                    keys.append(viewer['meta']['key'])
                    reasons.append({'key':viewer['meta']['key'],'room_index':room_index,'turn_index':turn_index,'removed':removed})
    args.output.write_text(json.dumps(sorted(set(keys)),ensure_ascii=False,indent=2)+'\n')
    args.output.with_suffix('.reasons.json').write_text(json.dumps({'rule':__doc__,'affected':reasons},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'keys':len(set(keys)),'pages':len(reasons)},ensure_ascii=False))


if __name__=='__main__':
    main()
