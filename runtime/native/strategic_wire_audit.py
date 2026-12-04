"""在全部既有真实页面上独立验证新版文本编码，先解码再逐字段比较。"""
import argparse
import json
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('roots',nargs='+',type=Path)
    args=parser.parse_args()
    checked=0
    errors=[]
    for root in args.roots:
        for path in sorted(root.glob('*/viewer.json')):
            viewer=json.loads(path.read_text())
            for room_index,room in enumerate(viewer['rooms']):
                for turn_index,turn in enumerate(room['turns']):
                    if turn['role']!='user':
                        continue
                    try:
                        body=turn['text'].split('本步输入：\n',1)[-1]
                        snapshot=parse_compact_text(body)
                        wire=format_compact_text(snapshot)
                        restored=parse_compact_text(wire)
                        assert restored==snapshot
                        checked+=1
                    except (AssertionError,ValueError,TypeError,KeyError,IndexError) as error:
                        errors.append({'path':str(path),'room_index':room_index,'turn_index':turn_index,'reason':f'{type(error).__name__}: {error}'})
    result={'checked':checked,'errors':errors,'source_roots':[str(root) for root in args.roots]}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checked':checked,'errors':len(errors)},ensure_ascii=False))
    raise SystemExit(bool(errors))


if __name__=='__main__':
    main()
