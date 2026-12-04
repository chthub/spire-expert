"""补测全部在奖励目录用选择工具引用隐藏动作号的来源，不按核验结果筛选。"""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    reasons=[]
    for path in sorted(args.root.glob('source-*/viewer.json')):
        viewer=json.loads(path.read_text())
        for ri,room in enumerate(viewer['rooms']):
            page=None
            for ti,turn in enumerate(room['turns']):
                if turn['role']=='user':
                    page=turn['page_type']
                elif turn['role']=='assistant' and page=='REWARDS' and json.loads(turn['text'])['name']=='选择':
                    reasons.append({'key':viewer['meta']['key'],'room_index':ri,'turn_index':ti})
    keys=sorted({row['key'] for row in reasons})
    args.output.write_text(json.dumps(keys,ensure_ascii=False,indent=2)+'\n')
    args.output.with_suffix('.reasons.json').write_text(json.dumps({'rule':__doc__,'references':reasons},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'sources':len(keys),'references':len(reasons)},ensure_ascii=False))


if __name__=='__main__':
    main()
