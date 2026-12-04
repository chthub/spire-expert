"""合计首次选路时已公开的完整地图与全部候选，包含此前先古页已给出的候选。"""
import argparse
import json
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text
from strategic_token_report import summarize
from tokenizers import Tokenizer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    tokenizer=Tokenizer.from_file('local/tokenizer.json')
    records=[]
    for path in sorted(args.root.glob('source-*/viewer.json')):
        viewer=json.loads(path.read_text())
        seen=set()
        for room_index,room in enumerate(viewer['rooms']):
            known={}
            for turn in room['turns']:
                if turn['role']!='user':
                    continue
                payload=parse_compact_text(turn['text'])
                state=payload.get('公开局面',payload.get('局面更新',{}))
                for key,value in state.items():
                    if key=='本幕完整地图' or key.startswith('路线候选'):
                        known[key]=value
                if '本幕完整地图' in state and room['act'] not in seen:
                    seen.add(room['act'])
                    assert any(key.startswith('路线候选') for key in known)
                    text=format_compact_text({'公开局面':known})
                    count=len(tokenizer.encode(text,add_special_tokens=False).ids)
                    records.append({'key':viewer['meta']['key'],'act':room['act'],'room_index':room_index,'tokens':count,'fields':list(known)})
    result={'scope':__doc__,'tokenizer':'Qwen3.8-27B/tokenizer.json','summary':summarize([row['tokens'] for row in records]),'records':records,'over3000':[row for row in records if row['tokens']>3000]}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'summary':result['summary'],'over3000':len(result['over3000'])},ensure_ascii=False))


if __name__=='__main__':
    main()
