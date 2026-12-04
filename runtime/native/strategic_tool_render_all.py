"""来源全量只读工具页投影；与真实双宿主工具执行、独立引擎对拍分开计数。"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.render import format_text
from sim.strategic_auto import automatic_transition_result
from strategic_json_host import W


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source-shops',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    adapter=NativeStrategicAdapter(W/'out/game/res/localization/zhs',vocabulary=tuple((W/'upstream/game-v0.111.0/engine/catalog/vocab.txt').read_text().splitlines()))
    jobs=json.loads((args.source/'source150-panel.json').read_text())
    counts=Counter()
    categories=Counter()
    errors=[]
    overlays={}
    if args.source_shops:
        for path in sorted(args.source_shops.glob('*/source-shop-frames.jsonl')):
            for line in path.read_text().splitlines():
                captured=json.loads(line)
                overlays[captured['key'],captured['step']]=captured
    for job in jobs:
        with gzip.open(args.source/'raw'/job['key']/'decisions.jsonl.gz','rt') as source,gzip.open(args.output/(job['key']+'.jsonl.gz'),'wt') as target:
            for line in source:
                row=json.loads(line)
                if captured:=overlays.get((row['key'],row['step'])):
                    if row['state']['run']!=captured['state']['run']:
                        raise ValueError('事件商店补充帧与原始入场状态不同')
                    row={**row,**captured,'action':row['action']}
                    counts['live_shop_overlays']+=1
                counts['source_pages']+=1
                try:
                    game=NativeStrategicGame(None,adapter,lambda step,row=row:row)
                    surface=game.surface()
                    automatic=bool(row.get('automatic') and not surface.rewards)
                    if automatic:
                        payload=automatic_transition_result(row['state']['run'],row['execution_result'])
                        text=format_text(payload)
                        counts['automatic_results']+=1
                    else:
                        payload={'公开局面':surface.snapshot}
                        text=format_compact_text(payload)
                        if parse_compact_text(text)!=payload:
                            raise ValueError('层级文本逆解析不等于公开快照')
                    target.write(json.dumps({'source_step':row['step'],'page_type':row['decision'],'automatic':automatic,'payload':payload,'text':text},ensure_ascii=False)+'\n')
                    categories[row['decision']]+=1
                    counts['rendered']+=1
                except Exception as error:  # noqa: BLE001 — 每页保留错误，不丢失分母。
                    errors.append({'key':job['key'],'step':row['step'],'type':row['decision'],'reason':f'{type(error).__name__}: {error}'})
        print(json.dumps({'key':job['key'],'rendered':counts['rendered'],'errors':len(errors)}),flush=True)
    report={'kind':'captured_readonly_tool_projection','source_games':len(jobs),'counts':dict(counts),'categories':dict(categories),'errors':errors,'usable_for_training':False}
    (args.output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
