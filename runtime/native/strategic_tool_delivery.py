"""汇总实际工具执行证据并导出纯JSON浏览资料；失败房间不进入可用样例。"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.compact_conversation import USER_INPUT_HEADER
from eval.strategic_tool_updates import apply_decision_update
from sim.compact_view import parse_compact_text

CATEGORIES=('ANCIENT','BUNDLE','CARD_REWARD','DISCARD_POTION','ENCHANT','EVENT','GENERATED_CARD_CHOICE','MAP','MINIGAME','OUTSIDE_POTION','REMOVE','REST_SITE','REWARDS','SHOP','TRANSFORM','TREASURE','UPGRADE')
REQUESTED=('source-DEFECT-NXRL8TYB3Z','source-SILENT-VW9W4MSPL9')


def room_categories(room):
    found=set()
    event_names=set()
    decision={}
    if room['room_type']=='先古':
        found.add('ANCIENT')
    if room['room_type'] in {'宝','?宝'}:
        found.add('TREASURE')
    for turn in room['turns']:
        if turn['role']=='assistant':
            call=json.loads(turn['text'])
            if call['name']=='药水':
                found.add('DISCARD_POTION' if call['arguments'].get('动作','使用')=='丢弃' else 'OUTSIDE_POTION')
            elif call['name']=='奖励':
                found.add('REWARDS')
                if any(isinstance(item,list) for item in call['arguments'].get('领取',[])):
                    found.add('CARD_REWARD')
        elif turn['role']=='user':
            category=turn.get('page_type')
            if category in CATEGORIES:
                found.add(category)
            parsed=parse_compact_text(turn['text'].split(USER_INPUT_HEADER+'\n',1)[-1])
            page=next(iter(parsed.values()))
            if '当前决策' in page:
                decision=page['当前决策']
            elif '当前决策更新' in page:
                decision=apply_decision_update(decision,page['当前决策更新'])
            title=decision.get('标题','')
            purpose=decision.get('用途','')
            for word,target in (('升级','UPGRADE'),('锻造','UPGRADE'),('移除','REMOVE'),('变化','TRANSFORM'),('附魔','ENCHANT')):
                if word in purpose or category=='CARD_SELECT' and word in title:
                    found.add(target)
            if purpose=='选择获得的卡牌' or '选择获得的卡牌' in title:
                found.add('GENERATED_CARD_CHOICE')
            if category=='EVENT' and room['room_type']!='先古' and title:
                event_names.add(title)
    return found,event_names


def failure_class(scene):
    if scene['status']=='error':
        reason=scene.get('reason','')
        if '停点拆段' in reason or '不能解释的药水' in reason:
            return '需按新信息或用药停点拆段'
        if '待选择缺少原过程可对应目标' in reason:
            return '额外目标无来源记录'
        return '执行或编译错误'
    paths={difference['path'] for difference in scene.get('differences',[])}
    if paths=={'/win_time'}:
        return '胜利计时不同'
    if paths and all('/map_point_history/' in path or '/discovered_potions/' in path for path in paths):
        return '领取弃瓶或发现历史不同'
    if scene['type']=='MINIGAME':
        return '小游戏真实终态不同'
    return '其他完整存档字段不同'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--render-audit',type=Path)
    parser.add_argument('--extra',type=Path,action='append',default=[])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    results=json.loads((args.root/'summary.json').read_text())
    types=defaultdict(Counter)
    failures=Counter()
    failed_scenes=[]
    samples=defaultdict(list)
    events={}
    room_counts=Counter()
    turn_counts=Counter()
    partial=[]
    all_viewers={}

    def collect_samples(viewer):
        for original_room in viewer['rooms']:
            shop_turns=[turn['text'] for turn in original_room['turns'] if turn['role']=='user' and turn.get('page_type')=='SHOP']
            if shop_turns and not any(('货架:' in text and '费' in text) or '\n        牌面:' in text or '\n        效果:' in text for text in shop_turns):
                continue
            room=original_room
            if not room['usable']:
                bad=[item.get('start',0) for item in room['validation'] if item['status']!='equal']
                cutoff=min(bad) if bad else 0
                turns=[turn for turn in room['turns'] if turn['native_steps'] and max(turn['native_steps'])<cutoff]
                validation=[item for item in room['validation'] if item['status']=='equal' and item['end']<=cutoff]
                if not turns or not validation:
                    continue
                room={**room,'turns':turns,'validation':validation,'usable':True,'sample_scope':'validated_prefix'}
            categories,names=room_categories(room)
            entry={'meta':viewer['meta'],'rooms':[room]}
            for category in categories:
                if len(samples[category])<3:
                    samples[category].append(entry)
            for name in names:
                events.setdefault(name,entry)

    for result in results:
        key=result['key']
        folder=args.root/key
        for scene in json.loads((folder/'audit.json').read_text()) if (folder/'audit.json').exists() else []:
            types[scene['type']][scene['status']]+=1
            if scene['status']!='equal':
                group=failure_class(scene)
                failures[group]+=1
                failed_scenes.append({'key':key,'type':scene['type'],'start':scene['start'],'end':scene['end'],'status':scene['status'],'failure_class':group,'reason':scene.get('reason'),'differences':scene.get('differences',[])})
        if result.get('status')=='error':
            partial.append(result)
        path=folder/'viewer.json'
        if not path.exists():
            continue
        viewer=json.loads(path.read_text())
        all_viewers[key]=viewer
        for room in viewer['rooms']:
            room_counts['all']+=1
            room_counts['usable' if room['usable'] else 'unusable']+=1
            turn_counts.update(turn['role'] for turn in room['turns'])
        collect_samples(viewer)
    extra_games=0
    for extra in args.extra:
        for path in sorted(extra.glob('*/viewer.json')):
            viewer=json.loads(path.read_text())
            viewer['meta'].update(complete=False,sample_scope='validated_ancient_prefix')
            collect_samples(viewer)
            extra_games+=1
    missing=[]
    for key in REQUESTED:
        viewer=all_viewers.get(key)
        if not viewer or not viewer['meta'].get('complete'):
            missing.append(key)
            continue
        (args.output/(key+'.json')).write_text(json.dumps(viewer,ensure_ascii=False,indent=2)+'\n')
    sample_document={'categories':{category:samples[category] for category in CATEGORIES},'events':[{'name':name,**entry} for name,entry in list(events.items())[:10]]}
    (args.output/'samples.json').write_text(json.dumps(sample_document,ensure_ascii=False,indent=2)+'\n')
    report={'source_games':len(results),'extra_sample_prefixes':extra_games,'finished_games':len(results)-len(partial),'partial_games':partial,'interface_validation':{key:dict(value) for key,value in sorted(types.items())},'failure_classes':dict(failures),'room_counts':dict(room_counts),'turn_counts':dict(turn_counts),'sample_counts':{category:len(samples[category]) for category in CATEGORIES},'distinct_sample_events':min(10,len(events)),'missing_complete_runs':missing,'excluded_save_fields':['start_time','run_time','save_time'],'training_used':False,'complete':False}
    if args.render_audit:
        report['readonly_render']=json.loads(args.render_audit.read_text())
    (args.output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (args.output/'failed-scenes.json').write_text(json.dumps(failed_scenes,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
