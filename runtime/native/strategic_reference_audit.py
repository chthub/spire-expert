"""逐项检查真实示范的引用能否从此前公开页面及结果中解析。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml
from eval.strategic_tool_updates import apply_decision_update
from sim.compact_view import parse_compact_text


def strings(value):
    if isinstance(value,str):
        return value
    if isinstance(value,dict):
        return ' '.join(strings(v) for v in value.values())
    if isinstance(value,list):
        return ' '.join(map(strings,value))
    return ''


def leaves(value):
    if isinstance(value,str):
        yield value
    elif isinstance(value,dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value,list):
        for item in value:
            yield from leaves(item)


def audit(viewer,origin):
    decision={}
    deck=Counter()
    potion='' 
    coords=set()
    records=[]
    counts=Counter()
    def check(kind,value,ok,room_index,turn_index):
        counts['references']+=1
        counts['resolved']+=bool(ok)
        counts['type:'+kind]+=1
        if not ok:
            records.append({'origin':origin,'key':viewer['meta']['key'],'room_index':room_index,'turn_index':turn_index,'kind':kind,'reference':value,'decision':decision})
    for ri,room in enumerate(viewer['rooms']):
        for ti,turn in enumerate(room['turns']):
            if turn['role']=='user':
                payload=parse_compact_text(turn['text'])
                state=payload.get('公开局面',payload.get('局面更新',{}))
                if '当前决策' in state:
                    decision=state['当前决策']
                elif '当前决策更新' in state:
                    decision=apply_decision_update(decision,state['当前决策更新'])
                summary=state.get('概要','').split('|')
                if len(summary)>=8:
                    deck.clear()
                    for item in summary[7].split(', '):
                        head,sep,count=item.rpartition('×')
                        deck[head if sep and count.isdigit() else item]+=int(count) if sep and count.isdigit() else 1
                if '药水' in state.get('玩家',''):
                    potion=state['玩家'].split('药水',1)[1]
                if '本幕完整地图' in state:
                    coords=set(re.findall(r'(首领|先古|战|精|火|店|宝|\?)\((\d+),(\d+)\)',strings(state['本幕完整地图'])))
                continue
            if turn['role']=='tool':
                data=yaml.safe_load(turn['text'])
                delta=data.get('变化',{}) if isinstance(data,dict) else {}
                player=delta.get('玩家','')
                for item in str(delta.get('牌组','')).split('；'):
                    if '→' in item:
                        old,new=item.split('→',1)
                        deck[old]-=1
                        deck[new]+=1
                    elif item.startswith(('新增','移除')):
                        sign=1 if item.startswith('新增') else -1
                        for name in item[2:].split('、'):
                            deck[name]+=sign
                if '药水' in player:
                    potion=player.split('药水',1)[1]
                continue
            if turn['role']!='assistant':
                continue
            counts['calls']+=1
            call=json.loads(turn['text'])
            name,args=call['name'],call['arguments']
            menu={row['动作'] for row in decision.get('选项',[]) if '动作' in row}
            shelf=decision.get('货架',{})
            choices=decision.get('当前选择',{})
            def validate(kind,value,ok,ri=ri,ti=ti):
                check(kind,value,ok,ri,ti)
            if name=='前往':
                for value in args['路线']:
                    match=re.fullmatch(r'(首领|先古|战|精|火|店|宝|\?)\((\d+),(\d+)\)',value)
                    validate('地图坐标',value,match is not None and match.groups() in coords)
            elif name=='篝火':
                for item in args['序列']:
                    number=item[0] if isinstance(item,list) else item
                    validate('篝火选项',number,number in menu)
                    if isinstance(item,list):
                        option=next((row for row in decision.get('选项',[]) if row.get('动作')==number),{})
                        key='可升级牌面' if '锻造' in str(option) else '可选牌面'
                        used=Counter()
                        for target in item[1:]:
                            used[target]+=1
                            validate(key,target,isinstance(target,str) and deck[target]>=used[target] and target in decision.get(key,'').split('、'))
            elif name=='购买':
                for item in args['序列']:
                    if isinstance(item,list):
                        names=[re.sub(r'×\d+$','',x) for x in decision.get('移除一张牌','').partition('：')[2].split('、')]
                        validate('移除牌面',item[1],isinstance(item[1],str) and deck[item[1]]>0 and item[1] in names)
                    else:
                        validate('货架号',item,item in shelf or str(item) in shelf)
            elif name=='选择':
                for value in args['选项']:
                    if isinstance(value,str):
                        validate('可选牌面',value,deck[value]>0 and value in decision.get('可选牌面','').split('、'))
                    else:
                        validate('当前选项',value,value in menu or value in choices or str(value) in choices)
            elif name=='奖励':
                rewards=decision.get('奖励',{})
                for item in args.get('领取',[]):
                    slot=item[0] if isinstance(item,list) else item
                    row=rewards.get(slot,rewards.get(str(slot)))
                    validate('奖励号',slot,row is not None)
                    if isinstance(item,list):
                        validate('奖励内牌号',item[1],any(text.startswith(str(item[1])+' ') for text in leaves(row)))
                for slot in args.get('弃药',[]):
                    validate('药水栏位',slot,bool(re.search(r'(?<!\d)'+str(slot)+':',potion)))
            elif name=='药水':
                slot=args['药水']
                validate('药水栏位',slot,bool(re.search(r'(?<!\d)'+str(slot)+':',potion)))
                if '目标' in args:
                    targets=decision.get('药水目标',{})
                    validate('药水目标',args['目标'],args['目标'] in targets or str(args['目标']) in targets)
    return counts,records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--viewer',type=Path)
    args=parser.parse_args()
    total=Counter()
    errors=[]
    groups={}
    paths=sorted(args.root.glob('source-*/viewer.json'))
    for path in paths:
        count,bad=audit(json.loads(path.read_text()),str(path))
        total.update(count)
        errors+=bad
    groups['all_runs']={'files':len(paths),**dict(total)}
    if args.viewer:
        public=Counter()
        for path in sorted(args.viewer.glob('*.json')):
            value=json.loads(path.read_text())
            viewers=[value] if 'rooms' in value else [v for values in value['categories'].values() for v in values]+value['events']
            for viewer in viewers:
                count,bad=audit(viewer,str(path))
                public.update(count)
                errors+=bad
        groups['delivery']={'files':len(list(args.viewer.glob('*.json'))),**dict(public)}
    report={'groups':groups,'errors':errors,'method':'编号按当前结构化菜单/货架/奖组/药栏分别核对；牌面名按公开候选子集精确匹配；路线坐标解析此前完整地图。查询自由文本不计对象引用。'}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'groups':groups,'errors':len(errors)},ensure_ascii=False))
    raise SystemExit(bool(errors) or not total['references'])


if __name__=='__main__':
    main()
