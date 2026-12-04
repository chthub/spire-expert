"""局外可逆文本的紧凑公共表示；不参与动作绑定。"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any


def inline(value: Any) -> str:
    if isinstance(value, str):
        return value.replace('\n', ' ')
    if isinstance(value, list):
        return '、'.join(inline(item) for item in value)
    if isinstance(value, dict):
        return '；'.join(f'{key}:{inline(item)}' for key,item in value.items() if not (key=='已升级' and item is False or key=='可购买' and item is True))
    return json.dumps(value, ensure_ascii=False)


def card_line(card: dict[str,Any]) -> str:
    known={'名称','已升级','费用','类型','稀有度','关键词','效果说明','第几张'}
    name=card.get('名称','')+('+' if card.get('已升级') else '')
    face=[str(card['费用'])+'费'] if '费用' in card else []
    face.extend(inline(card[key]) for key in ('类型','稀有度','关键词') if card.get(key))
    tail=[inline(card['效果说明'])] if card.get('效果说明') else []
    tail.extend(f'{key}:{inline(value)}' for key,value in card.items() if key not in known)
    return name+('（'+'·'.join(face)+'）' if face else '')+('：'+'；'.join(tail) if tail else '')


def entity_line(item: dict[str,Any], *, kind: str='') -> str:
    name=str(item.get('名称',kind))
    rarity=str(item.get('稀有度',''))
    if kind=='药水' and rarity and not rarity.endswith('药水'):
        rarity+='药水'
    tags=[rarity] if rarity else []
    if item.get('可购买') is False:
        tags.append(item.get('不可购买原因','不可购买'))
    effect=item.get('效果说明',item.get('说明',item.get('描述','')))
    extra={key:value for key,value in item.items() if key not in {'名称','类型','稀有度','效果说明','说明','描述','可购买','不可购买原因'}}
    tail='；'.join(part for part in (inline(effect),inline(extra)) if part)
    return name+('（'+'·'.join(tags)+'）' if tags else '')+('：'+tail if tail else '')


def compact_decision(page: dict[str,Any]) -> dict[str,Any]:
    page=dict(page)
    if '奖励' in page:
        rows={}
        for item in page.pop('奖励'):
            number=item['奖励号']
            candidates=item.get('候选')
            if candidates:
                content=[f"{card['第几张']} {card_line(card)}" for card in candidates]
                extra={k:v for k,v in item.items() if k not in {'奖励号','类型','候选'}}
                if extra:
                    content.append(inline(extra))
                rows[number]={f'卡牌（{len(candidates)}选一）':content}
            else:
                rows[number]=entity_line({k:v for k,v in item.items() if k!='奖励号'},kind=item.get('类型',''))
        page['奖励']=rows
    if '货架' in page:
        rows=[]
        for item in page.pop('货架'):
            face=card_line(item['牌面']) if '牌面' in item else item['名称']
            name=(item['牌面']['名称']+('+' if item['牌面'].get('已升级') else '')) if '牌面' in item else item['名称']
            text=f"{item['货架号']}: {name}, ${item['价格']}"+face[len(name):]
            if item.get('效果'):
                effect=item['效果']
                if isinstance(effect,dict):
                    line=entity_line({**effect,'可购买':item['可购买'],'不可购买原因':item.get('不可购买原因','不可购买')},kind=item.get('条目类型',''))
                    text=f"{item['货架号']}: {name}, ${item['价格']}"+line[len(name):]
                else:
                    text+='：'+inline(effect)
            reason=item.get('不可购买原因','不可购买')
            if not item['可购买'] and reason not in text:
                text+='（'+reason+'）'
            rows.append(text)
        page['货架']={index+1:text.split(': ',1)[1] for index,text in enumerate(rows)}
    # 根实例与取消编号仍原样保留；嵌套牌面改为一行标量。
    if '候选牌' in page:
        page['候选牌']={','.join(map(str,row['牌组编号'])):inline({key:value for key,value in row.items() if key!='牌组编号'}) for row in page['候选牌']}
    if '目标牌组' in page:
        page['目标牌组']=[inline(row) for row in page['目标牌组']]
    if '合法牌组编号' in page:
        represented=sorted({int(number) for group in page.get('候选牌',{}) for number in group.split(',')})
        if represented==page['合法牌组编号']:
            page.pop('合法牌组编号')
        else:
            page['合法牌组编号']=','.join(map(str,page['合法牌组编号']))
    page.pop('编号说明',None)
    if not page.get('选项'):
        page['选项']=[]
    if page.get('说明')=='金币奖励自动到账，无需领取。':
        page.pop('说明')
    return {key:value for key,value in page.items() if key=='选项' or value not in ([],{},None,'')}


def visible_snapshot(snapshot: dict[str,Any]) -> dict[str,Any]:
    result=dict(snapshot)
    if '当前决策' in result:
        result['当前决策']=compact_decision(result['当前决策'])
    return result


def changes(before: dict[str,Any], after: dict[str,Any]) -> dict[str,Any]:
    result={}
    if before.get('玩家')!=after.get('玩家') and '玩家' in after:
        old=str(before.get('玩家','')).split('|')
        new=str(after['玩家']).split('|')
        result['玩家']='|'.join(value for index,value in enumerate(new) if index>=len(old) or value!=old[index])
    old=str(before.get('概要','')).split('|')
    new=str(after.get('概要','')).split('|')
    if len(old)>=8 and len(new)>=8:
        for key,index in [('遗物',6),('牌组',7)]:
            def counts(text):
                values=Counter()
                for item in text.split(', '):
                    head,sep,quantity=item.rpartition('×')
                    if sep and quantity.isdigit():
                        values[head]+=int(quantity)
                    elif item!='无':
                        values[item]+=1
                return values
            a,b=counts(old[index]),counts(new[index])
            removed=list((a-b).elements())
            added=list((b-a).elements())
            upgraded=[]
            if key=='牌组':
                for name in removed[:]:
                    head,sep,tail=name.partition('（')
                    target=head+'+'+(sep+tail if sep else '')
                    if target in added:
                        removed.remove(name)
                        added.remove(target)
                        upgraded.append(name+'→'+target)
                # 同次结算同时退出和进入牌组的牌面统一显示替换；纯增减保留原写法。
                paired=min(len(removed),len(added))
                upgraded.extend(left+'→'+right for left,right in zip(removed[:paired],added[:paired],strict=True))
                removed=removed[paired:]
                added=added[paired:]
            if removed or added or upgraded:
                result[key]='；'.join([*upgraded,*(['新增'+inline(added)] if added else []),*(['移除'+inline(removed)] if removed else [])])
    for key in ('稀有牌概率','药水掉落概率','结果'):
        if key in after and before.get(key)!=after[key]:
            result[key]=after[key]
    return result


def result_line(reason: str, applied: int, next_item: int | None, delta: Any) -> str:
    import yaml
    return yaml.safe_dump(result_payload(reason,applied,next_item,delta),allow_unicode=True,sort_keys=False,default_flow_style=True,width=100000).strip()


def result_payload(reason: str, applied: int, next_item: int | None, delta: Any) -> dict[str,Any]:
    result={'停点':reason,'已执行':applied}
    if next_item is not None:
        result['下一项']=next_item+1
    if delta:
        result['变化']=delta
    return result


def minimal_arguments(name: str, args: dict[str,Any]) -> dict[str,Any]:
    defaults={'奖励':{'弃药':[],'领取':[],'离开':False},'购买':{'离开':False},'药水':{'动作':'使用'}}
    return {key:value for key,value in args.items() if key not in defaults.get(name,{}) or value!=defaults[name][key]}
