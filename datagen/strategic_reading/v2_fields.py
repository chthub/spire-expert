"""仅从原文可见字段补齐v2题型；内部快照不作为题面。"""
import re

from datagen.strategic_reading.v2_source import visible_deck
from sim.strategic_card_refs import deck_names


def questions(adapter,ctx,surface,snapshot):
    inv=ctx['state'];row=ctx['row'];summary=inv['概要'].split('|')
    bosses=snapshot['地图']['本幕最终Boss']
    shown=re.findall(r'([^(),]+)\(([0-9]+),([0-9]+)\)',summary[5])
    if bosses:
        yield '概要_首领名称','按概要顺序列出本幕已公开首领的名称。',[b['名称'] for b in bosses],[b[0] for b in shown]
        yield '概要_首领位置','按概要顺序列出本幕已公开首领的位置。',[b['位置'] for b in bosses],[f'首领({c},{r})' for _,c,r in shown]
    room=inv['当前房间'].split('|')
    yield '房间_坐标','当前房间的房型和坐标是什么？',snapshot['当前房间']['位置'],room[0]
    yield '房间_层数','当前房间行的层数是多少？',snapshot['层数'],int(room[1].removeprefix('层数'))
    d=surface.snapshot['当前决策'];shown_decision=inv['当前决策']
    for number,label in d.get('当前选择',{}).items():
        yield '选择_当前编号',f'当前选择号{number}对应什么？',label,shown_decision.get('当前选择',{}).get(number)
    from datagen.strategic_reading.pages import text_deck_counts
    counts=visible_deck(adapter,row);decoded=text_deck_counts(inv['概要'])
    raw_cards=[adapter.raw_card(c,v) for c,v in zip(row['state']['run']['deck'],row['public_details']['deck'],strict=True)]
    for name,detail in zip(deck_names(adapter.builder,raw_cards),row['public_details']['deck'],strict=True):
        enchant=detail.get('enchantment')
        if enchant and name in decoded and '_' in name:
            official=adapter.name('enchantments',enchant['id']);suffix=name.partition('_')[2]
            yield '牌组_附魔名称',f'牌面「{name}」下划线后的文字标明哪种附魔？',official,suffix.partition('（')[0].rstrip('0123456789')
            digits=suffix.partition('（')[0].removeprefix(official)
            if digits.isdigit():
                yield '牌组_附魔数值',f'牌面「{name}」的附魔后缀数字是多少？',enchant['Amount'],int(digits)
            if '（附魔层数' in name:
                yield '牌组_附魔消歧数值',f'牌面「{name}」的附魔层数消歧数字是多少？',enchant['Amount'],int(name.partition('（附魔层数')[2].partition('）')[0])
    for name,n in counts.items():
        if '（第' in name or '（附魔层数' in name:
            yield '牌组_区分后缀数量',f'完整牌面「{name}」有几张？',n,decoded.get(name)
    cards=[]
    for shelf in d.get('货架',[]):
        if '牌面' in shelf:
            cards.append((f'货架{shelf["货架号"]}卡牌',shelf['牌面'],shown_decision['货架'][shelf['货架号']]))
    for reward in d.get('奖励',[]):
        number=reward['奖励号'];display=shown_decision.get('奖励',{}).get(number)
        if reward.get('类型')=='卡牌组' and isinstance(display,dict):
            lines=next(iter(display.values()))
            for card in reward['候选']:
                cards.append((f'奖励{number}的第{card["第几张"]}张',card,lines[card['第几张']-1].split(' ',1)[1]))
        elif reward.get('类型') in {'药水','遗物'} and isinstance(display,str):
            tag=display.partition('（')[2].partition('）')[0].split('·')[0]
            rarity=reward.get('稀有度','')
            if reward['类型']=='药水' and rarity and not rarity.endswith('药水'):rarity+='药水'
            if rarity:yield '奖励_稀有度标签',f'奖励{number}括号中的稀有度和品类标签是什么？',rarity,tag
            yield '奖励_品类',f'奖励{number}是药水还是遗物？',reward['类型'],'药水' if '药水' in tag else '遗物' if '遗物' in tag else None
            if isinstance(reward.get('效果说明'),str):
                yield '奖励_效果说明',f'奖励{number}的效果说明是什么？',reward['效果说明'],display.partition('：')[2]
    for ref,card,line in cards:
        if '关键词' in card:
            tags=line.partition('（')[2].partition('）')[0].split('·')[3:]
            yield '牌面_关键词',f'{ref}标有哪些关键词？',card['关键词'],[k for tag in tags for k in tag.split('、')]
    shop=row['public_details'].get('event_shop') or row['observation']['extra'].get('shop') or {}
    removal=next((i for i in shop.get('items',[]) if i['k']=='REMOVAL'),None)
    line=shown_decision.get('移除一张牌')
    if removal and line:
        yield '商店_移除已使用','本店移除服务是否已经使用？',bool(removal.get('used')),'已使用' in line
        match=re.match(r'\$([0-9]+)',line)
        if match:yield '商店_移除价格','移除一张牌需要多少金币？',removal['cost'],int(match[1])
