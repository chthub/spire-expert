"""把原生奖励过程归并为净结果参数；本模块不宣称引擎终态一致。"""
from collections import Counter


def net_reward_arguments(entry,rows,final_run):
    success={}
    card_picks={}
    selected_at={}
    for row in rows:
        details=row['public_details']
        for reward in details.get('reward_items',[]):
            if reward['selected']:
                success[reward['slot']]=reward
                selected_at.setdefault(reward['slot'],row['step'])
        if row['decision']=='CARD_REWARD':
            action=row['action']
            choices=row['state']['choices']
            if choices[action][0]=='card_reward':
                slot=details['reward_active_slot']
                card_picks[slot]=sum(choice[0]=='card_reward' for choice in choices[:action])+1
    # 只保留终态真正保留的新增药水；相同旧瓶优先保留，数量不按名称去重。
    final=Counter(potion for potion in final_run['potions'] if potion is not None)
    discards=[]
    for index,potion in enumerate(entry['state']['run']['potions']):
        if potion is None:
            continue
        if final[potion]:
            final[potion]-=1
        else:
            discards.append(index+1)
    gained_relics=Counter(final_run['relics'])-Counter(entry['state']['run']['relics'])
    claims=[]
    for item in entry['public_details'].get('reward_items',[]):
        slot=item['slot']
        if item['selected'] or item['kind']=='GoldReward':
            continue
        kind=item['kind']
        if kind=='PotionReward':
            identifier=item['potion']['id']
            if final[identifier]:
                final[identifier]-=1
                claims.append((selected_at.get(slot,10**9),slot+1))
        elif kind=='CardReward':
            if slot in card_picks:
                claims.append((selected_at.get(slot,10**9),[slot+1,card_picks[slot]]))
        elif slot in success or kind=='RelicReward' and gained_relics[item['relic']['id']]>0:
            if kind=='RelicReward':
                gained_relics[item['relic']['id']]-=1
            claims.append((selected_at.get(slot,rows[0]['step'] if rows else -1),slot+1))
    if any(final.values()):
        raise ValueError('终态含入口奖品不能解释的药水；需按新信息停点拆段')
    claims.sort(key=lambda pair:pair[0])
    return {'弃药':discards,'领取':[value for _,value in claims],'离开':True}
