"""原生已生成奖励的结构化转换；渲染与独立引擎导入共用。"""

KINDS={'CardReward':'cards','SpecialCardReward':'special','RelicReward':'relic','PotionReward':'potion','CardRemovalReward':'remove'}


def native_reward_rows(details,raw_card):
    result=[]
    for item in details.get('reward_items',[]):
        if item['selected'] or item['kind']=='GoldReward':
            continue
        if item['kind'] not in KINDS:
            raise ValueError('奖励种类未覆盖:'+item['kind'])
        kind=KINDS[item['kind']]
        converted={'slot':item['slot'],'kind':kind,'group':item.get('group',-1)}
        if kind in {'cards','special'}:
            cards=item['cards'] if kind=='cards' else [item['special_card']]
            converted['cards']=[raw_card({'id':card['id'],'up':card.get('CurrentUpgradeLevel',0)},card) for card in cards]
        elif kind in {'potion','relic'}:
            converted['id']=item[kind]['id']
            if kind=='relic':
                converted['is_wax']=bool(item[kind].get('IsWax',False))
        else:
            converted['count']=1
        result.append(converted)
    return result
