"""局外工具公共引用的显示；两种引擎共用。"""
import re
from typing import Any


def shop_shelves(inventory):
    kinds={'cards':'shop_buy_card','relics':'shop_buy_relic','potions':'shop_buy_potion'}
    return [(key,{'action':kinds[key[0]],'idx':key[1]}) for key in sorted(inventory,key=lambda key:(list(kinds).index(key[0]),key[1]))]


def tool_shop_view(snapshot,inventory,actions,builder):
    if not inventory:
        return snapshot
    shelves=[]
    for number,(key,action) in enumerate(shop_shelves(inventory),1):
        item=inventory[key]
        name=builder.text.entity_data(key[0],item['id']).get('name') if item['stock'] else '已售出'
        row={'货架号':number,'名称':name,'价格':item['price'],'可购买':action in actions,'条目类型':{'relics':'遗物','potions':'药水','cards':'卡牌'}[key[0]]}
        if not row['可购买']:
            gold=re.search(r'金币([0-9]+)',snapshot.get('玩家',''))
            slots=re.search(r'药水（([0-9]+)/([0-9]+)）',snapshot.get('玩家',''))
            row['不可购买原因']='已售出' if not item['stock'] else '买不起' if gold and int(gold[1])<item['price'] else '药栏已满' if key[0]=='potions' and slots and int(slots[1])>=int(slots[2]) else '不可购买'
        if item['stock']:
            if key[0]=='cards':
                card=item.get('card',{'id':str(item['id']).rsplit('.',1)[-1]})
                row['牌面']=builder._translate(builder._card(card))
            else:
                face=builder._translate(builder._entity(key[0],item['id']))
                row['效果']=face.get('说明',face.get('描述',face))
        shelves.append(row)
    decision=dict(snapshot['当前决策'])
    rows=decision.get('选项',[])
    decision['货架']=shelves
    decision['其他操作']=[{'说明':row['说明']} for row in rows if '动作' in row and actions[row['动作']-1]['action'] not in {'shop_buy_card','shop_buy_relic','shop_buy_potion'}]
    decision['选项']=[]
    return {**snapshot,'当前决策':decision}


def tool_selection_view(snapshot,actions,roots,deck_size):
    if not any(roots):
        return snapshot
    decision=dict(snapshot['当前决策'])
    decision['合法牌组编号']=sorted({root+1 for group in roots for root in group})
    decision['编号说明']='选择工具的选项填写根牌组编号。'
    if '目标牌组' in decision:
        decision['目标牌组']=[{key:value for key,value in target.items() if key!='动作'} for target in decision['目标牌组']]
    decision['候选牌']=[{**{key:value for key,value in row.items() if key!='动作'},'牌组编号':[root+1 for root in roots[row['动作']-1]]} for row in decision.get('选项',[]) if row.get('动作') and roots[row['动作']-1]]
    decision['选项']=[{'动作':deck_size+1,'说明':'取消选牌，返回上一页'} for action in actions if action['action']=='cancel_deck_selection']
    return {**snapshot,'当前决策':decision}


def smith_description(count: int, targets: int, lang: str='zhs') -> str:
    return f'本次升级{count}张牌。' if lang=='zhs' else f'Upgrade {count} card(s) this time.'


def tool_public_refs(value: Any) -> Any:
    if isinstance(value,list):
        return [tool_public_refs(item) for item in value]
    if not isinstance(value,dict):
        return value
    result={key:tool_public_refs(item) for key,item in value.items()}
    for key in ('牌组编号','可移除牌组编号'):
        if key in result:
            indices=result[key]
            result[key]=[index+1 for index in indices] if isinstance(indices,list) else indices+1
    return result


def root_deck_view(builder, cards: list[dict[str,Any]]) -> list[dict[str,Any]]:
    rows=builder._deck(cards)
    for row in rows:
        index=row.pop('index')
        row['deck_indices']=[value+1 for value in index] if isinstance(index,list) else [index+1]
    return builder._translate(rows)
