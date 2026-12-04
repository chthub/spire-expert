"""公开牌面名与引擎根实例的确定性绑定；同一牌面取合法集合中的一张。"""
from collections import Counter


def deck_names(builder,cards):
    from sim.compact_view import _Labels
    groups=builder._translate(builder._deck(cards))
    labels=_Labels(groups,cards,builder)
    result=['']*len(cards)
    for roots,label,_ in labels.groups:
        for root in roots:
            result[root]=label
    return result


def target_index(surface,value,allowed=None):
    if isinstance(value,int):
        return value-1
    roots=range(surface.deck_size) if allowed is None else allowed
    matches=[i for i in roots if surface.deck_names[i]==value]
    if not matches:
        raise ValueError('牌面名不在当前可选牌组中：'+str(value))
    return matches[0]


def faces(names,roots):
    counts=Counter(names[i] for i in sorted(set(roots)))
    return '、'.join(name+(f'×{count}' if count>1 else '') for name,count in counts.items())


def public_targets(surface,names,removal=None):
    surface.deck_names=names
    decision=dict(surface.snapshot.get('当前决策',{}))
    options=decision.get('选项',[])
    decision['选项']=[row for row in options if not (row.get('动作') and 1<=row['动作']<=len(surface.actions) and surface.actions[row['动作']-1]['action']=='discard_potion')]
    if surface.phase=='selection' and any(surface.target_roots):
        allowed={i for group in surface.target_roots for i in group}
        decision['可选牌面']='、'.join(dict.fromkeys(names[i] for i in sorted(allowed)))
        for key in ('候选牌','合法牌组编号','编号说明','目标牌组'):
            decision.pop(key,None)
    if surface.phase=='rest_site' and surface.upgrade_roots:
        decision['可升级牌面']='、'.join(dict.fromkeys(names[root] for root in surface.upgrade_roots))
    if surface.phase=='rest_site':
        for i,action in enumerate(surface.actions):
            if action['action']=='compact_smith':
                # 合并锻造动作携带的目标资格是公开投影。
                roots=action.get('deck_indices',[])
                if not roots:
                    roots=surface.target_roots[i] if surface.target_roots else []
                if roots:
                    decision['可升级牌面']='、'.join(dict.fromkeys(names[root] for root in roots))
    if surface.phase=='shop':
        roots=[a['deck_idx'] for a in surface.actions if a['action']=='shop_remove_card' and a.get('deck_idx') is not None]
        decision.pop('其他操作',None)
        if removal is not None:
            import re
            gold=re.search(r'金币([0-9]+)',surface.snapshot.get('玩家',''))
            note='已使用' if removal.get('used') else '买不起' if gold and int(gold[1])<removal['price'] else '当前不可移除' if not removal.get('can_buy',bool(roots)) else ''
            decision['移除一张牌']=f"${removal['price']}"+('（'+note+'）' if note else '')+'：'+faces(names,removal.get('roots',roots))
    surface.snapshot={**surface.snapshot,'当前决策':decision}
    return surface


def named_arguments(surface,name,args):
    result=dict(args)
    if name=='篝火':
        result['序列']=[[item[0],surface.deck_names[item[1]-1]] if isinstance(item,list) and isinstance(item[1],int) else item for item in args['序列']]
    elif name=='购买':
        result['序列']=[[item[0],surface.deck_names[item[1]-1]] if isinstance(item,list) and item[0]=='移除' and isinstance(item[1],int) else item for item in args['序列']]
    elif name=='选择' and surface.phase=='selection' and any(surface.target_roots):
        result['选项']=[surface.deck_names[item-1] if isinstance(item,int) and 1<=item<=surface.deck_size else item for item in args['选项']]
    return result
