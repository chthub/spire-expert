"""按原生实打顺序编译购物列表，出现新信息后重新绑定公开货架。"""
from sim.strategic_tool_view import shop_shelves
from sim.strategic_tools import CHOICE, FINISHED, REVEAL, ROOM_END, dispatch
from strategic_source_match import matching_selection, source_card_name


def teacher_action(row,adapter,root=None):
    page=adapter.render({**row,'tool_mode':True})
    matches=[i for i,group in enumerate(page.native_groups) if row['action'] in group]
    if root is not None:
        matches=[i for i in matches if root in page.target_deck_indices[i]]
    if not matches:
        raise ValueError('老师原生动作没有公开工具绑定')
    return page.actions[matches[0]]


def cart_operations(rows,adapter):
    operations=[]
    skipped=set()
    for position,row in enumerate(rows):
        if row['step'] in skipped:
            continue
        if row['decision']!='SHOP':
            operations.append(('选择',row))
            continue
        action=teacher_action(row,adapter)
        kind=action['action']
        if kind.startswith('shop_buy_'):
            native=row['state']['choices'][row['action']]
            operations.append(('购买',{**action,'_source_id':native[2].removesuffix('+'),'_source_run':row.get('state',{}).get('run')}))
        elif kind=='shop_remove_card':
            target=next((other for other in rows[position+1:] if other['decision']=='CARD_SELECT'),None)
            if target is None:
                raise ValueError('购物移除缺少后续原生选牌目标')
            target_choice=target['state']['choices'][target['action']]
            if target_choice[0] in {'cancel','leave'}:
                skipped.add(target['step'])
                continue
            root=target['public_details']['choices'][target['action']].get('deck_index')
            if root is None or root<0:
                raise ValueError('购物移除缺少原牌组引用')
            operations.append(('购买',['移除',{'source_row':target,'source_root':root}]))
            skipped.add(target['step'])
        elif kind in {'leave_shop','leave_rest_site'}:
            operations.append(('离开',{'_source_run':row['state']['run']} if row.get('state',{}).get('run') is not None else None))
        elif kind in {'use_potion','discard_potion'}:
            arguments={'药水':action['potion_slot']+1,'动作':'使用' if kind=='use_potion' else '丢弃'}
            if 'target_index' in action:
                arguments['目标']=action['target_index']+1
            operations.append(('药水',arguments))
        else:
            raise ValueError('购物过程出现未覆盖的原生动作:'+kind)
    return operations


def execute_cart(game,operations,call=dispatch):
    calls=[]
    index=0
    while index<len(operations):
        name,item=operations[index]
        count=1
        if name=='选择' and item.get('public_details',{}).get('pending_potions'):
            from strategic_net_plan import net_reward_arguments
            cursor=index
            rows=[]
            while cursor<len(operations) and operations[cursor][0]=='选择' and operations[cursor][1]['decision'] in {'REWARDS','CARD_REWARD'}:
                rows.append(operations[cursor][1])
                cursor+=1
            # 净药栏取自回到商店时的实际老师状态，而非满栏中间状态。
            if cursor>=len(operations):
                raise ValueError('多瓶药水取舍缺少返回商店的来源状态')
            final_row=operations[cursor][1]
            # 购买操作保存的是语义动作，原始状态由cart_operations另行附带。
            final_run=final_row.get('_source_run') if isinstance(final_row,dict) else None
            if final_run is None:
                raise ValueError('药水取舍缺少后续原生药栏')
            name,args='奖励',net_reward_arguments(game.row,rows,final_run)
            count=cursor-index
        elif name=='选择':
            reference=matching_selection(game,item)
            action=game.surface().actions[reference-1] if isinstance(reference,int) else None
            if action and action['action']=='claim_reward':
                slot=action['slot']+1
                name,args='奖励',{'领取':[[slot,action['idx']+1] if action.get('idx') is not None else slot]}
            elif action and action['action']=='leave_rewards':
                name,args='奖励',{'离开':True}
            else:
                args={'选项':[reference]}
        elif name=='药水':
            args=item
        else:
            sequence=[]
            surface=game.surface()
            shelves=shop_shelves(surface.inventory)
            cursor=index
            leave=False
            while cursor<len(operations):
                verb,value=operations[cursor]
                if verb=='离开':
                    leave=True
                    cursor+=1
                    break
                if verb!='购买':
                    break
                if isinstance(value,list):
                    if isinstance(value[1],dict) and 'source_row' in value[1]:
                        target=value[1]
                        allowed=[action['deck_idx'] for action in surface.actions if action['action']=='shop_remove_card']
                        sequence.append(['移除',source_card_name(game,target['source_row'],target['source_root'],allowed)])
                    else:
                        sequence.append(value)
                else:
                    wanted={key:item for key,item in value.items() if key not in {'_source_id','_source_run'}}
                    matches=[number for number,(key,action) in enumerate(shelves,1) if action==wanted]
                    if '_source_id' in value:
                        semantic=[number for number,(key,action) in enumerate(shelves,1) if action['action']==value['action'] and str(surface.inventory[key]['id']).rsplit('.',1)[-1].removesuffix('+')==value['_source_id']]
                        if len(semantic)==1:
                            matches=semantic
                    if len(matches)!=1:
                        if sequence:
                            break
                        raise ValueError('原生商品与当前公开货架不唯一对应:'+repr({'target':value,'shelves':shelves}))
                    sequence.append(matches[0])
                cursor+=1
            name,args='购买',{'序列':sequence,'离开':leave}
            count=cursor-index
        response=call(game,name,args)
        calls.append({'name':name,'arguments':args,'text':response.text(),'native_steps':response.native_steps})
        applied=len(response.applied)
        if applied==0:
            raise ValueError('购物调用未提交:'+response.text())
        if response.reason not in {FINISHED,CHOICE,REVEAL,ROOM_END}:
            raise ValueError('购物调用失败:'+response.reason)
        index+=applied if name=='购买' else count
    return calls
