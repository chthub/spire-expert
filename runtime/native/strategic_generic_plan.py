"""从原生可见引用编译局外工具参数；不读取牌堆或随机流。"""
from sim.mapfmt import room_label
from strategic_shop_plan import teacher_action
from strategic_source_match import matching_selection, source_card_name


def teacher_route(row,records,adapter):
    act=row['map']['act']
    route=[]
    for source in records:
        if source['step']<row['step'] or source['map']['act']!=act or source['decision']!='MAP':
            continue
        action=teacher_action(source,adapter)
        if action['action']!='move':
            continue
        graph=adapter.graph(source,set())
        native=source['state']['choices'][source['action']]
        if not isinstance(native,list) or len(native)<3 or native[0]!='map':
            raise ValueError('老师前往动作缺少原生坐标')
        point=(int(native[2]),int(native[1]))
        if point not in graph.nodes:
            raise ValueError('老师地图目标不在当前公开图中')
        route.append(room_label(graph.nodes[point].kind,point))
    graph=adapter.graph(row,set())
    complete=bool(route and route[-1].startswith('首领('))
    return route,complete


def generic_call(game,row,records,adapter):
    """返回工具名/参数、对应原生步数、自动标记与示范可用性。"""
    action=teacher_action(row,adapter)
    kind=action['action']
    if kind=='move':
        if game.plan:
            return None,None,1,True,True
        route,complete=teacher_route(row,records,adapter)
        return '前往',{'路线':route},1,False,complete
    if kind in {'use_potion','discard_potion'}:
        args={'药水':action['potion_slot']+1,'动作':'使用' if kind=='use_potion' else '丢弃'}
        if action.get('target_index') is not None:
            args['目标']=action['target_index']+1
        return '药水',args,1,False,True
    if kind=='rest_option':
        surface=game.surface()
        matches=[index+1 for index,value in enumerate(surface.actions) if value==action]
        if len(matches)!=1:
            raise ValueError('篝火选项没有唯一工具编号')
        picks=[]
        for next_row in (source for source in records if source['step']>row['step']):
            if next_row['decision']!='CARD_SELECT':
                break
            root=next_row['public_details']['choices'][next_row['action']].get('deck_index')
            if root is None:
                break
            picks.append(source_card_name(game,next_row,root))
        if picks:
            return '篝火',{'序列':[[matches[0],*picks]]},1+len(picks),False,True
        return '篝火',{'序列':matches},1,False,True
    if kind=='claim_reward':
        # 奖励实例号在各自宿主内稳定；跨独立重放按公开奖品语义重新绑定。
        number=matching_selection(game,row)
        if not isinstance(number,int):
            raise ValueError('领取奖励应引用奖励目录编号')
        action=game.surface().actions[number-1]
        item=action['slot']+1
        if action.get('idx') is not None:
            item=[item,action['idx']+1]
        return '奖励',{'领取':[item],'离开':False},1,False,True
    if kind=='leave_rewards':
        return '奖励',{'领取':[],'离开':True},1,False,True
    if kind=='leave_shop':
        return '购买',{'序列':[],'离开':True},1,False,True
    return '选择',{'选项':[matching_selection(game,row)]},1,False,True
