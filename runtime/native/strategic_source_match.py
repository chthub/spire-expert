"""将来源公开选择引用绑定到当前真实工具候选，不依赖旧候选列表长度。"""

def source_card_name(game,row,root,allowed=None):
    """按来源牌的完整可见牌面匹配当前牌组；不复用已变化的物理位置。"""
    builder=game.adapter.builder
    source=game.adapter.raw_card(row['state']['run']['deck'][root],row['public_details']['deck'][root])
    face=builder._card(source)
    surface=game.surface()
    eligible=set(range(surface.deck_size) if allowed is None else allowed)
    matches=[]
    for index,(card,detail) in enumerate(zip(game.row['state']['run']['deck'],game.row['public_details']['deck'],strict=True)):
        if index in eligible and builder._card(game.adapter.raw_card(card,detail))==face:
            matches.append(index)
    if not matches:
        raise ValueError('来源可见牌面不在当前可选牌组中：'+repr(face))
    return surface.deck_names[matches[0]]


def matching_selection(game,row):
    surface=game.surface()
    original=row['state']['choices'][row['action']]
    detail=row['public_details']['choices'][row['action']]
    root=detail.get('deck_index')
    if isinstance(root,int) and root>=0:
        allowed={index for roots in surface.target_roots for index in roots}
        return source_card_name(game,row,root,allowed)
    else:
        if surface.phase=='selection' and any(surface.target_roots) and original[0]=='leave':
            return surface.deck_size+1
        native=[index for index,value in enumerate(game.row['state']['choices']) if value==original]
        if len(native)>1:
            source_index=row['action']
            current=game.row['public_details']['choices']
            if source_index in native and all(current[source_index].get(key)==detail.get(key) for key in ('a','b')):
                native=[source_index]
            else:
                native=[index for index in native if all(current[index].get(key)==detail.get(key) for key in ('a','b'))]
        matches=[index for index,group in enumerate(game.page.native_groups) if any(value in group for value in native)]
    if len(matches)!=1:
        raise ValueError('原生待选择目标与当前工具候选不唯一对应:'+repr({'original':original,'choices':game.row['state']['choices'],'groups':game.page.native_groups,'root':root,'target_roots':surface.target_roots,'source_detail':detail,'current_details':game.row['public_details']['choices']}))
    return matches[0]+1
