from eval.strategic_tool_conversation import ToolRoomConversation
from sim.compact_view import format_compact_text, parse_compact_text
from sim.strategic_presentation import changes, minimal_arguments, visible_snapshot


def test_reward_faces_are_one_line_and_round_trip():
    snapshot={'概要':'版本|角色|进阶0|地图1|暗港|首领|无|打击','当前决策':{'标题':'奖励','选项':[],'奖励':[{'奖励号':2,'类型':'卡牌组','候选':[{'第几张':1,'名称':'打击','已升级':False,'类型':'攻击','稀有度':'基础','费用':1,'效果说明':'造成6点伤害。'}]}]}}
    payload={'公开局面':visible_snapshot(snapshot)}
    text=format_compact_text(payload)
    assert '已升级' not in text
    assert '打击（1费·攻击·基础）：造成6点伤害。' in text
    assert parse_compact_text(text)==payload


def test_map_only_once_per_act_and_no_input_prefix():
    conversation=ToolRoomConversation(lambda messages:len(str(messages)),100000,100)
    snapshot={'概要':'版本','当前房间':'先古(0,0)','本幕完整地图':{'全程':['战(0,1)→首领(0,2)']},'当前决策':{'标题':'地图','选项':[]}}
    first,_=conversation.prepare((0,(0,0)),{'公开局面':snapshot})
    second,_=conversation.prepare((0,(0,1)),{'公开局面':snapshot})
    assert '本幕完整地图:' in first[-1]['content']
    assert '本幕完整地图:' not in second[-1]['content']
    assert '本步输入' not in first[-1]['content']


def test_changes_do_not_contain_map_decisions_or_unchanged_fields():
    before={'玩家':'10/20|金币100|药水（0/2）: 无','本幕完整地图':{},'当前决策':{},'计划路线':'A'}
    after={**before,'玩家':'10/20|金币90|药水（0/2）: 无','当前决策':{'标题':'新页'}}
    assert changes(before,after)=={'玩家':'金币90'}


def test_tool_result_is_lossless_flow_yaml():
    import yaml

    from sim.strategic_tools import ToolResult
    result=ToolResult('房间结束',[{'工具':'奖励'}],None,{},[],{'牌组':'新增打击'})
    assert yaml.safe_load(result.text())==result.visible_data()
    assert len(result.text().splitlines())==1


def test_group_count_delta_reports_only_the_added_copy():
    prefix='版本|角色|进阶0|地图1|名称|首领|无|'
    assert changes({'概要':prefix+'打击×4'},{'概要':prefix+'打击×5'})=={'牌组':'新增打击'}


def test_selection_updates_show_complete_decision_without_protocol_flags():
    conversation=ToolRoomConversation(lambda messages:len(str(messages)),100000,100)
    page={'标题':'移除2张','选项':[],'合法牌组编号':[1,2,3],'候选牌':[{'牌组编号':[1,2],'说明':'打击（2张中的1张）'},{'牌组编号':[3],'说明':'防御'}]}
    conversation.prepare((0,(0,1)),{'公开局面':{'概要':'版本','当前决策':page}})
    after={**page,'标题':'移除1张','合法牌组编号':[2,3],'候选牌':[{'牌组编号':[2],'说明':'打击'},{'牌组编号':[3],'说明':'防御'}]}
    messages,_=conversation.prepare((0,(0,1)),{'公开局面':{'概要':'版本','当前决策':after}})
    body=messages[-1]['content']
    assert '防御' in body
    assert '沿用未列字段' not in body and '逐项沿用' not in body
    assert '当前决策: 移除1张' in body
    assert '当前决策更新:' not in body
    assert '打击' in body
    assert parse_compact_text(body)
    from eval.strategic_tool_updates import reconstruct_decision
    assert reconstruct_decision(messages)==visible_snapshot({'当前决策':after})['当前决策']


def test_repair_is_a_serializable_field_without_input_header():
    conversation=ToolRoomConversation(lambda messages:len(str(messages)),100000,100)
    messages,_=conversation.prepare((0,(0,1)),{'公开局面':{'概要':'版本','当前决策':{'标题':'事件','选项':[]}}},repair='目标不合法')
    assert parse_compact_text(messages[-1]['content'])['纠错']=='目标不合法'
    assert '本步输入' not in messages[-1]['content']


def test_candidate_counts_have_a_lossless_tight_encoding():
    payload={'公开局面':{'概要':'版本','路线候选（本幕完整地图）':{'前半程':[{'编号':1,'说明':'战(1,1)→宝(1,9) | 火0–1 精2 店0 问1–3 怪4'}]},'当前决策':{'标题':'地图','选项':[]}}}
    wire=format_compact_text(payload)
    assert '火0–1精2店0问1–3怪4' in wire
    assert parse_compact_text(wire)==payload


def test_minigame_grid_encoding_keeps_every_target_and_revealed_cell():
    options=[{'动作':i+1,'说明':f'占卜格子({i//2},3)'+('（范围占卜）' if i%2 else '')} for i in range(14)]
    payload={'公开局面':{'概要':'版本','当前决策':{'标题':'水晶球：水晶球 剩余 3 次；已揭开(0,0)：空格；已揭开(1,0)：空格；尚未露面的固定物品：遗物×1','选项':options}}}
    wire=format_compact_text(payload)
    assert '格子号' in wire and '已揭开格' in wire
    assert parse_compact_text(wire)==payload


def test_shared_route_suffix_and_single_room_replacement_round_trip():
    rows=[{'编号':1,'说明':'宝(1,9)→火→首领(3,16) | 火1 精0 店0 问0 怪0'},{'编号':2,'说明':'宝(2,9)→火→首领(3,16) | 火1 精0 店0 问0 怪0'},{'编号':3,'说明':'宝(1,9)→火→首领(4,16) | 火1 精0 店0 问0 怪0'}]
    payload={'公开局面':{'概要':'版本','路线候选（本幕完整地图）':{'后半程':rows},'当前决策':{'标题':'地图','选项':[]}}}
    wire=format_compact_text(payload)
    assert '同第1条' in wire and '改为' in wire
    assert parse_compact_text(wire)==payload


def test_current_card_choice_numbers_include_skip_but_not_discard():
    from sim.strategic_card_choice import current_card_choices
    actions=[{'action':'pick_card_reward','idx':0},{'action':'pick_card_reward','idx':1},{'action':'pick_card_reward','idx':None},{'action':'discard_potion','potion_slot':0}]
    assert current_card_choices(actions,['打击','防御'])=={1:'打击',2:'防御',3:'跳过本次卡牌奖励'}


def test_known_routes_survive_same_room_child_selection_without_resending():
    conversation=ToolRoomConversation(lambda messages:len(str(messages)),100000,100)
    routes={'前半程':[{'编号':1,'说明':'战(1,1)→宝(1,9) | 火0 精0 店0 问0 怪1'}]}
    start={'概要':'版本','路线候选（本幕完整地图）':routes,'当前决策':{'标题':'先古','选项':[]}}
    conversation.prepare((0,(0,0)),{'公开局面':start})
    child={'概要':'版本','当前决策':{'标题':'牌包','选项':[]}}
    messages,_=conversation.prepare((0,(0,0)),{'公开局面':child})
    assert '移除公开字段' not in messages[-1]['content']
    messages,_=conversation.prepare((0,(0,0)),{'公开局面':start})
    assert '路线候选' not in messages[-1]['content']


def test_empty_and_default_parameters_are_omitted():
    assert minimal_arguments('奖励',{'领取':[[2,3]],'弃药':[],'离开':True})=={'领取':[[2,3]],'离开':True}
    assert minimal_arguments('药水',{'药水':1,'动作':'使用'})=={'药水':1}
