from sim.compact_view import format_compact_text, parse_compact_text
from sim.strategic_card_refs import named_arguments, public_targets, target_index
from sim.strategic_presentation import changes, entity_line
from sim.strategic_tool_game import StrategicToolGame, Surface
from sim.strategic_tools import FINISHED, INVALID, dispatch


class NamedRemoval(StrategicToolGame):
    def __init__(self):
        super().__init__()
        self.deck=['打击','防御','打击']
        self.removed=[]
    def surface(self):
        return Surface('selection',0,{},[{'action':'remove_deck_card','idx':i} for i in range(len(self.deck))],list(self.deck),target_roots=[(i,) for i in range(len(self.deck))],deck_size=len(self.deck),deck_names=list(self.deck))
    def submit(self,action):
        self.removed.append(self.deck.pop(action['_root_deck_index']))
        return [len(self.removed)]


def test_repeated_names_take_two_identical_faces_without_removing_the_other_card():
    game=NamedRemoval()
    response=dispatch(game,'选择',{'选项':['打击','打击']})
    assert response.reason==FINISHED
    assert game.deck==['防御']


def test_unknown_later_name_keeps_submitted_prefix():
    game=NamedRemoval()
    response=dispatch(game,'选择',{'选项':['打击','不存在']})
    assert response.reason==INVALID and len(response.applied)==1
    assert game.removed==['打击']


def test_names_resolve_within_eligible_subset():
    surface=Surface('selection',0,{},[],[],deck_size=4,deck_names=['打击','防御','打击','中和+'])
    assert target_index(surface,'打击',[2,3])==2
    assert named_arguments(surface,'篝火',{'序列':[[2,4]]})=={'序列':[[2,'中和+']]}


def test_eligible_names_and_no_discard_menu():
    surface=Surface('selection',0,{'当前决策':{'标题':'移除','选项':[{'动作':2,'说明':'弃防御药水'}]}},[{'action':'remove_deck_card'},{'action':'discard_potion'}],[],target_roots=[(0,2),()],deck_size=3)
    page=public_targets(surface,['打击','防御','打击']).snapshot['当前决策']
    assert page['可选牌面']=='打击'
    assert not page['选项']
    assert '候选牌' not in page


def test_shop_full_potion_slots_do_not_claim_insufficient_gold():
    from types import SimpleNamespace

    from sim.strategic_presentation import visible_snapshot
    from sim.strategic_tool_view import tool_shop_view
    builder=SimpleNamespace(text=SimpleNamespace(entity_data=lambda kind,identifier:{'name':'能量药水'}),_translate=lambda row:row,_entity=lambda kind,identifier:{'名称':'能量药水','稀有度':'普通','效果说明':'获得2点能量。'})
    inventory={('potions',0):{'id':'ENERGY_POTION','price':10,'stock':True}}
    snapshot={'玩家':'20/30|金币100|药水（2/2）: 1:能量药水, 2:火焰药水','当前决策':{'标题':'商店','选项':[]}}
    page=visible_snapshot(tool_shop_view(snapshot,inventory,[],builder))
    line=page['当前决策']['货架'][1]
    assert '药栏已满' in line and '买不起' not in line
    snapshot['玩家']='20/30|金币5|药水（0/2）: 无'
    page=visible_snapshot(tool_shop_view(snapshot,inventory,[],builder))
    assert '买不起' in page['当前决策']['货架'][1]


def test_upgrade_delta_and_entity_face():
    before={'概要':'v|人|A|幕|图|首领|遗物|中和, 打击×2'}
    after={'概要':'v|人|A|幕|图|首领|遗物|中和+, 打击×2'}
    assert changes(before,after)['牌组']=='中和→中和+'
    assert entity_line({'名称':'能量药水','稀有度':'普通','效果说明':'获得2点能量。'},kind='药水')=='能量药水（普通药水）：获得2点能量。'


def test_flat_decision_patch_and_removal_are_lossless():
    payload={'局面更新':{'当前决策更新':{'更新':{'标题':'商店','选项':[],'移除一张牌':'$75：打击×5、防御×5'}}}}
    text=format_compact_text(payload)
    assert '当前决策: 商店' in text
    assert '移除一张牌, $75' in text
    assert '当前决策更新:' not in text and '选项: []' not in text
    assert parse_compact_text(text)==payload


def test_rewards_have_direct_numbered_lines_without_wrapper_or_quoted_number():
    payload={'公开局面':{'概要':'版本','当前决策':{'标题':'奖励','选项':[],'奖励':{1:'能量药水（普通药水）：获得2点能量。',2:{'卡牌（2选一）':['1 中和（0费·攻击）：造成3点伤害。','2 防御（1费·技能）：获得5点格挡。']}}}}}
    text=format_compact_text(payload)
    assert '    1: 能量药水' in text
    assert '    2: 卡牌（2选一）' in text
    assert '\n    奖励:' not in text
    assert parse_compact_text(text)==payload
