"""相同牌面由名字选中不同实例后，后续标签不复用来源的旧物理位置。"""
from types import SimpleNamespace

from strategic_source_match import matching_selection, source_card_name


def test_rewards_opening_uses_visible_reward_slot_not_hidden_menu_number(monkeypatch):
    import strategic_shop_plan
    monkeypatch.setattr(strategic_shop_plan,'matching_selection',lambda game,row:1)
    game=SimpleNamespace(surface=lambda:SimpleNamespace(actions=[{'action':'claim_reward','slot':4}]))
    seen=[]
    def call(game,name,args):
        seen.append((name,args))
        return SimpleNamespace(applied=[{}],reason='需要选择',text=lambda:'完成',native_steps=[1])
    strategic_shop_plan.execute_cart(game,[('选择',{})],call=call)
    assert seen==[('奖励',{'领取':[5]})]


def test_source_target_matches_visible_face_after_root_positions_diverge():
    def row(cards):
        return {'state':{'run':{'deck':[{'id':'DEFEND'} for _ in cards]},'choices':[['select','DEFEND',0,0]]},'public_details':{'deck':cards,'choices':[{'deck_index':0}]},'action':0}
    source=row([{'upgraded':False}])
    current=row([{'upgraded':True},{'upgraded':False}])
    surface=SimpleNamespace(deck_size=2,deck_names=['防御+','防御'],target_roots=[(1,)])
    builder=SimpleNamespace(_card=lambda value:value)
    adapter=SimpleNamespace(builder=builder,raw_card=lambda card,detail:{**card,**detail})
    game=SimpleNamespace(row=current,adapter=adapter,surface=lambda:surface)
    assert source_card_name(game,source,0,{1})=='防御'
    assert matching_selection(game,source)=='防御'
