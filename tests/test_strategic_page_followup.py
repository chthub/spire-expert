"""局外界面独立于工具形态的四项回归。"""
from dataclasses import replace
from types import SimpleNamespace

from sim.compact_flight_routes import flight_candidate_rows
from sim.compact_view import potion_probability_text
from sim.mapfmt import PublicMap, PublicNode
from sim.reward_menu import pending_potion_rows
from sim.strategic_auto import automatic_result, automatic_transition_result, single_action_is_automatic


def test_every_flight_target_has_complete_following_routes():
    start, normal, a, b, left, right, boss = (0,1),(0,2),(2,2),(6,2),(2,3),(6,3),(3,4)
    nodes = {p:PublicNode(p,kind,children) for p,kind,children in (
        (start,"Monster",(normal,)), (normal,"Monster",(boss,)),
        (a,"Unknown",(left,right)),(b,"Unknown",(right,)),
        (left,"RestSite",(boss,)),(right,"Shop",(boss,)),(boss,"Boss",()))}
    graph = PublicMap(nodes,start,flight_charges_left=2)
    rows = flight_candidate_rows(graph,frozenset({0,2,6}))
    assert any("?(6,2)" in key for key in rows)
    assert any("?(2,2)" in key for key in rows)
    assert all("消耗1次飞行" in key for key in rows)
    text = str(rows)
    assert "火" in text and "店" in text
    assert sum(len(section) for section in rows.values()) == 2  # 同首步的两条普通分支合并展示。
    assert flight_candidate_rows(replace(graph,flight_charges_left=0),frozenset({0,2,6})) == {}
    assert flight_candidate_rows(graph,frozenset({0})) == {}


def test_potion_probability_pity_elite_bonus_force_and_clamp():
    assert potion_probability_text((0.4,False,False)) == "战40%|精52.5%"
    assert potion_probability_text((0.3,False,False)) == "战30%|精42.5%"
    assert potion_probability_text((-0.2,True,True)) == "战100%|精100%"
    assert potion_probability_text((-0.2,False,False)) == "战0%|精0%"
    assert potion_probability_text((1.1,False,False)) == "战100%|精100%"


def test_pending_potion_is_visible_without_adding_an_illegal_action():
    builder = SimpleNamespace(_entity=lambda kind,key:{"name":"再生药水","description":"获得再生。"})
    rows = pending_potion_rows(builder,[{"id":"REGEN_POTION"}])
    assert rows == [{"说明":"待领取药水：再生药水（药栏已满）：获得再生。"}]
    assert "动作" not in rows[0]


def test_single_option_auto_and_result_has_no_decision_page():
    assert single_action_is_automatic([{"action":"leave_rewards"}])
    assert single_action_is_automatic([{"action":"event_choice","idx":0}])
    assert not single_action_is_automatic([{"action":"compact_plan"}])
    assert not single_action_is_automatic([{"action":"compact_follow","cols":[0,1]}])
    assert automatic_result({"金币":2},{"金币":7,"当前决策":{"标题":"离开"}}) == {"自动结果":{"金币":7}}
    assert automatic_transition_result({}, {"in_combat":True,"draw":["私有牌序"]}) == {"自动结果":{"结果":"进入战斗"}}
