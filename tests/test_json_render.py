"""JSON 预览：稀有度、实际状态效果、每阶段地图身份、可见性与数值。"""
import copy
import json

import pytest
import sts2_rs

from sim.env import CHARACTERS, SpireEnv, Teacher
from sim.json_render import JsonRenderer
from sim.json_samples import (
    _assert_deck_grouping,
    effect_scenario,
    finish_neow,
    mummified_hand_scenario,
)
from sim.map_view import public_map_from_env
from sim.observation import ObservationBuilder
from sim.render import RenderTooLong


def first_combat(character="Ironclad", seed=0):
    env = SpireEnv().reset(seed, character, neow_start=False)  # 独立战斗单元夹具，显式跳过开局。
    env.step(env.legal_actions()[0])
    assert env.in_combat
    return env


@pytest.mark.parametrize("character", CHARACTERS)
def test_json_roundtrip_and_basic_fields(character):
    env = first_combat(character)
    r = JsonRenderer()
    data = r.observe(env)
    assert json.loads(r.render(env)) == data
    assert data["地图"]["幕数"] == 1
    assert data["地图"]["地图名称"] == "密林"
    assert data["地图"]["本幕最终Boss"][0]["名称"] == "墨影幻灵"
    assert data["玩家"]["生命"] > 0
    assert data["手牌"] and all("稀有度" in c for c in data["手牌"])
    assert all("稀有度" in r for r in data["玩家"]["遗物"])
    assert "增益" in data["玩家"] and "减益" in data["玩家"]
    assert all("增益" in e and "减益" in e for e in data["敌人"])
    assert "\\u" not in r.render(env)


def test_effects_from_relics_and_played_cards_are_not_lost():
    data = JsonRenderer().observe(effect_scenario())
    player = {p["名称"]: p for p in data["玩家"]["增益"]}
    assert player["力量"]["层数"] == 3  # 金刚杵1 + 实际打出的燃烧2。
    assert player["敏捷"]["层数"] == 1
    assert "3点" in player["力量"]["效果说明"]
    enemy = {p["名称"]: p for p in data["敌人"][0]["减益"]}
    assert enemy["易伤"]["层数"] == 2
    enemy_buffs = {p["名称"]: p for p in data["敌人"][0]["增益"]}
    assert enemy_buffs["力量"]["层数"] == 7  # 由敌人实际执行自身强化获得。
    assert {p["名称"] for p in data["玩家"]["减益"]} == {"不可抽牌"}
    assert {c["稀有度"] for c in data["手牌"]} == {"基础", "普通"}
    assert all("来源" not in p for p in player.values())  # 不从聚合层数伪造来源。


def test_negative_strength_and_unknown_power_not_silently_dropped():
    raw = sts2_rs.state_to_dict(first_combat().combat_state())
    raw["player"]["powers"] = [{"name": "STRENGTH", "amount": -2}]
    cs = sts2_rs.state_from_dict(raw)
    data = JsonRenderer().observe_combat(cs)
    assert not data["玩家"]["增益"]
    assert data["玩家"]["减益"][0]["名称"] == "力量"
    assert data["玩家"]["减益"][0]["层数"] == -2


@pytest.mark.parametrize("seed,name", [(0, "密林"), (5, "暗港")])
def test_map_and_boss_visible_in_map_combat_and_reward(seed, name):
    env = finish_neow(SpireEnv().reset(seed))
    r = JsonRenderer()
    before = r.observe(env)["地图"]
    assert before["地图名称"] == name
    assert before["本幕最终Boss"][0]["名称"]
    assert "已核验" not in before["本幕最终Boss"][0]
    assert before["原生路线"] and before["路线候选"]
    env.step(env.legal_actions()[0])
    combat = r.observe(env)
    assert combat["地图"]["本幕最终Boss"] == before["本幕最终Boss"]
    assert combat["地图"]["地图名称"] == name
    assert combat["当前房间"]["位置"] == f"战({env.rm.map_coord()[0]},{env.rm.map_coord()[1]})"
    assert combat["当前房间"]["类型"] == "普通战斗"
    assert "可达路线" not in combat["地图"]
    assert "当前位置" in combat["当前计划路线"]
    teacher = Teacher(seed=0, sims=30, boss_sims=50)
    for _ in range(300):
        if env.phase == "card_reward":
            break
        assert not env.is_over
        teacher.step(env)
    assert env.phase == "card_reward"
    assert r.observe(env)["地图"]["本幕最终Boss"] == before["本幕最终Boss"]
    assert r.observe(env)["地图"]["原生路线"]
    assert "当前位置" in r.observe(env)["当前计划路线"]
    assert r.observe(env)["当前房间"] == combat["当前房间"]
    assert all("稀有度" in c for c in r.observe(env)["当前决策"]["选项"])


@pytest.mark.parametrize("character", CHARACTERS)
def test_json_hidden_world_invariance_and_readonly(character):
    env = first_combat(character, 2001)
    cs = env.combat_state()
    assert cs is not None and env.rm is not None
    r = JsonRenderer()
    before = sts2_rs.state_to_dict(cs)
    text = r.render_combat(cs)
    for seed in (1, 99):
        assert r.render_combat(cs.sample_world(seed)) == text
    assert sts2_rs.state_to_dict(cs) == before
    rng = env.rm.rng_counters()
    r.render(env)
    assert env.rm.rng_counters() == rng


def test_json_cannot_dump_raw_fields_or_true_draw_order(monkeypatch):
    cs = first_combat().combat_state()
    raw = sts2_rs.state_to_dict(cs)
    expected = JsonRenderer().render_combat(cs)
    changed = copy.deepcopy(raw)
    changed.update(rng="SECRET_FUTURE", rng_counters="SECRET_CURSOR")
    changed["deck"]["draw_pile"].reverse()
    for card in changed["deck"]["draw_pile"]:
        card["stable_idx"] = "SECRET_UID"
    for enemy in changed["encounter"]:
        enemy.update(ai="SECRET_AI", move_state="SECRET_MOVE")
    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: changed)
    result = JsonRenderer().render_combat(cs)
    assert result == expected
    assert "SECRET" not in result


def test_json_keeps_public_stolen_card_tooltip_without_ids(monkeypatch):
    cs = first_combat().combat_state()
    raw = sts2_rs.state_to_dict(cs)
    raw["encounter"][0]["stolen_cards"] = [{"id": "DEFEND_IRONCLAD", "upgraded": True, "uid": "SECRET_UID"}]
    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: raw)
    data = JsonRenderer().observe_combat(cs)
    assert data["敌人"][0]["被偷走的牌"] == [{"名称": "防御", "已升级": True}]
    text = json.dumps(data, ensure_ascii=False)
    assert "SECRET_UID" not in text and "DEFEND_IRONCLAD" not in text


def test_json_numbers_match_english_without_changing_field_shape():
    env = effect_scenario()
    zh = JsonRenderer().observe(env)
    en = JsonRenderer("eng").observe(env)

    def numbers(value):
        if isinstance(value, dict):
            return [v for item in value.values() for v in numbers(item)]
        if isinstance(value, list):
            return [v for item in value for v in numbers(item)]
        return [value] if isinstance(value, (int, float, bool)) else []

    assert numbers(zh) == numbers(en)
    assert en["map"]["act_name"] == "Overgrowth"
    assert en["player"]["buffs"][0]["name"] == "Strength"


def test_json_renaming_does_not_keep_stable_entity_ids():
    env = first_combat()
    r = JsonRenderer(names={"BASH": "卡甲", "BURNING_BLOOD": "遗物甲", "FUZZY_WURM_CRAWLER": "敌甲", "VANTOM_BOSS": "首领甲"})
    text = r.render(env)
    for word in ("卡甲", "遗物甲", "敌甲", "首领甲"):
        assert word in text
    for word in ("痛击", "燃烧之血", "毛绒伏地虫", "墨影幻灵", "BASH", "BURNING_BLOOD", "VANTOM_BOSS"):
        assert word not in text


def test_json_current_map_does_not_reveal_unknown_room_contents():
    env = SpireEnv().reset(0)
    state = JsonRenderer().observe(env)
    assert any(n.kind == "Unknown" for n in public_map_from_env(env).nodes.values())
    assert "?" in json.dumps(state["地图"]["原生路线"], ensure_ascii=False)
    assert "可达路线" not in state["地图"]
    assert "房间计数" in state["地图"]["路线候选"][0]
    assert "节点" not in state["当前决策"]  # 地图统一在根层，不因 phase 改变可见性。


def test_json_pending_choice_preserves_instance_and_hides_pile_index():
    cs = first_combat().combat_state()
    assert cs is not None
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    cs.open_injected_choice("discard_from_hand", [{"id": hand[0]["id"], "pile": "hand", "index": 0}], 1, 1)
    pending = JsonRenderer().observe_combat(cs)["待选择"]
    assert pending["用途"] == "弃掉手牌"
    assert pending["选项"][0]["费用"] == hand[0]["cost_override"]
    assert "费用依据" not in pending["选项"][0]
    assert "pile" not in json.dumps(pending)
    assert "id" not in json.dumps(pending)


def test_observation_omits_redundant_and_debug_fields():
    state = JsonRenderer().observe(effect_scenario())
    assert "意图伤害说明" not in state
    assert "已核验" not in state["地图"]["本幕最终Boss"][0]
    assert "说明" not in state["玩家"]
    for field in ("增益", "减益", "其他状态", "遗物", "药水"):
        for item in state["玩家"].get(field, []):
            assert "类型" not in item
            assert "显示数值" not in item and "图标数值" not in item
    for enemy in state["敌人"]:
        assert "类型" not in enemy
        for item in enemy["增益"] + enemy["减益"]:
            assert "类型" not in item
    assert all("类型" in c and "费用依据" not in c for c in state["手牌"])
    assert all("各目标每击伤害" not in c for c in state["手牌"] if c["类型"] == "技能")


def test_display_value_kept_only_when_it_differs_from_stacks():
    raw = sts2_rs.state_to_dict(first_combat().combat_state())
    raw["player"]["powers"] = [{"name": "STRENGTH", "amount": 2, "counter": 0},
                                {"name": "ORBIT", "amount": 1, "counter": 2}]
    cs = sts2_rs.state_from_dict(raw)
    effects = JsonRenderer().observe_combat(cs)["玩家"]["增益"]
    strength = next(p for p in effects if p["名称"] == "力量")
    orbit = next(p for p in effects if p["名称"] == "环绕轨道")
    assert "图标数值" not in strength
    assert orbit["层数"] == 1 and orbit["图标数值"] == 2


def test_total_damage_unknown_is_not_zero_and_not_null(monkeypatch):
    cs = first_combat().combat_state()
    raw = sts2_rs.state_to_dict(cs)

    class Untrusted:
        game_version = cs.game_version
        intent_damage_known = False
        card_damage_preview = cs.card_damage_preview
        card_block_preview = cs.card_block_preview
        pending_choice = cs.pending_choice
        telegraph = cs.telegraph

    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: raw)
    state = JsonRenderer().observe_combat(Untrusted())
    assert state["总意图伤害（未扣格挡）"] == "未知"
    assert "意图伤害说明" not in state


def test_known_nonattack_intent_is_numeric_zero_not_unknown():
    env = first_combat()
    env.step(next(a for a in env.legal_actions() if a["action"] == "end_turn"))
    state = JsonRenderer().observe(env)
    assert type(state["总意图伤害（未扣格挡）"]) is int
    assert state["总意图伤害（未扣格挡）"] == 0


def test_current_room_is_not_invented_before_first_move():
    state = JsonRenderer().observe(SpireEnv().reset(0, neow_start=False))
    assert state["当前房间"] == {"位置": None, "类型": "未进入房间"}
    assert state["地图"]["原生路线"]
    assert state["地图"]["路线候选"] == []


def test_combat_plan_only_and_reward_reachable_graph_matches_public_edges():
    from sim.routes import demo_route
    env = finish_neow(SpireEnv().reset(0))
    env.set_route_plan(demo_route(env, env.visible_map()))
    env.step(env.legal_actions()[0])
    r = JsonRenderer()
    combat = r.observe(env)
    assert "可达路线" not in combat["地图"]
    assert "先古(3,0)（涅奥）" in combat["当前计划路线"]
    assert f"{combat['当前房间']['位置']}（当前位置）" in combat["当前计划路线"]
    assert "首领(3,16)（墨影幻灵）" in combat["当前计划路线"]
    teacher = Teacher(seed=0, sims=30, boss_sims=50)
    while env.in_combat:
        teacher.step(env)
    state = r.observe(env)
    native = {(n["col"], n["row"]): {tuple(c) for c in n["children"]} for n in env.rm.act_map()}
    here = env.rm.map_coord()
    reached, pending = {here}, [here]
    while pending:
        for child in native[pending.pop()]:
            if child not in reached:
                reached.add(child)
                pending.append(child)
    assert state["地图"]["原生路线"] and "可达路线" not in state["地图"]
    nodes = public_map_from_env(env).nodes
    assert set(nodes) == reached
    assert (3, 0) not in nodes  # 历史在计划摘要中，路线图只留当前及之后可达节点。
    for coord, node in nodes.items():
        assert set(node.children) == native[coord] & reached
    assert nodes[here].current


def test_winged_boots_keeps_future_branches_until_actual_charges_exhausted():
    env = SpireEnv().reset(0, neow_start=False)  # 明确的飞鞋诊断夹具。
    env.rm.force_add_relic("WINGED_BOOTS")
    def place():
        env.rm.debug_place_on_map(act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1)
    place()
    renderer = JsonRenderer()
    state = renderer.observe(env)
    assert state["地图"]["飞鞋剩余次数"] == 3
    coords = set(public_map_from_env(env).nodes)
    assert state["地图"]["路线候选"]
    assert all("飞行次数范围" in c for c in state["地图"]["路线候选"])
    assert coords == {(0, 1)} | {(n["col"], n["row"]) for n in env.rm.act_map() if n["row"] > 1}
    for _ in range(3):
        here = next(n for n in env.rm.act_map() if (n["col"], n["row"]) == (0, 1))
        children = {c for c, _ in here["children"]}
        env.step(next(a for a in env.legal_actions() if a["action"] == "move" and a["col"] not in children))
        place()
    assert env.flight_charges_left == 0
    exhausted = renderer.observe(env)
    assert exhausted["地图"]["飞鞋剩余次数"] == 0
    pruned = set(public_map_from_env(env).nodes)
    assert all("飞行次数范围" not in c for c in exhausted["地图"]["路线候选"])
    assert pruned < coords
    assert "后续未规划" in exhausted["当前计划路线"]  # 渲染器没有擅自做战略决策。


def test_mummified_hand_current_cost_and_conditional_basis():
    before, after = mummified_hand_scenario()
    r = JsonRenderer()
    old = {c["名称"]: c for c in r.observe(before)["手牌"]}
    current = {c["名称"]: c for c in r.observe(after)["手牌"]}
    assert old["痛击"]["费用"] == 2 and "费用依据" not in old["痛击"]
    assert current["痛击"]["费用"] == 0
    assert current["痛击"]["费用依据"] == "牌面费用为2"
    assert sum("费用依据" in c for c in current.values()) == 1
    for name in current.keys() - {"痛击"}:
        assert current[name]["费用"] == old[name]["费用"]
    # 次回合临时减费消失，不把一次效果写成永久减费。
    twin = after.clone()
    twin.step(next(a for a in twin.legal_actions() if a["action"] == "end_turn"))
    restored = next(c for c in r.observe(twin)["手牌"] if c["名称"] == "痛击")
    assert restored["费用"] == 2 and "费用依据" not in restored
    assert r.observe(before)["手牌"] == list(old.values())  # 后续状态不影响此前快照。


def test_upgraded_printed_cost_does_not_create_fake_discount():
    from sim.observation import ObservationBuilder
    builder = ObservationBuilder()
    upgraded = builder._translate(builder._card({"id": "BODY_SLAM", "upgraded": True, "cost_override": 0}, in_combat=True))
    assert upgraded["费用"] == 0 and "费用依据" not in upgraded
    uncertain = builder._translate(builder._card({"id": "BASH"}, in_combat=True))
    assert uncertain["费用"] == "未知" and "费用依据" not in uncertain


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("page", ["map_choice", "event", "rest_site", "shop", "card_reward", "boss_relic"])
def test_strategic_deck_groups_identical_faces_with_original_indices(lang, page):
    env = SpireEnv().reset(42, neow_start=False)  # 独立页面夹具，不跑整局。
    assert env.rm is not None
    env.rm.debug_set_master_deck(["StrikeIronclad", "DefendIronclad", "StrikeIronclad", "Bash", "DefendIronclad"])
    if page == "event":
        env.rm.debug_enter_event("AbyssalBaths")
    elif page == "rest_site":
        env.rm.debug_enter_rest_site()
    elif page == "shop":
        env.rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 75, "removal_used": False})
    elif page == "card_reward":
        env.rm.debug_open_card_offer(["Bash", "Bash"])
    elif page == "boss_relic":
        env.rm.debug_open_boss_relic(["BurningBlood", "Anchor"])
    before = env.rm.master_deck_detailed()
    state = JsonRenderer(lang).observe(env)
    deck = state["牌组" if lang == "zhs" else "deck"]
    index, count = ("编号", "数量") if lang == "zhs" else ("index", "count")
    assert [card[index] for card in deck] == [[0, 2], [1, 4], 3]
    assert [card.get(count) for card in deck] == [2, 2, None]
    assert count not in deck[2]
    assert env.rm.master_deck_detailed() == before
    if lang == "zhs":
        _assert_deck_grouping(state, env)
    if page == "card_reward":
        decision = state["当前决策" if lang == "zhs" else "decision"]
        action_number = "动作" if lang == "zhs" else "action_number"
        assert [card[action_number] for card in decision["选项" if lang == "zhs" else "options"]] == [1, 2]
        assert all(index not in card for card in decision["选项" if lang == "zhs" else "options"])


@pytest.mark.parametrize("field,value", [
    ("name", "另一张牌"), ("upgraded", True), ("type", "技能"), ("rarity", "稀有"),
    ("cost", 0), ("cost", "1"), ("cost", True), ("cost", 1.0),
    ("description", "附魔：黏糊×2"), ("description", "侵蚀×1"),
    ("keywords", ["固有"]), ("star_cost", 1), ("cost_basis", "牌面费用为2"),
    ("per_target_damage", [{"target": 0, "damage": 1}]),
    ("per_target_damage", [{"target": False, "damage": True}]),
])
def test_deck_group_key_compares_every_rendered_field_and_type(monkeypatch, field, value):
    builder = ObservationBuilder()
    first = {**builder._card({"id": "STRIKE_IRONCLAD"}), "keywords": [],
             "per_target_damage": [{"target": 0, "damage": True}]}
    second = {**copy.deepcopy(first), field: value}
    faces = iter([first, second, copy.deepcopy(first)])
    monkeypatch.setattr(builder, "_card", lambda _: next(faces))
    result = builder._deck([{}, {}, {}])
    assert [card["index"] for card in result] == [[0, 2], 1]
    assert result[0]["count"] == 2 and "count" not in result[1]


@pytest.mark.parametrize("change", [
    {"upgraded": True}, {"cost_override": 0}, {"flags": ["retain"]},
    {"enchantment": "GOOPY", "enchantment_amount": 1},
    {"enchantment": "GOOPY", "enchantment_amount": 2},
    {"affliction": "BOUND", "affliction_stacks": 1},
    {"affliction_applied_exhaust": True}, {"base_replay_count": 1},
])
def test_deck_groups_only_after_actual_card_rendering(change):
    builder = ObservationBuilder()
    original = {"id": "STRIKE_IRONCLAD"}
    result = builder._deck([original, {**original, **change}, original])
    assert [card["index"] for card in result] == [[0, 2], 1]
    assert result[0]["count"] == 2


def test_deck_group_key_ignores_hidden_ids_but_keeps_missing_visible_fields(monkeypatch):
    builder = ObservationBuilder()
    # 不同内部 ID 若公开牌面一致就合并；实例 uid 等隐藏属性不参与 key。
    result = builder._deck([{"id": "StrikeIronclad", "uid": "甲"},
                            {"id": "STRIKE_IRONCLAD", "uid": "乙"}])
    assert result[0]["index"] == [0, 1] and result[0]["count"] == 2
    visible = builder._card({"id": "STRIKE_IRONCLAD"})
    monkeypatch.setattr(builder, "_card", lambda _: copy.deepcopy(visible))
    same_face = builder._deck([{"id": "甲", "uid": 1}, {"id": "乙", "uid": 2}])
    assert same_face[0]["index"] == [0, 1] and same_face[0]["count"] == 2
    faces = iter([visible, {**visible, "star_cost": None}])
    monkeypatch.setattr(builder, "_card", lambda _: next(faces))
    assert [card["index"] for card in builder._deck([{}, {}])] == [0, 1]


def test_identical_combat_hand_and_pending_options_remain_individual():
    env = SpireEnv().reset(42, neow_start=False)
    assert env.rm is not None
    env.rm.debug_set_master_deck(["StrikeIronclad"] * 5)
    env.step(env.legal_actions()[0])
    cs = env.combat_state()
    assert cs is not None
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    cs.open_injected_choice("discard_from_hand", [
        {"id": card["id"], "pile": "hand", "index": i} for i, card in enumerate(hand)
    ], 1, 1)
    state = JsonRenderer().observe_combat(cs)
    assert len(state["手牌"]) == len(hand) == 5
    assert [card["编号"] for card in state["手牌"]] == list(range(5))
    assert [card["编号"] for card in state["待选择"]["选项"]] == list(range(5))
    assert all("数量" not in card for card in state["手牌"] + state["待选择"]["选项"])
    _assert_deck_grouping(state, env)


def test_stable_full_map_and_order_do_not_change_under_hidden_world_sampling(monkeypatch):
    env = first_combat("Ironclad", 2001)
    assert env.rm is not None
    cs = env.combat_state()
    assert cs is not None
    renderer = JsonRenderer()
    before = env.rm.rng_counters()
    expected = renderer.observe(env, stable_order=True, stable_map=True)
    for seed in (1, 99):
        world = cs.sample_world(seed)
        monkeypatch.setattr(env, "combat_state", lambda world=world: world)
        assert renderer.observe(env, stable_order=True, stable_map=True) == expected
    assert env.rm.rng_counters() == before
    assert "原生路线" in expected["地图"] and "路线候选" in expected["地图变化"]
    assert all(type(card["编号"]) is int and "数量" not in card for card in expected["手牌"])


def test_json_tokenizer_budget_and_version_checks():
    env = first_combat()
    with pytest.raises(RenderTooLong):
        JsonRenderer(token_count=lambda _: 1501).render(env)
    with pytest.raises(RuntimeError, match="reset"):
        JsonRenderer().observe(SpireEnv())
    old = SpireEnv().reset(0, game_version="v0.107.1")
    with pytest.raises(ValueError, match="v0.111.0"):
        JsonRenderer().render(old)
