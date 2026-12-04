"""JSON 与层级纯文本必须是同一状态的无损展示，而不是两种观察空间。"""
import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from sim.actions import prepare_actions
from sim.env import CHARACTERS, SpireEnv, Teacher
from sim.json_render import JsonRenderer, format_json
from sim.json_samples import (
    _assert_deck_grouping,
    effect_scenario,
    mummified_hand_scenario,
)
from sim.map_view import load_public_map
from sim.observation import ObservationBuilder
from sim.render import Renderer, format_text
from sim.route_text import split_route_scalar


def identical(left, right):
    """连类型也要一致，避免 Python 的 True == 1 掩盖格式转换错误。"""
    assert type(left) is type(right)
    if isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            identical(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            identical(a, b)
    else:
        assert left == right


def check_snapshot(state):
    def no_coordinate_fields(value):
        if isinstance(value, dict):
            assert not {"列", "行", "column", "row"}.intersection(value)
            for child in value.values():
                no_coordinate_fields(child)
        elif isinstance(value, list):
            for child in value:
                no_coordinate_fields(child)

    no_coordinate_fields(state)
    zh = "当前房间" in state
    room = state.get("当前房间" if zh else "current_room")
    if room is not None:
        position = room["位置" if zh else "position"]
        if position is not None:
            assert re.fullmatch(r"(?:先古|首领|[战精火店宝?])\(\d+,\d+\)", position)
            assert position in state["当前计划路线" if zh else "planned_route"]
        for boss in state["地图" if zh else "map"]["本幕最终Boss" if zh else "bosses"]:
            position = boss.get("位置" if zh else "position")
            assert position is None or re.fullmatch(r"首领\(\d+,\d+\)", position)
    for key in ("当前决策", "decision"):
        assert key not in state or state[key]
    before = copy.deepcopy(state)
    rendered = format_text(state)
    assert all(token.style not in {"|", ">"} for token in yaml.scan(rendered) if isinstance(token, yaml.ScalarToken))
    identical(yaml.safe_load(rendered), state)
    identical(json.loads(format_json(state)), state)
    identical(state, before)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("character", CHARACTERS)
def test_full_combat_both_formats_equal_same_observation(lang, character):
    env = SpireEnv().reset(5, character, neow_start=False)  # 本测试只比较首战两种排版。
    env.step(env.legal_actions()[0])
    text, json_renderer = Renderer(lang), JsonRenderer(lang)
    state = text.observe(env)
    identical(state, json_renderer.observe(env))
    identical(yaml.safe_load(text.render(env)), json.loads(json_renderer.render(env)))
    check_snapshot(state)
    assert JsonRenderer.observe is Renderer.observe
    assert JsonRenderer.observe_combat is Renderer.observe_combat


def test_nonempty_effects_rarity_and_boss_neither_format_can_omit():
    env = effect_scenario()
    state = Renderer().observe(env)
    assert state["玩家"]["增益"] and state["玩家"]["减益"]
    assert state["敌人"][0]["增益"] and state["敌人"][0]["减益"]
    assert all("稀有度" in c for c in state["手牌"])
    assert state["地图"]["本幕最终Boss"][0]["名称"] == "墨影幻灵"
    check_snapshot(state)
    identical(yaml.safe_load(Renderer().render(env)), json.loads(JsonRenderer().render(env)))


def test_strategy_pages_equivalent_including_compatibility_templates():
    env = SpireEnv().reset(0)
    teacher = Teacher(seed=0, sims=80, boss_sims=120)
    wanted = {"map_choice", "card_reward", "event", "rest_site", "shop"}
    checked = set()
    for _ in range(1500):
        if env.is_over:
            break
        if env.phase in wanted - checked:
            state = Renderer().observe(env)
            check_snapshot(state)
            identical(yaml.safe_load(Renderer().render(env)), json.loads(JsonRenderer().render(env)))
            checked.add(env.phase)
        if checked == wanted:
            break
        teacher.step(env)
    assert checked == wanted


def test_renamed_same_snapshot_preserves_types_zeros_and_all_fields():
    env = effect_scenario()
    names = {"BASH": "1", "INFLAME": "null", "STRIKE_IRONCLAD": "false", "VANTOM_BOSS": "首领甲"}
    text, json_renderer = Renderer(names=names), JsonRenderer(names=names)
    identical(yaml.safe_load(text.render(env)), json.loads(json_renderer.render(env)))
    check_snapshot({"零": 0, "负数": -2, "小数": 1.0, "空值": None, "布尔": False,
                    "字符串": ["1", "null", "false", "X", "a: b", "多行\n文字"], "空列表": [], "空对象": {}})


def test_mummified_hand_before_after_pair_keeps_zero_and_cost_basis():
    for env in mummified_hand_scenario():
        state = Renderer().observe(env)
        check_snapshot(state)
        identical(yaml.safe_load(Renderer().render(env)), json.loads(JsonRenderer().render(env)))
        assert state["当前房间"]["位置"]
        assert "当前位置" in state["当前计划路线"]
        assert "可达路线" not in state["地图"]


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("flights", [0, 3])
def test_compact_map_is_same_typed_snapshot_in_json_and_text(lang, flights):
    env = SpireEnv().reset(23)
    assert env.rm is not None
    if flights:
        env.rm.force_add_relic("WINGED_BOOTS")
    names = {"OVERGROWTH": "甲地图", "VANTOM_BOSS": "甲首领"}
    text, json_renderer = Renderer(lang, names=names), JsonRenderer(lang, names=names)
    state = text.observe(env)
    check_snapshot(state)
    identical(state, json_renderer.observe(env))
    identical(yaml.safe_load(text.render(env)), json.loads(json_renderer.render(env)))
    raw = state["地图" if lang == "zhs" else "map"]
    assert ("可达路线" if lang == "zhs" else "reachable_nodes") not in raw
    assert raw["原生路线" if lang == "zhs" else "native_routes"]
    assert len(raw["路线候选" if lang == "zhs" else "route_candidates"]) == 10


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_actual_map_lines_and_canonical_candidate_definitions_are_plain(lang):
    env = SpireEnv().reset(0, mode="agent")
    renderer = Renderer(lang)
    state = renderer.observe(env, stable_order=True, stable_map=True)
    rendered = format_text(state)
    identical(yaml.safe_load(rendered), json.loads(format_json(state)))
    map_key, native_key, lines_key = (
        ("地图", "原生路线", "表达式行") if lang == "zhs" else ("map", "native_routes", "lines")
    )
    sections = state[map_key][native_key]
    assert len(sections) == 2
    for section in sections:
        for line in section[lines_key]:
            assert f"- {line}\n" in rendered  # 前后半程都逐项 plain，坐标逗号无须引号。
    changes, candidates, expression = (
        ("地图变化", "路线候选", "表达式") if lang == "zhs" else ("map_changes", "route_candidates", "expression")
    )
    continued = [c[expression] for c in state[changes][candidates] if len(split_route_scalar(c[expression])) > 1]
    assert continued
    assert f"{expression}:\n" in rendered
    for value in continued:
        assert "\n" not in value
        assert " ".join(split_route_scalar(value)) == value
        assert all(f"{line}\n" in rendered for line in split_route_scalar(value))
    assert "\n\n" not in rendered and "\\n" not in rendered
    assert all(token.style not in {"'", '"', "|", ">"} for token in yaml.scan(rendered) if isinstance(token, yaml.ScalarToken))


@pytest.mark.parametrize("mode,neow_steps", [("agent", 0), ("agent", 1), ("parity", 0), ("parity", 1), ("parity", 2)])
@pytest.mark.parametrize("map_layout", ["full", "brief"])
def test_actual_action_menu_root_json_and_yaml_are_ordered_typed_equal(neow_steps, map_layout, mode):
    env = SpireEnv().reset(0, mode=mode)
    # 只覆盖真实战略页；agent 直接领取，parity 还保留遗物奖励确认页。
    for _ in range(neow_steps):
        env.step(env.legal_actions()[0])
    menu = prepare_actions(env, map_layout=map_layout)
    before = copy.deepcopy(menu.snapshot)
    text_rules, text_body = menu.prompt(format="text").split("\n", 1)
    json_rules, json_body = menu.prompt(format="json").split("\n", 1)
    assert text_rules == json_rules
    identical(yaml.safe_load(text_body), json.loads(json_body))
    assert all(token.style not in {"'", '"', "|", ">"} for token in yaml.scan(text_body) if isinstance(token, yaml.ScalarToken))
    identical(yaml.safe_load(text_body), menu.payload())
    identical(menu.snapshot, before)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_grouped_deck_both_formats_keep_all_indices_counts_and_visible_faces(lang):
    env = SpireEnv().reset(42, neow_start=False)  # 独立牌组／页面夹具。
    assert env.rm is not None
    env.rm.debug_set_master_deck([
        "StrikeIronclad", "DefendIronclad", "StrikeIronclad",
        {"id": "StrikeIronclad", "upgraded": True},
        {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 2},
        "Bash", "DefendIronclad",
    ])
    env.rm.debug_enter_rest_site()
    names = {"STRIKE_IRONCLAD": "false", "DEFEND_IRONCLAD": "1", "BASH": "null"}
    text, json_renderer = Renderer(lang, names=names), JsonRenderer(lang, names=names)
    state = text.observe(env)
    check_snapshot(state)
    identical(state, json_renderer.observe(env))
    identical(yaml.safe_load(text.render(env)), json.loads(json_renderer.render(env)))
    deck = state["牌组" if lang == "zhs" else "deck"]
    index, count = ("编号", "数量") if lang == "zhs" else ("index", "count")
    assert [card[index] for card in deck] == [[0, 2], [1, 6], 3, 4, 5]
    rendered = text.render(env)
    assert f"{index}: [0, 2]" in rendered
    assert f"{index}: [1, 6]" in rendered
    assert [card.get(count) for card in deck] == [2, 2, None, None, None]
    assert all(type(i) is int for card in deck for i in (card[index] if isinstance(card[index], list) else [card[index]]))
    assert all(type(card[count]) is int for card in deck if count in card)


def test_sample_generation_deck_assertions_validate_current_snapshot_without_writing_files():
    env = SpireEnv().reset(42, neow_start=False)
    assert env.rm is not None
    env.rm.debug_set_master_deck(["StrikeIronclad", "Bash", "StrikeIronclad"])
    state = JsonRenderer().observe(env)
    _assert_deck_grouping(state, env)
    bad = copy.deepcopy(state)
    bad["牌组"][0]["数量"] = 3
    with pytest.raises(AssertionError):
        _assert_deck_grouping(bad, env)
    bad = copy.deepcopy(state)
    bad["牌组"][0]["编号"] = [0, 1]
    with pytest.raises(AssertionError):
        _assert_deck_grouping(bad, env)
    bad = copy.deepcopy(state)
    bad["牌组"][0]["费用"] = True
    with pytest.raises(AssertionError):
        _assert_deck_grouping(bad, env)


def test_seven_stored_preview_pairs_are_typed_equal_and_sidecars_are_separate():
    directory = Path(__file__).resolve().parents[1] / "log/JSON预览"
    samples = sorted(path for path in directory.glob("*.json") if not path.name.endswith(".map.json"))
    assert len(samples) == 7
    for path in samples:
        state = json.loads(path.read_text(encoding="utf-8"))
        identical(yaml.safe_load(path.with_suffix(".txt").read_text(encoding="utf-8")), state)
        assert "可达路线" not in state["地图"]
        if "原生路线" in state["地图"]:
            assert load_public_map(path).nodes
            assert "已选路线组" in state["当前计划路线"]
            if path.name.startswith("07_"):
                assert len(state["地图"]["路线候选"]) == 10
        else:
            assert "路线候选" not in state["地图"]


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("stable_map", [False, True])
def test_stable_order_is_shared_by_json_text_and_preserves_all_fields(lang, stable_map):
    env = SpireEnv().reset(23)
    text, json_renderer = Renderer(lang), JsonRenderer(lang)
    legacy = text.observe(env, stable_map=stable_map)
    state = text.observe(env, stable_order=True, stable_map=stable_map)
    identical(state, json_renderer.observe(env, stable_order=True, stable_map=stable_map))
    identical(yaml.safe_load(text.render(env, stable_order=True, stable_map=stable_map)),
              json.loads(json_renderer.render(env, stable_order=True, stable_map=stable_map)))
    check_snapshot(state)
    zh = lang == "zhs"
    key = lambda cn, en: cn if zh else en
    restored = copy.deepcopy(state)
    player = restored[key("玩家", "player")]
    player[key("名称", "name")] = restored.pop(key("角色", "character"))
    player[key("遗物", "relics")] = restored.pop(key("遗物", "relics"))
    mapping = restored[key("地图", "map")]
    mapping[key("路线语法", "route_syntax")] = restored.pop(key("路线语法", "route_syntax"))
    mapping.update(restored.pop(key("地图变化", "map_changes")))
    if not stable_map:
        # 稳定顺序模式固定附飞鞋语法；旧模式仅有飞鞋时显示这条规则。
        legacy[key("地图", "map")][key("路线语法", "route_syntax")] = mapping[key("路线语法", "route_syntax")]
    assert json.dumps(restored, sort_keys=True, ensure_ascii=False) == json.dumps(legacy, sort_keys=True, ensure_ascii=False)
    assert list(state)[:8] == [key("路线语法", "route_syntax"), key("游戏版本", "version"),
                              key("角色", "character"), key("进阶", "ascension"),
                              key("地图", "map"), key("遗物", "relics"), key("牌组", "deck"), key("玩家", "player")]


def test_fixed_reordering_keeps_bool_int_float_none_and_nested_values_exactly():
    original = {
        "version": "v", "floor": 0, "phase": "event", "ascension": 0,
        "player": {"name": "1", "hp": 1, "max_hp": 1.0, "gold": True, "relics": [], "potions": [{"slot": False}]},
        "map": {"act_number": 1, "act_name": "false", "bosses": [], "native_routes": [],
                "route_syntax": "固定语法", "route_candidates": [], "flight_charges_left": 0, "warnings": ["null"]},
        "deck": [{"index": [0, 1], "count": 2, "name": "null", "upgraded": False, "cost": None}],
        "decision": {"options": []},
    }
    before = copy.deepcopy(original)
    ordered = ObservationBuilder("eng")._stable_order(original)
    identical(original, before)
    identical(yaml.safe_load(format_text(ordered)), json.loads(format_json(ordered)))
    player = ordered["player"]
    assert type(player["hp"]) is int and type(player["max_hp"]) is float and type(player["gold"]) is bool
    assert player["potions"][0]["slot"] is False
    assert ordered["deck"][0]["cost"] is None
    assert ordered["map_changes"]["warnings"] == ["null"]
    assert ordered["character"] == "1"


def test_standalone_combat_equal_without_invented_map():
    env = effect_scenario()
    cs = env.combat_state()
    text, json_renderer = Renderer(), JsonRenderer()
    identical(yaml.safe_load(text.render_combat(cs)), json.loads(json_renderer.render_combat(cs)))
    assert "地图" not in text.observe_combat(cs)
