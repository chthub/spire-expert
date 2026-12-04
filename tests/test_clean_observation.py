"""模型观察无开发状态；休息／锻造取真实确定值，保留只读与 NOSL。"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import yaml

from sim.actions import prepare_actions
from sim.env import SpireEnv
from sim.json_render import JsonRenderer
from sim.observation import ObservationBuilder
from sim.render import Renderer
from sim.render_audit import capture_fallbacks
from sim.strategic import _rest_values

CHARACTERS = ("Ironclad", "Silent", "Regent", "Necrobinder", "Defect")
FORBIDDEN = ("未核验", "未校验", "尚未", "unverified")


def assert_clean(value):
    text = json.dumps(value, ensure_ascii=False).lower()
    assert not any(word in text for word in FORBIDDEN), text
    assert "cost_kind" not in text and "核验提示" not in text
    assert "{Heal}" not in text and "{Count}" not in text and "{ExtraText}" not in text


def public_state(env):
    """连同 RNG 作开发侧只读断言；这些字段不送入模型观察。"""
    rm = env.rm
    assert rm is not None
    return copy.deepcopy((
        rm.current_hp, rm.max_hp, rm.gold, rm.phase(), rm.rng_counters(),
        rm.master_deck_detailed(), rm.master_deck_enchantments(), rm.relics(),
        rm.potions(), env.legal_actions(), env.route_plan, env.route_group,
        env._observed_visits, env._ancient_entries,
    ))


@pytest.mark.parametrize("hp", [10, 78, 80])
@pytest.mark.parametrize("relics,expected", [
    ((), (24, 2, 0)),
    (("REGAL_PILLOW",), (39, 2, 0)),
    (("BIG_HAT",), (24, 2, 0)),
    (("STONE_HUMIDIFIER",), (29, 7, 5)),
    (("REGAL_PILLOW", "BIG_HAT", "STONE_HUMIDIFIER", "DREAM_CATCHER", "TINY_MAILBOX"), (44, 7, 5)),
])
@pytest.mark.parametrize("mode", ["agent", "parity"])
def test_rest_actual_hp_includes_hooks_clamp_and_keeps_original_rng(hp, relics, expected, mode):
    env = SpireEnv().reset(42, mode=mode, neow_start=False)
    assert env.rm is not None
    for relic in relics:
        env.rm.force_add_relic(relic)
    env.rm.set_player(hp=hp, max_hp=80)
    env.rm.debug_enter_rest_site()
    before = public_state(env)
    # 绑定无只读 compute_rest_site_heal_amount；来源记录只留开发侧。
    with capture_fallbacks() as audit:
        actual, targets = _rest_values(env, 0, "HEAL")
    assert actual == expected[(10, 78, 80).index(hp)] and targets is None
    assert {row["category"] for row in audit} == {"rest_heal_clone"}
    state = JsonRenderer().observe(env)
    menu = prepare_actions(env)
    assert any(f"休息后生命增加{actual}点" in label for label in menu.labels)
    assert "页面说明" not in state.get("当前决策", {})
    assert_clean(state)
    assert public_state(env) == before
    # 原局后续真正执行仍得到同值；额外奖励只在执行后进入原局。
    env.step({"action": "rest_option", "idx": 0})
    assert env.rm.current_hp - before[0] == actual


def test_rest_clone_reads_only_resulting_public_hp(monkeypatch):
    env = SpireEnv().reset(42, neow_start=False)
    assert env.rm is not None
    env.rm.force_add_relic("DREAM_CATCHER")
    env.rm.force_add_relic("TINY_MAILBOX")
    env.rm.set_player(hp=10)
    env.rm.debug_enter_rest_site()
    clone = env.clone()
    assert clone.rm is not None
    clone_rm = clone.rm
    reads = []

    class OnlyHP:
        def __getattr__(self, name):
            reads.append(name)
            assert name == "current_hp", f"休息预览读取未来结果：{name}"
            return clone_rm.current_hp

    # step 在真实 clone 上执行，观察侧只持有公开生命接口。
    monkeypatch.setattr(env, "clone", lambda: SimpleNamespace(rm=OnlyHP(), step=clone.step))
    assert _rest_values(env, 0, "HEAL") == (24, None)
    assert reads == ["current_hp"]
    assert env.rm.current_hp == 10


@pytest.mark.parametrize("mode", ["agent", "parity"])
@pytest.mark.parametrize("targets", [0, 1, 3])
def test_smith_actual_count_is_not_number_of_candidates(mode, targets):
    env = SpireEnv().reset(42, mode=mode, neow_start=False)
    assert env.rm is not None
    env.rm.debug_set_master_deck(["Injury"] + ["StrikeIronclad"] * targets)
    env.rm.debug_enter_rest_site()
    before = public_state(env)
    with capture_fallbacks() as audit:
        state = JsonRenderer().observe(env)
    if targets:
        smith = next(label for label in prepare_actions(env).labels if "锻造" in label)
    else:
        smith = state["当前决策"]["不可选选项"][0]["效果说明"]
    assert "页面说明" not in state.get("当前决策", {})
    count = min(1, targets)
    assert f"本次升级{count}张牌；可升级目标有{targets}张" in smith
    assert ("不可选" in smith) == (targets == 0)
    assert public_state(env) == before
    assert_clean(state)
    assert any(row["category"] == "smith_count_clone" for row in audit) == bool(targets)
    if targets:
        env.step({"action": "rest_option", "idx": 1})
        if targets == 1:
            assert env.rm.master_deck_detailed()[1][1] is True
            assert not any(a["action"] == "smith_card" for a in env.legal_actions())
        else:
            assert len(env.rm.smith_options()) == targets
            assert all(not upgraded for _, upgraded in env.rm.master_deck_detailed())


def open_page(env, page):
    rm = env.rm
    assert rm is not None
    if page == "map":
        # 显式地图夹具拥有当前位置；跳过 Neow 的 reset 本身没有移动起点。
        rm.debug_place_on_map(act=1, col=3, row=0, visited=[(3, 0)], act_floor=0, total_floor=0)
    elif page == "event":
        rm.debug_enter_event("AbyssalBaths")
    elif page == "reward":
        rm.debug_open_card_offer(["Bash", {"id": "Anger", "upgraded": True}])
    elif page == "shop":
        rm.debug_open_shop({
            "cards": [{"id": "Bash", "price": 20, "available": True}],
            "relics": [{"id": "Anchor", "price": 80, "available": True}],
            "potions": [{"id": "FirePotion", "price": 30, "available": True}],
            "removal_cost": 75, "removal_used": False,
        })
    elif page in {"rest", "selection"}:
        rm.debug_enter_rest_site()
        if page == "selection":
            env.step({"action": "rest_option", "idx": 1})
    elif page == "combat":
        env.step(env.legal_actions()[0])
    elif page == "runover":
        # 只覆盖运行结束页；无需实际打完整局。
        class RunOver:
            def __getattr__(self, name):
                if name == "phase":
                    return lambda: "run_over"
                if name == "available_actions":
                    return list
                if name == "player_won":
                    return False
                return getattr(rm, name)
        env.rm = RunOver()


@pytest.mark.parametrize("character", CHARACTERS)
@pytest.mark.parametrize("mode", ["agent", "parity"])
@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("page", ["map", "event", "reward", "shop", "rest", "selection", "combat", "runover"])
def test_clean_snapshot_all_characters_modes_layouts_and_both_formats(character, mode, layout, page):
    env = SpireEnv().reset(42, character, mode=mode, neow_start=False)
    assert env.rm is not None
    # 使用同一可升级测试牌组，避免角色初始牌池差异遮蔽选牌页测试。
    env.rm.debug_set_master_deck(["StrikeIronclad", "DefendIronclad", "StrikeIronclad", "Bash", "Injury"])
    open_page(env, page)
    before = public_state(env)
    for lang in ("zhs", "eng"):
        builder = ObservationBuilder(lang)
        with capture_fallbacks() as audit:
            snapshot = builder.observe(env, map_layout=layout, stable_order=True, stable_map=True)
        encoded = json.loads(JsonRenderer(lang).render(env, map_layout=layout, stable_order=True, stable_map=True))
        plain = yaml.safe_load(Renderer(lang).render(env, map_layout=layout, stable_order=True, stable_map=True))
        assert json.dumps(encoded, ensure_ascii=False) == json.dumps(plain, ensure_ascii=False)
        assert snapshot == encoded
        assert_clean(snapshot)
        assert "rest_heal_clone" not in json.dumps(snapshot, ensure_ascii=False)
        assert all(set(row) == {"category", "entity", "detail"} for row in audit)
        if lang == "zhs" and not env.in_combat and env.legal_actions():
            menu = prepare_actions(env, map_layout=layout)
            for fmt in ("json", "text"):
                assert_clean(menu.prompt(format=fmt))
    assert public_state(env) == before


@pytest.mark.parametrize("mode", ["agent", "parity"])
def test_master_upgrade_preview_static_fallback_is_developer_only(mode):
    from sim.display_context import DisplayContext
    from sim.strategic import strategy_lines

    env = SpireEnv().reset(42, mode=mode, neow_start=False)
    assert env.rm is not None
    env.rm.debug_queue_deck_upgrades(1)
    with capture_fallbacks() as audit:
        snapshot = ObservationBuilder().observe(env)
        legacy = strategy_lines(env, DisplayContext())
    assert_clean(snapshot)
    assert_clean(legacy)
    assert "说明" not in snapshot["当前决策"]
    if mode == "agent":
        assert any(row["category"] == "upgrade_preview_static" for row in audit)
        assert "升级变化" in snapshot["当前决策"]["目标牌组"][0]


def test_combat_selection_purpose_fallback_is_clean():
    env = SpireEnv().reset(42, neow_start=False)
    env.step(env.legal_actions()[0])
    cs = env.combat_state()
    assert cs is not None
    cs.open_injected_choice("make_free_in_hand", [{"id": "BASH"}], 1, 1)
    result = ObservationBuilder().observe_combat(cs)
    assert result["待选择"]["用途"] == "选择卡牌"
    assert_clean(result)


def test_card_internal_cost_kind_does_not_leak_or_invent_current_cost(monkeypatch):
    builder = ObservationBuilder()
    card = builder.text.card_data({"id": "BASH"})
    monkeypatch.setattr(builder.text, "card_data", lambda *args, **kwargs: {**card, "cost_kind": "unverified", "cost": None})
    actual = builder._card({"id": "BASH"}, in_combat=True)
    assert actual["cost"] == "未知"
    assert "cost_basis" not in actual and "cost_kind" not in actual
    assert_clean(actual)
