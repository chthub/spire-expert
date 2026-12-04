"""compact 布局：名称化牌组／遗物与目标行、计划路线；现有 full／brief 不受影响。"""

from __future__ import annotations

import copy
import io
import json
import re
from pathlib import Path

import pytest

from eval.run_baseline import effective_game, reset_protocol_env
from public_menu import displayed_actions
from sim.actions import execute_auto_step, prepare_actions
from sim.compact_view import (
    SHOW_AMOUNT_ENCHANTMENTS,
    bind_plan_route,
    fallback_plan_route,
    format_plan_line,
    format_plan_route,
    parse_compact_text,
    split_plan_line,
)
from sim.descriptions import Descriptions
from sim.env import SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env
from sim.strategic import _cards

ROOT = Path(__file__).resolve().parents[1]
SCREENS = ["smith", "shop", "remove", "upgrade", "transform", "enchant"]
DECK = [
    "StrikeIronclad",
    "StrikeIronclad",
    {"id": "StrikeIronclad", "upgraded": True},
    {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 1},
    {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 2},
    {"id": "StrikeIronclad", "enchantment": "PERFECT_FIT", "enchantment_amount": 1},
    {"id": "DefendIronclad", "enchantment": "SHARP", "enchantment_amount": 2},
    {"id": "Bash", "upgraded": True, "enchantment": "CLONE", "enchantment_amount": 4},
    "DefendIronclad",
    "Injury",
]


def test_compact_auto_steps_keep_informative_lines_only():
    env = _env("smith")
    redundant = ["按先古页所选计划走首步", "前往 战(0,3)", "按计划走", "按计划走：前往 火(1,4)",
                 "离开", "离开（放弃剩余奖励）", "离开商店", "选择事件选项：继续"]
    informative = ["选择事件选项：付出 5 点生命，获得 45 金币", "获得牌：头槌"]
    steps = [{"步": i, "层数": 3, "说明": note} for i, note in enumerate(redundant + informative, 1)]
    menu = prepare_actions(env, map_layout="compact", auto_steps=steps)
    text = menu.prompt().split("\n", 1)[1]
    assert [line for line in text.splitlines() if line.startswith("  自动:")] == [f"  自动: {x}" for x in informative]
    assert "自动执行步骤" not in text and "步:" not in text and "层数:" not in text
    assert parse_compact_text(text) == json.loads(menu.prompt(format="json").split("\n", 1)[1]) == menu.payload()
    assert "自动" not in prepare_actions(env, map_layout="compact", auto_steps=steps[:len(redundant)]).snapshot
    for layout in ("full", "brief"):
        assert prepare_actions(env, map_layout=layout, auto_steps=steps).snapshot["自动执行步骤"] == steps


def _env(screen: str) -> SpireEnv:
    env = SpireEnv().reset(42, mode="agent", neow_start=False)
    rm = env.rm
    assert rm is not None
    rm.debug_set_master_deck(copy.deepcopy(DECK))
    if screen == "smith":
        rm.debug_enter_rest_site()
        env.step({"action": "rest_option", "idx": 1})
    elif screen == "shop":
        rm.debug_open_shop({"cards": [], "relics": [], "potions": [],
                            "removal_cost": 0, "removal_used": False})
    elif screen == "remove":
        rm.debug_queue_deck_removals(1)
    elif screen == "upgrade":
        rm.debug_queue_deck_upgrades(1)
    elif screen == "transform":
        rm.debug_queue_deck_transforms(1)
    else:
        rm.debug_queue_deck_enchant("GOOPY")
    return env


def _deck(env: SpireEnv) -> list[dict]:
    rm = env.rm
    assert rm is not None
    return _cards(rm.master_deck_detailed(), rm.master_deck_enchantments())


def _changed_card(before: list[dict], after: list[dict], screen: str) -> dict:
    """引擎实际改动的那张牌（执行前的牌面）。"""
    if screen in {"shop", "remove", "transform"}:
        rest = after[:-1] if screen == "transform" else after
        for i, card in enumerate(before):
            if before[:i] + before[i + 1:] == rest:
                return card
        raise AssertionError("找不到被移除／变化的牌")
    changed = [b for b, a in zip(before, after, strict=True) if a != b]
    assert len(changed) == 1
    return changed[0]


def _expected_parts(card: dict) -> tuple[str, bool, str | None]:
    text = Descriptions()
    enchant = None
    if card.get("enchantment"):
        key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(card["enchantment"])).upper()
        enchant = text.name("enchantments", key)
    return text.name("cards", card["id"]), bool(card.get("upgraded")), enchant


def _rows(menu):
    return [row for row in menu.snapshot["当前决策"]["选项"] if "动作" in row]


def _target(row) -> str:
    """目标行的“升级前”部分：升级页面写成“名称 -> 升级后: …”。"""
    return row["说明"].split(" -> ", 1)[0]


@pytest.mark.parametrize("screen", SCREENS)
def test_target_rows_are_distinct_and_each_action_executes_the_named_card(screen):
    menu = prepare_actions(_env(screen), map_layout="compact")
    rows = _rows(menu)
    assert [row["动作"] for row in rows] == list(range(1, len(menu.actions) + 1))
    texts = [row["说明"] for row in rows]
    assert len(texts) == len(set(texts))
    targets = [row for row in rows if menu.actions[row["动作"] - 1]["action"] not in {"leave_shop"}]
    assert len({_target(row) for row in targets}) == len(targets) >= 3
    assert not re.search(r"牌组编号|\"编号\"", json.dumps(menu.payload(), ensure_ascii=False))
    for row in targets:
        env = _env(screen)
        fresh = prepare_actions(env, map_layout="compact")
        assert fresh.payload() == menu.payload() and fresh.actions == menu.actions
        assert menu.labels[row["动作"] - 1].endswith("：" + _target(row))
        before = _deck(env)
        env.step(fresh.actions[row["动作"] - 1])
        card = _changed_card(before, _deck(env), screen)
        name, upgraded, enchant = _expected_parts(card)
        label = re.sub(r"（\d+张中的1张）$", "", _target(row))
        head = name + ("+" if upgraded else "")
        assert label == head or label.startswith(head + "_"), (label, card)
        if enchant is None:
            assert label == head
        else:
            assert label.startswith(f"{head}_{enchant}")
            amount = card["enchantment_amount"]
            shown = f"{head}_{enchant}{amount}"
            assert (label == shown) == (card["enchantment"] in SHOW_AMOUNT_ENCHANTMENTS)
        if screen in {"smith", "upgrade"}:
            after = row["说明"].split(" -> ", 2)[1].split(": ", 1)[0]
            assert after == re.sub(r"^([^_+（]+)", r"\1+", label, count=1)


def test_header_deck_and_upgrade_rows():
    menu = prepare_actions(_env("smith"), map_layout="compact")
    head = menu.snapshot["概要"].split("|")
    assert head[:5] == ["v0.111.0", "铁甲战士", "进阶0", "地图1", "密林"]
    assert head[-1] == ("打击×2, 打击+, 打击_黏糊（附魔层数1）, 打击_黏糊（附魔层数2）, 打击_完美契合, "
                        "防御_锋利2, 痛击+_克隆, 防御, 受伤")
    rows = {_target(row): row["说明"] for row in _rows(menu)}
    assert rows["打击（2张中的1张）"] == "打击（2张中的1张） -> 打击+: 造成6点伤害。 -> 造成9点伤害。"
    assert rows["打击_完美契合"] == "打击_完美契合 -> 打击+_完美契合: 造成6点伤害。 -> 造成9点伤害。"
    text = menu.prompt()
    assert "\n    - 1: 打击（2张中的1张） -> 打击+: " in text and "合法动作" not in text


def test_merged_smith_explains_removed_keyword_without_changing_card_effect():
    env = SpireEnv().reset(32, "Regent", 10, mode="agent")
    env.rm.debug_set_master_deck([{"id": "KnowThyPlace"}, {"id": "DefendRegent"}])
    env.rm.debug_enter_rest_site()
    menu = prepare_actions(env, map_layout="compact")
    row = next(r for r in menu.snapshot["当前决策"]["选项"] if "何人僭越" in r["说明"])
    assert row["说明"] == "锻造：何人僭越 -> 何人僭越+: 关键词消耗 -> 无"
    assert menu.actions[row["动作"] - 1]["action"] == "compact_smith"


def test_auto_step_summary_uses_compact_names():
    env = SpireEnv().reset(42, mode="agent", neow_start=False)
    env.rm.debug_set_master_deck([{"id": "StrikeIronclad", "enchantment": "SWIFT", "enchantment_amount": 1},
                                  {"id": "StrikeIronclad", "enchantment": "SWIFT", "enchantment_amount": 1}])
    env.rm.debug_queue_deck_removals(1)
    menu = prepare_actions(env, map_layout="compact")
    assert len(menu.actions) == 1
    record = execute_auto_step(env, menu, step=3)
    assert record["说明"] == "移除牌：打击_迅速1（2张中的1张）"


def _page(page: str) -> SpireEnv:
    env = finish_neow(SpireEnv().reset(23, mode="agent"))
    rm = env.rm
    assert rm is not None
    if page == "card_reward":
        rm.debug_open_card_offer(["Bash", "Anger"])
    elif page == "rest_site":
        rm.debug_enter_rest_site()
    elif page == "shop":
        rm.debug_open_shop({"cards": [{"id": "Bash", "price": 20, "available": True},
                                      {"id": "Anger", "price": 999, "available": True}],
                            "relics": [{"id": "Anchor", "price": 80, "available": True}],
                            "potions": [{"id": "FirePotion", "price": 30, "available": True}],
                            "removal_cost": 75, "removal_used": False})
    elif page == "event":
        rm.debug_enter_event("AbyssalBaths")
    elif page == "smith":
        rm.debug_enter_rest_site()
        env.step({"action": "rest_option", "idx": 1})
    elif page == "boss_relic":
        rm.debug_open_boss_relic(["BurningBlood", "Anchor"])
    return env


@pytest.mark.parametrize("fmt", ["text", "json"])
@pytest.mark.parametrize("page", ["map_choice", "card_reward", "rest_site", "shop", "event", "smith", "boss_relic"])
def test_compact_builds_all_page_types_without_route_syntax(page, fmt):
    env = _page(page)
    full = prepare_actions(env)
    compact = prepare_actions(env, map_layout="compact")
    if page != "rest_site":
        assert compact.actions == full.actions
    body = compact.prompt(format=fmt).split("\n", 1)[1]
    payload = parse_compact_text(body) if fmt == "text" else json.loads(body)
    assert payload == compact.payload()
    state = compact.snapshot
    head = state["概要"].split("|")
    assert re.fullmatch(r"[^|(]+\(\d+,\d+\)", head[5]) and head[3] == "地图1"
    assert re.fullmatch(r"\d+/\d+\|金币\d+\|药水（0/3）: 无", state["玩家"])
    assert re.fullmatch(r".+\(\d+,\d+\)\|层数\d+", state["当前房间"])
    assert len(displayed_actions(compact.payload())) == len(compact.actions)
    assert "合法动作" not in compact.payload()
    numbered = [row["动作"] for row in state["当前决策"]["选项"] if "动作" in row]
    assert sorted(numbered) == list(range(1, len(compact.actions) + 1))
    assert all(row["说明"] for row in state["当前决策"]["选项"] if "说明" in row)
    assert "路线语法" not in body
    if page == "map_choice":
        assert "地图范围" not in state and "原生路线" not in state
        assert set(state["路线候选（从当前位置可达）"]) == {"前半程", "后半程"}
        assert isinstance(full.snapshot["地图变化"]["路线候选"], list)
        assert compact.rules() == "" and full.rules()
    else:
        assert not {"原生路线", "地图范围", "路线候选", "飞鞋剩余次数"} & set(state)
    assert state["计划路线"] == "尚未制定" and "前方概况" not in state
    assert re.fullmatch(r"战\d+%\|精\d+%\|店\d+%", state["稀有牌概率"])
    if page == "shop":
        text = compact.prompt()
        assert "    卡牌:\n    - 1: 痛击, $20\n    - 愤怒, $999（不可购买）\n" in text
        assert "    移除一张牌, $75:\n" in text and text.rstrip().endswith(": 离开商店")
    if page == "event":
        assert all("：" in row["说明"] for row in state["当前决策"]["选项"])


def test_non_route_page_shows_only_plan_from_current_position():
    env = finish_neow(SpireEnv().reset(23, mode="agent"))
    graph = public_map_from_env(env)
    moves = env.legal_actions()
    route = fallback_plan_route(graph, moves)
    plan = bind_plan_route(graph, 1, route, moves)
    env.step(moves[0])
    plan.advance(tuple(env.rm.map_coord()), env.flight_charges_left, 1)
    env.rm.debug_enter_rest_site()
    menu = prepare_actions(env, map_layout="compact", route_plan=plan)
    state = menu.snapshot
    assert "前方概况" not in state and env.route_group is None
    assert state["计划路线"] == format_plan_route(plan)
    assert "→" in state["计划路线"] and " " not in state["计划路线"]
    body = menu.prompt().split("\n", 1)[1]
    assert parse_compact_text(body)["公开局面"]["计划路线"] == state["计划路线"]


@pytest.mark.parametrize(("seed", "parent", "room", "resolved", "code"), [
    (20, (0, 6), (1, 7), "event", "?事"),
    (26, (0, 2), (0, 3), "monster", "?战"),
])
def test_plan_history_records_engine_room_at_entry(seed, parent, room, resolved, code):
    env = finish_neow(SpireEnv().reset(seed, mode="agent"))
    rm = env.rm
    assert rm is not None
    rm.debug_place_on_map(act=1, col=parent[0], row=parent[1], visited=[parent], act_floor=parent[1], total_floor=parent[1])
    env.step({"action": "move", "col": room[0]})
    assert rm.current_room()["room_type"] == resolved
    assert env.prior_rooms() == ()  # 还没离开；不把当前房间放到竖线左边。
    child = public_map_from_env(env).nodes[room].children[0]
    # 跳过中间的战斗／事件结算，走真实下一步。
    rm.debug_place_on_map(act=1, col=room[0], row=room[1], visited=[room], act_floor=room[1], total_floor=room[1])
    env.step({"action": "move", "col": child[0]})
    assert env.clone().prior_rooms() == ((room, "Unknown", resolved),)
    rm.debug_place_on_map(act=1, col=child[0], row=child[1], visited=[room, child], act_floor=child[1], total_floor=child[1])
    moves = [a for a in env.legal_actions() if a["action"] == "move"]
    graph = public_map_from_env(env)
    plan = bind_plan_route(graph, 1, fallback_plan_route(graph, moves), moves)
    menu = prepare_actions(env, map_layout="compact", route_plan=plan)
    text = parse_compact_text(menu.prompt().split("\n", 1)[1])["公开局面"]["计划路线"]
    walked = f"{code}({room[0]},{room[1]})"
    assert text == f"{walked}→{format_plan_route(plan)}"
    assert split_plan_line(text, menu.snapshot["当前房间"]) == (walked, format_plan_route(plan))
    rm.debug_place_on_map(act=2, col=3, row=0, visited=[], act_floor=0, total_floor=16)
    assert env.prior_rooms() == () and format_plan_line(env, None) == "尚未制定"


def test_plan_history_can_render_unknown_shop_and_treasure(monkeypatch):
    env = SpireEnv()
    monkeypatch.setattr(env, "prior_rooms", lambda: (((2, 5), "Unknown", "shop"), ((4, 6), "Unknown", "treasure")))
    assert format_plan_line(env, None, "火(3,7)") == "?店(2,5)→?宝(4,6)→火(3,7)→尚未制定"


def test_compact_does_not_change_later_full_or_brief_output():
    env = _env("smith")
    first = {layout: prepare_actions(env, map_layout=layout) for layout in ("full", "brief")}
    prepare_actions(env, map_layout="compact")
    for layout, menu in first.items():
        again = prepare_actions(env, map_layout=layout)
        assert again.prompt() == menu.prompt() and again.prompt(format="json") == menu.prompt(format="json")
        assert "牌组编号" in again.prompt()


@pytest.mark.parametrize("choices", [{}, {"player_choices": True}], ids=["冻结协议", "开放玩家选择"])
def test_protocol_map_layouts_agree_on_potion_actions(choices):
    protocol = {"character": "Defect", "ascension": 0, "game_version": "v0.111.0", "neow_start": True, **choices}
    env = finish_neow(reset_protocol_env(1, protocol, decision_mode="agent", model_side=True))
    env.rm.debug_set_potion_state(["FRUIT_JUICE"])
    full = prepare_actions(env, map_layout="full")
    compact = prepare_actions(env, map_layout="compact")
    assert full.actions == compact.actions
    assert any(a["action"] == "move" for a in full.actions)
    assert {a["action"] for a in full.actions if a["action"] != "move"} == (
        {"use_potion", "discard_potion"} if choices else set()
    )


@pytest.mark.skipif(not (ROOT / "log/baseline_v7_full_20261116/Defect_A0/attempt-01/seed-01/model.jsonl").exists(),
                    reason="基线逐步日志不在仓库内")
def test_full_layout_still_reproduces_logged_inputs_and_compact_has_same_actions(monkeypatch):
    import eval.run_game as run_game_module
    from eval.llm_client import ModelReply

    cell = ROOT / "log/baseline_v7_full_20261116/Defect_A0/attempt-01"
    protocol = json.loads((cell / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    records = [json.loads(line) for line in (cell / "seed-01/model.jsonl").read_text(encoding="utf-8").splitlines()]
    first_calls = [r for r in records if r["类型"] == "模型输出"][:4]
    assert len(first_calls) == 4
    calls = iter(first_calls)
    env = reset_protocol_env(1, protocol, decision_mode=protocol["decision_mode"], model_side=True)
    seen: list[int] = []
    original = run_game_module.prepare_actions

    def prepare(env, **kwargs):
        menu = original(env, **kwargs)
        options = {k: v for k, v in kwargs.items() if k not in {"map_layout", "auto_steps"}}
        if env.phase != "rest_site":
            assert original(env, map_layout="compact", **options).actions == menu.actions
        return menu

    def call(actual):
        record = next(calls)
        assert actual == record["输入"]
        seen.append(record["步"])
        return ModelReply(**record["外部响应"])

    monkeypatch.setattr(run_game_module, "prepare_actions", prepare)
    stream = io.StringIO()
    game = {**effective_game(protocol), "max_steps": first_calls[-1]["步"]}
    result = run_game_module.run_game(env, call, stream, **game)
    errors = [row for line in stream.getvalue().splitlines() if (row := json.loads(line))["类型"] == "运行异常"]
    assert not errors, errors
    assert result["status"] == "max_steps", result
    assert seen == [r["步"] for r in first_calls], result


def test_potion_title_and_swap_labels_name_the_replaced_potion():
    env = SpireEnv().reset(42, mode="agent", neow_start=False)
    env.rm.debug_set_potion_state(["FIRE_POTION", "FIRE_POTION", "BLOCK_POTION"])
    env.rm.debug_queue_potion_swap("ENERGY_POTION")
    full = prepare_actions(env)
    menu = prepare_actions(env, map_layout="compact")
    assert menu.actions == full.actions
    assert menu.snapshot["玩家"].endswith("|药水（3/3）: 火焰药水, 火焰药水, 格挡药水")
    labels = {a["discard_slot"]: label for a, label in zip(menu.actions, menu.labels, strict=True)
              if a["action"] == "potion_swap"}
    assert "弃格挡药水" in menu.labels  # 独立弃瓶不是领取并替换。
    assert labels[None] == "放弃能量药水"
    assert labels[0] == "用能量药水替换火焰药水（第1瓶）"
    assert labels[1] == "用能量药水替换火焰药水（第2瓶）"
    assert labels[2] == "用能量药水替换格挡药水"
    before = env.rm.potions()
    env.step(menu.actions[[a.get("discard_slot") for a in menu.actions].index(2)])
    assert env.rm.potions()[:2] == before[:2] and env.rm.potions()[2] != before[2]
