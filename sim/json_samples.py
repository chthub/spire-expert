"""生成 JSON 预览；包含一个明确标注的效果测试场景，禁止作为训练数据。"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import sts2_rs
import yaml

from sim.env import SpireEnv, Teacher
from sim.json_render import JsonRenderer, format_json
from sim.map_view import load_public_map, public_map_from_env, public_map_snapshot
from sim.observation import ObservationBuilder
from sim.render import format_text
from sim.routes import demo_route


def _assert_same_snapshot(actual: object, expected: object) -> None:
    """逐字段、逐类型核对，避免 True == 1 掩盖序列化类型变化。"""
    assert type(actual) is type(expected)
    if isinstance(actual, dict) and isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in actual:
            _assert_same_snapshot(actual[key], expected[key])
    elif isinstance(actual, list) and isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            _assert_same_snapshot(a, b)
    else:
        assert actual == expected


def _assert_position_notation(state: dict[str, Any]) -> None:
    """样例只显示房型坐标位置，空决策不进入模型输入。"""
    position = state["当前房间"]["位置"]
    assert position is None or re.fullmatch(r"(?:先古|首领|[战精火店宝?])\(\d+,\d+\)", position)
    for boss in state["地图"]["本幕最终Boss"]:
        if "位置" in boss:
            assert re.fullmatch(r"首领\(\d+,\d+\)", boss["位置"])
    assert "当前决策" not in state or state["当前决策"]


def _assert_deck_grouping(state: dict[str, Any], env: SpireEnv) -> None:
    """样例牌组逐索引回查完整可见牌面，手牌始终逐张保留。"""
    if env.in_combat:
        assert [card["编号"] for card in state["手牌"]] == list(range(len(state["手牌"])))
        assert all("数量" not in card for card in state["手牌"])
        return
    from sim.strategic import _cards

    assert env.rm is not None
    renderer = ObservationBuilder()
    cards = _cards(env.rm.master_deck_detailed(), env.rm.master_deck_enchantments())
    expected = [renderer._translate(renderer._card(card)) for card in cards]
    seen_indices: list[int] = []
    seen_faces: set[str] = set()
    first_indices: list[int] = []
    for entry in state["牌组"]:
        indices = entry["编号"]
        if isinstance(indices, list):
            assert len(indices) > 1 and indices == sorted(indices)
            assert type(entry["数量"]) is int and entry["数量"] == len(indices)
        else:
            assert type(indices) is int and "数量" not in entry
            indices = [indices]
        visible = {key: value for key, value in entry.items() if key not in {"编号", "数量"}}
        face = json.dumps(visible, ensure_ascii=False, sort_keys=True)
        assert face not in seen_faces
        seen_faces.add(face)
        first_indices.append(indices[0])
        for index in indices:
            assert type(index) is int
            _assert_same_snapshot(visible, expected[index])
        seen_indices.extend(indices)
    assert sorted(seen_indices) == list(range(len(cards)))
    assert first_indices == sorted(first_indices)
    assert "牌组（下标从0开始）：" not in state.get("当前决策", {}).get("页面说明", [])


def finish_neow(env: SpireEnv) -> SpireEnv:
    """仅供样例采集：让老师实际完成先古选择及其后续交互，不伪造访问记录。"""
    teacher = Teacher(seed=0, sims=80, boss_sims=120)
    for _ in range(100):
        if env.phase == "map_choice":
            return env
        if env.is_over or env.in_combat:
            raise RuntimeError("先古阶段未正常返回地图")
        teacher.step(env)
    raise RuntimeError("先古阶段后续选择过多，无法生成样例")


def effect_scenario() -> SpireEnv:
    """实际完成先古，再设定测试牌组／遗物，由引擎触发双方状态。"""
    env = finish_neow(SpireEnv().reset(0))
    assert env.rm is not None
    env.rm.debug_set_loadout(
        deck=["INFLAME", "BASH", "DEFEND_IRONCLAD", "BATTLE_TRANCE", "SHRUG_IT_OFF"],
        relics=["BURNING_BLOOD", "VAJRA", "ODDLY_SMOOTH_STONE"],
    )
    env.step(env.legal_actions()[0])
    def play(wanted: str) -> None:
        hand = sts2_rs.state_to_dict(env.combat_state())["deck"]["hand"]
        index = next(i for i, c in enumerate(hand) if c["id"].removesuffix("_CARD") == wanted)
        action = next(a for a in env.legal_actions() if a["action"] == "play_card" and a["hand_idx"] == index)
        env.step(action)

    play("INFLAME")
    play("BASH")
    # 等敌人执行首个攻击及自身强化，再重新施加易伤，让双方效果同时非空。
    for _ in range(2):
        env.step(next(a for a in env.legal_actions() if a["action"] == "end_turn"))
    play("BASH")
    play("BATTLE_TRANCE")  # 真实获得本回合“不可抽牌”减益，不手工填 powers。
    return env


def mummified_hand_scenario() -> tuple[SpireEnv, SpireEnv]:
    """在观察到随机结果之前留存快照；减费通过真实打出能力牌触发。"""
    env = finish_neow(SpireEnv().reset(0))
    assert env.rm is not None
    env.rm.debug_set_loadout(
        deck=["INFLAME", "BASH", "DEFEND_IRONCLAD", "SHRUG_IT_OFF", "POMMEL_STRIKE"],
        relics=["BURNING_BLOOD", "MUMMIFIED_HAND"],
    )
    env.step(env.legal_actions()[0])
    before = env.clone()
    hand = sts2_rs.state_to_dict(env.combat_state())["deck"]["hand"]
    index = next(i for i, card in enumerate(hand) if card["id"] == "INFLAME")
    env.step(next(a for a in env.legal_actions() if a["action"] == "play_card" and a["hand_idx"] == index))
    return before, env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("log/JSON预览"))
    parser.add_argument("--stable-order", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stable-map", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    effect = effect_scenario()
    hand_before, hand_after = mummified_hand_scenario()
    underdocks = finish_neow(SpireEnv().reset(5))
    underdocks.step(underdocks.legal_actions()[0])
    overgrowth_map = finish_neow(SpireEnv().reset(0))
    reward = finish_neow(SpireEnv().reset(0))
    teacher = Teacher(seed=0, sims=80, boss_sims=120)
    for _ in range(500):
        if reward.phase == "card_reward":
            break
        if reward.is_over:
            raise RuntimeError("奖励预览采样前对局已结束")
        teacher.step(reward)
    else:
        raise RuntimeError("未取得奖励页面")
    samples = [
        ("01_增益减益场景.json", effect,
         "测试场景：初始牌组与遗物为人工指定，随后实际打出燃烧和痛击，并推进到敌人自身强化后再次痛击。力量3由金刚杵1与燃烧2共同产生；敏捷1来自意外光滑的石头；玩家还通过实际打出战斗专注获得不可抽牌减益；敌人力量7来自它自己的强化，易伤2来自痛击。不是自然老师对局，也不是伪造状态字段。"),
        ("02_暗港战斗.json", underdocks, "正常对局：种子5，铁甲，A0，暗港首战；不注入任何状态。"),
        ("03_密林地图.json", overgrowth_map, "正常对局：种子0，铁甲，A0，尚未选路；问号节点不展开为真实房间。"),
        ("04_选牌奖励.json", reward, "正常老师对局：种子0，铁甲，A0，首战后的当前奖励；显示候选牌稀有度。"),
        ("05_干瘪之手打出能力前.json", hand_before,
         "测试场景：指定初始牌组与干瘪之手，尚未打出燃烧。此时痛击费用2，尚不知道遗物将随机选中哪张手牌，因此不展示未来的减费结果。"),
        ("06_干瘪之手打出能力后.json", hand_after,
         "与上一局面同一回合，真实打出燃烧后：本种子下干瘪之手随机选中了痛击，本回合费用变为0。仅这张牌补充费用依据：牌面费用为2；其他费用未变化的牌不重复说明。未直接改写任何费用字段。"),
        ("07_复杂地图_种子23.json", SpireEnv().reset(23),
         "正常先古开局：种子23，铁甲，A0，尚未完成先古选择；没有提前领取奖励或选路。用于展示复杂地图的10组候选。显式绑定候选1仅为演示意图，若后续先古选择改变地图，计划需重新校验。"),
    ]
    renderer = JsonRenderer()
    index = ["# JSON 与纯文本等价预览", "", "仅供人工审阅，禁止混入训练集。种子与场景来源在本索引中，不写入模型局面。", "",
             "每组 JSON 与层级纯文本（YAML 样式）由同一个 snapshot 序列化，字段、类型、数值和信息量完全一致。生成时自动反序列化核对，不允许某种格式额外增删信息。", "",
             "重点检查：稀有度、双方增益／减益、当前房间坐标、简化计划路线和本幕 Boss。"
             + ("稳定地图模式保留本幕完整公开原生主体，可能含历史或不可达分支；候选仍从真实当前位置和飞鞋余量生成，最多10组，不重复附逐房坐标列表。"
                if args.stable_map else "战斗只展示计划摘要，非战斗使用紧凑原生地图表达式及最多10组候选；已离开的分支被剪除，有可用飞鞋时保留后续公开节点。"), "",
             "含原生地图的同名 .map.json 仅为绘图／审计公开源，保留主体所用公开坐标与实际连线，不属于模型输入，也不得混入训练；绘图读取侧车会核对主体坐标、地图名称、公开Boss、原生表达式和飞鞋余量，缺失或不匹配时明确报错。03种子0地图实际只有7个补给骨架候选，默认上限10，不凑重复；07种子23复杂地图实际展示10组。", "",
             "03地图、04奖励和07复杂地图通过 set_route_group('候选1') 显式绑定路线组，保留组内选择；模型后续可输出候选编号或完整路线组表达式，不要求逐点坐标。其他战斗样例保留兼容的 set_route_plan 点计划。均为演示意图，不是老师最优标签，不保证实际未来按此行动；正常渲染不会擅自替玩家选路线。", "",
             "普通状态不展示核验标志和重复类别；图标数值仅在不同于层数时保留；费用依据仅在实际费用与牌面费用不同时保留。总意图伤害未扣格挡，无法确定时直接写“未知”，不是0。", "",
             "卡牌、遗物和药水在有对应元数据时显示稀有度；敌人没有卡牌式稀有度。增益来源未由模拟器逐项记录，JSON 不编造来源。", "",
             "事件、篝火与部分选择屏暂保留模板页面说明，两种格式保留同样内容；尚未完全拆成结构化选项。token 长度仍待实际底座分词器验收。", ""]
    for filename, env, note in samples:
        if filename.startswith(("03_", "04_", "07_")):
            env.set_route_group("候选1")
        else:
            env.set_route_plan(demo_route(env, env.visible_map() or {}))
        state = renderer.observe(env, stable_order=args.stable_order, stable_map=args.stable_map)
        _assert_position_notation(state)
        _assert_deck_grouping(state, env)
        text, plain = format_json(state), format_text(state)
        _assert_same_snapshot(json.loads(text), state)
        _assert_same_snapshot(yaml.safe_load(plain), state)
        (args.output / filename).write_text(text + "\n", encoding="utf-8")
        plain_name = Path(filename).with_suffix(".txt").name
        (args.output / plain_name).write_text(plain + "\n", encoding="utf-8")
        if "原生路线" in state["地图"]:
            graph = public_map_from_env(env, full=args.stable_map)
            source = public_map_snapshot(graph)
            sidecar_name = Path(filename).with_suffix(".map.json").name
            (args.output / sidecar_name).write_text(
                json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            assert load_public_map(args.output / filename) == graph
        index += [f"## {Path(filename).stem}", "", note, "",
                  f"[JSON]({args.output.name}/{filename}) · [等价纯文本]({args.output.name}/{plain_name})", "",
                  f"JSON {len(text)} 字符；纯文本 {len(plain)} 字符（都不是 token 数）。", ""]
    readme = args.output.parent / "JSON渲染预览.md"
    readme.write_text("\n".join(index), encoding="utf-8")
    print(f"已生成 {len(samples)} 个 JSON 局面：{readme}")


if __name__ == "__main__":
    main()
