"""紧凑布局：在同一份公开观察上做有损的名称化排版，只供战略输入（简体中文）。

开头一行显示版本、角色、进阶、地图、遗物和牌组。玩家、稀有牌概率、当前房间和
剩余计划各一行；制定页显示完整公开地图和候选，后续选路只显示可达部分。当前决策每个动作一行，
锻造和选目标合为一步，升级目标写“升级前 -> 升级后”。文本用本模块的专用排版，可由
``parse_compact_text`` 无损还原为同一 payload；JSON 直接序列化同一 payload。
"""
# pyright: reportImportCycles=false
# 公开观察与渲染器通过函数内延迟导入互相调用；不在模块初始化时构建观察。
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from math import floor
from pathlib import Path
from typing import Any

import yaml

from release_config import path
from sim.compact_routes import Route, terminal_fires
from sim.decision_view import _VERBS
from sim.deck_choices import TARGET_PURPOSES, target_choices
from sim.env import Action, SpireEnv
from sim.map_candidates import _transitions
from sim.mapfmt import KINDS, Coord, PublicMap, room_label
from sim.route_groups import RouteGroupPlan, bind_route_group

# 游戏只对这些附魔在牌面显示数值（子类覆盖 EnchantmentModel.ShowAmount => true，
# 由 NCard 的附魔数字标签读取）；其余附魔只显示图标与名称。
SHOW_AMOUNT_ENCHANTMENTS = frozenset({"ADROIT", "MOMENTUM", "NIMBLE", "SHARP", "SWIFT", "VIGOROUS"})

SUMMARY = "概要"  # JSON 字段名；文本中这一行不带标签。
ACT_CANDIDATES = "路线候选（本幕完整地图）"
REACHABLE_CANDIDATES = "路线候选（从当前位置可达）"
FLIGHT_CANDIDATES = "路线候选（使用飞鞋）"
CANDIDATE_TITLES = ("路线候选", ACT_CANDIDATES, REACHABLE_CANDIDATES, FLIGHT_CANDIDATES)
_RAW_LINES = ("玩家", "稀有牌概率", "药水掉落概率", "当前房间", "计划路线")
_PLAN_ROOM = re.compile(r"(先古|首领|战|精|火|店|宝|\?)\(([0-9]+),([0-9]+)\)")
PLAN_OUTPUT = "自写从当前位置到最终首领（含两端），用 → 分隔；未抽象房间用房型(列,行)。"
_ENCHANT_IN_TEXT = re.compile(r"附魔：([^；×]+)(?:×(\d+))?")


def _indices(value: Any) -> list[int]:
    return value if isinstance(value, list) else [value]


def _one_line(text: Any) -> str:
    return re.sub(r"\s*\n\s*", " ", str(text))


@cache
def _enchant_ids_by_name() -> dict[str, str]:
    rows = json.loads((path("CONTENT_DB", "gamedb/public/v0.111.0") / "misc.json")
                      .read_text(encoding="utf-8"))["enchantments"]
    return {row["zhs"]["name"]: row["id"] for row in rows}


def _enchant_suffix(name: str, key: str, amount: Any) -> str:
    return "_" + name + (str(amount) if key in SHOW_AMOUNT_ENCHANTMENTS and amount is not None else "")


def card_text(row: dict[str, Any]) -> str:
    """候选牌（奖励、商店、获得牌）的紧凑名称：附魔从同一牌面的效果说明读出。"""
    text = row["名称"] + ("+" if row.get("已升级") else "")
    match = _ENCHANT_IN_TEXT.search(row.get("效果说明", ""))
    if match:
        name = match[1]
        text += _enchant_suffix(name, _enchant_ids_by_name().get(name, ""), match[2])
    return text


class _Labels:
    """每个牌组归组一个名称；同名冲突时补内部层数，再不行补序号，保证两两不同。"""

    def __init__(self, deck: list[dict[str, Any]], raw_deck: list[dict[str, Any]], builder: Any) -> None:
        self.groups: list[tuple[list[int], str, str]] = []  # (牌组实例, 名称, 牌名)
        base: list[tuple[str, str]] = []
        for group in deck:
            masters = _indices(group["编号"])
            card = raw_deck[masters[0]]
            name = group["名称"] + ("+" if group.get("已升级") else "")
            fallback = name
            if card.get("enchantment"):
                from sim.descriptions import _id

                value = card["enchantment"]
                key = _id(str(value.get("id", "?") if isinstance(value, dict) else value))
                amount = card.get("enchantment_amount")
                suffix = _enchant_suffix(builder.text.name("enchantments", key), key, amount)
                name += suffix
                hidden = key not in SHOW_AMOUNT_ENCHANTMENTS and amount is not None
                fallback = name + (f"（附魔层数{amount}）" if hidden else "")
            base.append((name, fallback))
            self.groups.append((masters, name, group["名称"]))
        counts = Counter(name for name, _ in base)
        labels = [fallback if counts[name] > 1 else name for name, fallback in base]
        counts = Counter(labels)
        seen: Counter[str] = Counter()
        for i, label in enumerate(labels):
            if counts[label] > 1:
                seen[label] += 1
                labels[i] = label + f"（第{seen[label]}组）"
        self.groups = [(masters, label, card) for (masters, _, card), label in zip(self.groups, labels, strict=True)]

    def _group(self, master: int) -> tuple[list[int], str, str]:
        return next(group for group in self.groups if master in group[0])

    def deck_text(self) -> str:
        return ", ".join(label + (f"×{len(masters)}" if len(masters) > 1 else "")
                         for masters, label, _ in self.groups) or "无"

    def target(self, masters: list[int]) -> str:
        label = self._group(masters[0])[1]
        if len(masters) > 1:
            # 每个目标动作只作用于其中一张；写明是同样牌中的一张，避免误读为一次处理多张。
            label += f"（{len(masters)}张中的1张）"
        return label

    def upgraded(self, master: int) -> str:
        """同一张牌升级后的名称：牌名后加“+”，附魔等后缀不变。"""
        _, label, card = self._group(master)
        return card + "+" + label[len(card):] if label.startswith(card) and not label[len(card):].startswith("+") else label


_RELIC_FLAGS = ("蜡制", "已熔化")
_RELIC_COUNT = re.compile(r"([0-9]+)$")
_RELIC_FLAG_SUFFIX = re.compile(r"（(蜡制(?:、已熔化)?|已熔化)）$")


def _relic_text(relics: list[dict[str, Any]]) -> str:
    parts = []
    for relic in relics:
        text = relic["名称"].replace("\\", "\\\\")
        # 只转义与计数后缀同形的名字；名称内部的下划线、数字原样保留。
        text = re.sub(r"_(?=[0-9]+$)", r"\\_", text)
        count = relic.get("可见计数")
        if type(count) is int and count >= 0 and not relic.get("已熔化"):
            text += f"_{count}"
        flags = [flag for flag in _RELIC_FLAGS if relic.get(flag) is True]
        if flags:
            text += "（" + "、".join(flags) + "）"
        parts.append(text)
    return ", ".join(parts) or "无"


def parse_compact_relics(text: str) -> list[dict[str, Any]]:
    """单独反解概要里的遗物字段；整页逆解析仍保留「概要」原字符串。"""
    if text == "无":
        return []
    relics = []
    for item in text.split(", "):
        flags = _RELIC_FLAG_SUFFIX.search(item)
        token = item[:flags.start()] if flags else item
        chars = []
        i = 0
        row: dict[str, Any] = {}
        while i < len(token):
            if token[i] == "\\" and i + 1 < len(token) and token[i + 1] in "\\_":
                i += 1
            elif token[i] == "_" and (match := _RELIC_COUNT.fullmatch(token, i + 1)):
                row["可见计数"] = int(match[1])
                break
            chars.append(token[i])
            i += 1
        row["名称"] = "".join(chars)
        if flags:
            row.update(dict.fromkeys(flags[1].split("、"), True))
        relics.append(row)
    return relics


def _map_text(mapping: dict[str, Any]) -> str:
    bosses = []
    for boss in mapping.get("本幕最终Boss", []):
        text = boss["名称"]
        position = boss.get("位置")
        if isinstance(position, str) and "(" in position:
            text += position[position.index("("):]
        bosses.append(text)
    return f"地图{mapping.get('幕数')}|{mapping.get('地图名称')}|" + ",".join(bosses)


def _player_text(player: dict[str, Any], *, numbered: bool = False) -> tuple[str, dict[Any, str]]:
    """生命|金币|药水（数量/容量）: 名称；返回各槽位药水名供替换动作说明使用。"""
    potions = player.get("药水", [])
    slots = {row.get("槽位"): row["名称"] for row in potions}
    names = ", ".join((f"{row['槽位'] + 1}:" if numbered else "") + row["名称"] for row in potions) or "无"
    text = (f"{player.get('生命')}/{player.get('最大生命')}|金币{player.get('金币')}"
            f"|药水（{len(potions)}/{player.get('药水容量')}）: {names}")
    return text, slots


def compact_reachable_map(graph: PublicMap) -> PublicMap:
    """公开图已剪掉历史；有飞鞋时再剔除预算内走不到的未来房间。"""
    if graph.current is None or not graph.flight_charges_left:
        return graph
    bosses = [p for p, node in graph.nodes.items() if node.kind == "Boss"]
    last_row = max((p[1] for p in bosses), default=-1)
    _, states = _transitions(graph, {p for p in bosses if p[1] == last_row})
    reachable = {state.position for state in states}
    return replace(graph, nodes={p: replace(node, children=tuple(c for c in node.children if c in reachable))
                                 for p, node in graph.nodes.items() if p in reachable})


def format_plan_route(plan: RouteGroupPlan | None) -> str:
    """只排版仍可执行的剩余计划；暂未决定的房间并列显示。"""
    if plan is None:
        return "尚未制定"
    if plan.status not in {"active", "completed"}:
        return "需重新制定"
    rows: dict[int, set[Coord]] = {}
    live = plan._live_states()
    for state in live:
        col, row = plan.states[state].position
        rows.setdefault(row, set()).add((col, row))
    fires = terminal_fires(replace(plan.graph, flight_charges_left=0))
    text = []
    for row, positions in sorted(rows.items()):
        if len(positions) > 1 and len(rows.get(row + 1, ())) > 1:
            pairs = {(plan.states[e.source].position, plan.states[e.target].position) for e in plan.edges
                     if e.source in live and plan.states[e.source].position[1] == row}
            if rows[row + 1] <= fires:
                text.append("/".join(room_label(plan.graph.nodes[p].kind, p) for p in sorted(positions)))
                text.append("火")
            else:
                text.append("/".join("(" + "→".join(room_label(plan.graph.nodes[p].kind, p) for p in pair) + ")"
                                     for pair in sorted(pairs)))
        elif len(positions) <= 1 or len(rows.get(row - 1, ())) <= 1:
            text.append("/".join("火" if len(positions) == 1 and p in fires and p != plan.current else
                                 room_label(plan.graph.nodes[p].kind, p) for p in sorted(positions)))
    return "→".join(text)


def format_plan_line(env: SpireEnv, plan: RouteGroupPlan | None, current_room: str | None = None) -> str:
    """左侧只列本幕实际走过且已离开的地图房间，右侧沿用计划语法。"""
    upcoming = format_plan_route(plan)
    resolved_labels = {"monster": "战", "event": "事", "shop": "店", "treasure": "宝"}
    history = []
    for coord, kind, resolved in env.prior_rooms():
        label = room_label(kind, coord)
        if kind == "Unknown" and resolved is not None and resolved in resolved_labels:
            label = "?" + resolved_labels[resolved] + label[1:]
        history.append(label)
    if not history:
        return upcoming
    if current_room and (plan is None or plan.status not in {"active", "completed"}):
        upcoming = current_room + "→" + upcoming
    return "→".join([*history, upcoming])


def split_plan_line(route: str, current_room: str) -> tuple[str, str] | None:
    """按当前房间的坐标拆成已走与从当前位置起的路线；无对应坐标时不猜测。"""
    current = _PLAN_ROOM.fullmatch(current_room.split("|", 1)[0])
    if current is None:
        return None
    rooms = route.split("→")
    for i, room in enumerate(rooms):
        point = _PLAN_ROOM.fullmatch(room)
        if point and point.groups()[1:] == current.groups()[1:]:
            return "→".join(rooms[:i]), "→".join(rooms[i:])
    return None


def bind_plan_route(graph: PublicMap, act: int, text: str, moves: Sequence[Action]) -> RouteGroupPlan:
    """检查模型的单线坐标序列，再复用路线组的坐标／资源网络来推进。"""
    if len(text) > 4096:
        raise ValueError("计划路线过长")
    # 箭头是当前写法，仍能检查历史预览使用的空格单线。
    rooms = [token.strip() for token in text.split("→")] if "→" in text else text.split()
    if len(rooms) < 2:
        raise ValueError("至少写出当前位置和下一房，直到最终首领")
    previous = None
    expression = []
    flights = graph.flight_charges_left
    fires = terminal_fires(graph) if "火" in rooms else frozenset()
    for token in rooms:
        match = _PLAN_ROOM.fullmatch(token)
        if match:
            pos, label = (int(match[2]), int(match[3])), match[1]
        elif previous is not None and token in {"火", "首领"}:
            children = graph.nodes[previous].children
            if len(children) != 1:
                raise ValueError("不带坐标的火或首领必须是唯一普通后继")
            pos, label = children[0], token
            if token == "火" and pos not in fires:
                raise ValueError("只有可唯一还原的末火可以省略坐标")
            if token == "首领" and flights and any(p[1] == pos[1] and n.kind == "Boss" and p != pos
                                                    for p, n in graph.nodes.items()):
                raise ValueError("首领不唯一，请补坐标")
        else:
            raise ValueError(PLAN_OUTPUT)
        node = graph.nodes.get(pos)
        if node is None or KINDS[node.kind] != label:
            raise ValueError(f"坐标{pos}不在公开地图上或房型不符")
        if previous is None:
            if pos != graph.current:
                raise ValueError("计划必须从当前位置开始")
        else:
            if pos[1] != previous[1] + 1:
                raise ValueError("每一步必须前进一行，不能跳格")
            if not expression and {"action": "move", "col": pos[0]} not in moves:
                raise ValueError("首步不在当前合法移动中")
            flight = pos not in graph.nodes[previous].children
            flights -= flight
            if flights < 0:
                raise ValueError("房间无连线且剩余飞鞋不足")
            expression.append(room_label(node.kind, pos) + ("〔飞1〕" if flight else ""))
        previous = pos
    return bind_route_group(graph, "→".join(expression), act=act, candidate_count=0)


def bind_candidate_plan(graph: PublicMap, act: int, route: Route, moves: Sequence[Action]) -> RouteGroupPlan:
    """候选用已有路线状态网络绑定。只接受图上真实单房菱形，飞鞋仅用于固定段。"""
    if len(route) < 2 or route[0] != (graph.current,) or any(
        not options or any(p not in graph.nodes for p in options) for options in route
    ):
        raise ValueError("路段已不在当前可达地图中")
    if any({"action": "move", "col": p[0]} not in moves for p in route[1]):
        raise ValueError("候选包含不合法的首步")
    expression = []
    for i, options in enumerate(route[1:], 1):
        previous = route[i - 1]
        if len(options) > 1 and (
            len(previous) != 1 or i + 1 == len(route) or len(route[i + 1]) != 1
            or any(p not in graph.nodes[previous[0]].children or route[i + 1][0] not in graph.nodes[p].children
                   for p in options)
        ):
            raise ValueError("候选菱形须经单房后汇合到同一个普通后继")
        expression.append("/".join(
            room_label(graph.nodes[p].kind, p) + ("〔飞1〕" if p not in graph.nodes[previous[0]].children else "")
            for p in options
        ))
    return bind_route_group(graph, "→".join(expression), act=act, candidate_count=0)


def fallback_plan_route(graph: PublicMap, moves: Sequence[Action]) -> str:
    """只用公开图找一条兜底路线；优先沿普通连线，过滤不合法的第一步。"""
    current = graph.current
    finals = [p[1] for p, node in graph.nodes.items() if node.kind == "Boss"]
    if current is None or not finals:
        raise ValueError("公开地图缺少当前位置或最终首领")
    last_row = max(finals)
    columns = {a["col"] for a in moves if a["action"] == "move"}

    @cache
    def visit(pos: Coord, flights: int) -> tuple[Coord, ...]:
        node = graph.nodes[pos]
        if pos[1] >= last_row:
            return (pos,) if pos[1] == last_row and node.kind == "Boss" else ()
        targets = sorted(node.children)
        if flights:
            targets += sorted(p for p in graph.nodes if p[1] == pos[1] + 1 and p not in node.children)
        for target in targets:
            if pos == current and target[0] not in columns:
                continue
            suffix = visit(target, flights - (target not in node.children))
            if suffix:
                return (pos, *suffix)
        return ()

    path = visit(current, graph.flight_charges_left)
    if len(path) < 2:
        raise ValueError("当前合法移动无法接到公开最终首领")
    return " ".join(room_label(graph.nodes[p].kind, p) for p in path)


def rarity_probability_text(offset: float, ascension: int) -> str:
    """战／精／店的单张稀有概率；正好半个百分点时向上取整。"""
    bases = (1.49, 5, 4.5) if ascension >= 7 else (3, 10, 9)
    # 将 Rust f32 多次累加的误差与实际半百分点区分开。
    modifier = round(offset * 100, 4)
    return "|".join(f"{label}{floor(max(0, base + modifier) + 0.5)}%"
                    for label, base in zip("战精店", bases, strict=True))


def potion_probability_text(odds: tuple[float, bool, bool] | None) -> str:
    """读取引擎基础值及强制掉落标记；精英实际加12.5个百分点。"""
    if odds is None:
        return "当前引擎缺少只读接口"
    base, normal_force, elite_force = odds
    return "|".join(
        f"{label}{(100 if forced else min(100, max(0, (base + bonus) * 100))):g}%"
        for label, bonus, forced in (("战", 0, normal_force), ("精", 0.125, elite_force))
    )


def _plain_description(card: dict[str, Any], builder: Any) -> str:
    """牌面效果说明；附魔已写进名称，能确定时去掉末尾的附魔说明段。"""
    with_enchant = builder._card(card)["description"]
    if not card.get("enchantment"):
        return with_enchant
    plain = {key: value for key, value in card.items() if key not in {"enchantment", "enchantment_amount"}}
    without = builder._card(plain)["description"]
    return without if with_enchant.startswith(without + "；") else with_enchant


def _value_text(value: Any) -> str:
    if isinstance(value, list):
        return "、".join(map(str, value)) or "无"
    if isinstance(value, bool):
        return "是" if value else "否"
    return str(value)


def _upgrade_text(row: dict[str, Any], face: dict[str, Any], card: dict[str, Any],
                  names: _Labels, target: str, builder: Any) -> str:
    """名称与效果说明写“升级前 -> 升级后”，费用等其他变化同理接在后面。"""
    master = _indices(row["牌组编号"])[0]
    changes = row.get("升级变化", {})
    parts = []
    upgraded = row.get("升级后牌面", {**card, "upgraded": True})
    before, after = _plain_description(card, builder), _plain_description(upgraded, builder)
    if before != after:
        parts.append(f"{before} -> {after}")
    for key, value in changes.items():
        if key in {"已升级", "效果说明", "移除字段"}:
            continue
        parts.append(f"{key}{_value_text(face.get(key, '无'))} -> {_value_text(value)}")
    for key in changes.get("移除字段", []):
        parts.append(f"{key}{_value_text(face.get(key))} -> 无")
    summary = f"{target} -> {names.upgraded(master)}"
    return summary + (": " + "；".join(parts) if parts else "")


def _simplify_label(label: str, phase: str) -> str:
    for prefix in ("选择事件选项：", "选择篝火选项："):
        if label.startswith(prefix):
            return label[len(prefix):]
    if label.startswith("离开当前商店或篝火"):
        return "离开商店" if phase == "商店" else "离开篝火"
    if label.startswith(("跳过本次卡牌奖励", "跳过遗物【")):
        return "跳过"
    return label


def _title(full: dict[str, Any], decision: dict[str, Any], actions: Sequence[Action]) -> str:
    kinds = {a["action"] for a in actions}
    phase = full.get("当前阶段", "")
    if "potion_swap" in kinds:
        offered = decision.get("待获得药水", {}).get("名称", "新药水")
        title = f"待获得药水：{offered}"
    elif decision.get("用途") and phase != "商店":
        title = decision["用途"]
    elif "pick_card_reward" in kinds:
        title = "卡牌奖励"
    elif kinds & {"pick_relic_reward", "skip_relic"}:
        title = "宝箱遗物" if phase == "宝箱" else "遗物奖励"
    else:
        title = phase or "当前页面"
    page = [] if "leave_rewards" in kinds else [_one_line(line) for line in decision.get("页面说明", [])]
    return title + ("：" + "；".join(page) if page else "")


def _decision(full: dict[str, Any], env: SpireEnv, builder: Any, names: _Labels,
              raw_deck: list[dict[str, Any]], actions: Sequence[Action], labels: list[str],
              slots: dict[Any, str]) -> dict[str, Any]:
    decision = full.get("当前决策") or {}
    phase = full.get("当前阶段", "")
    texts: dict[int, str] = {}
    groups: dict[str, list[dict[str, Any]]] = {}
    group_of: dict[int, str] = {}

    def add(group: str, number: Any, text: str) -> None:
        row: dict[str, Any] = {"说明": _one_line(text)}
        if type(number) is int:
            row = {"动作": number, **row}
            texts[number] = row["说明"]
            group_of[number] = group
        groups.setdefault(group, []).append(row)

    shop = phase == "商店"
    for field in ("卡牌", "遗物", "药水"):
        for row in decision.get(field, []) if shop else []:
            if not isinstance(row, dict) or "名称" not in row:
                continue  # 已售罄。
            text = (card_text(row) if field == "卡牌" else row["名称"]) + f", ${row.get('价格')}"
            if "动作" not in row:
                text += "（不可购买）"
            add(field, row.get("动作"), text)
    targets = decision.get("目标牌组", [])
    rendered: list[str] = []
    for row in targets:
        masters = _indices(row["牌组编号"])
        rendered.append(names.target(masters))
    counts = Counter(rendered)
    seen: Counter[str] = Counter()
    removal = f"移除一张牌, ${decision.get('移除牌价格')}"
    for row, target in zip(targets, rendered, strict=True):
        if counts[target] > 1:  # parity 逐实例动作：同一组的多个目标按牌组顺序编号。
            seen[target] += 1
            target += f"（第{seen[target]}张）"
        number = row.get("动作")
        if type(number) is int and actions[number - 1]["action"] in TARGET_PURPOSES:
            labels[number - 1] = f"{_VERBS[actions[number - 1]['action']]}：{target}"
        text = target
        if "升级变化" in row:
            master = _indices(row["牌组编号"])[0]
            face = next(g for g in full.get("牌组", []) if master in _indices(g["编号"]))
            text = _upgrade_text(row, face, raw_deck[master], names, target, builder)
        add(removal if shop else "", number, text)
    for row in decision.get("选项", []):
        if not isinstance(row, dict) or "动作" not in row:
            continue
        kind = actions[row["动作"] - 1]["action"]
        text = card_text(row) if "类型" in row or kind == "grant_deck_card" else row.get("名称", row.get("效果说明", ""))
        add("", row["动作"], text)
    for bundle in decision.get("牌包", []):
        if isinstance(bundle, dict) and "动作" in bundle:
            add("", bundle["动作"], "牌包：" + "、".join(card_text(card) for card in bundle.get("卡牌", [])))
    # 药水满槽替换：动作号不变，说明用被替换药水的名称代替槽位号。
    swaps = [(i, a) for i, a in enumerate(actions) if a["action"] == "potion_swap"]
    if swaps:
        offered = decision.get("待获得药水", {}).get("名称", "新药水")
        by_slot = {a["discard_slot"]: slots.get(a["discard_slot"], f"槽位{a['discard_slot']}")
                   for _, a in swaps if a["discard_slot"] is not None}
        repeats = Counter(by_slot.values())
        seen_potion: Counter[str] = Counter()
        for slot in sorted(by_slot):
            if repeats[by_slot[slot]] > 1:
                seen_potion[by_slot[slot]] += 1
                by_slot[slot] = f"{by_slot[slot]}（第{seen_potion[by_slot[slot]]}瓶）"
        for i, action in swaps:
            slot = action["discard_slot"]
            labels[i] = f"放弃{offered}" if slot is None else f"用{offered}替换{by_slot[slot]}"
    side = [(i, a) for i, a in enumerate(actions) if a["action"] in {"use_potion", "discard_potion"}]
    repeats = Counter(slots.values())
    for i, action in side:
        slot = action["potion_slot"]
        name = slots[slot]
        if repeats[name] > 1:
            name += f"#{slot + 1}"
        labels[i] = ("用" if action["action"] == "use_potion" else "弃") + name
    for number in range(1, len(actions) + 1):
        if number not in texts:
            add("", number, _simplify_label(labels[number - 1], phase))
    rows: list[dict[str, Any]] = []
    if any(a["action"] == "leave_rewards" for a in actions):
        rows.extend({"说明": _one_line(line)} for line in decision.get("页面说明", []))
    order = ["卡牌", "遗物", "药水", removal, ""]
    for group in sorted(groups, key=lambda g: order.index(g) if g in order else len(order)):
        if group:
            rows.append({"小标题": group})
        items = groups[group]
        rows.extend(sorted((r for r in items if "动作" in r), key=lambda r: r["动作"]))
        rows.extend(r for r in items if "动作" not in r)
    return {"标题": _title(full, decision, actions), "选项": rows}


def _merge_smith(env, builder, names, deck, decision, actions, labels, smith_projection=None):
    """克隆仅用于读取锻造的公开目标和唯一目标自动升级的牌面。"""
    options = env.rm.rest_site_options()
    smith = next((a for a in actions if a["action"] == "rest_option"
                  and options[a["idx"]][0] == "SMITH"), None)
    if smith is None:
        return actions, labels
    probe = None
    if smith_projection is None:
        probe = env.clone()
        probe.step(smith)
        picks = [a for a in probe.legal_actions() if a["action"] == "smith_card"]
        groups, _ = target_choices(probe, deck, picks, builder._card)
        targets = [(row["deck_indices"], {"action": "smith_card", "idx": row["representative_index"]})
                   for row in groups]
    else:
        targets = smith_projection["targets"]
    if not targets:
        if smith_projection is not None:
            raise ValueError("合法锻造缺少公开目标")
        assert probe is not None
        changed = [i for i, ((_, before), (_, after)) in enumerate(zip(
            env.rm.master_deck_detailed(), probe.rm.master_deck_detailed(), strict=True)) if not before and after]
        if len(changed) != 1:
            raise ValueError("合法锻造未提供目标，也未自动升级一张牌")
        targets = [(changed, None)]
    merged, descriptions, rows = [], [], []
    old_text = {r["动作"]: r["说明"] for r in decision["选项"] if "动作" in r}
    for n, (action, label) in enumerate(zip(actions, labels, strict=True), 1):
        if action == smith:
            for masters, pick in targets:
                card = deck[masters[0]]
                before = builder._card(card)
                after = builder._card(smith_projection["previews"][masters[0]]) if smith_projection else builder._card({**card, "upgraded": True})
                changes = {key: value for key, value in after.items() if key not in before or before[key] != value}
                if removed := [key for key in before if key not in after]:
                    changes["removed_fields"] = [next(iter(builder._translate({key: None}))) for key in removed]
                changes = builder._translate(changes)
                text = "锻造：" + _upgrade_text({"牌组编号": masters, "升级变化": changes},
                                              builder._translate(before), card, names, names.target(masters), builder)
                merged.append({"action": "compact_smith", "rest": smith, "target": pick,
                               **({"deck_indices":list(masters)} if getattr(env,"strategic_tool_mode",False) else {})} if pick else smith)
                descriptions.append(text)
                rows.append({"动作": len(merged), "说明": _one_line(text)})
        else:
            merged.append(action)
            descriptions.append(label)
            rows.append({"动作": len(merged), "说明": old_text[n]})
    decision["选项"] = rows
    return merged, descriptions


def compact_snapshot(
    snapshot: dict[str, Any], env: SpireEnv, builder: Any, *,
    actions: Sequence[Action], labels: Sequence[str], route_plan: RouteGroupPlan | None,
    reward_items: list[dict[str, Any]] | None = None,
    raw_deck: list[dict[str, Any]] | None = None,
    merge_smith: bool = True,
    smith_projection: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[str, ...], tuple[Action, ...]]:
    """重排中文公开观察；可接受原生适配器已抽取的牌组，返回同一页面与动作。"""
    from sim.compact_battle import battle_summary_fields
    from sim.reward_menu import compact_reward_page
    from sim.strategic import _cards

    if builder.lang != "zhs":
        raise ValueError("紧凑布局目前只支持简体中文")
    rm = env.rm
    if rm is None:
        raise RuntimeError("请先调用 SpireEnv.reset()")
    if raw_deck is None:
        raw_deck = _cards(rm.master_deck_detailed(), rm.master_deck_enchantments())
    names = _Labels(snapshot.get("牌组", []), raw_deck, builder)
    mapping = dict(snapshot.get("地图", {}))
    player, slots = _player_text(snapshot.get("玩家", {}), numbered=getattr(env,"strategic_tool_mode",False))
    head = [snapshot.get("游戏版本"), snapshot.get("角色"), f"进阶{snapshot.get('进阶')}",
            _map_text(mapping), _relic_text(snapshot.get("遗物", [])), names.deck_text()]
    out: dict[str, Any] = {SUMMARY: "|".join(map(str, head)), "玩家": player,
                           "稀有牌概率": rarity_probability_text(rm.card_rarity_offset, env.ascension)}
    out["药水掉落概率"] = potion_probability_text(getattr(rm, "potion_reward_odds", None))
    room = snapshot.get("当前房间", {})
    room_parts = [str(room.get("位置") or room.get("类型")), f"层数{snapshot.get('层数')}"]
    if battle := env.compact_finished_battle():
        room_parts.extend(battle_summary_fields(battle, builder.text))
    out["当前房间"] = "|".join(room_parts)
    out["计划路线"] = format_plan_line(env, route_plan, room.get("位置"))
    new_labels = list(labels)
    decision: dict[str,Any]
    if getattr(env, "strategic_tool_mode", False) and reward_items is not None:
        from sim.reward_menu import reward_catalogue

        decision = {"标题":"奖励", "说明":"金币奖励自动到账，无需领取。", "奖励":reward_catalogue(builder,reward_items), "选项":[]}
    elif reward_items is not None:
        decision = compact_reward_page(builder, reward_items, actions, new_labels, slots,
                                       full_belt=len(slots) >= rm.max_potion_slots())
    else:
        decision = _decision(snapshot, env, builder, names, raw_deck, actions, new_labels, slots)
    if merge_smith and env.phase == "rest_site" and reward_items is None and not getattr(env,"strategic_tool_mode",False):
        actions, new_labels = _merge_smith(env, builder, names, raw_deck, decision, actions, new_labels, smith_projection)
    pending = getattr(rm, "pending_reward_potions", None)
    if pending is None and reward_items is not None:
        pending = [item for item in reward_items if item["kind"] == "potion"]
    if pending and len(slots) >= rm.max_potion_slots() and not getattr(env,"strategic_tool_mode",False):
        from sim.reward_menu import pending_potion_rows

        decision["选项"] = pending_potion_rows(builder, pending) + decision["选项"]
    out["当前决策"] = decision
    return out, tuple(new_labels), tuple(actions)


# ---------------------------------------------------------------- 文本排版


def compact_auto_notes(steps: Sequence[dict[str, Any]]) -> list[str]:
    """当前位置已覆盖走路及离开；保留能说明事件结果、获得或消耗的动作。"""
    generic = {"按先古页所选计划走首步", "按计划走", "离开", "离开（放弃剩余奖励）",
               "离开商店", "离开篝火", "离开当前商店或篝火", "继续", "选择事件选项：继续"}
    notes = []
    for step in steps:
        note = _one_line(step["说明"])
        if note and note not in generic and not note.startswith(("前往 ", "按计划走：", "按计划走:")):
            notes.append(note)
    return notes


class _DecisionDumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow,False)


def format_compact_text(payload: dict[str, Any]) -> str:
    """紧凑布局的专用文本；开头一行、玩家、房间与决策为单行，其余字段沿用层级文本。"""
    from sim.render import format_text
    from sim.strategic_wire import encode
    payload=encode(payload)
    heading = next((key for key in ("飞鞋路线展开", "先古后续选择", "局面更新") if key in payload), "公开局面")
    lines = [heading + ":"]
    for key, value in payload[heading].items():
        if key == SUMMARY:
            lines.append("  " + (f"{SUMMARY}: " if heading == "局面更新" else "") + value)
        elif key in _RAW_LINES:
            lines.append(f"  {key}: {value}")
        elif key == "自动":
            lines.extend(f"  自动: {note}" for note in value)
        elif key in CANDIDATE_TITLES:
            lines.append(f"  {key}:")
            for section, rows in value.items():
                lines.append(f"    {section}:")
                lines.extend(f"      {number}: {label}" for number,label in _candidate_lines(rows))
        elif key == "当前决策":
            lines.append(f"  当前决策: {value['标题']}")
            for field, content in value.items():
                if field=='奖励' and isinstance(content,dict) and all(isinstance(number,int) for number in content):
                    for number,item in content.items():
                        if isinstance(item,dict) and len(item)==1:
                            title,cards=next(iter(item.items()))
                            lines.append(f'    {number}: {title}')
                            lines.extend('      - '+card for card in cards)
                        else:
                            lines.append(f'    {number}: {item}')
                elif field=='移除一张牌':
                    lines.append('    移除一张牌, '+str(content))
                elif field not in {"标题", "选项"}:
                    lines.extend("    " + line for line in yaml.dump({field:content},Dumper=_DecisionDumper,allow_unicode=True,sort_keys=False,width=10000).rstrip("\n").split("\n"))
            for row in value["选项"]:
                if "小标题" in row:
                    lines.append(f"    {row['小标题']}:")
                elif "动作" in row:
                    lines.append(f"    - {row['动作']}: {row['说明']}")
                else:
                    lines.append(f"    - {row['说明']}")
        else:
            lines.extend("  " + line for line in format_text({key: value}).rstrip("\n").split("\n"))
    rest = {key: value for key, value in payload.items() if key != heading}
    text = "\n".join(lines) + "\n"
    return text + (format_text(rest) if rest else "")


def _tight_candidate(text: str) -> str:
    head,sep,stats=text.partition(' | ')
    return head+sep+re.sub(r' (?=[火精店问怪][0-9])','',stats)


def _expand_candidate(text: str) -> str:
    head,sep,stats=text.partition(' | ')
    return head+sep+re.sub(r'(?<=[0-9])(?=[火精店问怪])',' ',stats)


def _candidate_lines(rows):
    known={}
    previous={}
    room_pattern=r'(?:战|精|火|店|宝|先古|首领|\?)\([0-9]+,[0-9]+\)'
    for row in rows:
        number,label=row['编号'],row['说明']
        head,sep,tail=label.partition('→')
        choices=[_tight_candidate(label)]
        if sep and head.count('(')==head.count(')') and tail in known:
            choices.append(f'{head}→[同第{known[tail]}条后续]')
        new_rooms=re.findall(room_pattern,label)
        for old_number,old in previous.items():
            old_rooms=re.findall(room_pattern,old)
            if len(old_rooms)!=len(new_rooms):
                continue
            changed=[(a,b) for a,b in zip(old_rooms,new_rooms,strict=True) if a!=b]
            if len(changed)==1:
                a,b=changed[0]
                if old.count(a)==1 and old.replace(a,b,1)==label:
                    choices.append(f'同第{old_number}条，{a}改为{b}')
        yield number,min(choices,key=len)
        previous[number]=label
        if sep and tail not in known:
            known[tail]=number


def _decode_candidates(rows):
    result=[]
    known={}
    for row in ([rows] if isinstance(rows,dict) else rows):
        for number,value in row.items():
            match=re.fullmatch(r'(.*?)→\[同第([0-9]+)条后续\]',value)
            replacement=re.fullmatch(r'同第([0-9]+)条，(.+)改为(.+)',value)
            if replacement:
                label=known[int(replacement[1])].replace(replacement[2],replacement[3],1)
            else:
                label=match[1]+'→'+known[int(match[2])].partition('→')[2] if match else _expand_candidate(value)
            known[number]=label
            result.append({'编号':number,'说明':label})
    return result


def _candidate_block(lines: list[str], index: int):
    for line in lines[index + 1:]:
        if not line.startswith("    "):
            break
        yield line


def parse_compact_text(text: str) -> dict[str, Any]:
    """``format_compact_text`` 的逆变换，用于核对文本与 JSON 表达同一 payload。"""
    lines = text.rstrip("\n").split("\n")
    if lines[0] not in {"公开局面:", "飞鞋路线展开:", "先古后续选择:", "局面更新:"}:
        raise ValueError("缺少公开局面或后续选择页")
    heading = lines[0][:-1]
    snapshot: dict[str, Any] = {SUMMARY: lines[1][2:]} if heading == "公开局面" else {}
    chunk: list[str] = []

    def flush() -> None:
        if chunk:
            snapshot.update(yaml.safe_load("\n".join(line[2:] for line in chunk)))
            chunk.clear()

    i = 2 if heading == "公开局面" else 1
    while i < len(lines) and lines[i].startswith("  "):
        line = lines[i]
        key = line[2:].split(": ", 1)[0]
        if (key in _RAW_LINES or key == SUMMARY) and not line.startswith("   "):
            flush()
            # 全程计划路线是一个字段；续接时整体替换，需要分段时按当前房间坐标定位。
            snapshot[key] = line[2:].split(": ", 1)[1]
        elif line.startswith("  自动: "):
            flush()
            snapshot.setdefault("自动", []).append(line.removeprefix("  自动: "))
        elif line.endswith(":") and line[2:-1] in CANDIDATE_TITLES:
            flush()
            sections = yaml.safe_load("\n".join(_candidate_block(lines, i)))
            snapshot[line[2:-1]] = {section: _decode_candidates(rows) for section,rows in sections.items()}
            i += sum(1 + len(rows) for rows in sections.values())
        elif line.startswith("  当前决策: "):
            flush()
            rows: list[dict[str, Any]] = []
            extras: dict[str, Any] = {}
            while i + 1 < len(lines) and lines[i + 1].startswith("    "):
                i += 1
                item = lines[i][4:]
                match = re.match(r"- (\d+): (.*)$", item)
                reward=re.fullmatch(r'([0-9]+): (.*)',item)
                if reward:
                    number,title=int(reward[1]),reward[2]
                    cards=[]
                    while i+1<len(lines) and lines[i+1].startswith('      - '):
                        i+=1
                        cards.append(lines[i].removeprefix('      - '))
                    extras.setdefault('奖励',{})[number]={title:cards} if cards or re.fullmatch(r'卡牌（[0-9]+选一）',title) else title
                elif item.startswith('移除一张牌, '):
                    extras['移除一张牌']=item.removeprefix('移除一张牌, ')
                elif match:
                    rows.append({"动作": int(match[1]), "说明": match[2]})
                elif item.startswith("- "):
                    rows.append({"说明": item[2:]})
                elif ": " in item or (i + 1 < len(lines) and lines[i + 1].startswith("      ")):
                    block = [item]
                    while i + 1 < len(lines) and lines[i + 1].startswith("      "):
                        i += 1
                        block.append(lines[i][4:])
                    extras.update(yaml.safe_load("\n".join(block)))
                else:
                    rows.append({"小标题": item.removesuffix(":")})
            snapshot["当前决策"] = {"标题": line[len("  当前决策: "):], **extras, "选项": rows}
        else:
            chunk.append(line)
        i += 1
    flush()
    rest = yaml.safe_load("\n".join(lines[i:])) if i < len(lines) else None
    from sim.strategic_wire import decode
    return decode({heading: snapshot, **(rest or {})})
