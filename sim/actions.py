"""当步合法动作的中文编号；只从唯一公开观察生成标签。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

from public_menu import page_actions
from sim.compact_route_variants import VariantSegments, first_rooms
from sim.compact_routes import BACK, FRONT
from sim.decision_view import SKIP_STOLEN_CARD_ZH, STOLEN_CARD_REWARD_ZH
from sim.deck_choices import TARGET_PURPOSES
from sim.env import POTION_SIDE_ACTIONS, Action, SpireEnv
from sim.json_render import format_json
from sim.map_view import public_map_from_env
from sim.mapfmt import Coord, room_label
from sim.observation import MAP_LAYOUTS, ObservationBuilder, _map_last
from sim.render import format_text
from sim.route_groups import RouteGroupPlan
from strategic_prompt import USER_INPUT_HEADER

_VERBS = {
    "event_choice": "选择事件选项",
    "rest_option": "选择篝火选项",
    "pick_card_reward": "领取卡牌奖励",
    "reclaim_stolen_card": STOLEN_CARD_REWARD_ZH,
    "skip_stolen_card": SKIP_STOLEN_CARD_ZH,
    "pick_boss_relic": "领取遗物",
    "shop_buy_card": "购买卡牌",
    "shop_buy_relic": "购买遗物",
    "shop_buy_potion": "购买药水",
    "shop_remove_card": "付费移除牌",
    "remove_deck_card": "移除牌",
    "upgrade_deck_card": "升级牌",
    "transform_deck_card": "变化牌",
    "enchant_deck_card": "附魔牌",
    "grant_deck_card": "获得牌",
    "smith_card": "锻造牌",
    "pick_relic_reward": "领取当前遗物奖励",
    "skip_relic": "跳过遗物奖励",
    "confirm_deck_selection": "确认已选牌",
    "cancel_deck_selection": "取消选牌并返回",
    "reroll_card_reward": "重抽卡牌奖励",
    "collect_treasure": "打开宝箱",
    "sacrifice_card_reward": "献祭本次卡牌奖励",
    "leave_shop": "离开当前商店或篝火",
}


def _indexed(items: list[dict[str, Any]], index: int) -> str | None:
    for item in items:
        number = item.get("编号")
        if number == index or isinstance(number, list) and index in number:
            return item.get("名称")
    return None


def action_label(action: Action, snapshot: dict[str, Any]) -> str:
    """标签不查询引擎；仅同名歧义时由菜单补充定位编号。"""
    kind = action["action"]
    decision = snapshot.get("当前决策", {})
    if kind == "move":
        raise ValueError("移动说明需要公开地图目标，请使用 prepare_actions")
    if kind == "potion_swap":
        slot = action["discard_slot"]
        return "放弃新药水" if slot is None else f"用新药水替换槽位{slot}的药水"
    if kind in {"claim_reward", "skip_reward", "sacrifice_reward", "leave_rewards"}:
        from sim.reward_menu import reward_labels

        return reward_labels(action)
    if kind == "pick_card_reward" and action.get("idx") is None:
        return "跳过本次卡牌奖励"
    if kind in {"pick_relic_reward", "skip_relic"}:
        options = decision.get("选项", [])
        reward = options[0] if options else {}
        name = reward.get("名称", "遗物")
        if kind == "skip_relic":
            return f"跳过遗物【{name}】"
        description = reward.get("效果说明", "")
        return f"领取遗物【{name}】：{description}"
    if kind not in _VERBS:
        raise ValueError("当前合法动作尚无中文标签")
    verb = _VERBS[kind]
    index = action.get("deck_idx", action.get("idx"))
    if kind in TARGET_PURPOSES:
        purpose = TARGET_PURPOSES[kind][0]
        for group in decision.get("目标牌组", []):
            if group.get(
                "用途", decision.get("用途")
            ) == purpose and index in group.get("编号", []):
                return f"{verb}：{group['名称']}"
    if index is None:
        return verb
    pool = decision.get("选项", [])
    if kind.startswith("shop_buy_"):
        field = {
            "shop_buy_card": "卡牌",
            "shop_buy_relic": "遗物",
            "shop_buy_potion": "药水",
        }[kind]
        pool = decision.get(field, [])
    if kind == "shop_remove_card" or "deck_idx" in action:
        pool = snapshot.get("牌组", [])
    name = _indexed(pool, index)
    if name:
        return f"{verb}：{name}"
    if kind == "pick_card_reward" and "牌包" in decision:
        names = "、".join(card["名称"] for card in decision["牌包"][index])
        return f"领取牌包：{names}"
    # 事件／篝火／选牌屏当前仍由共享观察提供页面模板，复用其中的选项文字。
    for line in reversed(decision.get("页面说明", [])):
        match = re.match(rf"^{index}:\s*(.*)", line)
        if match:
            return f"{verb}：{match[1]}"
    return f"{verb}（见当前决策说明）"


def _disambiguate_labels(
    actions: tuple[Action, ...],
    snapshot: dict[str, Any],
    labels: list[str],
) -> list[str]:
    """同名选项只补本次最终动作号，不公开另一套页面索引。"""
    counts = Counter(labels)
    result = []
    for position, (action, label) in enumerate(zip(actions, labels, strict=True), 1):
        if counts[label] == 1:
            result.append(label)
            continue
        result.append(f"{label}（动作{position}）")
    return result


@dataclass(frozen=True)
class ActionMenu:
    phase: str
    actions: tuple[Action, ...]
    snapshot: dict[str, Any]
    labels: tuple[str, ...]
    stable_order: bool = False
    _route_aliases: dict[Coord, str] | None = field(default=None, repr=False)
    map_layout: str = "full"
    _action_aliases: tuple[tuple[Action, Action], ...] = field(default=(), repr=False)
    plan_task: str = ""
    plan_moves: tuple[Action, ...] = field(default=(), repr=False)
    variant_paths: VariantSegments = field(default_factory=dict, repr=False)
    flight_moves: tuple[Action, ...] = ()
    boot_prompt: bool = False
    flight_page: bool = False
    ancient_plan: bool = False
    ancient_child: bool = False
    ordinary_menu: ActionMenu | None = field(default=None, repr=False)

    def plan_binding(self, kind: str) -> tuple[VariantSegments, tuple[Action, ...]]:
        menu = (
            self.ordinary_menu
            if kind == "compact_plan" and self.ordinary_menu is not None
            else self
        )
        return menu.variant_paths, tuple(
            a for a in menu.plan_moves if a["action"] == "move"
        )

    def equivalent_action(self, action: Action) -> Action | None:
        """将本次原始合法目标映射到代表动作；未列入本次合法动作则返回 None。"""
        mapped = next(
            (
                representative
                for original, representative in self._action_aliases
                if original == action
            ),
            action,
        )
        return next(
            (
                representative
                for representative in self.actions
                if representative == mapped
            ),
            None,
        )

    @property
    def allows_routes(self) -> bool:
        # 选牌等抢占屏可能保留map_choice阶段，此时不能移动。
        return (
            self.map_layout != "compact"
            and self.phase == "map_choice"
            and any(a["action"] == "move" for a in self.actions)
        )

    def public_actions(self) -> list[dict[str, Any]]:
        return [{"动作": i, "说明": label} for i, label in enumerate(self.labels, 1)]

    def rules(self) -> str:
        """仅返回本页面适用的规则；通用输出约定由稳定system给出。"""
        if self.ancient_child:
            parts = "／".join(self.variant_paths)
            return f"可用 {parts} 改写路线（首步有多个房间时填首步列），不写则沿用。"
        if self.ancient_plan:
            fields = "".join(f',"{part}":N' for part in self.variant_paths)
            return (
                f'同一回答选择先古选项和普通路线：{{"动作":N{fields}}}。'
                + self.segment_rules(self.variant_paths)
                + "先结算先古及后续选择，再走计划首步；只用普通连线。"
            )
        if self.plan_task:
            kinds = [a["action"] for a in self.actions]
            rules = []
            if "compact_open_flight" in kinds:
                rules.append("查看飞鞋路线不移动，也不消耗次数。")
            if (
                "compact_follow" in kinds
                and len(self.actions[kinds.index("compact_follow")]["cols"]) > 1
            ):
                rules.append('按计划走需加"首步列":C。')
            for number, kind in enumerate(kinds, 1):
                if kind not in {"compact_plan", "compact_fly"}:
                    continue
                paths, _ = self.plan_binding(kind)
                fields = "".join(f',"{part}":N' for part in paths)
                target = (
                    "上一页普通候选"
                    if self.flight_page and kind == "compact_plan"
                    else "飞鞋候选"
                    if kind == "compact_fly"
                    else "候选"
                )
                rules.append(f'选{target}用{{"动作":{number}{fields}}}。')
                rules.append(self.segment_rules(paths))
            return "".join(rules)
        if self.allows_routes:
            return (
                '选路可用{"理由":"依据","路线组":"候选2"}或完整路线表达式；'
                "首步唯一才执行，多个首步用“动作”编号明确选择。坐标为(列,行)。"
            )
        if any(a["action"] == "pick_relic_reward" for a in self.actions):
            return "当前决策中的遗物是待领取奖励，遗物区是已持有；根据本次奖励名称和效果选择领取或跳过。"
        return ""

    @staticmethod
    def segment_rules(paths: VariantSegments) -> str:
        rules = (
            "宝箱坐标须相同。"
            if set(paths) == {FRONT, BACK}
            else "各段接口坐标须相同。"
            if len(paths) > 1
            else ""
        )
        if any(len(first_rooms(row)) > 1 for row in next(iter(paths.values()))):
            rules += '候选首步有多个房间时加"首步列":C。'
        return rules

    def payload(self) -> dict[str, Any]:
        """两种格式共享同一顺序和字段；动态任务与动作放稳定观察之后。"""
        if self.ancient_child:
            payload: dict[str, Any] = {
                "先古后续选择": {"当前决策": self.snapshot["当前决策"]}
            }
        elif self.ordinary_menu is not None:
            from sim.compact_view import FLIGHT_CANDIDATES

            payload = {
                "飞鞋路线展开": {
                    key: self.snapshot[key]
                    for key in (FLIGHT_CANDIDATES, "当前决策")
                    if key in self.snapshot
                }
            }
        else:
            payload = {"公开局面": self.snapshot}
        rules = self.rules()
        if rules:
            payload["本步规则"] = rules
        covered = {row["动作"] for row in page_actions(self.snapshot)}
        remaining = [row for row in self.public_actions() if row["动作"] not in covered]
        if remaining:
            payload["合法动作"] = remaining
        return payload

    def full_payload(self) -> dict[str, Any]:
        """供房间续接的完整公开菜单；飞鞋页保留被引用的普通候选。"""
        payload = self.payload()
        if "公开局面" not in payload:
            public = dict(self.snapshot)
            if self.ordinary_menu is not None:
                for key, value in self.ordinary_menu.snapshot.items():
                    if key.startswith("路线候选（"):
                        public.setdefault(key, value)
            return {
                "公开局面": public,
                **{
                    k: v
                    for k, v in payload.items()
                    if k not in {"先古后续选择", "飞鞋路线展开"}
                },
            }
        return payload

    def prompt(self, *, format: str = "text") -> str:
        if format not in ("text", "json"):
            raise ValueError("输入格式必须为 text 或 json")
        serialize = format_text if format == "text" else format_json
        if (
            format == "text"
            and self.map_layout == "compact"
            and "概要" in self.snapshot
        ):
            from sim.compact_view import format_compact_text

            serialize = format_compact_text
        return USER_INPUT_HEADER + "\n" + serialize(self.payload())


def prepare_actions(
    env: SpireEnv,
    *,
    auto_steps: list[dict[str, Any]] | None = None,
    stable_order: bool = True,
    stable_map: bool = True,
    map_layout: str = "full",
    route_plan: RouteGroupPlan | None = None,
    full_plan_map: bool = False,
    compact_cut: str = "two",
    compact_two_room: bool = True,
    compact_flight_page: bool = False,
) -> ActionMenu:
    """先 materialize 合法动作，再从 ObservationBuilder 取公开状态。"""
    if map_layout not in MAP_LAYOUTS:
        raise ValueError("map_layout 必须为 full、brief 或 compact")
    actions = tuple(copy.deepcopy(env.legal_actions()))
    if not actions:
        raise ValueError("未结束的局面没有合法动作")
    builder = ObservationBuilder()
    snapshot = builder.observe(
        env,
        stable_order=stable_order,
        stable_map=stable_map,
        map_layout=map_layout,
        **(
            {
                "route_plan": route_plan,
                "full_plan_map": full_plan_map,
                "compact_cut": compact_cut,
                "compact_two_room": compact_two_room,
                "compact_flight_page": compact_flight_page,
            }
            if map_layout == "compact"
            else {}
        ),
    )
    action_aliases = builder._action_aliases
    if action_aliases:
        actions = tuple(
            action
            for action in actions
            if not any(
                original == action and representative != action
                for original, representative in action_aliases
            )
        )
    if map_layout == "compact" and builder._compact_actions is not None:
        actions = builder._compact_actions
    if auto_steps and map_layout == "compact":
        from sim.compact_view import compact_auto_notes

        if notes := compact_auto_notes(auto_steps):
            decision = snapshot.pop("当前决策", None)
            snapshot["自动"] = notes
            if decision is not None:
                snapshot["当前决策"] = decision
    elif auto_steps:
        history = copy.deepcopy(auto_steps)
        if stable_order:
            snapshot = {
                key: value
                for key, value in snapshot.items()
                if key not in ("层数", "当前阶段", "当前决策")
            } | {
                "自动执行步骤": history,
                **{
                    key: snapshot[key]
                    for key in ("层数", "当前阶段", "当前决策")
                    if key in snapshot
                },
            }
        else:
            snapshot["自动执行步骤"] = history
        if stable_order and map_layout == "brief":
            snapshot = _map_last(snapshot)
    published_labels = getattr(builder, "_action_labels", ())
    labels = [
        ""
        if action["action"] == "move"
        else (
            next(
                (label for original, label in published_labels if original == action),
                None,
            )
            or action_label(action, snapshot)
        )
        for action in actions
    ]
    if any(a["action"] == "move" for a in actions):
        graph = public_map_from_env(env)
        if graph.current is None:
            raise ValueError("移动动作缺少公开当前位置，不能猜测下一房")
        current = graph.nodes[graph.current]
        for i, action in enumerate(actions):
            if action["action"] != "move":
                continue
            target = (action["col"], graph.current[1] + 1)
            if target not in graph.nodes:
                raise ValueError("合法移动目标不在公开地图，不能猜测房型")
            flight = target not in current.children
            labels[i] = "前往 " + room_label(graph.nodes[target].kind, target)
            if flight:
                labels[i] += "（消耗1次飞鞋）"
    labels = _disambiguate_labels(actions, snapshot, labels)
    if (
        map_layout == "compact"
        and isinstance(snapshot.get("当前决策"), dict)
        and "概要" in snapshot
    ):
        # 移动说明要公开地图目标，只能在这里补进紧凑布局的同一选项列表。
        for row in snapshot["当前决策"]["选项"]:
            number = row.get("动作")
            if type(number) is int and actions[number - 1]["action"] == "move":
                row["说明"] = labels[number - 1]
    aliases = getattr(builder, "_route_aliases", None)
    ancient_moves = getattr(builder, "_compact_ancient_moves", ())
    return ActionMenu(
        env.phase,
        actions,
        snapshot,
        tuple(labels),
        stable_order=stable_order,
        _route_aliases=aliases,
        map_layout=map_layout,
        _action_aliases=action_aliases,
        variant_paths=getattr(builder, "_compact_variants", {}),
        ancient_plan=bool(ancient_moves),
        plan_moves=ancient_moves,
        plan_task="先古选择与制定路线" if ancient_moves else "",
        flight_moves=getattr(builder, "_compact_flights", ()),
        boot_prompt=getattr(builder, "_compact_boot_prompt", False),
        flight_page=compact_flight_page,
    )


def legal_plan_moves(
    plan: RouteGroupPlan, moves: tuple[Action, ...]
) -> tuple[Action, ...]:
    columns = {step.position[0] for step in plan.next_steps}
    allowed = tuple(a for a in moves if a["action"] == "move" and a["col"] in columns)
    return allowed if {a["col"] for a in allowed} == columns else ()


OPEN_FLIGHT_LABEL = "查看额外的飞鞋路线"
FLIGHT_TASK = "使用飞鞋更改路线"


def plan_menu(menu: ActionMenu, task: str, plan: RouteGroupPlan | None) -> ActionMenu:
    """改写只用普通候选；查看飞鞋是同一步内的追加询问。"""
    actions: tuple[Action, ...]
    rewrite = {"action": "compact_plan"}
    if task in {"岔路口", "按计划走"}:
        allowed = legal_plan_moves(plan, menu.actions) if plan is not None else ()
        if not allowed:
            raise ValueError("计划没有当前合法首步")
        labels = tuple(menu.labels[menu.actions.index(move)] for move in allowed)
        if menu.boot_prompt:
            actions = (
                {"action": "compact_follow", "cols": [a["col"] for a in allowed]},
            )
            labels = ("按计划走：" + "／".join(labels),)
        else:
            actions = allowed
            labels = tuple("按计划走：" + label for label in labels)
        if task == "岔路口" and menu.variant_paths:
            actions += (rewrite,)
            labels += ("改写计划",)
    elif menu.variant_paths:
        actions, labels = (rewrite,), (task,)
    else:
        actions, labels = menu.actions, menu.labels
    # 计划菜单是移动的改写；药水栏操作始终留在本步。
    for action, label in zip(menu.actions, menu.labels, strict=True):
        if action["action"] in POTION_SIDE_ACTIONS and action not in actions:
            actions += (action,)
            labels += (label,)
    if menu.flight_moves:
        actions += ({"action": "compact_open_flight"},)
        labels += (OPEN_FLIGHT_LABEL,)
    return _route_menu(menu, task, actions, labels)


def flight_menu(menu: ActionMenu, ordinary: ActionMenu, charges: int) -> ActionMenu:
    """保留第一页可执行选项，将最后的查看动作替换为飞行改写。"""
    assert (
        menu.flight_page
        and charges > 0
        and ordinary.actions[-1]["action"] == "compact_open_flight"
    )
    actions, labels = ordinary.actions[:-1], ordinary.labels[:-1]
    if menu.variant_paths:
        actions += ({"action": "compact_fly"},)
        labels += (f"飞行并改写计划（飞鞋 {charges}→{charges - 1}）",)
    return replace(
        _route_menu(menu, FLIGHT_TASK, actions, labels), ordinary_menu=ordinary
    )


def _route_menu(
    menu: ActionMenu, task: str, actions: tuple[Action, ...], labels: tuple[str, ...]
) -> ActionMenu:
    page = {
        "标题": task,
        "选项": [{"动作": i, "说明": label} for i, label in enumerate(labels, 1)],
    }
    return replace(
        menu,
        actions=actions,
        labels=labels,
        snapshot={**menu.snapshot, "当前决策": page},
        plan_task=task,
        plan_moves=menu.actions,
    )


def execute_action(env: SpireEnv, action: Action) -> None:
    """合并锻造按相同引擎动作执行，公开目标必须与预览时一致。"""
    if action["action"] == "compact_smith":
        env.step(action["rest"])
        target = action["target"]
        if target not in env.legal_actions():
            raise RuntimeError("锻造目标与公开预览不一致")
        env.step(target)
    else:
        env.step(action)


def execute_auto_step(env: SpireEnv, menu: ActionMenu, *, step: int) -> dict[str, Any]:
    """战略屏仅有一个合法动作时执行，返回可供日志和下次决策复用的公开记录。"""
    if env.in_combat or len(menu.actions) != 1:
        raise ValueError("自动执行要求非战斗屏恰好有一个合法动作")
    execute_action(env, menu.actions[0])
    return {"步": step, "层数": env.floor, "说明": menu.labels[0]}


@dataclass(frozen=True)
class Decision:
    number: int | None = None
    route: str | None = None
    segments: dict[str, int] | None = None
    first_col: int | None = None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON字段重复")
        result[key] = value
    return result


def parse_decision(output: str, menu: ActionMenu) -> Decision:
    """只接受最终 JSON，不把理由、代码或其他正文当成动作。"""
    try:
        value = json.loads(output, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("需要一个有效JSON对象") from exc
    number_fields = set(menu.variant_paths) | set(menu.plan_binding("compact_plan")[0])
    plan_fields = {"首步列"} | number_fields
    fields = {"动作", "路线组", "理由"} | (plan_fields if menu.plan_task else set())
    if not isinstance(value, dict) or set(value) - fields:
        raise ValueError("JSON包含未支持的字段或不是对象")
    if "理由" in value and not isinstance(value["理由"], str):
        raise ValueError("理由必须是字符串")
    if ("动作" in value) == ("路线组" in value):
        raise ValueError("动作和路线组必须且只能选择一个")
    if "动作" in value:
        number = value["动作"]
        if type(number) is not int or not 1 <= number <= len(menu.actions):
            raise ValueError("动作编号不在本次合法范围内")
        action = menu.actions[number - 1]
        first_col = value.get("首步列")
        if "首步列" in value and (type(first_col) is not int or first_col < 0):
            raise ValueError("首步列必须是非负整数")
        if menu.ancient_child:
            numbers = {key: value[key] for key in value.keys() & number_fields}
            return Decision(
                number=number, segments=numbers or None, first_col=first_col
            )
        if action["action"] in {"compact_plan", "compact_fly"} or (
            menu.ancient_plan and action["action"] == "event_choice"
        ):
            paths, _ = menu.plan_binding(action["action"])
            if (
                numbers := {key: value[key] for key in value.keys() & number_fields}
            ).keys() != paths.keys():
                raise ValueError("请填写所选路线的全部路段编号")
            return Decision(number=number, segments=numbers, first_col=first_col)
        if action["action"] == "compact_follow":
            cols = action["cols"]
            if number_fields & value.keys() or (len(cols) > 1 and first_col is None):
                raise ValueError("按计划走只需动作号；计划有多个首步时填写首步列")
            if first_col is not None and first_col not in cols:
                raise ValueError("首步列不在计划中")
            return Decision(number=number, first_col=first_col)
        if plan_fields & value.keys():
            raise ValueError("此动作不需要路线字段")
        return Decision(number=number)
    route = value["路线组"]
    if not menu.allows_routes or not isinstance(route, str) or not route.strip():
        raise ValueError("路线组必须是地图阶段的非空字符串")
    return Decision(route=route)


def resolve_decision(env: SpireEnv, menu: ActionMenu, decision: Decision) -> Action:
    """绑定同次动作列表；路线组由现有语法校验并绑定，只返回一个合法首步。"""
    if decision.number is not None:
        return copy.deepcopy(menu.actions[decision.number - 1])
    if decision.route is None:
        raise ValueError("缺少动作或路线组")
    old_group = env.route_group
    old_plan, old_act = env.route_plan, env.route_plan_act
    try:
        env.set_route_group(decision.route, aliases=menu._route_aliases)
        allowed = env.route_group_actions()
        if not allowed or any(action not in menu.actions for action in allowed):
            raise ValueError("路线组没有本次允许的合法首步")
        if len(allowed) != 1:
            choices = "；".join(
                f"{i}：{label}"
                for i, (action, label) in enumerate(
                    zip(menu.actions, menu.labels, strict=True), 1
                )
                if action in allowed
            )
            raise ValueError(
                '路线组有多个合法首步，请用{"理由":"具体选择依据","动作":N}明确选择。本组可选首步：'
                + choices
            )
        return copy.deepcopy(allowed[0])
    except ValueError as exc:
        env.route_group = old_group
        env.route_plan, env.route_plan_act = old_plan, old_act
        raise ValueError("路线组无法绑定当前公开地图：" + str(exc)) from None
