"""spire-mentor 模拟器的统一封装（主方案阶段 0 组件 1）。

数据生成、评测、RL 环境都只通过这一层访问模拟器；以后换模拟器或升级版本只改这里。

约定
- 动作一律用模拟器的“整局动作”字典：{"action": "play_card", "hand_idx": 0, "target_index": 0} 等。
- 搜索默认用 beliefdraw（诚实模式）：根节点只依赖玩家可见信息，不读真实抽牌顺序和随机数游标。
  clairvoyant（上帝视角）只允许在测试里当对照，不得用于生成标签或评测。
"""

from __future__ import annotations

import copy
import importlib
import json
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sim.compact_battle import BattleSummary
    from sim.mapfmt import Coord, PublicMap
    from sim.route_groups import RouteGroupPlan

def _backend() -> Any:
    """仅模拟器执行时加载 Rust 扩展；原生宿主页面不依赖该扩展。"""
    return importlib.import_module("sts2_rs")


Action = dict[str, Any]
POTION_SIDE_ACTIONS = frozenset({"use_potion", "discard_potion"})

CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")
HONEST = "beliefdraw"
GAME_VERSION = "v0.111.0"  # 训练与评测的基准游戏版本（2026-11-14 定）
# 训练数据与正常对局共用；上游补全后从此处逐个移除。
EXCLUDED_EVENT_IDS = (
    "ABYSSAL_BATHS",
    "FAKE_MERCHANT",
    "PUNCH_OFF",
    "SPIRALING_WHIRLPOOL",
    "SUNKEN_TREASURY",
    "TRIAL",
    "WATERLOGGED_SCRIPTORIUM",
    "WELCOME_TO_WONGOS",
    "WOOD_CARVINGS",
)


def action_key(a: Action) -> str:
    """动作的规范化字符串，用作字典键和比较。"""
    return json.dumps(a, sort_keys=True, ensure_ascii=False)


def combat_to_run_action(a: Action) -> Action:
    """战斗搜索的动作格式 → 整局动作格式。"""
    kind = a["action"]
    if kind == "play":
        return {"action": "play_card", "hand_idx": a["card_index"], "target_index": a.get("target_index")}
    if kind in ("drink_potion", "potion"):
        return {"action": "drink_potion", "potion_slot": a["slot"], "target_index": a.get("target_index")}
    if kind == "choose":
        return {"action": "combat_resolve_choice", "option": a["index"]}
    if kind == "end_turn":
        return {"action": "end_turn"}
    raise ValueError(f"未知的战斗动作: {a}")


class SpireEnv:
    """一局游戏。接口：reset / legal_actions / step / clone / mcts。"""

    def __init__(self) -> None:
        self.rm: Any = None
        self.seed = 0
        self.character = "Ironclad"
        self.ascension = 0
        self.version = GAME_VERSION
        self.neow_start = True
        self.mode = "parity"
        self.player_choices = False
        self.interactive_potion_swap = False
        self.excluded_events: tuple[str, ...] = EXCLUDED_EVENT_IDS
        self._ancient_entries: dict[int, tuple[int, int]] = {}
        self._observed_visits: dict[int, set[tuple[int, int]]] = {}
        self._entered_rooms: dict[int, dict[Coord, tuple[str, str | None]]] = {}
        self._offpath_flights_used = 0
        self._compact_relic_counts: dict[str, int] | None = None
        self._compact_battle = False
        self._battle_enemies: tuple[str, ...] | None = None
        self._battle_entry_hp: int | None = None
        self._finished_battle: tuple[tuple, BattleSummary] | None = None
        self.route_plan: tuple[tuple[int, int], ...] = ()
        self.route_plan_act: int | None = None
        self.route_group: RouteGroupPlan | None = None

    # ---- 生命周期 ----
    def reset(
        self, seed: int, character: str = "Ironclad", ascension: int = 0, game_version: str = GAME_VERSION,
        *, mode: str = "parity", interactive_potion_swap: bool = False, neow_start: bool = True,
        excluded_events: Iterable[str] | None = EXCLUDED_EVENT_IDS,
        interactive_stolen_card_reward: bool = False, player_choices: bool | None = None,
    ) -> SpireEnv:
        """正常开局经历涅奥；excluded_events=None/() 关闭，其他序列替换默认名单。

        mode="agent" 开放遗物／事件触发的删牌、升级、变化（含附魔）目标选择，
        并直接领取事件遗物；parity 保留这些效果的自动结算。商店删牌与篝火锻造两模式均可选目标。
        药水满槽替换和被偷牌奖励独立于 mode。被偷牌默认自动取回，模型对局显式启用取回／跳过。
        agent 默认开启选敌、主动弃药、战斗外用药及宝箱领／跳；冻结协议显式关闭。
        自选奖励额外要求 mode="agent" 且显式传入 player_choices=True。
        neow_start=False 仅用于明确标注的独立测试夹具。
        """
        if character not in CHARACTERS:
            raise ValueError(f"未知角色 {character!r}，可选 {CHARACTERS}")
        if isinstance(excluded_events, (str, bytes)):
            raise TypeError("excluded_events 必须是事件 ID 字符串序列或 None")
        provided = tuple(excluded_events) if excluded_events is not None else ()
        if any(not isinstance(item, str) for item in provided):
            raise TypeError("excluded_events 必须是事件 ID 字符串序列或 None")
        exclusions = tuple(dict.fromkeys(provided))
        self.seed, self.character, self.ascension = seed, character, ascension
        self.version = game_version
        self.neow_start = neow_start
        self.mode = mode
        self.player_choices = mode == "agent" if player_choices is None else player_choices
        self.interactive_potion_swap = interactive_potion_swap
        self.excluded_events = exclusions
        self._ancient_entries = {}
        self._observed_visits = {}
        self._entered_rooms = {}
        self._offpath_flights_used = 0
        self._compact_relic_counts = None
        self._compact_battle = False
        self._battle_enemies = None
        self._battle_entry_hp = None
        self._finished_battle = None
        self.route_plan = ()
        self.route_plan_act = None
        self.route_group = None
        options: dict[str, Any] = {
            "seed": seed, "character": character, "ascension_level": ascension,
            "game_version": game_version, "neow_start": neow_start,
            "mode": mode, "interactive_potion_swap": interactive_potion_swap,
        }
        if player_choices is not None:
            options["player_choices"] = player_choices
        if exclusions:
            options["excluded_events"] = list(exclusions)
        if interactive_stolen_card_reward:
            options["interactive_stolen_card_reward"] = True
        try:
            self.rm = _backend().RunManager(**options)
        except TypeError as exc:
            if (exclusions and "excluded_events" in str(exc)) or (
                interactive_stolen_card_reward and "interactive_stolen_card_reward" in str(exc)
            ):
                raise RuntimeError(
                    "sts2_rs 缺少整局补丁。请在仓库根目录运行 "
                    "bash sim/patches/build_sts2_rs.sh，然后重启 Python 进程。"
                ) from exc
            raise
        self._remember_ancient_entry()
        return self

    def clone(self) -> SpireEnv:
        """完整复制当前局面（含随机数状态），用于反事实：同一局面试不同选择。"""
        other = SpireEnv()
        other.seed, other.character, other.ascension = self.seed, self.character, self.ascension
        other.version = self.version
        other.neow_start = self.neow_start
        other.mode = self.mode
        other.player_choices = self.player_choices
        other.interactive_potion_swap = self.interactive_potion_swap
        other.excluded_events = self.excluded_events
        other._ancient_entries = dict(self._ancient_entries)
        other._observed_visits = {act: set(coords) for act, coords in self._observed_visits.items()}
        other._entered_rooms = {act: dict(rooms) for act, rooms in self._entered_rooms.items()}
        other._offpath_flights_used = self._offpath_flights_used
        other._compact_relic_counts = None if self._compact_relic_counts is None else dict(self._compact_relic_counts)
        other.route_plan, other.route_plan_act = self.route_plan, self.route_plan_act
        other.route_group = copy.deepcopy(self.route_group)
        other.rm = self.rm.clone()
        other._finished_battle = self._finished_battle
        return other

    # ---- 观察 ----
    @property
    def phase(self) -> str:
        return self.rm.phase()

    @property
    def in_combat(self) -> bool:
        return self.rm.phase() == "combat"

    @property
    def is_over(self) -> bool:
        return self.rm.is_over()

    @property
    def won(self) -> bool:
        return bool(self.rm.player_won)

    @property
    def floor(self) -> int:
        return self.rm.total_floor()

    @property
    def game_version(self) -> str:
        return self.rm.game_version

    def combat_state(self) -> Any:
        return self.rm.combat_state() if self.in_combat else None

    def _remember_ancient_entry(self) -> None:
        """初始 Neow 入场的明确证据；后续幕仅凭实际动作导致的跨幕记录。"""
        if self.rm is None:
            return
        rm = self.rm
        if not (self.neow_start and rm.act_index == 1 and rm.phase() == "event" and rm.current_event_name() == "Neow"):
            return
        room = rm.current_room()
        if room is not None and room["room_type"] == "event" and rm.map_coord() is None:
            self._record_ancient_entry()

    def _record_ancient_entry(self) -> None:
        if self.rm is None:
            return
        rm = self.rm
        visible = rm.full_map() or {}
        entries = [(n["col"], n["row"]) for row in visible.get("rows", []) for n in row
                   if n["row"] == 0 and n["type"] == "Ancient"]
        if len(entries) == 1:
            self._ancient_entries[rm.act_index] = entries[0]
            self._observed_visits.setdefault(rm.act_index, set()).add(entries[0])

    def visible_map(self) -> dict[str, Any] | None:
        """公开地图及真实入场／移动记录；补上游缺失标记，不改引擎或猜测历史。"""
        if self.rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        visible = copy.deepcopy(self.rm.full_map())
        if visible is None:
            return None
        act = self.rm.act_index
        entered = self._ancient_entries.get(act)
        if entered is not None and self.rm.map_coord() is None and visible.get("current_coord") is None:
            visible["current_coord"] = {"col": entered[0], "row": entered[1]}
        raw_current = visible.get("current_coord")
        current = (raw_current["col"], raw_current["row"]) if raw_current else None
        visits = self._observed_visits.get(act, set())
        flags = {}
        for row in visible["rows"]:
            for node in row:
                coord = node["col"], node["row"]
                node["visited"] = node["visited"] or coord in visits or coord == current
                node["current"] = coord == current
                flags[coord] = node["visited"]
        for slot in ("boss", "second_boss"):
            node = visible.get(slot)
            if node is not None:
                coord = node["col"], node["row"]
                node["visited"] = flags.get(coord, False) or coord in visits or coord == current
                node["current"] = coord == current
        return visible

    def prior_rooms(self) -> tuple[tuple[Coord, str, str | None], ...]:
        """本幕已经离开的房间；房型在真实入房时记录，问号结果不从后续阶段推断。"""
        if self.rm is None or (position := self.rm.map_coord()) is None:
            return ()
        return tuple((coord, kind, resolved) for coord, (kind, resolved) in
                     self._entered_rooms.get(self.rm.act_index, {}).items() if coord[1] < position[1])

    def _record_entered_room(self, act: int, position: Coord) -> None:
        assert self.rm is not None
        rows = (self.rm.full_map() or {}).get("rows", ())
        kind = next((node["type"] for row in rows for node in row
                     if node and (node["col"], node["row"]) == position), None)
        if kind is None:
            return
        room = self.rm.current_room() if kind == "Unknown" else None
        resolved = room["room_type"] if room and tuple(room.get("map_coord") or ()) == position else None
        self._entered_rooms.setdefault(act, {})[position] = (kind, resolved)

    @property
    def flight_charges_left(self) -> int:
        """飞鞋次数：v0.111.0 固定3次，仅扣除实际选择的非连线移动。"""
        if self.rm is None or not any(r.rsplit(".", 1)[-1] == "WINGED_BOOTS" for r in self.rm.relics()):
            return 0
        return max(0, 3 - self._offpath_flights_used)

    def compact_relic_counts(self, relics: list[str]) -> dict[str, int]:
        """紧凑战略页启用已核验的跨战计数，不改变其他观察入口。"""
        from sim.compact_relics import initial_counts, relic_id

        owned = {relic_id(key) for key in relics}
        if self._compact_relic_counts is None:
            self._compact_relic_counts = initial_counts(owned) if self.floor == 0 and "TOY_BOX" not in owned else {}
        counts = {key: n for key, n in self._compact_relic_counts.items() if key in owned}
        if "WINGED_BOOTS" in owned and (left := self.flight_charges_left) > 0:
            counts["WINGED_BOOTS"] = left
        return counts

    def set_route_plan(self, coords: list[tuple[int, int]]) -> None:
        """记录战略层提供的计划，不执行移动；后续偏离时由显示层标记需重规划。"""
        if self.rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        if any(not isinstance(c, (tuple, list)) or len(c) != 2 or any(type(v) is not int for v in c) for c in coords):
            raise ValueError("计划路线必须使用整数坐标（列，行）")
        self.route_plan = tuple((c[0], c[1]) for c in coords)
        self.route_plan_act = self.rm.act_index
        self.route_group = None

    def set_route_group(self, choice: int | str | dict[str, Any], *, aliases: dict[Coord, str] | None = None) -> RouteGroupPlan:
        """绑定路线组；aliases 仅定位自由式入口，合法性仍按当前可达图核对。

        不执行动作；成功后清除点坐标计划，失败保持旧计划。
        """
        from sim.route_groups import plan_from_env

        plan = plan_from_env(self, choice, aliases=aliases)
        self.route_group = plan
        self.route_plan, self.route_plan_act = (), None
        return plan

    def route_group_summary(self, *, public_graph: PublicMap | None = None, compact: bool = False, lang: str = "zhs") -> dict[str, Any] | None:
        """公开计划状态/剩余表达式/全部首步；不推进事件或游戏 RNG。"""
        if self.route_group is None:
            return None
        if self.rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        plan = copy.deepcopy(self.route_group)
        if public_graph is None:
            from sim.map_view import public_map_from_env

            try:
                public_graph = public_map_from_env(self)
            except ValueError:
                plan.invalidate("当前公开地图不可用，需重新规划")
        if public_graph is not None:
            plan.reconcile(public_graph, self.rm.act_index)
        return plan.summary(compact=compact, lang=lang)

    def route_group_actions(self) -> list[Action]:
        """仅在 map_choice 返回当前计划允许的真实合法 move，不自动执行。"""
        if self.rm is None or self.phase != "map_choice" or self.route_group is None:
            return []
        summary = self.route_group_summary(compact=True)
        if summary is None or summary["status"] != "active":
            return []
        columns = {step["position"]["column"] for step in summary["next_steps"]}
        return [action for action in self.legal_actions() if action.get("action") == "move" and action.get("col") in columns]

    def step_route_group(self) -> Action:
        """仅在合法首步唯一时执行一个动作；多个首步需调用者明确选择。"""
        if self.rm is None or self.phase != "map_choice":
            raise ValueError("路线组只能在 map_choice 阶段执行一个首步")
        actions = self.route_group_actions()
        if not actions:
            raise ValueError("当前路线组没有允许的合法首步，需检查计划状态或重新规划")
        if len(actions) != 1:
            raise ValueError("当前路线组有多个合法首步，请明确选择动作后调用 step")
        action = actions[0]
        self.step(action)
        return action

    def enable_compact_battle_summary(self) -> None:
        if not self._compact_battle:
            self._compact_battle = True
            if hasattr(self.rm, "set_record_combat_log"):
                self.rm.set_record_combat_log(True)

    def _battle_room(self) -> tuple:
        return self.rm.act_index, self.floor, self.rm.map_coord()

    def compact_finished_battle(self) -> BattleSummary | None:
        if self._finished_battle is not None and self._finished_battle[0] == self._battle_room():
            return self._finished_battle[1]
        return None

    def _finish_compact_battle(self) -> None:
        from sim.compact_battle import summarize_battle

        assert self._battle_enemies is not None
        cs = self.rm.combat_state()
        terminal = _backend().state_to_dict(cs) if cs is not None and cs.terminal_value()[0] else None
        rows = (self.rm.combat_log() if terminal is not None and hasattr(self.rm, "combat_log_dropped")
                and not self.rm.combat_log_dropped() else None)
        summary = summarize_battle(self._battle_enemies, terminal, rows, self._battle_entry_hp)
        self._finished_battle = self._battle_room(), summary
        self._battle_enemies = None

    def _movement_context(self) -> tuple | None:
        if self.rm is None:
            return None
        phase = self.phase
        tracked_owned = set(self.rm.relics()) if self._compact_relic_counts is not None else set()
        if self._compact_battle and phase == "combat" and self._battle_enemies is None:
            cs = self.combat_state()
            data = _backend().state_to_dict(cs) if cs is not None else {}
            self._battle_enemies = tuple(e["kind"] for e in data.get("encounter", ()) if e.get("kind"))
            self._battle_entry_hp = data.get("player", {}).get("hp")
        if phase != "map_choice":
            return self.rm.act_index, None, set(), 0, phase, tracked_owned
        view = self.visible_map() or {}
        coord = view.get("current_coord")
        current = (coord["col"], coord["row"]) if coord else None
        children = set()
        if current is not None:
            # 当前幕的平铺公开图包含第一 Boss 到第二 Boss 的连线；full_map.rows 可能省略它。
            for node in self.rm.act_map() or []:
                if (node["col"], node["row"]) == current:
                    children = {tuple(p) for p in node["children"]}
        return self.rm.act_index, current, children, self.flight_charges_left, phase, tracked_owned

    def _record_movement(self, before: tuple | None, action: Action | None) -> None:
        if self.rm is None:
            return
        if before is not None:
            act, current, children, charges, phase, tracked_owned = before
            if self._compact_battle and phase == "combat" and not self.in_combat and self._battle_enemies is not None:
                self._finish_compact_battle()
            if self._compact_relic_counts is not None and not self.in_combat:
                from sim.compact_relics import finished_counts, initial_counts, relic_id

                owned = {relic_id(r) for r in self.rm.relics()}
                if phase == "combat":
                    counts = finished_counts(self.rm, owned)
                else:
                    counts = {key: n for key, n in self._compact_relic_counts.items() if key in owned}
                if "TOY_BOX" not in owned:
                    # 精英奖品可在战斗结束动作中取得，此时旧战斗快照还没有该遗物。
                    for key, value in initial_counts(owned - {relic_id(r) for r in tracked_owned}).items():
                        counts.setdefault(key, value)
                self._compact_relic_counts = counts
            if self.rm.act_index == act + 1:
                # 由本次真实 Boss 奖励／先古结算等动作触发跨幕，已进入新幕先古。
                self._record_ancient_entry()
            if phase == "map_choice" and action is not None and action.get("action") == "move":
                target = self.rm.map_coord()
                if self.rm.act_index == act and target is not None and tuple(target) != current:
                    self._observed_visits.setdefault(act, set()).add(tuple(target))
                    self._record_entered_room(act, tuple(target))
                    if current is not None and tuple(target) not in children and charges > 0:
                        self._offpath_flights_used += 1
                    if self.route_group is not None:
                        self.route_group.advance(tuple(target), self.flight_charges_left, act)
        if self.route_group is not None:
            if self.rm.act_index != self.route_group.act:
                self.route_group.invalidate("已跨幕，需重新规划")
            else:
                coord = self.rm.map_coord()
                if coord is None:
                    raw = (self.visible_map() or {}).get("current_coord")
                    coord = (raw["col"], raw["row"]) if raw else None
                self.route_group.check_state(self.rm.act_index, tuple(coord) if coord is not None else None, self.flight_charges_left)
        self._remember_ancient_entry()

    def legal_actions(self) -> list[Action]:
        # 事件房间要先“落地”才有真实选项（与 spire-mentor 自己的驱动循环一致）
        if self.rm.phase() == "event":
            self.rm.materialize_event()
        return list(self.rm.available_actions())

    def summary(self) -> dict[str, Any]:
        rm = self.rm
        return {
            "seed": self.seed,
            "character": self.character,
            "ascension": self.ascension,
            "game_version": self.version,
            "neow_start": self.neow_start,
            "excluded_events": list(self.excluded_events),
            "phase": rm.phase(),
            "act": rm.act_index,  # 上游接口从 1 开始，不是数组下标
            "floor": rm.total_floor(),
            "hp": rm.current_hp,
            "max_hp": rm.max_hp,
            "gold": rm.gold,
            "over": rm.is_over(),
            "won": bool(rm.player_won),
        }

    # ---- 行动 ----
    def step(self, action: Action) -> str:
        before = self._movement_context()
        result = self.rm.take_action(action)
        self._record_movement(before, action)
        return result

    # ---- 搜索 ----
    def mcts(self, sims: int = 1000, seed: int = 0, hidden_info: str = HONEST) -> list[dict[str, Any]]:
        """对当前战斗局面做一次搜索。

        返回与 legal_actions() 顺序一致的列表，每项：
        {"action": 整局动作, "visits", "q", "p_win", "mean_final_hp", "is_best"}。
        单线程，所以同一 (局面, sims, seed) 的结果可复现。
        """
        cs = self.combat_state()
        if cs is None:
            raise RuntimeError("当前不在战斗中")
        res = _backend().mcts_recommend(cs, sims=sims, seed=seed, threads=1, hidden_info=hidden_info,
                                     legacy_potion_targets=not self.player_choices)
        by_key = {action_key(combat_to_run_action(r["action"])): r for r in res["actions"]}

        # 搜索把手里“内容完全相同”的牌合并成一个动作（打哪张打击都一样），
        # 这里按牌的内容把结果分发回每个合法动作，保证与 legal_actions() 一一对应。
        hand = _backend().state_to_dict(cs)["deck"]["hand"]

        def content(a: Action) -> str:
            if a["action"] != "play_card":
                return action_key(a)
            card = {k: v for k, v in hand[a["hand_idx"]].items() if k != "stable_idx"}
            return json.dumps([card, a.get("target_index")], sort_keys=True)

        by_content = {content(json.loads(k)): r for k, r in by_key.items()}
        out = []
        for a in self.legal_actions():
            if a["action"] in POTION_SIDE_ACTIONS:
                continue  # 弃药是手动补充动作，不进入战术搜索。
            r = by_key.get(action_key(a)) or by_content.get(content(a))
            if r is None:
                raise RuntimeError(f"搜索结果里缺少合法动作 {a}；搜索给出的是 {list(by_key)}")
            out.append(
                {
                    "action": a,
                    "visits": r["visits"],
                    "q": r["q"],
                    "p_win": r["p_win"],
                    "mean_final_hp": r["mean_final_hp"],
                    "is_best": r["is_best"] and action_key(a) in by_key,
                }
            )
        return out


# ---- 老师 ----
CHAMPIONS_PATH = (
    Path(__file__).resolve().parents[1]
    / "third_party/spire-mentor/sts2-pycli/data/ppo/champions.toml"
)


def teacher_champion_config(character: str) -> dict[str, str]:
    """读取角色冠军的权重及训练 schema；不接受进程环境变量覆盖。"""
    if character not in CHARACTERS:
        raise ValueError(f"未知老师角色 {character!r}，可选 {CHARACTERS}")
    with CHAMPIONS_PATH.open("rb") as stream:
        entry = tomllib.load(stream)[character.lower()]
    model_path = CHAMPIONS_PATH.parent / entry["onnx"]
    if not model_path.is_file():
        raise FileNotFoundError(f"角色 {character} 的冠军权重不存在: {model_path}")
    return {
        "manifest": str(CHAMPIONS_PATH), "model_path": str(model_path),
        "features": entry["features"], "sha256": entry["sha256"],
    }


class _ChampionAgents:
    """按传入 RunManager 的角色缓存 PPO；保留原 agent 的三个公开调用。"""

    def __init__(self, seed: int, sims: int, boss_sims: int) -> None:
        self.seed, self.sims, self.boss_sims = seed, sims, boss_sims
        self._agents: dict[str, Any] = {}

    def for_run(self, rm: Any) -> Any:
        character = rm.character
        if character not in self._agents:
            config = teacher_champion_config(character)
            self._agents[character] = _backend().PpoRunAgent(
                seed=self.seed, sims=self.sims, boss_sims=self.boss_sims,
                model_path=config["model_path"], features=config["features"],
            )
        return self._agents[character]

    def step(self, rm: Any) -> dict[str, Any] | None:
        return self.for_run(rm).step(rm)

    def evaluate(self, rm: Any) -> Any:
        return self.for_run(rm).evaluate(rm)

    def evaluate_with_actions(self, rm: Any) -> Any:
        return self.for_run(rm).evaluate_with_actions(rm)


class Teacher:
    """spire-mentor 老师：战略决策用 PPO 冠军网络，战斗用诚实 MCTS。"""

    def __init__(self, seed: int = 0, sims: int = 1000, boss_sims: int = 4000) -> None:
        self.agent: Any = _ChampionAgents(seed=seed, sims=sims, boss_sims=boss_sims)

    def step(self, env: SpireEnv) -> dict[str, Any] | None:
        """走一步并返回记录：phase / action / combat_search（战斗时含各动作的搜索统计）。"""
        before = env._movement_context()
        record = self.agent.step(env.rm)
        if record is not None:
            env._record_movement(before, record.get("action"))
        return record


class CombatTeacher:
    """只负责战斗的 MCTS（“模型只做战略、战斗交给 MCTS”模式用）。"""

    def __init__(self, seed: int = 0, sims: int = 1000, boss_sims: int = 4000) -> None:
        self.agent = _backend().MctsCombatAgent(seed=seed, sims=sims, boss_sims=boss_sims)

    def step(self, env: SpireEnv) -> dict[str, Any] | None:
        if not env.in_combat:
            raise RuntimeError("CombatTeacher 只能在战斗中调用")
        before = env._movement_context()
        record = self.agent.step(env.rm)
        if record is not None:
            env._record_movement(before, record.get("action"))
        return record
