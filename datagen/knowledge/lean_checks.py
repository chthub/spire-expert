"""只用版本化场景与合法动作的参数化CPU检查。

spec为JSON对象：
{id, template, scenario, steps, checks}。
scenario使用公开build_scenario_state参数；默认Ironclad/NIBBIT、80HP。
steps使用op=play(card, occurrence?, upgraded?, target?)、choose(index或
indices或card, pile?, choice_kind?)、drink(slot, target?)、end_turn。
checks为{key,path,measure,expected,before?,after?,...}；快照0是开局，
每步后递增，after默认final。measure=value/delta/loss/count/exists。
path=player_power/enemy_power(power)、energy/block/hp/max_hp、enemy_hp/
enemy_block/hand_count、card(card,pile,field)、card_count、card_upgraded、
card_pile。pile默认all，field默认count，可按upgraded筛选。

sequence还支持sequences:[{id,steps,checks},...]，各序列从同一原生状态
clone后执行。模板只指定检查意图，数值均由相同观察器读取。
end_turn包含敌方行动与下一玩家回合开始。手牌再次出现也可能来自重抽，
保留机制应配置足够长的牌组并按stable_idx跟踪同一张牌。

不支持直接配置力量、格挡或卡牌数值；这些前提须由真实动作获得。
未知配置返回review_only，非法动作返回rejected，断言不符返回failed。
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import sts2_rs as _engine

ENGINE: Any = _engine
Record = dict[str, Any]
VERSION = "v0.111.0"
TEMPLATES = frozenset(
    {
        "card_damage",
        "power_delta",
        "block_delta",
        "heal_cap",
        "draw_count",
        "generated_card",
        "end_turn_retention",
        "sequence",
    }
)
SCENARIO_KEYS = frozenset(
    {
        "seed",
        "character",
        "deck",
        "hp",
        "max_hp",
        "relics",
        "encounter",
        "ascension",
        "monsters",
        "potions",
        "potion_slots",
        "game_version",
    }
)
PILES = ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play_pile")
CARD_FIELDS = frozenset(
    {
        "count",
        "upgraded",
        "base_cost",
        "cost_override",
        "base_damage",
        "base_block",
        "calculated_value",
        "stable_idx",
    }
)


class _Unsupported(ValueError):
    pass


class _Rejected(ValueError):
    pass


def _wire(cs: Any) -> Record:
    if cs.game_version != VERSION:
        raise _Rejected("引擎状态版本不符")
    return ENGINE.state_to_dict(cs)


def _scenario(config: Record) -> Any:
    unknown = set(config) - SCENARIO_KEYS
    if unknown:
        raise _Unsupported(
            f"场景公开参数不支持：{sorted(unknown)}；请通过合法动作建立前提"
        )
    if config.get("game_version", VERSION) != VERSION:
        raise _Rejected("检查固定使用v0.111.0")
    values: Record = {
        "seed": 0,
        "character": "Ironclad",
        "deck": ["ANGER"],
        "hp": 80,
        "max_hp": 80,
        "relics": [],
        "encounter": "NIBBITS_WEAK",
        **config,
        "game_version": VERSION,
    }
    if "monsters" not in config and "encounter" not in config:
        values["monsters"] = ["NIBBIT"]
    try:
        cs = ENGINE.build_scenario_state(**values)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _Unsupported(f"公开场景构造失败：{exc}") from exc
    _wire(cs)
    return cs


def _card_id(value: str) -> str:
    return value.split("+", 1)[0].removesuffix("_CARD").removesuffix("_STATUS")


def _matches(card: Record, selector: Record) -> bool:
    query = str(selector.get("card", ""))
    upgraded = selector.get("upgraded")
    if "+" in query and upgraded is None:
        suffix = query.rsplit("+", 1)[1]
        if suffix not in {"0", "1"}:
            raise _Unsupported("牌选择仅支持+0/+1或upgraded布尔条件")
        upgraded = suffix == "1"
    return (
        (not query or _card_id(str(card["id"])) == _card_id(query))
        and (upgraded is None or card.get("upgraded", False) == upgraded)
        and (
            "stable_idx" not in selector
            or card.get("stable_idx") == selector["stable_idx"]
        )
    )


def _select_occurrence(items: list[Any], selector: Record) -> Any:
    occurrence = selector.get("occurrence", 0)
    if type(occurrence) is not int or occurrence < 0:
        raise _Rejected("occurrence应为从0开始的非负整数")
    if occurrence >= len(items):
        raise _Rejected("当前公开选项中没有所指定的牌或出现次数")
    return items[occurrence]


def _action(cs: Any, step: Record) -> Record:
    op = step.get("op")
    legal = list(cs.legal_actions())
    if op == "play":
        if not isinstance(step.get("card"), str) or not step["card"]:
            raise _Rejected("play须指定card")
        hand = _wire(cs)["deck"]["hand"]
        index = _select_occurrence(
            [i for i, c in enumerate(hand) if _matches(c, step)], step
        )
        candidates = [
            a for a in legal if a["action"] == "play" and a["card_index"] == index
        ]
    elif op == "choose":
        choice = cs.pending_choice()
        if not choice:
            raise _Rejected("当前没有待解决的选择")
        if "choice_kind" in step and choice.get("kind") != step["choice_kind"]:
            raise _Rejected("实际选择类型与choice_kind不符")
        if "card" in step:
            options = [
                c
                for c in choice.get("cards", [])
                if _matches(c, step)
                and (
                    "pile" not in step
                    or str(c.get("pile", "")).removesuffix("_pile")
                    == str(step["pile"]).removesuffix("_pile")
                )
            ]
            indices = [_select_occurrence(options, step)["index"]]
        elif "indices" in step:
            indices = step["indices"]
        elif "index" in step:
            indices = [step["index"]]
        else:
            raise _Rejected("choose须指定card、index或indices")
        candidates = [
            a
            for a in legal
            if a["action"] == "choose"
            and a.get("selection", [a.get("index")]) == indices
        ]
    elif op == "drink":
        slot = step.get("slot", 0)
        if type(slot) is not int or slot < 0:
            raise _Rejected("slot应为从0开始的药水槽位")
        candidates = [
            a
            for a in legal
            if a["action"] in {"potion", "drink_potion"} and a.get("slot") == slot
        ]
    elif op == "end_turn":
        candidates = [a for a in legal if a["action"] == "end_turn"]
    else:
        raise _Unsupported(f"不支持的操作：{op}")
    if "target" in step:
        candidates = [a for a in candidates if a.get("target_index") == step["target"]]
    if len(candidates) != 1:
        raise _Rejected(
            f"操作{op}的合法匹配数为{len(candidates)}；牌不可打出、资源不足或目标需明确指定"
        )
    return candidates[0]


def _power_id(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", name).replace(" ", "_").upper()


@lru_cache(maxsize=1)
def _known_powers() -> frozenset[str]:
    # 数据库这里只提供名称，不读取其数值。
    path = Path(__file__).resolve().parents[2] / "gamedb/v0.111.0/powers.json"
    return frozenset(_power_id(row["id"]) for row in json.loads(path.read_text()))


def _observe(wire: Record, check: Record) -> Any:
    path = check.get("path")
    if not isinstance(path, str):
        raise _Unsupported("观测须指定字符串path")
    path = {"player_hp": "hp", "player_energy": "energy", "player_block": "block"}.get(
        path, path
    )
    if path in {"energy", "block", "hp", "max_hp"}:
        return wire["player"][path]
    if path in {"enemy_hp", "enemy_block", "player_power", "enemy_power"}:
        owner = (
            wire["player"]
            if path == "player_power"
            else wire["encounter"][check.get("enemy", 0)]
        )
        if path.endswith("power"):
            if "power" not in check:
                raise _Unsupported("power观测须指定状态名称power")
            requested = _power_id(str(check["power"]))
            actual = {_power_id(p["name"]) for p in owner.get("powers", [])}
            if requested not in _known_powers() | actual:
                raise _Unsupported(
                    f"未知状态名称，不能将拼写错误当作0层：{check['power']}"
                )
            return sum(
                p["amount"]
                for p in owner.get("powers", [])
                if _power_id(p["name"]) == requested
            )
        return owner[path.removeprefix("enemy_")]
    if path == "hand_count":
        return len(wire["deck"]["hand"])
    if path not in {"card", "card_count", "card_upgraded", "card_pile"}:
        raise _Unsupported(f"不支持的观测路径：{path}")
    pile = check.get("pile", "all")
    pile = {
        "draw": "draw_pile",
        "discard": "discard_pile",
        "exhaust": "exhaust_pile",
        "play": "play_pile",
    }.get(pile, pile)
    if pile != "all" and pile not in PILES:
        raise _Unsupported(f"不支持的牌堆：{pile}")
    selected = [
        (p, c)
        for p in PILES
        if pile in {"all", p}
        for c in wire["deck"].get(p, [])
        if isinstance(c, dict) and _matches(c, check)
    ]
    if path == "card_pile":
        return [p for p, _ in selected]
    field = {"card_count": "count", "card_upgraded": "upgraded"}.get(
        path, check.get("field", "count")
    )
    if field not in CARD_FIELDS:
        raise _Unsupported(f"不支持的牌实例字段：{field}")
    if field == "count":
        return len(selected)
    if not selected:
        return None
    if len(selected) > 1 and "occurrence" not in check:
        raise _Unsupported("多个匹配实例须指定occurrence，或改用count")
    card = _select_occurrence([c for _, c in selected], check)
    if field not in card:
        if field == "upgraded":
            return False
        raise _Unsupported(f"引擎实例没有字段{field}")
    return card[field]


def _snapshot(snapshots: list[Record], index: Any) -> Record:
    if index == "final":
        return snapshots[-1]
    if type(index) is not int or not 0 <= index < len(snapshots):
        raise _Rejected("快照编号须在0至实际操作次数之间，或为final")
    return snapshots[index]


def _evaluate(snapshots: list[Record], check: Record) -> Record:
    if "expected" not in check:
        raise _Unsupported("每个check须指定expected")
    after = _observe(_snapshot(snapshots, check.get("after", "final")), check)
    measure = check.get("measure", "value")
    before = None
    if measure in {"delta", "loss"}:
        before = _observe(_snapshot(snapshots, check.get("before", 0)), check)
        if type(before) not in {int, float} or type(after) not in {int, float}:
            raise _Unsupported("delta/loss只适用于数值观测")
        actual = after - before if measure == "delta" else before - after
    elif measure == "count":
        if not isinstance(after, (list, dict, str)):
            raise _Unsupported(
                "count用于集合观测；card_count已经是数值，应使用value/delta"
            )
        actual = len(after)
    elif measure == "exists":
        actual = bool(after)
    elif measure == "value":
        actual = after
    else:
        raise _Unsupported(f"不支持的测量方式：{measure}")
    expected = check["expected"]
    passed = actual == expected and (
        type(actual) is type(expected)
        if isinstance(actual, bool) or isinstance(expected, bool)
        else True
    )
    return {
        "key": check.get("key", str(check.get("path"))),
        "status": "passed" if passed else "failed",
        "actual": actual,
        "expected": expected,
        "before": before,
        "after": after,
        "spec": copy.deepcopy(check),
    }


def _execute(cs: Any, spec: Record) -> Record:
    steps, checks = spec.get("steps", []), spec.get("checks", [])
    if not isinstance(steps, list) or not isinstance(checks, list) or not checks:
        raise _Unsupported("steps/checks须为数组，checks至少包含一项")
    if len(steps) > 128 or len(checks) > 128:
        raise _Unsupported("一次性检查上限为128个动作与128个观测")
    if spec["template"] == "card_damage" and not any(
        s.get("op") == "play" for s in steps
    ):
        raise _Rejected("card_damage须实际执行play；不可打出的牌只能使用状态观测模板")
    if spec["template"] == "end_turn_retention" and not any(
        s.get("op") == "end_turn" for s in steps
    ):
        raise _Rejected("end_turn_retention须实际执行end_turn")
    snapshots = [_wire(cs)]
    trace = []
    for i, step in enumerate(steps):
        action = _action(cs, step)
        cs.apply(action)
        trace.append(
            {"step": i + 1, "requested": copy.deepcopy(step), "legal_action": action}
        )
        snapshots.append(_wire(cs))
    observations = [_evaluate(snapshots, check) for check in checks]
    return {
        "status": "passed"
        if all(r["status"] == "passed" for r in observations)
        else "failed",
        "observations": observations,
        "trace": trace,
        "snapshot_count": len(snapshots),
    }


def run_check(spec: Record) -> Record:
    """统一执行一个JSON检查；不支持的配置保留reason供人工复核。"""
    result: Record = {
        "id": spec.get("id"),
        "game_version": VERSION,
        "template": spec.get("template"),
    }
    try:
        if spec.get("template") not in TEMPLATES:
            raise _Unsupported(f"不支持的模板：{spec.get('template')}")
        cs = _scenario(spec.get("scenario", {}))
        if "sequences" in spec:
            if (
                spec["template"] != "sequence"
                or not isinstance(spec["sequences"], list)
                or not 1 <= len(spec["sequences"]) <= 16
            ):
                raise _Unsupported("sequences仅用于sequence模板，支持1至16组顺序")
            sequences = []
            for sequence in spec["sequences"]:
                try:
                    sequences.append(
                        {
                            "id": sequence.get("id"),
                            **_execute(
                                cs.clone(), {**sequence, "template": "sequence"}
                            ),
                        }
                    )
                except (_Unsupported, _Rejected) as exc:
                    sequences.append(
                        {
                            "id": sequence.get("id"),
                            "status": "review_only"
                            if isinstance(exc, _Unsupported)
                            else "rejected",
                            "reason": str(exc),
                        }
                    )
            statuses = {s["status"] for s in sequences}
            status = (
                "passed"
                if statuses == {"passed"}
                else next(
                    s for s in ("failed", "rejected", "review_only") if s in statuses
                )
            )
            result.update(
                status=status, sequences=sequences, same_initial_observation=True
            )
        else:
            result.update(_execute(cs, spec))
        result["source"] = {
            "kind": "engine_execution",
            "path": "third_party/spire-mentor/sts2-rs/crates/sts2-py/src/lib.rs",
            "detail": "build_scenario_state显式v0.111.0创建原生卡牌；仅合法动作改变状态，state_to_dict只读观测；end_turn含敌方行动与下一玩家回合开始。",
            "scenario": copy.deepcopy(spec.get("scenario", {})),
            "engine_build": ENGINE.build_info(),
        }
    except (_Unsupported, _Rejected) as exc:
        result.update(
            status="review_only" if isinstance(exc, _Unsupported) else "rejected",
            reason=str(exc),
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        StopIteration,
        OverflowError,
    ) as exc:
        result.update(
            status="review_only",
            reason=f"无法可靠执行此JSON配置：{type(exc).__name__}: {exc}",
        )
    return result


def run_checks(specs: list[Record]) -> Record:
    """批量顺序执行；每条独立保留状态和复核原因。"""
    results = [run_check(spec) for spec in specs]
    counts = dict(Counter(r["status"] for r in results))
    status = (
        "passed"
        if counts.get("passed", 0) == len(results) and results
        else "review_only"
    )
    if counts.get("failed"):
        status = "failed"
    elif counts.get("rejected"):
        status = "rejected"
    return {
        "status": status,
        "game_version": VERSION,
        "counts": counts,
        "results": results,
    }
