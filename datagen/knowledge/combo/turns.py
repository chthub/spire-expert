"""人工验收用整回合确定性组合题；版本化原生造牌、clone 深搜，单进程。"""

from __future__ import annotations

from release_config import path as release_path

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import sts2_rs as _engine

from datagen.knowledge.combo import turn_support as support

ENGINE: Any = _engine  # 上游存根尚未收录场景构造与只读序列化接口。
VERSION = "v0.111.0"
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。"
)
EXAM_SYSTEM = SYSTEM + "只输出题目要求的JSON。"
DAMAGE_DEFINITION = "停止出牌时、结束回合前敌方累计实际生命损失（包括出牌中触发和激发）"
Record = dict[str, Any]
NAMES = {k: r["name"]["zhs"] for k, r in support.database().items()}
RELIC_NAMES = {k: r["name"]["zhs"] for k, r in support.database("relics").items()}


def _check_hand(wire: Record) -> None:
    if len(wire["deck"]["hand"]) > 10:
        raise ValueError("引擎手牌超过10张，拒绝生成题目")


def _snapshot(state: Any, known_draw: bool = False) -> Record:
    """只读；保留构造器的全部卡牌字段，不输出随机数游标。"""
    wire = ENGINE.state_to_dict(state)
    wire.pop("rng", None)
    wire.pop("rng_counters", None)
    _check_hand(wire)
    if not known_draw:
        draw = wire["deck"]["draw_pile"]
        pins = {
            key: [draw[i]["stable_idx"] for i in wire["deck"].get(key, [])]
            for key in ("pinned_top", "pinned_bottom")
        }
        draw.sort(key=lambda c: json.dumps(c, sort_keys=True))
        locations = {c["stable_idx"]: i for i, c in enumerate(draw)}
        for key, ids in pins.items():
            if key in wire["deck"]:
                wire["deck"][key] = [locations[uid] for uid in ids]
    return wire


def _name(card: Record) -> str:
    return NAMES.get(support.canonical(card["id"]), "衍生牌") + (
        "+" if card["upgraded"] else ""
    )


def _powers(creature: Record) -> dict[str, int]:
    return {p["name"]: p["amount"] for p in creature.get("powers", [])}


def build_fixture(
    deck: list[str], seed: int, relics: list[str] | None = None
) -> tuple[Any, Record]:
    """从公开版本构造器正常开战，不修改状态或卡牌字段。"""
    config = {
        "seed": seed,
        "character": "Ironclad",
        "deck": deck,
        "hp": 80,
        "max_hp": 80,
        "relics": relics or [],
        "potions": [],
        "encounter": "NIBBITS_WEAK",
        "monsters": ["NIBBIT"],
        "ascension": 0,
        "game_version": VERSION,
    }
    state = ENGINE.build_scenario_state(**config)
    if state.game_version != VERSION:
        raise ValueError("场景版本不符")
    return state, config


def _card_fields(deck: Record) -> Record:
    """规范化实例编号与随状态重算的预览值，保留所有牌面字段与键。"""
    return {
        pile: [
            {
                k: (None if k == "calculated_value" else v)
                for k, v in card.items()
                if k != "stable_idx"
            }
            for card in cards
        ]
        for pile, cards in deck.items()
    }


def _apply_conditions(state: Any, conditions: Record) -> Any:
    """只在原生构造结果上补题面生命、格挡和状态，不补写卡牌字段。"""
    if not conditions:
        return state
    wire = ENGINE.state_to_dict(state)
    original_cards = json.loads(json.dumps(wire["deck"]))
    enemy = wire["encounter"][0]
    for key in ("enemy_hp", "enemy_block", "enemy_powers", "player_powers"):
        if key not in conditions:
            continue
        value = conditions[key]
        if key == "enemy_hp":
            enemy["hp"] = enemy["max_hp"] = value
        elif key == "enemy_block":
            enemy["block"] = value
        else:
            owner = enemy if key == "enemy_powers" else wire["player"]
            owner["powers"] = [p for p in owner["powers"] if p["name"] not in value]
            owner["powers"].extend(
                {"name": name, "amount": amount, "counter": 0}
                for name, amount in value.items()
            )
    if wire["deck"] != original_cards:
        raise ValueError("前提补写改变了卡牌字段")
    patched = ENGINE.state_from_dict(wire)
    if patched.game_version != VERSION:
        raise ValueError("补前提后版本不符")
    if _card_fields(_snapshot(patched)["deck"]) != _card_fields(original_cards):
        raise ValueError("原生完整卡牌字段在补前提后发生变化")
    return patched


def _validate(state: Any, known_draw: bool = False) -> None:
    wire = _snapshot(state, known_draw)
    if state.game_version != VERSION or wire["phase"] != "PlayerPlayPhase":
        raise ValueError("仅支持指定版本玩家阶段")
    if wire["player"]["class"].title() not in support.CHARACTERS:
        raise ValueError("不支持的角色")
    unsupported = [
        r["id"]
        for r in wire["player"]["relics"]
        if r["id"] not in support.SAFE_RELIC_IDS
    ]
    if unsupported:
        raise ValueError("未审计遗物：" + ",".join(unsupported))


def _label(state: Any, action: Record) -> str:
    if action["action"] == "play":
        return _name(_snapshot(state)["deck"]["hand"][action["card_index"]])
    choice = state.pending_choice()
    if not choice:
        raise ValueError("当前无待选择项")
    indices = action.get("selection", [action.get("index", 0)])
    names = [
        _name(choice["cards"][i])
        for i in indices
        if 0 <= i < len(choice.get("cards", []))
    ]
    kind = choice.get("kind", "")
    verb = (
        "弃掉"
        if "discard" in kind
        else "消耗"
        if "exhaust" in kind
        else "升级"
        if "upgrade" in kind
        else "取回"
        if "retrieve" in kind
        else "选择"
    )
    return verb + "、".join(names) if names else "完成选择"


def _execute_checked(
    state: Any, action: Record, known_draw: bool
) -> tuple[Any, Record]:
    if action["action"] not in {"play", "choose"}:
        raise ValueError("仅支持打牌和选择，不使用药水或结束回合")
    if action["action"] == "play":
        card = _snapshot(state)["deck"]["hand"][action["card_index"]]
        policy = support.card_policy(card["id"])
        knowledge = state.draw_pile_knowledge()
        if (
            not known_draw
            and support.source_info(card["id"]).get("hidden_order_read")
            and len(knowledge["pinned_top"]) + len(knowledge["pinned_bottom"])
            < len(ENGINE.state_to_dict(state)["deck"]["draw_pile"])
        ):
            raise ValueError("动作可能读取未知抽牌顺序，需要known_draw=True")
        if not policy["supported"]:
            raise ValueError(
                "不支持的合法打牌：" + str(policy["reason"]) + ":" + card["id"]
            )
    # raw真实状态不允许直接fingerprint；belief视图使任何未知抽牌可被RNG检测。
    if not state.draw_pile_knowledge()["deferred_draw_order"]:
        state = state.belief_view(0)
    child = state.clone()
    before = _snapshot(state, known_draw)
    ENGINE.set_damage_trace(True)
    ENGINE.take_damage_trace()
    try:
        verdict = child.apply_step(action)
        hits = ENGINE.take_damage_trace()
        dropped = ENGINE.damage_trace_dropped()
    finally:
        ENGINE.set_damage_trace(False)
    after = _snapshot(child, known_draw)
    if verdict not in {"advanced", "pending_choice", "combat_won"} or dropped:
        raise ValueError("引擎拒绝动作或伤害trace不完整")
    if child.rng_fingerprint() != state.rng_fingerprint():
        raise ValueError("动作包含随机分支或洗牌")
    if after["turn"] != before["turn"]:
        raise ValueError("动作越过玩家回合")
    if not known_draw:
        old_draw = {c["stable_idx"] for c in before["deck"]["draw_pile"]}
        new_draw = {c["stable_idx"] for c in after["deck"]["draw_pile"]}
        pinned = {
            before["deck"]["draw_pile"][i]["stable_idx"]
            for key in ("pinned_top", "pinned_bottom")
            for i in before["deck"].get(key, [])
        }
        if (old_draw - new_draw) - pinned:
            raise ValueError("动作抽取或访问未知抽牌堆，需要known_draw=True")
    return child, {
        "action": action,
        "label": _label(state, action),
        "engine_result": verdict,
        "before": before,
        "after": after,
        "choice_before": state.pending_choice(),
        "choice_after": child.pending_choice(),
        "damage_trace": hits,
        "damage_trace_dropped": dropped,
    }


def describe_actions(
    state: Any, actions: list[Record], *, known_draw: bool = False
) -> Record:
    """重放并返回actual before/after、逐hit原生trace与中文算式；不读取预览作答案。"""
    current = state.clone()
    trace = []
    texts = []
    for action in actions:
        if action not in current.legal_actions():
            raise ValueError("路径包含非法动作")
        current, step = _execute_checked(current, action, known_draw)
        before, after = step["before"], step["after"]
        hp_before = sum(e["hp"] for e in before["encounter"])
        hp_after = sum(e["hp"] for e in after["encounter"])
        delta = hp_before - hp_after
        hit_losses = [
            h["hp_loss"]
            for h in step["damage_trace"]
            if h.get("target_uid") in {e["uid"] for e in before["encounter"]}
        ]
        step["enemy_hp_loss"] = delta
        step["traced_enemy_hp_loss"] = sum(hit_losses)
        step["other_enemy_hp_change"] = delta - sum(hit_losses)
        block_before, block_after = before["player"]["block"], after["player"]["block"]
        expression = "＋".join(map(str, hit_losses)) if hit_losses else str(delta)
        if sum(hit_losses) != delta:
            expression += f"＋{delta - sum(hit_losses)}"
        details = []
        for owner, label in (("player", "自己"), ("enemy", "敌人")):
            left = before["player"] if owner == "player" else before["encounter"][0]
            right = after["player"] if owner == "player" else after["encounter"][0]
            old, new = _powers(left), _powers(right)
            for name in sorted(old.keys() | new.keys()):
                if old.get(name, 0) != new.get(name, 0):
                    chinese = (
                        support.database("powers")
                        .get(name, {})
                        .get("name", {})
                        .get("zhs", "能力")
                    )
                    details.append(
                        f"{label}{chinese}{old.get(name, 0)}→{new.get(name, 0)}"
                    )
        old_cards = {
            c["stable_idx"]: c
            for rows in before["deck"].values()
            if isinstance(rows, list)
            for c in rows
            if isinstance(c, dict)
        }
        new_cards = {
            c["stable_idx"]: c
            for rows in after["deck"].values()
            if isinstance(rows, list)
            for c in rows
            if isinstance(c, dict)
        }
        generated = [_name(new_cards[k]) for k in new_cards.keys() - old_cards.keys()]
        if generated:
            details.append("生成" + "、".join(generated))
        for key, label in (("draw_pile", "抽牌堆张数"), ("exhaust_pile", "消耗堆张数")):
            left, right = (
                len(before["deck"].get(key, [])),
                len(after["deck"].get(key, [])),
            )
            if left != right:
                details.append(f"{label}{left}→{right}")
        for key, label in (("stars", "星星"), ("orbs", "充能球数量")):
            left, right = before["player"].get(key, 0), after["player"].get(key, 0)
            if key == "orbs":
                left, right = (
                    len(left) if isinstance(left, list) else 0,
                    len(right) if isinstance(right, list) else 0,
                )
            if left != right:
                details.append(f"{label}{left}→{right}")
        step["state_changes"] = details
        texts.append(
            f"{step['label']}：伤害{expression}＝{delta}，格挡{block_before}→{block_after}"
            + ("，" + "，".join(details) if details else "")
            + "。"
        )
        trace.append(step)
    if current.pending_choice():
        raise ValueError("路径留有未完成选择")
    initial, final = _snapshot(state, known_draw), _snapshot(current, known_draw)
    return {
        "state": current,
        "final_state": final,
        "trace": trace,
        "answer_text": "".join(texts),
        "damage": sum(e["hp"] for e in initial["encounter"])
        - sum(e["hp"] for e in final["encounter"]),
        "block": final["player"]["block"],
    }


def action_calculation(
    state: Any, action: Record, *, known_draw: bool = False
) -> Record:
    """单步接口；可以留下待选择状态，真实结果与原生trace一并返回。"""
    child, evidence = _execute_checked(state, action, known_draw)
    return {**evidence, "state": child}


def enumerate_turn(
    state: Any,
    *,
    max_nodes: int = 100_000,
    max_seconds: float = 10.0,
    max_plays: int = 20,
    minimum_block: int = 0,
    known_draw: bool = False,
    use_potions: bool = False,
) -> Record:
    """穷举全部合法打牌/选择路径；一个分支无法核验就返回整树非完备。

    持有药水允许，默认use_potions=False。known_draw=False在belief视图搜索，
    完整最优路径回原始clone核对；True要求题面已公开且全量pinned的抽牌堆。
    不执行 end_turn，终点是玩家停止出牌的瞬间；待选择时不可停止。
    nodes 包含根与选择节点；不合并等价状态，保留不同牌序。
    最多20次 play，choose 不计入出牌次数；触及出牌上限后仍穷举选择，
    scope 标注限定范围，global_complete=False。nodes/time 预算截断返回
    complete=False、maximum_damage=None，best_damage_seen 仅为下界。
    只 clone 分支，调用者的原始状态保持不变。
    """
    if max_nodes < 1 or max_seconds <= 0 or not 1 <= max_plays <= 20:
        raise ValueError("节点/时间预算须为正，出牌上限须在1至20之间")
    if type(minimum_block) is not int or minimum_block < 0:
        raise ValueError("minimum_block须为非负整数")
    if use_potions:
        raise ValueError("当前接口只支持use_potions=False；持有药水不影响出牌搜索")
    _validate(state, known_draw)
    original = state
    if known_draw and len(state.draw_pile_knowledge()["pinned_top"]) + len(
        state.draw_pile_knowledge()["pinned_bottom"]
    ) != len(ENGINE.state_to_dict(state)["deck"]["draw_pile"]):
        raise ValueError("known_draw=True要求完整抽牌堆登记已知位置")
    state = state.belief_view(0)
    start = perf_counter()
    initial = _snapshot(state, known_draw)
    initial_hp = sum(e["hp"] for e in initial["encounter"])
    outcomes: list[Record] = []
    nodes = 0
    reason: str | None = None
    play_limit_reached = False

    def visit(
        current: Any, actions: list[Record], labels: list[str], plays: int
    ) -> None:
        nonlocal nodes, reason, play_limit_reached
        if reason is not None:
            return
        if nodes >= max_nodes:
            reason = "max_nodes"
            return
        if perf_counter() - start >= max_seconds:
            reason = "max_seconds"
            return
        nodes += 1
        wire = _snapshot(current, known_draw)
        choice = current.pending_choice()
        if not choice:
            outcomes.append(
                {
                    "actions": actions,
                    "sequence": labels,
                    "damage": initial_hp - sum(e["hp"] for e in wire["encounter"]),
                    "block": wire["player"]["block"],
                    "energy": wire["player"]["energy"],
                    "observation_hash": current.observation_hash(),
                }
            )
        legal = list(current.legal_actions())
        if any(
            a["action"] not in {"play", "choose", "end_turn", "potion", "drink_potion"}
            for a in legal
        ):
            reason = "unsupported_action"
            return
        branches = [a for a in legal if a["action"] in {"play", "choose"}]
        for action in branches:
            if reason is not None:
                break
            if action["action"] == "play" and plays >= max_plays:
                play_limit_reached = True
                continue
            try:
                child, evidence = _execute_checked(current, action, known_draw)
                label = evidence["label"]
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                reason = "unsupported_transition: " + str(exc)
                return
            visit(
                child,
                [*actions, dict(action)],
                [*labels, label],
                plays + int(action["action"] == "play"),
            )

    visit(state.clone(), [], [], 0)
    feasible = [o for o in outcomes if o["block"] >= minimum_block]
    best = min(
        feasible,
        key=lambda o: (-o["damage"], len(o["actions"]), o["sequence"]),
        default=None,
    )
    complete = reason is None
    if complete and not known_draw:
        for solution in [o for o in feasible if best and o["damage"] == best["damage"]]:
            if perf_counter() - start >= max_seconds:
                reason, complete = "max_seconds", False
                break
            raw = original.clone()
            for action in solution["actions"]:
                if action not in raw.legal_actions():
                    reason = "original_replay_illegal"
                    break
                raw.apply_step(action)
            actual = _snapshot(raw)
            if (
                reason
                or initial_hp - sum(e["hp"] for e in actual["encounter"])
                != solution["damage"]
                or actual["player"]["block"] != solution["block"]
                or raw.observation_hash() != solution["observation_hash"]
            ):
                reason = reason or "original_replay_mismatch"
                complete = False
                break
    all_optimal = (
        [o for o in feasible if best and o["damage"] == best["damage"]]
        if complete
        else []
    )
    return {
        "complete": complete,
        "known_draw": known_draw,
        "use_potions": use_potions,
        "damage_definition": DAMAGE_DEFINITION,
        "stop_reason": reason,
        "global_complete": complete and not play_limit_reached,
        "play_limit": max_plays,
        "play_limit_reached": play_limit_reached,
        "scope": f"{max_plays}次出牌内最大值" if play_limit_reached else "本回合最大值",
        "nodes": nodes,
        "elapsed_seconds": perf_counter() - start,
        "outcomes": outcomes,
        "best_damage_seen": best["damage"] if best else None,
        "maximum_damage": best["damage"] if complete and best else None,
        "optimal": best if complete else None,
        "minimum_block": minimum_block,
        "feasible_stopping_positions": len(feasible),
        "all_optimal_solutions": all_optimal,
        "optimal_solution_count": len(all_optimal),
    }


def _resolve(state: Any, selector: str) -> Record:
    """题库的牌名选择器仅用在元数据；实际执行仍须匹配当前合法动作。"""
    choose = selector.startswith("upgrade:")
    token = selector.removeprefix("upgrade:")
    card_id = token.split("+", 1)[0]
    upgraded = "+1" in token
    legal = list(state.legal_actions())
    if choose:
        choice = state.pending_choice()
        if not choice:
            raise ValueError("指定了升级选择，但引擎没有待选择项")
        indices = [
            i
            for i, c in enumerate(choice["cards"])
            if c["id"] == card_id and c["upgraded"] == upgraded
        ]
        return next(
            a for a in legal if a["action"] == "choose" and a["index"] in indices
        )
    hand = _snapshot(state)["deck"]["hand"]
    indices = [
        i
        for i, c in enumerate(hand)
        if c["id"] == card_id and c["upgraded"] == upgraded
    ]
    return next(
        a for a in legal if a["action"] == "play" and a["card_index"] in indices
    )


def _card_face(card: Record) -> str:
    from sim.descriptions import Descriptions

    data = Descriptions("zhs").card_data(card)
    cid = support.canonical(card["id"])
    inert = "unplayable" in card.get("flags", [])
    if inert:
        # 不可打状态牌的回合末伤害不是base_damage；用同版本静态效果，避免灼伤被渲染为0。
        variant = "upgraded" if card["upgraded"] else "base"
        description = support.database()[cid]["desc"]["zhs"][variant]
    elif cid == "BONE_SHARDS" and card["upgraded"]:
        description = "奥斯提对所有敌人造成12点伤害，获得12点格挡，然后奥斯提死去。"
    else:
        description = data["description"]
    description = re.sub(
        r"[；;]\s*基础(?:伤害|格挡)\s*-?\d+(?:\.\d+)?[（(]非最终预览[）)]",
        "",
        description,
    ).removeprefix("基础效果：")
    keywords = [k for k in data.get("keywords", []) if k != "不能被打出"]
    if keywords:
        description = (
            description.rstrip("。")
            + ("。" if description else "")
            + "、".join(keywords)
            + "。"
        )
    if inert:
        return f"{_name(card)}（不能被打出）" + (
            f"：{description}" if description else "。"
        )
    cost = (
        "X"
        if support.database().get(cid, {}).get("x_cost")
        else str(card["cost_override"])
    )
    star = support.database().get(cid, {}).get("star_cost")
    star_text = f"，{star}星星" if star else ""
    return f"{_name(card)}（{cost}费{star_text}）：{description}"


def _replay(
    state: Any, actions: list[Record], known_draw: bool = False
) -> tuple[Any, list[Record], str]:
    result = describe_actions(state, actions, known_draw=known_draw)
    return result["state"], result["trace"], result["answer_text"]


def _case_state(
    spec: Record, seed: int, relics: list[str] | None = None
) -> tuple[Any, Record, Record, list[str]]:
    character = spec["character"]
    draw = [
        ("STRIKE_" if i % 2 == 0 else "DEFEND_") + character.upper()
        for i in range(spec["draw_count"])
    ]
    native, config = support.native_state(
        spec["hand"] + draw,
        character,
        seed,
        spec["relics"] if relics is None else relics,
    )
    native_wire = _snapshot(native)
    state = support.reorder_native(
        native, spec["hand"], draw, enemy_block=spec["enemy_block"]
    )
    return state, config, native_wire, draw


def _normalized_replay(
    state: Any, actual_trace: list[Record], known_draw: bool
) -> Record:
    current = state.clone()
    actions = []
    for step in actual_trace:
        old = step["action"]
        legal = current.legal_actions()
        if old["action"] == "play":
            card = step["before"]["deck"]["hand"][old["card_index"]]
            hand = _snapshot(current)["deck"]["hand"]
            indices = [
                i
                for i, c in enumerate(hand)
                if support.canonical(c["id"]) == support.canonical(card["id"])
                and c["upgraded"] == card["upgraded"]
            ]
            action = next(
                a
                for a in legal
                if a["action"] == "play"
                and a["card_index"] in indices
                and a.get("target_index") == old.get("target_index")
            )
        else:
            original_options = step["choice_before"]["cards"]
            wanted = [original_options[i] for i in old.get("selection", [])]
            now = current.pending_choice()
            if now is None:
                raise StopIteration("移除遗物后该选择不再存在")
            selection = []
            for card in wanted:
                selection.append(
                    next(
                        i
                        for i, c in enumerate(now["cards"])
                        if support.canonical(c["id"]) == support.canonical(card["id"])
                        and c["upgraded"] == card["upgraded"]
                        and i not in selection
                    )
                )
            action = next(
                a
                for a in legal
                if a["action"] == "choose" and a.get("selection", []) == selection
            )
        current, _ = _execute_checked(current, action, known_draw)
        actions.append(action)
    return describe_actions(state, actions, known_draw=known_draw)


def _executed_card_sources(trace: list[Record]) -> list[Record]:
    """完整执行证据；包含牌本体，但不直接计入额外影响来源。"""
    from datagen.knowledge.combo.turn_explain import cards

    initial_cards = cards(trace[0]["before"]) if trace else {}
    origins = {
        uid: support.canonical(card["id"]) for uid, card in initial_cards.items()
    }
    roots: dict[str, Record] = {}
    last_root = None
    for i, step in enumerate(trace):
        action = step["action"]
        if action["action"] == "play":
            played = step["before"]["deck"]["hand"][action["card_index"]]
            last_root = origins.get(
                played["stable_idx"], support.canonical(played["id"])
            )
        if last_root is not None:
            for uid in cards(step["after"]).keys() - cards(step["before"]).keys():
                origins[uid] = last_root
        if last_root is None:
            continue
        root = roots.setdefault(
            last_root,
            {
                "kind": "card",
                "entity_id": last_root,
                "source": {
                    k: v
                    for k, v in support.source_info(last_root).items()
                    if k != "production"
                },
                "evidence": [],
            },
        )
        root["evidence"].append(
            {
                "action_index": i,
                "action": action,
                "label": step["label"],
                "enemy_hp_loss": step["enemy_hp_loss"],
                "block_change": step["after"]["player"]["block"]
                - step["before"]["player"]["block"],
                "state_changes": step["state_changes"],
                "damage_trace": step["damage_trace"],
            }
        )
    return list(roots.values())


def _additional_card_proofs(
    trace: list[Record], root: Record, *, include_block: bool
) -> list[Record]:
    """保守保留有后续实际消费者的额外状态／资源变化；一条牌因果链只计一次。"""
    from datagen.knowledge.combo.turn_explain import cards

    for event in root["evidence"]:
        i = event["action_index"]
        producer = trace[i]
        before, after = producer["before"], producer["after"]
        old_player, new_player = before["player"], after["player"]
        producer_card = (
            before["deck"]["hand"][producer["action"]["card_index"]]
            if producer["action"]["action"] == "play"
            else None
        )
        producer_id = support.canonical(producer_card["id"]) if producer_card else None
        # 仅把主动给予的加成记给牌；手里剑、武器库等反应仍归其真实来源，
        # 不把触发反应的普通攻击再算一个力量来源。
        old_powers, new_powers = _powers(old_player), _powers(new_player)
        old_cards, new_cards = cards(before), cards(after)
        new_ids = new_cards.keys() - old_cards.keys()
        hand_added = cards(after, "hand").keys() - cards(before, "hand").keys()
        discarded = (
            cards(after, "discard_pile").keys() - cards(before, "discard_pile").keys()
        ) & cards(before, "hand").keys()
        if producer["action"]["action"] == "play":
            played_uid = before["deck"]["hand"][producer["action"]["card_index"]][
                "stable_idx"
            ]
            discarded -= {played_uid}  # 出牌后进弃牌堆不等于“丢弃一张牌”。
        changed_damage = {
            uid
            for uid in old_cards.keys() & new_cards.keys()
            if old_cards[uid]["upgraded"] == new_cards[uid]["upgraded"]
            and new_cards[uid]["base_damage"] > old_cards[uid]["base_damage"]
        }
        cheaper = {
            uid
            for uid in old_cards.keys() & new_cards.keys()
            if old_cards[uid]["upgraded"] == new_cards[uid]["upgraded"]
            and new_cards[uid]["cost_override"] < old_cards[uid]["cost_override"]
        }
        old_enemy, new_enemy = (
            _powers(before["encounter"][0]),
            _powers(after["encounter"][0]),
        )
        for j in range(i + 1, len(trace)):
            consumer = trace[j]
            if consumer["action"]["action"] != "play":
                continue
            cb, ca = consumer["before"], consumer["after"]
            card = cb["deck"]["hand"][consumer["action"]["card_index"]]
            cid = support.canonical(card["id"])
            row = support.database().get(cid, {})
            damage_used = consumer["enemy_hp_loss"] > 0
            block_used = include_block and ca["player"]["block"] > cb["player"]["block"]
            if not damage_used and not block_used:
                continue
            mechanism = None
            consumed = card["stable_idx"] in new_ids or card["stable_idx"] in hand_added
            if consumed:
                mechanism = "提供后续使用的牌"
            elif (
                new_ids
                & (cards(ca, "exhaust_pile").keys() - cards(cb, "exhaust_pile").keys())
                and cid == "FIEND_FIRE"
            ):
                mechanism = "补充后续消耗的手牌"
            elif hand_added & cards(cb, "hand").keys() and cid == "FIEND_FIRE":
                mechanism = "抽牌增加恶魔之焰的消耗次数"
            elif discarded and cid == "MEMENTO_MORI":
                mechanism = "弃牌增加铭记死亡的伤害"
            elif card["stable_idx"] in cheaper:
                mechanism = "先前效果降低后续出牌费用"
            elif card["stable_idx"] in changed_damage and damage_used:
                mechanism = "先前强化提高后续牌的基础伤害"
            elif (
                after["player"]["block"] > before["player"]["block"]
                and producer_card is not None
                and (
                    producer_card["base_block"] > 0
                    or producer_id in {"MIRAGE", "DEATHS_DOOR"}
                )
                and cid == "BODY_SLAM"
                and damage_used
            ):
                mechanism = "先前获得的格挡提高全身撞击伤害"
            elif (
                old_enemy.get("VULNERABLE", 0) == 0 < new_enemy.get("VULNERABLE", 0)
                and _powers(cb["encounter"][0]).get("VULNERABLE", 0)
                and row.get("type") == "Attack"
                and damage_used
            ):
                mechanism = "先前易伤提高后续攻击伤害"
            elif new_enemy.get("DOOM", 0) > old_enemy.get("DOOM", 0) and (
                (cid == "TIMES_UP" and damage_used)
                or (cid == "DEATHS_DOOR" and block_used)
            ):
                mechanism = "先前灾厄改变后续结算"
            elif new_enemy.get("POISON", 0) > old_enemy.get("POISON", 0) and (
                (cid == "OUTBREAK" and damage_used) or (cid == "MIRAGE" and block_used)
            ):
                mechanism = "先前中毒改变后续结算"
            elif (
                producer_id in {"INFLAME", "FEEDING_FRENZY"}
                and new_powers.get("STRENGTH", 0) > old_powers.get("STRENGTH", 0)
                and row.get("type") == "Attack"
                and damage_used
            ):
                mechanism = "先前力量提高后续攻击伤害"
            elif (
                producer_id == "FOOTWORK"
                and new_powers.get("DEXTERITY", 0) > old_powers.get("DEXTERITY", 0)
                and block_used
            ):
                mechanism = "先前敏捷提高后续格挡"
            elif (
                producer_id == "ACCURACY"
                and new_powers.get("ACCURACY", 0) > old_powers.get("ACCURACY", 0)
                and cid == "SHIV"
                and damage_used
            ):
                mechanism = "精准提高后续小刀伤害"
            elif (
                producer_id in {"HOTFIX", "DEFRAGMENT"}
                and new_powers.get("FOCUS", 0) > old_powers.get("FOCUS", 0)
                and (
                    any(
                        h["source"].startswith("orb:") for h in consumer["damage_trace"]
                    )
                    or (cid in {"DUALCAST", "QUADCAST", "MULTI_CAST"} and block_used)
                )
            ):
                mechanism = "先前集中提高后续充能球效果"
            elif after["player"].get("orbs") != before["player"].get("orbs") and (
                any(h["source"].startswith("orb:") for h in consumer["damage_trace"])
                or (
                    cid in {"DUALCAST", "QUADCAST", "MULTI_CAST", "BARRAGE"}
                    and (damage_used or block_used)
                )
            ):
                mechanism = "先前充能球改变后续结算"
            elif (
                producer_id == "RAGE"
                and new_powers.get("RAGE", 0) > old_powers.get("RAGE", 0)
                and row.get("type") == "Attack"
                and block_used
            ):
                mechanism = "狂怒使后续攻击给予额外格挡"
            elif (
                producer_id == "ARSENAL"
                and new_powers.get("ARSENAL", 0) > old_powers.get("ARSENAL", 0)
                and damage_used
                and any(
                    _powers(t["after"]["player"]).get("STRENGTH", 0)
                    > _powers(t["before"]["player"]).get("STRENGTH", 0)
                    and cards(t["after"]).keys() - cards(t["before"]).keys()
                    for t in trace[i + 1 : j]
                )
            ):
                mechanism = "武器库经生成牌提供后续力量"
            elif (
                producer_id == "BODYGUARD"
                and old_player.get("osty", {}) != new_player.get("osty", {})
                and cid in {"UNLEASH", "BONE_SHARDS", "FLATTEN", "FETCH", "SIC_EM"}
                and damage_used
                and (not old_player.get("osty", {}).get("alive") or cid == "UNLEASH")
            ):
                mechanism = "先前召唤启用或增强奥斯提攻击"
            elif (
                producer_id in {"ADRENALINE", "DOUBLE_ENERGY", "BIG_BANG"}
                and new_player["energy"] > old_player["energy"]
                and sum(
                    max(
                        0,
                        t["before"]["player"]["energy"]
                        - t["after"]["player"]["energy"],
                    )
                    for t in trace[i + 1 :]
                )
                > old_player["energy"]
            ):
                mechanism = "额外能量支持后续出牌"
            elif (
                producer_id in {"GATHER_LIGHT", "GLOW", "BIG_BANG", "HIDDEN_CACHE"}
                and new_player.get("stars", 0) > old_player.get("stars", 0)
                and sum(
                    max(
                        0,
                        t["before"]["player"].get("stars", 0)
                        - t["after"]["player"].get("stars", 0),
                    )
                    for t in trace[i + 1 :]
                )
                > old_player.get("stars", 0)
            ):
                mechanism = "额外星星支持后续出牌"
            if mechanism:
                return [
                    {
                        "mechanism": mechanism,
                        "producer_action_index": i,
                        "consumer_action_index": j,
                        "consumer_action": consumer["action"],
                        "consumer_hp_loss": consumer["enemy_hp_loss"],
                        "consumer_block_change": ca["player"]["block"]
                        - cb["player"]["block"],
                        "consumer_damage_trace": consumer["damage_trace"],
                    }
                ]
    return []


def _influences(
    spec: Record,
    seed: int,
    trace: list[Record],
    actual: Record,
    *,
    include_block: bool = True,
) -> tuple[list[Record], list[str]]:
    """只计额外独立影响；本体执行与生成牌沿同一根因保存，避免重复计数。"""
    influences = []
    for root in _executed_card_sources(trace):
        proofs = _additional_card_proofs(trace, root, include_block=include_block)
        if proofs:
            influences.append({**root, "modifier_proofs": proofs})
    active_relics = []
    for relic in spec["relics"]:
        reduced, _, _, _ = _case_state(
            spec, seed, [r for r in spec["relics"] if r != relic]
        )
        try:
            counterfactual = _normalized_replay(
                reduced, trace, bool(spec["draw_count"])
            )
            evidence = {
                "actual_damage": actual["damage"],
                "without_relic_damage": counterfactual["damage"],
                "actual_block": actual["block"],
                "without_relic_block": counterfactual["block"],
                "actual_enemy_powers": [
                    _powers(e) for e in actual["final_state"]["encounter"]
                ],
                "without_relic_enemy_powers": [
                    _powers(e) for e in counterfactual["final_state"]["encounter"]
                ],
                "actual_player_powers": _powers(actual["final_state"]["player"]),
                "without_relic_player_powers": _powers(
                    counterfactual["final_state"]["player"]
                ),
                "actions": [t["action"] for t in counterfactual["trace"]],
                "trace": counterfactual["trace"],
            }
            changed = (
                actual["damage"] != counterfactual["damage"]
                or actual["block"] != counterfactual["block"]
                or evidence["actual_enemy_powers"]
                != evidence["without_relic_enemy_powers"]
                or evidence["actual_player_powers"]
                != evidence["without_relic_player_powers"]
            )
        except StopIteration as exc:
            evidence = {
                "actual_actions": [t["action"] for t in trace],
                "without_relic_path_legal": False,
                "without_relic_initial_state": _snapshot(
                    reduced, bool(spec["draw_count"])
                ),
                "reason": str(exc) or "移除遗物后原路径不在合法动作中",
            }
            changed = True
        if changed:
            active_relics.append(relic)
            influences.append(
                {
                    "kind": "relic",
                    "entity_id": relic,
                    "source": support.relic_source_info(relic),
                    "evidence": evidence,
                }
            )
    if spec["enemy_block"]:
        influences.append(
            {
                "kind": "enemy_block",
                "entity_id": "enemy_block",
                "evidence": {
                    "initial_block": spec["enemy_block"],
                    "blocked_hits": [
                        h for t in trace for h in t["damage_trace"] if h["blocked"]
                    ],
                },
            }
        )
    return influences, active_relics


def _actual_mechanics(trace: list[Record], minimum_block: int) -> list[str]:
    from datagen.knowledge.combo.turn_explain import cards

    result = set()
    if minimum_block:
        result.add("格挡约束")
    for step in trace:
        before, after = step["before"], step["after"]
        if step["action"]["action"] == "choose":
            result.add("选择")
        else:
            card = before["deck"]["hand"][step["action"]["card_index"]]
            row = support.database().get(support.canonical(card["id"]), {})
            if row.get("x_cost"):
                result.add("X费")
            elif card["cost_override"] == 0:
                result.add("零费")
            if row.get("type") == "Power":
                result.add("能力")
        if len(step["damage_trace"]) > 1:
            result.add("多段")
        if cards(before, "draw_pile").keys() - cards(after, "draw_pile").keys():
            result.add("抽牌")
        if cards(after, "exhaust_pile").keys() - cards(before, "exhaust_pile").keys():
            result.add("消耗")
        if (
            cards(after, "discard_pile").keys()
            & (cards(before, "hand").keys() - cards(after, "hand").keys())
        ) and (
            step["action"]["action"] == "choose"
            or support.canonical(
                before["deck"]["hand"][step["action"]["card_index"]]["id"]
            )
            == "STORM_OF_STEEL"
        ):
            result.add("弃牌")
        if cards(after).keys() - cards(before).keys():
            result.add("生成牌")
        if before["player"].get("orbs") or after["player"].get("orbs"):
            result.add("充能球")
        if before["player"].get("stars", 0) != after["player"].get("stars", 0):
            result.add("星星")
        if before["player"].get("osty") != after["player"].get("osty"):
            result.add("奥斯提")
        for power, label in (
            ("POISON", "中毒"),
            ("DOOM", "灾厄"),
            ("VULNERABLE", "易伤"),
            ("WEAK", "虚弱"),
        ):
            if _powers(before["encounter"][0]).get(power, 0) or _powers(
                after["encounter"][0]
            ).get(power, 0):
                result.add(label)
    return sorted(result)


def _question_prefix(state: Any, spec: Record, draw: list[str]) -> str:
    player = _snapshot(state, bool(draw))["player"]
    character_names = {
        "Ironclad": "铁甲战士",
        "Silent": "静默猎手",
        "Defect": "故障机器人",
        "Necrobinder": "亡灵契约师",
        "Regent": "储君",
    }
    text = f"你是{character_names[spec['character']]}，本回合尚未出牌，有3点能量、{player['block']}点格挡"
    for key, title in (("STRENGTH", "力量"), ("DEXTERITY", "敏捷"), ("FOCUS", "集中")):
        if _powers(player).get(key, 0):
            text += f"，{title}{_powers(player)[key]}"
    if spec["character"] == "Regent":
        text += f"，当前星星{player.get('stars', 0)}"
    if spec["character"] == "Necrobinder":
        osty = player.get("osty", {})
        if osty.get("alive"):
            text += f"，奥斯提生命{osty['hp']}、格挡{osty['block']}"
        else:
            text += "，奥斯提不在场"
    text += "。"
    hand_ids = {support.canonical(c["id"]) for c in _snapshot(state)["deck"]["hand"]}
    relic_ids = set(spec["relics"])
    history = []
    played = player.get("cards_played_this_turn", [0, 0, 0, 0, 0])
    # 这些夹具直接来自正常开战构造与牌堆重排，尚未执行本回合任何动作。
    if "MEMENTO_MORI" in hand_ids:
        history.append("本回合已弃牌0张")
    if "FINISHER" in hand_ids or relic_ids & {"SHURIKEN", "KUNAI", "ORNAMENTAL_FAN"}:
        history.append(f"本回合已打出攻击牌{played[0]}张")
    if "LUNAR_BLAST" in hand_ids or "LETTER_OPENER" in relic_ids:
        history.append(f"本回合已打出技能牌{played[1]}张")
    if "BEAT_INTO_SHAPE" in hand_ids:
        history.append("本回合尚未命中过该敌人")
    if "DEATHS_DOOR" in hand_ids:
        history.append("本回合尚未施加灾厄")
    if hand_ids & {"FLATTEN", "FETCH"}:
        history.append("本回合奥斯提尚未攻击")
    if "FETCH" in hand_ids:
        history.append("取回本回合尚未打出")
    if history:
        text += "；".join(history) + "。"
    if spec["relics"]:
        text += (
            "持有"
            + "、".join(RELIC_NAMES[r] for r in spec["relics"])
            + "，开局效果已计入。"
        )
    text += f"敌人生命5000、格挡{spec['enemy_block']}。手牌：\n"
    text += (
        "\n".join(_card_face(card) for card in _snapshot(state)["deck"]["hand"]) + "\n"
    )
    if draw:
        text += (
            "已知抽牌堆从上到下为"
            + "、".join(NAMES[support.canonical(k)] for k in draw)
            + "。"
        )
    return text + "本题不使用药水。"


def _make_record(split: str, index: int, spec: Record) -> Record:
    from datagen.knowledge.combo.turn_explain import cards, explain

    seed = (610000 if split == "train" else 710000) + index
    state, config, native_wire, draw = _case_state(spec, seed)
    if any(
        not support.allowed_for_character(k.split("+", 1)[0], spec["character"])
        for k in spec["hand"]
    ):
        raise ValueError("初始手牌包含其它角色的专属牌")
    search = enumerate_turn(
        state, minimum_block=spec["minimum_block"], known_draw=bool(draw)
    )
    if not search["global_complete"] or not search["optimal"]:
        raise ValueError(f"{split}/{index}未完成真正最优搜索：{search['stop_reason']}")
    if spec["fixed"]:
        current = state.clone()
        actions = []
        for selector in spec["fixed"]:
            action = _resolve(current, selector)
            actions.append(action)
            current.apply_step(action)
        chosen = next(o for o in search["outcomes"] if o["actions"] == actions)
    else:
        chosen = search["optimal"]
    actual = describe_actions(state, chosen["actions"], known_draw=bool(draw))
    calculation, proofs = explain(actual["trace"])
    if actual["block"] < spec["minimum_block"]:
        raise ValueError("答案未满足最低格挡")
    influences, active_relics = _influences(
        spec,
        seed,
        actual["trace"],
        actual,
        include_block=(split == "train" or spec["minimum_block"] > 0),
    )
    if set(active_relics) != set(spec["relics"]):
        raise ValueError(
            f"{split}/{index}含未参与本题实际计算的遗物：{set(spec['relics']) - set(active_relics)}"
        )
    # 背景遗物保留在真实夹具与题面；题意归因和relic_ids仅保留被问及的来源。
    supplementary_sources = []
    counted = []
    for source in influences:
        if source["kind"] != "relic":
            counted.append(source)
            continue
        evidence = source["evidence"]
        if evidence.get("without_relic_path_legal") is False:
            counted.append(source)
            continue
        damage_changed = evidence["actual_damage"] != evidence["without_relic_damage"]
        block_changed = evidence["actual_block"] != evidence["without_relic_block"]
        block_queried = (split == "train" and block_changed) or (
            evidence["without_relic_block"]
            < spec["minimum_block"]
            <= evidence["actual_block"]
        )
        if damage_changed or block_queried:
            counted.append(source)
        else:
            poison_changed = any(
                a.get("POISON", 0) != b.get("POISON", 0)
                for a, b in zip(
                    evidence["actual_enemy_powers"],
                    evidence["without_relic_enemy_powers"],
                    strict=True,
                )
            )
            supplementary_sources.append(
                {
                    **source,
                    "unasked_quantity": "格挡"
                    if block_changed
                    else "中毒"
                    if poison_changed
                    else "能力状态",
                    "counted_in_source_count": False,
                }
            )
    influences = counted
    task = (
        "specified_sequence"
        if spec["fixed"]
        else "constrained_maximum_damage"
        if spec["minimum_block"]
        else "maximum_damage"
    )
    question = _question_prefix(state, spec, draw)
    if spec["fixed"]:
        question += (
            "按"
            + "→".join(chosen["sequence"])
            + "只出牌、不结束回合，共打掉敌人多少生命"
        )
        question += "、自己有多少格挡？" if split == "train" else "？"
    else:
        question += (
            f"出牌后至少保有{spec['minimum_block']}点格挡，"
            if spec["minimum_block"]
            else ""
        ) + "只出牌，在结束回合前最多能打掉敌人多少生命？"
        if split == "train":
            question += "给出一种最优出牌顺序，并说明该顺序最后有多少格挡。"
    answer: Record = {"总伤害": actual["damage"]}
    if split == "train" and not spec["fixed"]:
        answer["最优顺序"] = chosen["sequence"]
    if split == "train":
        answer["格挡"] = actual["block"]
    if split == "exam":
        question += "输出JSON，键为“总伤害”，值为整数。"
    answer_text = f"总伤害为{actual['damage']}点，最终有{actual['block']}点格挡。"
    if not spec["fixed"]:
        answer_text += "一种最优顺序是" + "→".join(chosen["sequence"]) + "。"
    answer_text += calculation
    if spec["minimum_block"]:
        answer_text += f"最终格挡{actual['block']}≥{spec['minimum_block']}，满足要求。"
    # 题意身份与初始全部手牌分开；未被使用的静置占位只进hand_card_ids。
    all_ids: set[str] = set()
    for step in actual["trace"]:
        action = step["action"]
        if action["action"] == "play":
            all_ids.add(
                support.canonical(
                    step["before"]["deck"]["hand"][action["card_index"]]["id"]
                )
            )
        else:
            for selected_index in action.get("selection", []):
                all_ids.add(
                    support.canonical(
                        step["choice_before"]["cards"][selected_index]["id"]
                    )
                )
        after_cards = cards(step["after"])
        material = (
            cards(step["after"], "exhaust_pile").keys()
            - cards(step["before"], "exhaust_pile").keys()
        )
        material |= (
            cards(step["after"], "discard_pile").keys()
            - cards(step["before"], "discard_pile").keys()
        ) & cards(step["before"], "hand").keys()
        all_ids.update(support.canonical(after_cards[uid]["id"]) for uid in material)
    unconstrained = max(o["damage"] for o in search["outcomes"])
    initial = _snapshot(state, bool(draw))
    content = (
        answer_text if split == "train" else json.dumps(answer, ensure_ascii=False)
    )
    return {
        "id": f"combo_turns_{split}_{index:03d}",
        "layer": 2,
        "split": split,
        "messages": [
            {"role": "system", "content": SYSTEM if split == "train" else EXAM_SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": content},
        ],
        "question": question,
        "answer": answer,
        "answer_text": answer_text,
        "metadata": {
            "preview_only": True,
            "game_version": VERSION,
            "build_info": ENGINE.build_info(),
            "character": spec["character"],
            "card_ids": sorted(all_ids),
            "hand_card_ids": [
                support.canonical(c["id"]) for c in initial["deck"]["hand"]
            ],
            "relic_ids": [
                source["entity_id"]
                for source in influences
                if source["kind"] == "relic"
            ],
            "mechanics": _actual_mechanics(actual["trace"], spec["minimum_block"]),
            "influence_sources": influences,
            "executed_card_sources": _executed_card_sources(actual["trace"]),
            "source_count_definition": "额外独立影响来源；不计牌本体、基础数值或升级；同一牌的生成／状态因果链合并一次",
            "supplementary_sources": supplementary_sources,
            "influence_target_quantities": ["总伤害", "所示顺序最终格挡"]
            if split == "train"
            else ["总伤害", "最低格挡条件"]
            if spec["minimum_block"]
            else ["总伤害"],
            "source_count": len(influences),
            "case_spec": spec,
            "fixture": config,
            "layout": {
                "hand": spec["hand"],
                "draw": draw,
                "energy": 3,
                "enemy_hp": 5000,
                "enemy_block": spec["enemy_block"],
            },
            "split_seed": seed,
            "known_draw": bool(draw),
            "topic": "、".join(spec["mechanics"]),
            "task": task,
            "minimum_block": spec["minimum_block"],
            "damage_definition": DAMAGE_DEFINITION,
            "unconstrained_maximum_damage": unconstrained,
            "constraint_damage_cost": unconstrained - search["maximum_damage"],
            "native_initial_state": native_wire,
            "initial_state": initial,
            "initial_values": {
                k: initial["player"].get(k, 0)
                for k in ("energy", "block", "stars", "osty", "orbs")
            },
            "native_card_fields_preserved": True,
            "actions": chosen["actions"],
            "sequence": chosen["sequence"],
            "all_optimal_solutions": search["all_optimal_solutions"],
            "optimal_solution_count": search["optimal_solution_count"],
            "engine_trace": actual["trace"],
            "calculation_proofs": proofs,
            "engine_result": {
                "damage": actual["damage"],
                "block": actual["block"],
                "final_state": actual["final_state"],
            },
            "search": {
                k: v
                for k, v in search.items()
                if k not in {"outcomes", "optimal", "all_optimal_solutions"}
            },
            "stopping_positions": len(search["outcomes"]),
            "optimality_scope": "满足最低格挡；仅出牌、不结束回合时的敌方实际生命损失；不用药水",
        },
    }


def grade_answer(row: Record, prediction: str | Record) -> bool:
    if isinstance(prediction, str):
        try:
            prediction = json.loads(prediction)
        except json.JSONDecodeError:
            return False
    if not isinstance(prediction, dict):
        return False
    value, expected = prediction.get("总伤害"), row["answer"].get("总伤害")
    return type(value) is int and type(expected) is int and value == expected


def generate(output_dir: Path) -> dict[str, Any]:
    from collections import Counter

    from datagen.knowledge.combo import turn_cases

    output_dir.mkdir(parents=True, exist_ok=True)
    # 所有595身份的基础/升级请求均实际构造和执行，未选入样例不作为排除理由。
    report = support.audit_support()
    report["audit_code_sha256"] = (
        __import__("hashlib").sha256(Path(support.__file__).read_bytes()).hexdigest()
    )
    report["workers"] = report["threads"] = 1
    records = {
        split: [_make_record(split, i, spec) for i, spec in enumerate(specs, 1)]
        for split, specs in (("train", turn_cases.TRAIN), ("exam", turn_cases.EXAM))
    }
    all_rows = records["train"] + records["exam"]
    hand_counts = Counter(
        support.canonical(c["id"])
        for row in all_rows
        for c in row["metadata"]["initial_state"]["deck"]["hand"]
    )
    excess = {
        k: v
        for k, v in hand_counts.items()
        if v > 3 and support.database()[k]["rarity"] != "Basic"
    }
    if excess or len(hand_counts) < 35:
        raise ValueError(f"手牌覆盖或非基础牌频次不符：{excess}")
    for split, rows in records.items():
        (output_dir / f"turns_{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    (output_dir / "turns_support.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    tasks = ("maximum_damage", "constrained_maximum_damage", "specified_sequence")
    stats = {
        "preview_only": True,
        "game_version": VERSION,
        "build_info": ENGINE.build_info(),
        "train": 15,
        "exam": 10,
        "complete": sum(r["metadata"]["search"]["complete"] for r in all_rows),
        "global_complete": sum(
            r["metadata"]["search"]["global_complete"] for r in all_rows
        ),
        "nodes": sum(r["metadata"]["search"]["nodes"] for r in all_rows),
        "elapsed_seconds": sum(
            r["metadata"]["search"]["elapsed_seconds"] for r in all_rows
        ),
        "tasks": {
            split: {
                task: sum(r["metadata"]["task"] == task for r in rows) for task in tasks
            }
            for split, rows in records.items()
        },
        "characters": {
            split: dict(Counter(r["metadata"]["character"] for r in rows))
            for split, rows in records.items()
        },
        "distinct_hand_cards": len(hand_counts),
        "hand_card_counts": dict(sorted(hand_counts.items())),
        "card_ids_definition": "最优路径实际出牌、选择、消耗及弃牌材料的身份；不纳入整副牌组背景",
        "hand_card_ids_definition": "初始真实5个手牌槽，原顺序保留重复，包含不可打占位",
        "hand_sampling": {
            "slots": sum(hand_counts.values()),
            "status_slots": sum(
                v
                for k, v in hand_counts.items()
                if support.database()[k]["rarity"] == "Status"
            ),
            "curse_slots": sum(
                v
                for k, v in hand_counts.items()
                if support.database()[k]["rarity"] == "Curse"
            ),
            "reference": {
                "games": 48,
                "snapshots": 3323,
                "hand_slots": 19176,
                "status_slots": 516,
                "curse_slots": 390,
            },
            "scope": "参考这48局缓存的手牌槽经验比例；其它特殊类别定向补覆盖，非随机抽样，也不代表全游戏自然分布",
        },
        "distinct_relics": len(
            {k for r in all_rows for k in r["metadata"]["relic_ids"]}
        ),
        "mechanics": dict(
            Counter(k for r in all_rows for k in r["metadata"]["mechanics"])
        ),
        "hand_size": 5,
        "hand_limit": 10,
        "play_limit": 20,
        "workers": 1,
        "threads": 1,
        "optimal_solution_count": sum(
            r["metadata"]["optimal_solution_count"] for r in all_rows
        ),
        "availability": report["availability"],
        "support_report": {
            "path": "turns_support.json",
            "identities": report["identities"],
            "variant_requests": report["variant_requests"],
            "supported_identities": report["supported_identities"],
            "supported_variant_requests": sum(
                r["supported"] for r in report["variants"]
            ),
        },
        "representative_ids": [
            "combo_turns_train_002",
            "combo_turns_train_004",
            "combo_turns_train_005",
            "combo_turns_exam_009",
        ],
        "per_question": [{"id": r["id"], **r["metadata"]["search"]} for r in all_rows],
    }
    (output_dir / "turns_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    return stats


if __name__ == "__main__":
    print(
        json.dumps(
            generate(release_path('TURNS_DATA_KNOWLEDGE_V0_PREVIEW_COMBO', 'data/knowledge/v0/preview_combo')),
            ensure_ascii=False,
            indent=2,
        )
    )
