"""第三层全量：正常对局、确定执行标签、按身份补覆盖与可独立重放的来源。

只有私有文件保存完整wire。正式记录只含玩家可见文本、过去动作和安全数值证据。
不读取未来抽牌身份；最大值保留所有合法分支，未完备的整棵树不出题。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import copy
import heapq
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.combo import real, turns
from datagen.knowledge.combo import real_curriculum as c
from datagen.knowledge.combo import real_formula as formula
from datagen.knowledge.combo.turn_support import ROOT, canonical, database

Record = dict[str, Any]
CHARACTERS = real.CHARACTERS
DEFAULT_OUTPUT = release_path('FULL_REAL_DATA_KNOWLEDGE_V0_FULL_COMBO', 'data/knowledge/v0/full_combo')
REVISION = 1
NUMERIC_POWERS = {
    "STRENGTH",
    "DEXTERITY",
    "VIGOR",
    "WEAK",
    "FRAIL",
    "VULNERABLE",
    "LETHALITY",
    "CALCIFY",
    "POISON",
    "DOOM",
    "ARTIFACT",
}
NUMERIC_RELICS = {
    "THE_BOOT",
    "STRIKE_DUMMY",
    "PAPER_PHROG",
    "PEN_NIB",
    "MINIATURE_CANNON",
    "VAMBRACE",
    "RED_SKULL",
    "FIDDLE",
}
RARE_RARITIES = {"Ancient", "Event", "Curse", "Status", "Token", "Quest"}


def _worker_init() -> None:
    if os.nice(0) < 10:
        os.nice(10 - os.nice(0))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _dump(path: Path, value: Any, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    if private:
        temporary.chmod(0o600)
    temporary.replace(path)


def _cid(name: str) -> str:
    name = name.split("+", 1)[0]
    if name in database() or name.isupper():
        return canonical(name)
    return canonical(re.sub(r"(?<!^)(?=[A-Z])", "_", name.split("+", 1)[0]).upper())


def hand_key(ids: list[str]) -> str:
    """初始手牌按基础身份归并数量，忽略升级及顺序；供跨split排重。"""
    return json.dumps(
        sorted(Counter(canonical(k.split("+", 1)[0]) for k in ids).items()),
        ensure_ascii=False,
    )


def _snapshot(
    env: Any, prefix: list[Record], split: str, seed: int, path: Path
) -> Record:
    state = env.combat_state()
    wire = real.engine.state_to_dict(state)
    assert env.rm is not None
    observation = real.ObservationBuilder()
    public = observation.observe_combat(state)
    deck = real._cards(env.rm.master_deck_detailed(), env.rm.master_deck_enchantments())
    public["完整牌组"] = observation._translate({"deck": observation._deck(deck)})[
        "牌组"
    ]
    early = not (
        20 <= len(env.rm.master_deck()) <= 40 and 5 <= len(env.rm.relics()) <= 20
    )
    return {
        "wire": wire,
        "public": public,
        "metadata": {
            "preview_only": False,
            "game_version": real.GAME_VERSION,
            "build_info": real.engine.build_info(),
            "split": split,
            "character": env.character,
            "source_character": env.character,
            "seed": seed,
            "source_seed": seed,
            "mode": env.mode,
            "ascension": env.ascension,
            "neow_start": True,
            "excluded_events": list(real.EXCLUDED_EVENT_IDS),
            "action_prefix": copy.deepcopy(prefix),
            "act": env.rm.act_index,
            "floor": env.floor,
            "turn": wire["turn"],
            "deck_size": len(env.rm.master_deck()),
            "relic_count": len(wire["player"]["relics"]),
            "original_run_relic_count": len(env.rm.relics()),
            "observed_at": datetime.now(UTC).isoformat(),
            "private_snapshot": str(path),
            "snapshot_index": -1,
            "teacher_sims": getattr(env, "_sampling_teacher_sims", 128),
            "teacher_boss_sims": getattr(env, "_sampling_teacher_boss_sims", 512),
            **(
                {
                    "scale_exception": "early_quest",
                    "scale_exception_reason": "任务牌真实在手的正常早期局面",
                }
                if early
                else {}
            ),
        },
    }


def _honest_path(state: Any, actions: list[Record]) -> Any:
    current = state
    for action in actions:
        current, _ = turns._execute_checked(current, action, known_draw=False)
    return current


def _resolve(
    state: Any, first: Record, limit: int = 5
) -> list[tuple[list[Record], str | None]]:
    """只解析公开待选择，保留实际选择目标身份；不跳过未知随机动作。"""
    child = _honest_path(state, [first])
    queue: list[tuple[Any, list[Record], str | None]] = [(child, [first], None)]
    results = []
    while queue and len(results) < limit:
        current, actions, target = queue.pop()
        choice = current.pending_choice()
        if not choice:
            results.append((actions, target))
            continue
        if len(actions) >= 5:
            continue
        cards = choice.get("cards", [])
        for action in list(current.legal_actions())[:12]:
            if action["action"] != "choose":
                continue
            picked = action.get("selection", [action.get("index", -1)])
            chosen = next(
                (
                    canonical(cards[i]["id"])
                    for i in picked
                    if isinstance(i, int) and 0 <= i < len(cards)
                ),
                target,
            )
            nxt = _honest_path(current, [action])
            queue.append((nxt, [*actions, action], chosen))
    return results


def _measure(result: Record, quantity: str, start: int = 0) -> int:
    if not start:
        return result[quantity]
    if quantity == "damage":
        return sum(step["damage"] for step in result["steps"][start:])
    if quantity == "block":
        return result["final_block"] - result["steps"][start]["block_before"]
    return result[quantity]


def _sources(
    state: Any,
    actions: list[Record],
    result: Record,
    quantity: str,
    start: int = 0,
    intrinsic: list[Record] | None = None,
) -> tuple[list[Record], list[Record]]:
    active, evidence = [], []
    for probe in c._source_probes(state):
        if probe["kind"] == "遗物" and probe["id"] not in NUMERIC_RELICS:
            continue
        if probe["kind"] == "状态" and probe["id"] not in NUMERIC_POWERS:
            continue
        try:
            altered = real._rebuild(
                state, probe["removed_relic"], probe["removed_power"]
            )
            _honest_path(altered, actions)
            value = _measure(c.execute(altered, actions), quantity, start)
        except (ValueError, RuntimeError, KeyError, StopIteration):
            continue
        item = {
            "kind": probe["kind"],
            "id": probe["id"],
            "name": probe["name"],
            "owner": probe["owner"],
            "affected": value != _measure(result, quantity, start),
            "evidence": {
                "method": "current_moment_single_removal",
                "baseline": _measure(result, quantity, start),
                "without": value,
                "removed_relic": probe["removed_relic"],
                "removed_power": probe["removed_power"],
            },
        }
        evidence.append(item)
        if item["affected"]:
            active.append(item)
    active.extend(result["intrinsic_sources"] if intrinsic is None else intrinsic)
    active = list({(s["kind"], s["id"], s["owner"]): s for s in active}.values())
    return active, evidence


def _row(
    snapshot: Record,
    state: Any,
    actions: list[Record],
    primary: str,
    question: str,
    answer: Record,
    answer_text: str,
    kind: str,
    quantity: str,
    result: Record,
    sources: list[Record],
    comparisons: list[Record],
) -> Record:
    m = snapshot["metadata"]
    ids = [canonical(card["id"]) for card in snapshot["wire"]["deck"]["hand"]]
    parameters = {
        "energy": snapshot["wire"]["player"]["energy"],
        "block": snapshot["wire"]["player"]["block"],
        "stars": snapshot["wire"]["player"].get("stars", 0),
        "player_powers": formula.powers(snapshot["wire"]["player"]),
        "player_relics": copy.deepcopy(snapshot["wire"]["player"]["relics"]),
        "enemies": [
            {"hp": e["hp"], "block": e["block"], "powers": formula.powers(e)}
            for e in snapshot["wire"]["encounter"]
        ],
        "cards": [
            {
                k: card[k]
                for k in (
                    "id",
                    "upgraded",
                    "base_damage",
                    "base_block",
                    "cost_override",
                )
                if k in card
            }
            for card in snapshot["wire"]["deck"]["hand"]
        ],
    }
    context = real._public_question(
        snapshot, snapshot["wire"], [], relevant_card_ids=sorted(set(ids))
    )
    metadata = {
        **m,
        "full_real_revision": REVISION,
        "question_type": kind,
        "asked_quantity": quantity,
        "primary_card_id": primary,
        "card_ids": sorted(set(result["card_ids"]) | {primary}),
        "hand_card_ids": ids,
        "mechanism_group": f"{primary}:{kind}:{quantity}",
        "variation_group": f"{primary}:{quantity}:{m['source_seed']}:{m['floor']}:{m['turn']}",
        "numeric_parameters": parameters,
        "public_state_key": json.dumps(
            snapshot["public"], ensure_ascii=False, sort_keys=True
        ),
        "test_actions": actions,
        "engine_result": result,
        "influence_sources": sources,
        "source_count": len(sources),
        "source_comparisons": comparisons,
        "trivial": not sources,
        "relic_ids": sorted({s["id"] for s in sources if s["kind"] == "遗物"}),
        "active_relic_ids": sorted({s["id"] for s in sources if s["kind"] == "遗物"}),
        "known_draw": False,
        "use_potions": False,
        "damage_definition": "enemy_hp_loss",
        "roundtrip_matches_original": True,
        "all_card_values_preserved": True,
        "determinism_evidence": "每步belief视图RNG与未知牌堆访问检查；原始clone及完整重建量值相同",
        "source_count_scope": "成功核对的来源下界；不把升级/基础面板/库存当来源",
    }
    row: Record = {
        "layer": 3,
        "split": m["split"],
        "question": context + "\n" + question,
        "answer": answer,
        "answer_text": answer_text,
        "metadata": metadata,
        "messages": [],
    }
    if len(answer) == 1 and isinstance(next(iter(answer.values())), int):
        value = next(iter(answer.values()))
        row["format_options"] = {
            "number": {
                "question": row["question"] + "只输出一个整数。",
                "answer": value,
            }
        }
    return row


def _candidate(
    snapshot: Record, state: Any, actions: list[Record], primary: str, kind: str
) -> Record | None:
    _honest_path(state, actions)
    result = c.execute(state, actions)
    rebuilt = c.execute(real._rebuild(state), actions)
    if result != rebuilt:
        raise ValueError("原始与重建执行不同")
    if result["damage"] > 0:
        quantity, key, noun = "damage", "伤害", "打掉的生命"
    elif result["block"] > 0:
        quantity, key, noun = "block", "格挡", "获得的格挡"
    else:
        return None
    if not result["expressions"]:
        return None
    sources, comparisons = _sources(state, actions, result, quantity)
    labels = c.natural_sequence(state, actions)
    seq = "，再".join(labels)
    question = (
        f"只{('打出' if len(actions) == 1 else '按顺序打出')}{seq}，{noun}是多少？"
    )
    text = (
        f"{('打掉' if quantity == 'damage' else '获得')}{result[quantity]}点{('生命' if quantity == 'damage' else '格挡')}。"
        + c._math(result)
    )
    return _row(
        snapshot,
        state,
        actions,
        primary,
        question,
        {key: result[quantity]},
        text,
        kind,
        quantity,
        result,
        sources,
        comparisons,
    )


def _choice_effect_row(
    snapshot: Record, state: Any, selected: str, before: int, prefix_before: int
) -> Record:
    """正常选诅咒并完成其公开推进后，只问实际新增状态，不读取未来牌序。"""
    after = formula.powers(snapshot["wire"]["player"]).get(selected, 0)
    if after <= before:
        raise ValueError("实际选择未增加对应状态")
    rebuilt = real._rebuild(state)
    if (
        formula.powers(real.engine.state_to_dict(rebuilt)["player"]).get(selected, 0)
        != after
    ):
        raise ValueError("选择后状态未被重建保留")
    name = real.ObservationBuilder().text.name("cards", selected)
    delta = after - before
    question = f"刚才实际选择了{name}，选择前玩家已有{before}层同名状态。这次选择新增多少层该状态？"
    result = {
        "damage": 0,
        "block": 0,
        "card_ids": [selected],
        "steps": [],
        "expressions": [f"{after}－{before}＝{delta}"],
    }
    row = _row(
        snapshot,
        state,
        [],
        selected,
        question,
        {"新增层数": delta},
        f"新增{delta}层。选择前{before}层，选择后{after}层，{after}－{before}＝{delta}。",
        "choice_effect",
        "power",
        result,
        [],
        [],
    )
    row["metadata"].update(
        choice_effect={
            "card_id": selected,
            "before": before,
            "after": after,
            "prefix_before": prefix_before,
        },
        choice_role="public_generated_selection_not_hand",
        determinism_evidence="正常合法选择后推进到公开状态；状态增量由原始/完整重建及正常整局前缀重放核对",
    )
    return row


def _max_row(snapshot: Record, state: Any) -> Record | None:
    search = turns.enumerate_turn(
        state, max_nodes=2500, max_seconds=0.10, known_draw=False, use_potions=False
    )
    if (
        not search["global_complete"]
        or not search["optimal"]
        or search["maximum_damage"] <= 0
    ):
        return None
    minimum = 0
    candidates = sorted({o["block"] for o in search["outcomes"] if o["block"] > 0})
    for block in candidates:
        best = max(
            (o for o in search["outcomes"] if o["block"] >= block),
            key=lambda o: o["damage"],
        )
        if 0 < best["damage"] < search["maximum_damage"]:
            minimum = block
            break
    unconditioned = search["maximum_damage"]
    if minimum:
        search = turns.enumerate_turn(
            state,
            minimum_block=minimum,
            max_nodes=2500,
            max_seconds=0.15,
            known_draw=False,
            use_potions=False,
        )
    if not search["global_complete"] or not search["optimal"]:
        return None
    actions = search["optimal"]["actions"]
    if len(actions) < 2:
        return None
    result = c.execute(state, actions)
    if (
        result != c.execute(real._rebuild(state), actions)
        or result["damage"] != search["maximum_damage"]
    ):
        return None
    active, comparisons = [], []
    for probe in c._source_probes(state):
        if probe["id"] not in NUMERIC_POWERS | NUMERIC_RELICS:
            continue
        altered = real._rebuild(state, probe["removed_relic"], probe["removed_power"])
        alt = turns.enumerate_turn(
            altered,
            minimum_block=minimum,
            max_nodes=2500,
            max_seconds=0.15,
            known_draw=False,
            use_potions=False,
        )
        if not alt["global_complete"]:
            continue
        value = alt["maximum_damage"]
        item = {
            "kind": probe["kind"],
            "id": probe["id"],
            "name": probe["name"],
            "owner": probe["owner"],
            "affected": value != result["damage"],
            "evidence": {
                "method": "global_optimum_single_removal",
                "baseline": result["damage"],
                "without": value,
                "global_complete": True,
                "removed_relic": probe["removed_relic"],
                "removed_power": probe["removed_power"],
            },
        }
        comparisons.append(item)
        if item["affected"]:
            active.append(item)
    primary = next(
        (k for k in result["card_ids"] if k not in formula.BASIC), result["card_ids"][0]
    )
    condition = f"至少保住{minimum}点格挡时，" if minimum else ""
    question = f"只出牌、不用药水，{condition}在结束回合前最多能打掉多少生命？请说明一种出牌顺序。"
    # 数字格式另给完整问句，不要求顺序后却只收数字。
    sequence = "、".join(c.natural_sequence(state, actions))
    text = f"最多打掉{result['damage']}点生命，顺序可以是{sequence}。" + c._math(result)
    kind = "turn_constrained_maximum_damage" if minimum else "turn_maximum_damage"
    row = _row(
        snapshot,
        state,
        actions,
        primary,
        question,
        {"最大伤害": result["damage"]},
        text,
        kind,
        "damage",
        result,
        active,
        comparisons,
    )
    row["metadata"].update(
        search={
            k: v
            for k, v in search.items()
            if k not in {"outcomes", "all_optimal_solutions"}
        },
        minimum_block=minimum,
        unconditioned_maximum_damage=unconditioned,
        search_evidence={
            "global_complete": True,
            "legal_stopping_positions": len(search["outcomes"]),
            "known_draw": False,
            "use_potions": False,
        },
    )
    row["format_options"]["number"]["question"] = row["question"].replace(
        "请说明一种出牌顺序。", "只输出一个整数。"
    )
    return row


def _terminal_sequence(
    snapshot: Record,
    state: Any,
    prefix: list[Record],
    follow: list[Record],
    primary: str,
) -> Record | None:
    child = _honest_path(state, prefix)
    _honest_path(child, follow)
    terminal = c.execute(child, follow)
    quantity = (
        "damage"
        if terminal["damage"] > 0
        else "block"
        if terminal["block"] > 0
        else None
    )
    if quantity is None or not terminal["expressions"]:
        return None
    actions = [*prefix, *follow]
    result = c.execute(state, actions)
    if result != c.execute(real._rebuild(state), actions):
        raise ValueError("序列原始/重建不同")
    # 不执行前牌、直接打同一个真实手牌实例，验证前牌确实影响所问的末牌结果。
    after_prefix = real.engine.state_to_dict(child)
    follow_card = after_prefix["deck"]["hand"][follow[0]["card_index"]]
    root = snapshot["wire"]
    original_index = next(
        (
            i
            for i, card in enumerate(root["deck"]["hand"])
            if card["stable_idx"] == follow_card["stable_idx"]
        ),
        None,
    )
    without = None
    if original_index is not None:
        direct = {**follow[0], "card_index": original_index}
        try:
            endings = _resolve(state, direct, limit=1)
            without = c.execute(state, endings[0][0])[quantity] if endings else None
        except (ValueError, RuntimeError, KeyError, StopIteration, IndexError):
            pass
    baseline = terminal[quantity]
    if without == baseline:
        return None
    sources, comparisons = _sources(state, actions, result, quantity, len(prefix), [])
    preceding_id = canonical(root["deck"]["hand"][prefix[0]["card_index"]]["id"])
    source = {
        "kind": "先前出牌",
        "id": preceding_id,
        "name": real.ObservationBuilder().text.name("cards", preceding_id),
        "owner": "玩家",
        "evidence": {
            "method": "omit_public_preceding_card",
            "baseline": baseline,
            "without": without,
            "original_hand_instance": original_index is not None,
            "enables_followup": without is None,
        },
    }
    # 前牌→历史计数/力量→后牌只计一条链；红头骨由前牌掉血触发时也不双计。
    crossed_red = (
        any(s["id"] == "RED_SKULL" for s in sources)
        and root["player"]["hp"]
        > root["player"]["max_hp"] / 2
        >= after_prefix["player"]["hp"]
    )
    if not crossed_red:
        sources.append(source)
    labels = c.natural_sequence(state, actions)
    verb, noun, key = (
        ("打掉", "生命", "伤害") if quantity == "damage" else ("获得", "格挡", "格挡")
    )
    question = f"先{'、'.join(labels[: len(prefix)])}，再{'、'.join(labels[len(prefix) :])}，只计算后面这张牌{verb}多少点{noun}？"
    text = f"后面这张牌{verb}{baseline}点{noun}。" + c._math(terminal)
    row = _row(
        snapshot,
        state,
        actions,
        primary,
        question,
        {key: baseline},
        text,
        "sequence",
        quantity,
        result,
        sources,
        comparisons,
    )
    row["metadata"].update(
        measure_from=len(prefix),
        omitted_prefix_value=without,
        source_count=len(sources),
    )
    return row


def _conflict_row(snapshot: Record, state: Any) -> Record | None:
    proto = c.conflict_candidate(state, snapshot, [])
    if proto is None:
        return None
    m = proto["metadata"]
    row = _row(
        snapshot,
        state,
        m["test_actions"],
        "COOLHEADED",
        proto["question"].rsplit("\n", 1)[-1].split("只输出JSON")[0],
        proto["answer"],
        proto["answer_text"],
        "conflict",
        "drawn",
        m["engine_result"],
        m["influence_sources"],
        [],
    )
    row["metadata"]["counterfactual_draw_count"] = m["counterfactual_draw_count"]
    return row


def _inactive_row(snapshot: Record, state: Any, maximum: Record) -> Record | None:
    ids = {r["id"] for r in snapshot["wire"]["player"]["relics"]}
    options = ids & {
        "WHETSTONE",
        "VAJRA",
        "AKABEKO",
        "WINGED_BOOTS",
        "NUTRITIOUS_OYSTER",
        "BAG_OF_MARBLES",
    }
    if not options:
        return None
    before = turns.enumerate_turn(
        state, max_nodes=2500, max_seconds=0.15, known_draw=False, use_potions=False
    )
    if not before["global_complete"]:
        return None
    for id_ in sorted(options):
        after = turns.enumerate_turn(
            real._rebuild(state, id_),
            max_nodes=2500,
            max_seconds=0.15,
            known_draw=False,
            use_potions=False,
        )
        if not after["global_complete"] or c._signature(before) != c._signature(after):
            continue
        name = real.ObservationBuilder().text.name("relics", id_)
        m = maximum["metadata"]
        question = f"只出牌、不用药水，在结束回合前，{name}还会改变任何出牌路线能打掉的生命吗？"
        answer_text = (
            f"{name}不会再改变这回合任意出牌顺序的伤害。最大值仍为{before['maximum_damage']}，"
            + c._math(m["engine_result"])
        )
        row = _row(
            snapshot,
            state,
            m["test_actions"],
            m["primary_card_id"],
            question,
            {"不起作用的遗物": [name]},
            answer_text,
            "inactive_relics",
            "damage",
            m["engine_result"],
            [],
            [],
        )
        row["metadata"].update(
            inactive_relic_id=id_,
            relic_ids=[id_],
            all_routes_comparison={
                "global_complete": True,
                "same_action_path_set": True,
                "every_legal_prefix_same_damage": True,
                "compared_paths": len(before["outcomes"]),
            },
        )
        return row
    return None


def _make_rows(
    snapshot: Record,
    state: Any,
    targets: dict[str, int],
    seen: Counter[str],
    allow_max: bool,
) -> tuple[list[Record], Counter[str]]:
    rows, errors = [], Counter()
    wire = snapshot["wire"]
    legal = [a for a in state.legal_actions() if a["action"] == "play"]
    legal.sort(
        key=lambda a: (
            targets.get(canonical(wire["deck"]["hand"][a["card_index"]]["id"]), 0),
            -seen[canonical(wire["deck"]["hand"][a["card_index"]]["id"])],
        ),
        reverse=True,
    )
    unique = set()
    for action in legal:
        primary = canonical(wire["deck"]["hand"][action["card_index"]]["id"])
        if primary in unique:
            continue
        unique.add(primary)
        try:
            resolved = _resolve(state, action, limit=10)
            for actions, chosen in resolved:
                principal = (
                    primary
                    if targets.get(primary, 0) > targets.get(chosen or "", 0)
                    else (chosen or primary)
                )
                row = _candidate(
                    snapshot,
                    state,
                    actions,
                    principal,
                    "sequence" if len(actions) > 1 else "single",
                )
                if row:
                    rows.append(row)
                    # 留一个遗物对照；数值结论两端各自从真实实例执行取得。
                    for source in row["metadata"]["influence_sources"]:
                        if source["kind"] != "遗物":
                            continue
                        ev = source["evidence"]
                        cf = copy.deepcopy(row)
                        name = source["name"]
                        key = next(iter(row["answer"]))
                        cf["question"] += f"如果没有{name}，结果又是多少？"
                        cf["answer"] = {
                            "有遗物时" + key: ev["baseline"],
                            "无遗物时" + key: ev["without"],
                        }
                        cf["answer_text"] = (
                            f"有{name}时为{ev['baseline']}，没有它时为{ev['without']}。"
                            + c._math(row["metadata"]["engine_result"])
                        )
                        cf["metadata"].update(
                            question_type="counterfactual",
                            removed_relic=source["id"],
                            counterfactual_value=ev["without"],
                        )
                        cf.pop("format_options", None)
                        rows.append(cf)
                        break
                # 能力/支援先打，再接当前可见手牌中的攻击或格挡，不把未知抽牌引入解释。
                if len(rows) < 12:
                    child = _honest_path(state, actions)
                    for follow in child.legal_actions():
                        if follow["action"] != "play":
                            continue
                        try:
                            for extra, _ in _resolve(child, follow, limit=1):
                                sequence = _terminal_sequence(
                                    snapshot, state, actions, extra, principal
                                )
                                if sequence is None and not row:
                                    sequence = _candidate(
                                        snapshot,
                                        state,
                                        [*actions, *extra],
                                        principal,
                                        "sequence",
                                    )
                                if sequence:
                                    rows.append(sequence)
                                    break
                        except (
                            ValueError,
                            RuntimeError,
                            KeyError,
                            StopIteration,
                            IndexError,
                        ):
                            continue
                        if (
                            rows
                            and rows[-1]["metadata"]["primary_card_id"] == principal
                        ):
                            break
        except (ValueError, RuntimeError, KeyError, StopIteration, IndexError) as exc:
            errors[str(exc)[:120]] += 1
        if len(rows) >= 10:
            break
    if allow_max:
        try:
            row = _max_row(snapshot, state)
            if row:
                rows.append(row)
                inactive = _inactive_row(snapshot, state, row)
                if inactive:
                    rows.append(inactive)
        except (ValueError, RuntimeError, KeyError, StopIteration, IndexError) as exc:
            errors["整手：" + str(exc)[:100]] += 1
    try:
        conflict = _conflict_row(snapshot, state)
        if conflict:
            rows.append(conflict)
    except (ValueError, RuntimeError, KeyError, StopIteration, IndexError):
        pass
    return rows, errors


def _strategic_override(
    env: Any, legal: list[Record], targets: dict[str, int], owned: Counter[str]
) -> tuple[Record | None, list[str]]:
    """只看当前真实公开奖励、商店和masked事件选项；不预演未来收益。"""
    rm = env.rm
    offered = []
    if any(a["action"] == "pick_boss_relic" for a in legal):
        options = rm.boss_relic_options()
        wanted = {
            "DUSTY_TOME",
            "DISTINGUISHED_CAPE",
            "ARCHAIC_TOOTH",
            "TANXS_WHISTLE",
            "CLAWS",
        }
        for action in legal:
            if (
                action["action"] == "pick_boss_relic"
                and _cid(options[action["idx"]]) in wanted
            ):
                return action, offered
    if any(
        a["action"] == "pick_card_reward" and a.get("idx") is not None for a in legal
    ):
        ids = rm.card_reward_option_ids() or []
        bundles = rm.card_reward_bundles()
        options = (
            [[_cid(k) for k in b] for b in bundles]
            if bundles
            else [[_cid(k)] for k in ids]
        )
        choices = []
        for a in legal:
            i = a.get("idx")
            if (
                a["action"] == "pick_card_reward"
                and isinstance(i, int)
                and i < len(options)
            ):
                offered.extend(options[i])
                score = max(
                    (targets.get(k, 0) + 2 / (1 + owned[k]) for k in options[i]),
                    default=0,
                )
                choices.append((score, a))
        if choices and len(rm.master_deck()) < 39:
            return max(choices, key=lambda item: item[0])[1], offered
    if (
        any(a["action"] == "shop_buy_card" for a in legal)
        and len(rm.master_deck()) < 38
    ):
        inventory = rm.shop_inventory() or {}
        entries = {e["idx"]: _cid(e["id"]) for e in inventory.get("cards", [])}
        choices = [
            (
                targets.get(entries.get(a.get("idx"), ""), 0)
                + 1 / (1 + owned[entries.get(a.get("idx"), "")]),
                a,
            )
            for a in legal
            if a["action"] == "shop_buy_card"
        ]
        offered.extend(entries.values())
        if choices:
            return max(choices, key=lambda item: item[0])[1], offered
    if env.phase == "event":
        name = rm.current_event_name()
        infos = rm.event_option_infos(masked=True) or []
        neow = rm.neow_offers() if name == "Neow" else None
        preferred = []
        for a in legal:
            if a["action"] != "event_choice" or a["idx"] >= len(infos):
                continue
            i = a["idx"]
            loc = str(infos[i].get("loc_key", ""))
            if (
                neow
                and i < len(neow)
                and _cid(neow[i])
                in {"DOWSING_ROD", "LARGE_CAPSULE", "NUTRITIOUS_OYSTER"}
            ):
                preferred.append((20 if _cid(neow[i]) == "DOWSING_ROD" else 5, a))
            if name in {"ByrdonisNest", "TheLegendsWereTrue", "TheLanternKey"} and any(
                token in loc.upper().split(".")[-1]
                for token in ("TAKE", "NAB", "KEEP", "FIGHT")
            ):
                preferred.append((9, a))
            if any(
                token in loc.upper()
                for token in (
                    "NAB_THE_MAP",
                    "KEEP_THE_KEY",
                    "KEEP_KEY",
                    "TAKE_THE_EGG",
                    "TAKE_EGG",
                    "TAKE_THE_BOOK",
                )
            ):
                preferred.append((8, a))
        if preferred:
            return max(preferred, key=lambda item: item[0])[1], offered
    return None, offered


def _small_deck_override(
    env: Any,
    legal: list[Record],
    policy: Record,
    prefix: list[Record],
    targets: dict[str, int],
    hand_seen: set[str],
    teacher: Any,
) -> tuple[Record | None, list[str]]:
    """按当前公开菜单执行小牌组政策；保留原地图/事件路线，保护缺口身份。"""
    rm = env.rm
    deck = [_cid(k) for k in rm.master_deck()]
    wanted = set(policy["wanted"])
    held = bool(wanted & (set(deck) | hand_seen))
    minimum = policy.get("min_after", 22) if held else policy.get("min_before", 16)
    cap = policy.get("cap_after", 28) if held else policy.get("cap_before", 18)
    kinds = {a["action"] for a in legal}

    def prefer(choices: list[Record]) -> Record:
        evaluation = teacher.agent.evaluate_with_actions(rm)
        if evaluation is None:
            return choices[0]
        actions, scores, _, _ = evaluation
        return max(
            choices, key=lambda a: scores[actions.index(a)] if a in actions else -1
        )

    if "move" in kinds:
        index = sum(a["action"] == "move" for a in prefix)
        moves = policy.get("source_moves", [])
        if index < len(moves) and moves[index] in legal:
            return moves[index], []
    if "remove_deck_card" in kinds or "transform_deck_card" in kinds:
        kind = (
            "remove_deck_card" if "remove_deck_card" in kinds else "transform_deck_card"
        )
        options = (
            rm.card_removal_options()
            if kind == "remove_deck_card"
            else [rm.master_deck()[i] for i in rm.transform_select_deck_indices()]
        )
        ids = [_cid(k[0] if isinstance(k, (tuple, list)) else k) for k in options]
        choices = [
            a
            for a in legal
            if a["action"] == kind
            and a["idx"] < len(ids)
            and ids[a["idx"]] not in wanted
        ]
        if choices:
            return max(
                choices,
                key=lambda a: (
                    ids[a["idx"]] in formula.BASIC,
                    ids[a["idx"]].startswith("STRIKE"),
                ),
            ), []
        if any(a["action"] == "confirm_deck_selection" for a in legal):
            return next(a for a in legal if a["action"] == "confirm_deck_selection"), []
        raise ValueError("小牌组政策无法在合法强制移除/变化中保护目标牌")
    if "pick_boss_relic" in kinds:
        options = [_cid(k) for k in rm.boss_relic_options()]
        previous = sum(a["action"] == "pick_boss_relic" for a in prefix)
        source = policy.get("source_boss_relics", [])
        desired = (
            "TANXS_WHISTLE"
            if "WHISTLE" in wanted and "TANXS_WHISTLE" in options
            else "DISTINGUISHED_CAPE"
            if wanted & {"NORMALITY", "SHAME", "WRITHE"}
            and "DISTINGUISHED_CAPE" in options
            else source[previous]
            if previous < len(source)
            else None
        )
        matching = [
            a
            for a in legal
            if a["action"] == "pick_boss_relic" and options[a["idx"]] == desired
        ]
        if matching:
            return matching[0], []
    if env.phase == "event":
        name = rm.current_event_name()
        infos = rm.event_option_infos(masked=True) or []
        source = [
            r["loc_key"]
            for r in policy.get("source_events", [])
            if r["act"] == rm.act_index
            and r["floor"] == env.floor
            and r["name"] == name
        ]
        for action in legal:
            if action["action"] != "event_choice" or action["idx"] >= len(infos):
                continue
            loc = infos[action["idx"]].get("loc_key", "")
            if name == "Reflections" and "BAD_LUCK" in wanted:
                if loc.endswith(".SHATTER"):
                    return action, []
            elif loc in source:
                return action, []
    if "pick_card_reward" in kinds:
        bundles = rm.card_reward_bundles()
        options = (
            [[_cid(k) for k in b] for b in bundles]
            if bundles
            else [[_cid(k)] for k in (rm.card_reward_option_ids() or [])]
        )
        available = [
            a
            for a in legal
            if a["action"] == "pick_card_reward"
            and isinstance(a.get("idx"), int)
            and a["idx"] < len(options)
            and len(deck) + len(options[a["idx"]]) <= cap
        ]
        wanted_available = [a for a in available if wanted & set(options[a["idx"]])]
        if wanted_available:
            return wanted_available[0], [k for b in options for k in b]
        if len(deck) < minimum and available:
            return prefer(available), [k for b in options for k in b]
        skips = [
            a
            for a in legal
            if a["action"] == "pick_card_reward" and a.get("idx") is None
        ]
        if skips:
            return skips[0], [k for b in options for k in b]
    if "leave_shop" in kinds:
        removes = [
            a
            for a in legal
            if a["action"] == "shop_remove_card"
            and deck[a["deck_idx"]] in formula.BASIC
            and len(deck) > max(12, minimum)
        ]
        if removes:
            return removes[0], []
        if len(deck) < minimum:
            inventory = rm.shop_inventory() or {}
            entries = {r["idx"]: _cid(r["id"]) for r in inventory.get("cards", [])}
            buys = [
                a for a in legal if a["action"] == "shop_buy_card" and len(deck) < cap
            ]
            if buys:
                return max(
                    buys, key=lambda a: entries.get(a["idx"], "") not in formula.BASIC
                ), []
        choices = [
            a
            for a in legal
            if a["action"] in {"shop_buy_relic", "shop_buy_potion", "leave_shop"}
        ]
        if choices:
            return prefer(choices), []
    return None, []


def _collect_game(spec: Record) -> Record:
    _worker_init()
    output = Path(spec["output"])
    split, character, seed = spec["split"], spec["character"], spec["seed"]
    suffix = "_" + spec["episode_tag"] if spec.get("episode_tag") else ""
    cache = output / "real_candidates" / f"{split}_{character}_{seed}{suffix}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    private = output / "real_private" / f"{split}_{character}_{seed}{suffix}.json"
    env: Any = real.SpireEnv().reset(
        seed,
        character=character,
        ascension=spec.get("ascension", 0),
        game_version=real.GAME_VERSION,
        mode=spec.get("mode", "parity"),
    )
    assert env.rm is not None
    env._sampling_teacher_sims = spec.get("teacher_sims", 128)
    env._sampling_teacher_boss_sims = spec.get("teacher_boss_sims", 512)
    teacher = real.Teacher(
        seed=seed,
        sims=env._sampling_teacher_sims,
        boss_sims=env._sampling_teacher_boss_sims,
    )
    targets = spec.get("targets", {})
    prefix, snapshots, rows = [], [], []
    for action in spec.get("replay_prefix", []):
        if action not in env.legal_actions():
            raise ValueError("定向获取的正常来源前缀不合法")
        env.step(action)
        prefix.append(action)
    seen_primary, seen_frames, rejected, offered = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    owned_ids, hand_seen, master_seen, quest_seen, events = (
        set(),
        set(),
        set(),
        set(),
        set(),
    )
    stopped = None
    observed_frames = 0
    max_attempts = 0
    started = time.monotonic()
    for _ in range(3500):
        if spec.get("max_seconds") and time.monotonic() - started > spec["max_seconds"]:
            stopped = "定向采样达到单局时间预算"
            break
        if env.is_over:
            break
        legal = env.legal_actions()
        if not legal:
            stopped = "没有合法动作"
            break
        owned_ids = {_cid(k) for k in env.rm.master_deck()}
        master_seen.update(owned_ids)
        if env.phase == "event" and env.rm.current_event_name():
            events.add(env.rm.current_event_name())
        if env.in_combat:
            state = env.combat_state()
            wire = real.engine.state_to_dict(state)
            ids = [canonical(card["id"]) for card in wire["deck"]["hand"]]
            hand_seen.update(ids)
            quest_seen.update(
                k for k in ids if database().get(k, {}).get("rarity") == "Quest"
            )
            typical = (
                20 <= len(env.rm.master_deck()) <= 40
                and 5 <= len(env.rm.relics()) <= 20
            )
            early = (
                bool(quest_seen.intersection(ids))
                and env.rm.act_index == 1
                and len(env.rm.master_deck()) <= 40
                and len(env.rm.relics()) <= 20
            )
            key = (env.floor, wire["turn"], hand_key(ids))
            if (
                (typical or early)
                and (
                    not spec.get("capture_targets_only")
                    or bool(set(ids) & set(targets))
                )
                and len(ids) <= 10
                and seen_frames[key] < 1
                and observed_frames < 200
            ):
                seen_frames[key] += 1
                try:
                    snapshot = _snapshot(env, prefix, split, seed, private)
                    snapshot["metadata"]["snapshot_index"] = len(snapshots)
                    # 不完整/错误的手牌描述拒绝整帧，不拼造卡牌基础值。
                    real._public_question(
                        snapshot, wire, [], relevant_card_ids=sorted(set(ids))
                    )
                    allow_max = (
                        max_attempts < 14 and len(ids) <= 7 and observed_frames % 3 == 0
                    )
                    candidates, errors = _make_rows(
                        snapshot, state, targets, seen_primary, allow_max
                    )
                    max_attempts += int(allow_max)
                    rejected.update(errors)
                    if candidates:
                        snapshots.append(snapshot)
                        rows.extend(candidates)
                        seen_primary.update(
                            r["metadata"]["primary_card_id"] for r in candidates
                        )
                    observed_frames += 1
                except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                    rejected["题面：" + str(exc)[:100]] += 1
        pending_curse = None
        curse_powers = {}
        current_combat = env.combat_state() if env.in_combat else None
        if current_combat is not None:
            pending_curse = current_combat.pending_choice()
            if pending_curse and pending_curse.get("kind") == "monster_curse_select":
                curse_powers = formula.powers(
                    real.engine.state_to_dict(current_combat)["player"]
                )
            else:
                pending_curse = None
        override, options = (
            _small_deck_override(
                env, legal, spec["small_policy"], prefix, targets, hand_seen, teacher
            )
            if spec.get("small_policy") and not env.in_combat
            else _strategic_override(env, legal, targets, Counter(owned_ids))
            if not env.in_combat
            else (None, [])
        )
        offered.update(options)
        if override is not None:
            env.step(override)
            prefix.append(override)
        else:
            try:
                record = teacher.step(env)
                if record is None or record["action"] not in legal:
                    stopped = "老师没有返回前置合法动作"
                    break
                prefix.append(record["action"])
                if (
                    pending_curse
                    and record["action"]["action"] == "combat_resolve_choice"
                    and env.in_combat
                ):
                    cid = canonical(
                        pending_curse["cards"][record["action"]["option"]]["id"]
                    )
                    if (
                        20 <= len(env.rm.master_deck()) <= 40
                        and 5 <= len(env.rm.relics()) <= 20
                    ):
                        try:
                            snapshot = _snapshot(env, prefix, split, seed, private)
                            snapshot["metadata"]["snapshot_index"] = len(snapshots)
                            choice_row = _choice_effect_row(
                                snapshot,
                                env.combat_state(),
                                cid,
                                curse_powers.get(cid, 0),
                                len(prefix) - 1,
                            )
                            snapshots.append(snapshot)
                            rows.append(choice_row)
                            seen_primary[cid] += 1
                        except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                            rejected["真实选择后题面：" + str(exc)[:100]] += 1
            except (ValueError, RuntimeError) as exc:
                stopped = type(exc).__name__ + ":" + str(exc)[:160]
                break
    run = {
        "metadata": {
            "source_seed": seed,
            "seed": seed,
            "split": split,
            "character": character,
            "mode": env.mode,
            "small_policy": spec.get("small_policy"),
            "ascension": env.ascension,
            "game_version": real.GAME_VERSION,
            "neow_start": True,
            "build_info": real.engine.build_info(),
            "action_prefix": prefix,
            "teacher_sims": env._sampling_teacher_sims,
            "teacher_boss_sims": env._sampling_teacher_boss_sims,
            "final_floor": env.floor,
            "over": env.is_over,
            "stopped_reason": stopped,
        },
        "snapshots": snapshots,
    }
    _dump(private, run, private=True)
    result = {
        "seed": seed,
        "split": split,
        "character": character,
        "rows": rows,
        "snapshot_count": len(snapshots),
        "master_seen": sorted(master_seen),
        "hand_seen": sorted(hand_seen),
        "quest_seen": sorted(quest_seen),
        "offered": dict(offered),
        "events": sorted(events),
        "rejected": dict(rejected),
        "stopped_reason": stopped,
    }
    _dump(cache, result)
    return result


def _initial_availability(output: Path) -> Record:
    path = output / "real_initial_availability.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        return _with_protocol(output, manifest)
    preview = json.loads((real.OUTPUT_DIR / "real_stats.json").read_text())
    available = preview["availability"]
    manifest = {
        "usable_card_ids": available["usable_card_ids"],
        "roles": available["roles"],
        "scope": available.get("scope"),
        "captured_at": datetime.now(UTC).isoformat(),
        "source": str(real.OUTPUT_DIR / "real_stats.json"),
        "frozen": True,
    }
    _dump(path, manifest)
    return _with_protocol(output, manifest)


def _with_protocol(output: Path, manifest: Record) -> Record:
    audit_path = output / "reachability_audit.json"
    if not audit_path.exists():
        return manifest
    audit = json.loads(audit_path.read_text())
    records = {r["card_id"]: r for r in audit["records"]}
    baseline = manifest["usable_card_ids"]
    excluded = {
        k: records[k]
        for k in baseline
        if records[k]["status"] in {"multiplayer_only", "excluded_event"}
    }
    manifest["protocol_inapplicable"] = excluded
    manifest["protocol_applicable_ids"] = sorted(set(baseline) - set(excluded))
    manifest["reachability_records"] = {k: records[k] for k in baseline}
    manifest["reachability_audit"] = str(audit_path)
    _dump(output / "real_initial_availability.json", manifest)
    return manifest


def _acquisition_evidence(ids: list[str]) -> dict[str, list[str]]:
    base = ROOT / "third_party/spire-mentor/sts2-rs/crates/sts2-content/src"
    needles = {
        id_: "CardId::" + "".join(w.title() for w in id_.lower().split("_"))
        for id_ in ids
    }
    evidence: dict[str, list[str]] = {k: [] for k in ids}
    for path in base.rglob("*.rs"):
        if "tests" in path.parts or path.name.startswith("test"):
            continue
        raw = path.read_text().split("#[cfg(test)]", 1)[0]
        raw = re.sub(r"/\*.*?\*/|//[^\n]*", "", raw, flags=re.DOTALL)
        for id_, needle in needles.items():
            if needle in raw and len(evidence[id_]) < 8:
                evidence[id_].append(str(path.relative_to(ROOT)))
    return evidence


def repair_from_recorded_run(spec: Record) -> Record:
    """重放已保存正常动作，在所需身份真实在手时补题；不再调用Teacher。"""
    _worker_init()
    source = Path(spec["path"])
    output = Path(spec["output"])
    targets = spec["targets"]
    repair_tag = "_context4" if spec.get("context_coverage") else "_repair2"
    cached = output / "real_candidates" / (source.stem + repair_tag + ".json")
    if cached.exists():
        return json.loads(cached.read_text())
    run = json.loads(source.read_text())
    m = run["metadata"]
    private = output / "real_private" / (source.stem + repair_tag + ".json")
    env = real.SpireEnv().reset(
        m["seed"],
        character=m["character"],
        ascension=m.get("ascension", 0),
        game_version=real.GAME_VERSION,
        mode=m.get("mode", "parity"),
    )
    prefix, snapshots, rows = [], [], []
    rejected: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    frame_keys = set()
    masters = set()
    hands = set()
    for action in m["action_prefix"]:
        legal = env.legal_actions()
        assert env.rm is not None
        masters.update(_cid(k) for k in env.rm.master_deck())
        if env.in_combat:
            state = env.combat_state()
            wire = real.engine.state_to_dict(state)
            ids = [canonical(card["id"]) for card in wire["deck"]["hand"]]
            hands.update(ids)
            selected = set(ids) & set(targets)
            typical = (
                20 <= len(env.rm.master_deck()) <= 40
                and 5 <= len(env.rm.relics()) <= 20
            )
            early = (
                any(database().get(k, {}).get("rarity") == "Quest" for k in ids)
                and env.rm.act_index == 1
                and len(env.rm.master_deck()) <= 40
                and len(env.rm.relics()) <= 20
            )
            key = (env.floor, wire["turn"], hand_key(ids))
            if (
                selected
                and (typical or early)
                and key not in frame_keys
                and len(snapshots) < 45
            ):
                frame_keys.add(key)
                try:
                    snapshot = _snapshot(env, prefix, m["split"], m["seed"], private)
                    snapshot["metadata"]["snapshot_index"] = len(snapshots)
                    made, errors = _make_rows(snapshot, state, targets, seen, False)
                    rejected.update(errors)
                    made = [
                        r
                        for r in made
                        if spec.get("context_coverage")
                        or r["metadata"]["primary_card_id"] in targets
                    ]
                    if made:
                        rows.extend(made)
                        snapshots.append(snapshot)
                        seen.update(r["metadata"]["primary_card_id"] for r in made)
                except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                    rejected[str(exc)[:100]] += 1
        if action not in legal:
            raise ValueError("补题重放前缀不合法")
        env.step(action)
        prefix.append(action)
    _dump(private, {"metadata": m, "snapshots": snapshots}, private=True)
    result = {
        "seed": m["seed"],
        "split": m["split"],
        "character": m["character"],
        "rows": rows,
        "snapshot_count": len(snapshots),
        "master_seen": sorted(masters),
        "hand_seen": sorted(hands),
        "quest_seen": [],
        "offered": {},
        "events": [],
        "rejected": dict(rejected),
        "stopped_reason": None,
    }
    _dump(cached, result)
    return result


def _expanded_rows(results: list[Record]) -> list[Record]:
    rows = []
    for run in results:
        for row in run["rows"]:
            m = row["metadata"]
            typical = 20 <= m["deck_size"] <= 40 and 5 <= m["relic_count"] <= 20
            early_quest = (
                m.get("scale_exception") == "early_quest"
                and m["act"] == 1
                and m["deck_size"] <= 40
                and m["relic_count"] <= 20
                and any(
                    database().get(k, {}).get("rarity") == "Quest"
                    for k in m["hand_card_ids"]
                )
            )
            if not (typical or early_quest):
                continue
            rows.append(row)
            without = m.get("omitted_prefix_value")
            if (
                m["question_type"] != "sequence"
                or m.get("measure_from") is None
                or not isinstance(without, int)
                or len(row["answer"]) != 1
            ):
                continue
            baseline = next(iter(row["answer"].values()))
            if not isinstance(baseline, int) or without <= baseline:
                continue
            extra = copy.deepcopy(row)
            context, query = extra["question"].rsplit("\n", 1)
            query = query.split("，只计算", 1)[0]
            reduction = (
                "少打掉多少点生命"
                if m["asked_quantity"] == "damage"
                else "少获得多少点格挡"
            )
            extra["question"] = (
                context
                + "\n"
                + query
                + "。比不打前牌、直接打后牌时，后者"
                + reduction
                + "？"
            )
            extra["answer"] = {"减少量": without - baseline}
            extra["answer_text"] = (
                f"减少{without - baseline}点，不打前牌为{without}，先打前牌后为{baseline}。"
                + row["answer_text"].split("。", 1)[-1]
            )
            extra["metadata"].update(
                question_type="conflict",
                conflict_mode="preceding_card_reduces_followup",
            )
            extra["format_options"] = {
                "number": {
                    "question": extra["question"] + "只输出一个整数。",
                    "answer": without - baseline,
                }
            }
            rows.append(extra)
    return rows


def _ensure_types(selected: dict[str, list[Record]], candidates: list[Record]) -> None:
    train_hands = {hand_key(r["metadata"]["hand_card_ids"]) for r in selected["train"]}
    exam_hands = {
        hand_key(r["metadata"]["hand_card_ids"])
        for r in candidates
        if r["split"] == "exam"
    }
    for split in ("train", "exam"):
        rows = selected[split]
        counts = Counter(r["metadata"]["question_type"] for r in rows)
        used = {
            (
                r["metadata"]["seed"],
                len(r["metadata"]["action_prefix"]),
                r["metadata"]["primary_card_id"],
                r["metadata"]["question_type"],
            )
            for r in rows
        }
        for kind, minimum in (
            ("conflict", 6 if split == "train" else 1),
            ("inactive_relics", 3 if split == "train" else 1),
        ):
            for candidate in candidates:
                m = candidate["metadata"]
                if counts[kind] >= minimum:
                    break
                if candidate["split"] != split or m["question_type"] != kind:
                    continue
                signature = hand_key(m["hand_card_ids"])
                if (split == "train" and signature in exam_hands) or (
                    split == "exam"
                    and (signature in train_hands or len(m["hand_card_ids"]) < 5)
                ):
                    continue
                key = (m["seed"], len(m["action_prefix"]), m["primary_card_id"], kind)
                if key in used:
                    continue
                replacements = [
                    (i, r)
                    for i, r in enumerate(rows)
                    if r["metadata"]["character"] == m["character"]
                    and r["metadata"]["question_type"] in {"single", "sequence"}
                ]
                if not replacements:
                    continue
                primary_counts = Counter(r["metadata"]["primary_card_id"] for r in rows)
                expendable = [
                    (i, r)
                    for i, r in replacements
                    if primary_counts[r["metadata"]["primary_card_id"]] > 3
                ]
                i, old = min(
                    expendable or replacements,
                    key=lambda pair: pair[1]["metadata"]["source_count"],
                )
                rows[i] = candidate
                counts[old["metadata"]["question_type"]] -= 1
                counts[kind] += 1
                used.add(key)


def _coverage_ids(row: Record) -> set[str]:
    return set(row["metadata"].get("card_ids", [])) | set(
        row["metadata"]["hand_card_ids"]
    )


def _ensure_context_coverage(
    selected: dict[str, list[Record]], candidates: list[Record], initial: Record
) -> None:
    """真实题意身份与初手占位均计覆盖，同角色同主牌类别替换，不增加数值来源。"""
    rows = selected["train"]
    covered = Counter(k for r in rows for k in _coverage_ids(r))
    primaries = Counter(r["metadata"]["primary_card_id"] for r in rows)
    kinds = Counter(r["metadata"]["question_type"] for r in rows)
    reserved = {
        hand_key(r["metadata"]["hand_card_ids"])
        for r in candidates
        if r["split"] == "exam"
        and len(r["metadata"]["hand_card_ids"]) >= 5
        and sum(k not in formula.BASIC for k in r["metadata"]["hand_card_ids"]) >= 2
    }

    def key(r: Record) -> tuple[Any, ...]:
        m = r["metadata"]
        return (
            m["seed"],
            len(m["action_prefix"]),
            m["public_state_key"],
            m["primary_card_id"],
            m["question_type"],
        )

    used = {key(r) for r in rows}
    multi = sum(r["metadata"]["source_count"] >= 2 for r in rows)
    pool = [
        r
        for r in candidates
        if r["split"] == "train"
        and hand_key(r["metadata"]["hand_card_ids"]) not in reserved
    ]
    for cid in initial.get("protocol_applicable_ids", initial["usable_card_ids"]):
        if covered[cid] >= 3:
            continue
        options = [r for r in pool if cid in _coverage_ids(r)]
        options.sort(
            key=lambda r: (
                r["metadata"]["source_count"] >= 2,
                -sum(covered[k] < 3 for k in _coverage_ids(r)),
            ),
            reverse=True,
        )
        for candidate in options:
            if covered[cid] >= 3:
                break
            if key(candidate) in used:
                continue
            m = candidate["metadata"]
            new_ids = _coverage_ids(candidate)
            for i, old in enumerate(rows):
                om = old["metadata"]
                old_ids = _coverage_ids(old)
                if cid in old_ids:
                    continue
                if (
                    om["character"] != m["character"]
                    or database()[om["primary_card_id"]]["rarity"]
                    != database()[m["primary_card_id"]]["rarity"]
                ):
                    continue
                if any(covered[k] == 3 for k in old_ids - new_ids):
                    continue
                if kinds[om["question_type"]] <= (
                    3 if om["question_type"] == "inactive_relics" else 1
                ):
                    continue
                if (
                    multi + int(m["source_count"] >= 2) - int(om["source_count"] >= 2)
                    < len(rows) * 0.60
                ):
                    continue
                rows[i] = candidate
                used.add(key(candidate))
                covered.subtract(old_ids)
                covered.update(new_ids)
                primaries[om["primary_card_id"]] -= 1
                primaries[m["primary_card_id"]] += 1
                kinds[om["question_type"]] -= 1
                kinds[m["question_type"]] += 1
                multi += int(m["source_count"] >= 2) - int(om["source_count"] >= 2)
                break


def _rebalance_rarity(
    selected: dict[str, list[Record]], candidates: list[Record], initial: Record
) -> None:
    """同角色换入不足类别的真实候选；保留每身份3题和多来源主体，不更改局面。"""
    applicable = initial.get("protocol_applicable_ids", initial["usable_card_ids"])
    exam_hands = {
        hand_key(r["metadata"]["hand_card_ids"])
        for r in candidates
        if r["split"] == "exam"
    }
    for split in ("train", "exam"):
        rows = selected[split]
        targets = _rarity_targets(len(rows), applicable)
        primary_counts = Counter(r["metadata"]["primary_card_id"] for r in rows)
        categories = Counter(
            database()[r["metadata"]["primary_card_id"]]["rarity"] for r in rows
        )
        kinds = Counter(r["metadata"]["question_type"] for r in rows)
        multi = sum(r["metadata"]["source_count"] >= 2 for r in rows)
        floor = int(len(rows) * (0.60 if split == "train" else 0.45))
        used = {
            (
                r["metadata"]["seed"],
                len(r["metadata"]["action_prefix"]),
                r["metadata"]["primary_card_id"],
                r["metadata"]["question_type"],
            )
            for r in rows
        }
        pool = [
            r
            for r in candidates
            if r["split"] == split
            and (
                split == "exam"
                or hand_key(r["metadata"]["hand_card_ids"]) not in exam_hands
            )
            and (
                split == "train"
                or (
                    len(r["metadata"]["hand_card_ids"]) >= 5
                    and sum(
                        k not in formula.BASIC for k in r["metadata"]["hand_card_ids"]
                    )
                    >= 2
                )
            )
        ]
        for category in sorted(
            targets, key=lambda k: targets[k] - categories[k], reverse=True
        ):
            if categories[category] >= targets[category]:
                continue
            options = [
                r
                for r in pool
                if database()[r["metadata"]["primary_card_id"]]["rarity"] == category
            ]
            options.sort(
                key=lambda r: (
                    r["metadata"]["source_count"] >= 2,
                    r["metadata"]["source_count"],
                ),
                reverse=True,
            )
            for candidate in options:
                if categories[category] >= targets[category]:
                    break
                m = candidate["metadata"]
                key = (
                    m["seed"],
                    len(m["action_prefix"]),
                    m["primary_card_id"],
                    m["question_type"],
                )
                if key in used:
                    continue
                possible = []
                for i, old in enumerate(rows):
                    om = old["metadata"]
                    oc = database()[om["primary_card_id"]]["rarity"]
                    if (
                        om["character"] != m["character"]
                        or categories[oc] <= targets[oc]
                        or primary_counts[om["primary_card_id"]]
                        <= (3 if split == "train" else 0)
                    ):
                        continue
                    if kinds[om["question_type"]] <= (
                        6
                        if om["question_type"] in {"conflict", "inactive_relics"}
                        else 1
                    ):
                        continue
                    if (
                        multi
                        - int(om["source_count"] >= 2)
                        + int(m["source_count"] >= 2)
                        < floor
                    ):
                        continue
                    possible.append((i, old, categories[oc] - targets[oc]))
                if not possible:
                    continue
                i, old, _ = max(
                    possible,
                    key=lambda item: (
                        item[2],
                        item[1]["metadata"]["source_count"] < 2,
                        primary_counts[item[1]["metadata"]["primary_card_id"]],
                    ),
                )
                om = old["metadata"]
                oc = database()[om["primary_card_id"]]["rarity"]
                rows[i] = candidate
                used.add(key)
                categories[oc] -= 1
                categories[category] += 1
                primary_counts[om["primary_card_id"]] -= 1
                primary_counts[m["primary_card_id"]] += 1
                kinds[om["question_type"]] -= 1
                kinds[m["question_type"]] += 1
                multi += int(m["source_count"] >= 2) - int(om["source_count"] >= 2)


def _select(
    candidates: list[Record], train_count: int, exam_count: int, initial: Record
) -> tuple[list[Record], list[Record]]:
    roles = Counter(
        database()[k]["rarity"]
        for k in initial.get("protocol_applicable_ids", initial["usable_card_ids"])
    )
    total = sum(roles.values())
    result: dict[str, list[Record]] = {"train": [], "exam": []}
    eligible_exam = [
        r
        for r in candidates
        if r["split"] == "exam"
        and len(r["metadata"]["hand_card_ids"]) >= 5
        and sum(k not in formula.BASIC for k in r["metadata"]["hand_card_ids"]) >= 2
    ]
    # 连备用闭卷组合也预留，后续只换闭卷不会重新碰到本层训练手牌。
    reserved_hands = {hand_key(r["metadata"]["hand_card_ids"]) for r in eligible_exam}
    for split, count in (("exam", exam_count), ("train", train_count)):
        used = set()
        primaries: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        rarities: Counter[str] = Counter()
        run_counts: Counter[int] = Counter()
        for character in CHARACTERS:
            quota = count // len(CHARACTERS) + int(
                CHARACTERS.index(character) < count % len(CHARACTERS)
            )
            pool = [
                r
                for r in (eligible_exam if split == "exam" else candidates)
                if r["split"] == split
                and r["metadata"]["character"] == character
                and (
                    split == "exam"
                    or hand_key(r["metadata"]["hand_card_ids"]) not in reserved_hands
                )
            ]

            def priority(
                r: Record,
                count: int = count,
                primaries: Counter[str] = primaries,
                kinds: Counter[str] = kinds,
                rarities: Counter[str] = rarities,
                run_counts: Counter[int] = run_counts,
            ) -> tuple[int, ...]:
                m = r["metadata"]
                p = m["primary_card_id"]
                rarity = database()[p]["rarity"]
                return (
                    -int(primaries[p] < 3),
                    -int(m["source_count"] >= 2),
                    -int(rarities[rarity] < count * roles[rarity] / total),
                    -int(kinds[m["question_type"]] < max(3, count // 15)),
                    primaries[p],
                    run_counts[m["seed"]],
                    -m["source_count"],
                    len(m["test_actions"]),
                )

            heap = [(priority(r), i, r) for i, r in enumerate(pool)]
            heapq.heapify(heap)
            picked = 0
            while heap and picked < quota:
                _, index, row = heapq.heappop(heap)
                m = row["metadata"]
                key = (
                    m["seed"],
                    len(m["action_prefix"]),
                    m["primary_card_id"],
                    m["question_type"],
                )
                if key in used:
                    continue
                new_rank = priority(row)
                if heap and new_rank > heap[0][0]:
                    heapq.heappush(heap, (new_rank, index, row))
                    continue
                result[split].append(row)
                picked += 1
                used.add(key)
                primaries[m["primary_card_id"]] += 1
                kinds[m["question_type"]] += 1
                rarities[database()[m["primary_card_id"]]["rarity"]] += 1
                run_counts[m["seed"]] += 1
    _ensure_types(result, candidates)
    _rebalance_rarity(result, candidates, initial)
    _ensure_context_coverage(result, candidates, initial)
    return result["train"], result["exam"]


def _localize_full_text(text: str) -> str:
    for old, new in (
        ("Temporary Strength Down", "临时失去力量"),
        ("Temporary Strength", "临时力量"),
        ("Temporary Focus", "临时集中"),
        ("Temporary Dexterity", "临时敏捷"),
        ("DenseVegetationWriggler", T.monster_name("DENSE_VEGETATION_WRIGGLER")),
        ("基础效果：", ""),
        ("（升级）", "+"),
        ("(升级)", "+"),
    ):
        text = text.replace(old, new)
    text = re.sub(r"(?<![\d.＋－×÷+*/-])（(\d+)）＝\1(?![\d.])", r"\1", text)
    text = re.sub(r"(?<![\d.＋－×÷+*/-])(\d+)＝\1(?![\d.])", r"\1", text)
    if (
        re.search(r"×(?:虚弱0[.]75|易伤1[.]5|纸蛙易伤1[.]75|脆弱0[.]75)", text)
        and "向下取整" not in text
    ):
        text += "各段独立计算，乘区合成后一次向下取整。"
    return text


def _attach_combat_relic_evidence(results: list[Record]) -> None:
    cache: dict[str, list[list[Record]]] = {}
    for run in results:
        for row in run["rows"]:
            m = row["metadata"]
            path = m["private_snapshot"]
            if path not in cache:
                cache[path] = [
                    s["wire"]["player"]["relics"]
                    for s in json.loads(Path(path).read_text())["snapshots"]
                ]
            relics = cache[path][m["snapshot_index"]]
            m.setdefault("original_run_relic_count", m["relic_count"])
            m["relic_count"] = len(relics)
            m["relic_count_source"] = "current_combat_wire"
            m["numeric_parameters"]["player_relics"] = relics


def _prefix_change_text(row: Record, snapshot: Record) -> str:
    m = row["metadata"]
    stop = m.get("measure_from")
    if not stop or m["asked_quantity"] not in {"block", "damage"}:
        return ""
    state = real.engine.state_from_dict(snapshot["wire"])
    child = _honest_path(state, m["test_actions"][:stop])
    before = snapshot["wire"]
    after = real.engine.state_to_dict(child)
    bp, ap = formula.powers(before["player"]), formula.powers(after["player"])
    attrs = (
        {"DEXTERITY": "敏捷", "FRAIL": "脆弱"}
        if m["asked_quantity"] == "block"
        else {"STRENGTH": "力量", "WEAK": "虚弱", "VIGOR": "活力"}
    )
    changes = [
        f"{name}由{bp.get(k, 0)}变为{ap.get(k, 0)}"
        for k, name in attrs.items()
        if bp.get(k, 0) != ap.get(k, 0)
    ]
    br = {r["id"]: r.get("counter", 0) for r in before["player"]["relics"]}
    ar = {r["id"]: r.get("counter", 0) for r in after["player"]["relics"]}
    relevant_relics = (
        {"PAELS_LEGION", "VAMBRACE"} if m["asked_quantity"] == "block" else {"PEN_NIB"}
    )
    for rid in relevant_relics & br.keys() & ar.keys():
        if rid == "PEN_NIB" and br[rid] % 10 != 9 and ar[rid] % 10 != 9:
            continue
        if br[rid] != ar[rid] and br[rid] >= 0 and ar[rid] >= 0:
            name = real.ObservationBuilder().text.name("relics", rid)
            changes.append(f"{name}计数由{br[rid]}变为{ar[rid]}")
    if m["asked_quantity"] == "damage":
        target = m["test_actions"][stop].get("target_index")
        for i, (be, ae) in enumerate(zip(before["encounter"], after["encounter"])):
            if target is not None and target != i:
                continue
            eb, ea = formula.powers(be), formula.powers(ae)
            for key, name in {
                "VULNERABLE": "易伤",
                "DOOM": "灾厄",
                "INTANGIBLE": "无实体",
            }.items():
                if key == "DOOM" and "灾厄" not in row["answer_text"]:
                    continue
                if eb.get(key, 0) != ea.get(key, 0):
                    changes.append(
                        f"从左数第{i + 1}只敌人的{name}由{eb.get(key, 0)}变为{ea.get(key, 0)}"
                    )
            if be["block"] != ae["block"]:
                changes.append(
                    f"从左数第{i + 1}只敌人的格挡由{be['block']}变为{ae['block']}"
                )
            if be["hp"] != ae["hp"] and "剩余生命不足" in row["answer_text"]:
                changes.append(
                    f"从左数第{i + 1}只敌人的生命由{be['hp']}变为{ae['hp']}，后牌受剩余生命限制"
                )
    if not changes:
        return ""
    labels = "、".join(c.natural_sequence(state, m["test_actions"][:stop]))
    tender = (
        (
            "，期间柔嫩在每张牌结算后降低1点敏捷"
            if m["asked_quantity"] == "block"
            else "，期间柔嫩在每张牌结算后降低1点力量"
        )
        if bp.get("TENDER", 0) > 0
        else ""
    )
    return f"前置{labels}结算后，{'，'.join(changes)}{tender}。"


def _sync_prefix_explanations(rows: list[Record]) -> None:
    groups: dict[str, list[Record]] = {}
    for row in rows:
        if row["metadata"].get("measure_from"):
            groups.setdefault(row["metadata"]["private_snapshot"], []).append(row)
    for path, group in groups.items():
        snapshots = json.loads(Path(path).read_text())["snapshots"]
        for row in group:
            try:
                text = _prefix_change_text(
                    row, snapshots[row["metadata"]["snapshot_index"]]
                )
            except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                row["metadata"]["prefix_explanation_check_error"] = str(exc)
                text = ""
            previous = row["metadata"].get("prefix_attribute_explanation", "")
            if previous and row["answer_text"].startswith(previous):
                row["answer_text"] = row["answer_text"][len(previous) :]
            if text:
                row["metadata"]["prefix_attribute_explanation"] = text
                row["answer_text"] = text + row["answer_text"]


def _localized_question_for_row(row: Record, question: str) -> str:
    question = _localize_full_text(question)
    relics = row["metadata"]["numeric_parameters"].get("player_relics")
    if relics is not None:
        text = real.ObservationBuilder().text
        names = []
        for relic in relics:
            name = text.name("relics", relic["id"])
            counter = relic.get("counter", 0)
            if relic["id"] == "PAELS_LEGION":
                note = (
                    f"休眠，冷却计数{counter}；每次玩家回合开始减1，归0后就绪"
                    if counter > 0
                    else "就绪，可将卡牌格挡翻倍"
                    if counter == 0
                    else "本次牌的格挡翻倍处理中，休眠尚未开始"
                )
                name += f"（{note}）"
            elif "counter" in relic or relic["id"] in {"PEN_NIB", "VAMBRACE"}:
                name += f"（当前计数{counter}）"
            names.append(name)
        question = re.sub(
            r"(?m)^遗物（\d+件）：[^\n]*",
            f"遗物（{len(relics)}件）：" + "、".join(names) + "。",
            question,
        )
    swords = iter(
        c["base_damage"]
        for c in row["metadata"]["numeric_parameters"]["cards"]
        if c["id"] == "SOVEREIGN_BLADE"
    )

    def current_sword(match: re.Match[str]) -> str:
        value = next(swords, None)
        return (
            match.group(0) if value is None else match.group(1) + f"造成{value}点伤害。"
        )

    return re.sub(
        r"(君王之剑[+]?（[^）\n]*）：)造成\d+点伤害。", current_sword, question
    )


def _write_rows(
    output: Path,
    train: list[Record],
    exam: list[Record],
    reserve: list[Record] | None = None,
) -> None:
    for tag, rows in (
        ("train", train),
        ("exam", exam),
        ("exam_reserve", reserve or []),
    ):
        split = "train" if tag == "train" else "exam"
        path = output / f"real_{tag}.jsonl"
        with path.open("w") as stream:
            for i, original in enumerate(rows):
                row = copy.deepcopy(original)
                row["question"] = _localized_question_for_row(row, row["question"])
                row["answer_text"] = _localize_full_text(row["answer_text"])
                if "number" in row.get("format_options", {}):
                    row["format_options"]["number"]["question"] = (
                        _localized_question_for_row(
                            row, row["format_options"]["number"]["question"]
                        )
                    )
                row["id"] = f"full_real_{tag}_{i:05d}"
                if split == "exam":
                    # 闭卷只问固定JSON键，不继续要求自然出牌顺序。
                    row["question"] = row["question"].replace(
                        "请说明一种出牌顺序。", ""
                    )
                    instruction = "只输出JSON，键为：" + "、".join(row["answer"]) + "。"
                    if not row["question"].endswith(instruction):
                        row["question"] += instruction
                row["messages"] = [
                    {"role": "system", "content": real.SYSTEM},
                    {"role": "user", "content": row["question"]},
                    {
                        "role": "assistant",
                        "content": json.dumps(row["answer"], ensure_ascii=False)
                        if split == "exam"
                        else row["answer_text"],
                    },
                ]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _rarity_targets(count: int, identities: list[str]) -> dict[str, int]:
    weights = Counter(database()[k]["rarity"] for k in identities)
    denominator = sum(weights.values())
    targets = {k: count * n // denominator for k, n in weights.items()}
    order = sorted(weights, key=lambda k: (-(count * weights[k] % denominator), k))
    for k in order[: count - sum(targets.values())]:
        targets[k] += 1
    return targets


def _stats(
    output: Path,
    results: list[Record],
    train: list[Record],
    exam: list[Record],
    initial: Record,
) -> Record:
    counts = Counter(k for r in train for k in _coverage_ids(r))
    primary_counts = Counter(r["metadata"]["primary_card_id"] for r in train)
    master = {k for run in results for k in run["master_seen"]}
    hand = {k for run in results for k in run["hand_seen"]}
    candidate_ids = {
        k for run in results for r in run["rows"] for k in _coverage_ids(r)
    }
    deficit = [k for k in initial["usable_card_ids"] if counts[k] < 3]
    evidence = _acquisition_evidence(deficit)
    coverage = {}
    acquisition_path = output / "real_acquisition_evidence.json"
    observed_acquisition = (
        json.loads(acquisition_path.read_text()) if acquisition_path.exists() else {}
    )
    scale_path = output / "real_context_scale_audit.json"
    scale_audit = json.loads(scale_path.read_text()) if scale_path.exists() else {}
    for id_ in initial["usable_card_ids"]:
        reason = None
        if counts[id_] < 3:
            reason = (
                "正常采样尚未获得，继续保留原可用身份"
                if id_ not in master and id_ not in hand
                else "已取得但未在可用规模帧抽到"
                if id_ not in hand
                else "真实手牌已出现，尚无通过本层确定性/题面/公式检查的目标题"
                if id_ not in candidate_ids
                else "通过当前检查的真实候选，在跨split初手隔离及场景去重后不足3题"
            )
        protocol = initial.get("reachability_records", {}).get(id_, {})
        if counts[id_] < 3 and protocol.get("status") in {
            "multiplayer_only",
            "excluded_event",
        }:
            reason = "当前协议不适用：" + protocol["reason"]
        elif counts[id_] < 3 and protocol.get("status") == "choice_only":
            reason = "仅知识恶魔公开选择对象；尚无实际选择后影响的确定目标题，不将该身份放进手牌"
        if counts[id_] < 3 and id_ == "MURDER":
            reason = "真实入手；伤害需要本场累计抽牌次数，当前公开历史计数不足，不从最终伤害反推；尚缺真实选择它的合格题"
        elif counts[id_] < 3 and id_ in {
            "FOLLY",
            "INJURY",
            "NORMALITY",
            "REGRET",
            "SHAME",
            "SOOT",
            "WRITHE",
        }:
            reason = "真实入手，可作为真实初手背景占位计覆盖；现有典型帧中尚无通过本层完整检查的问题"
        if counts[id_] < 3 and id_ in scale_audit:
            scales = [tuple(map(int, re.findall(r"\d+", k))) for k in scale_audit[id_]]
            if scales and not any(20 <= n <= 40 and 5 <= r <= 20 for n, r in scales):
                reason = f"真实在手帧已找到，牌组{min(n for n, _ in scales)}—{max(n for n, _ in scales)}张；全部未满足20—40张牌/5—20件遗物的典型规模，未放宽准入"
        if counts[id_] < 3 and id_ in observed_acquisition:
            reason = observed_acquisition[id_]["reason"]
        coverage[id_] = {
            "train_questions": counts[id_],
            "primary_questions": primary_counts[id_],
            "observed_acquisition": observed_acquisition.get(id_),
            "reachability_status": protocol.get("status"),
            "protocol_evidence": protocol.get("evidence", []),
            "initial_role": initial["roles"][id_],
            "seen_master": id_ in master,
            "seen_hand": id_ in hand,
            "has_candidate": id_ in candidate_ids,
            "reason": reason,
            "acquisition_references": evidence.get(id_, []),
            "evidence_scope": "生产获取候选引用；不把引用本身当作正常获取已完成",
        }
    stats = {
        "preview_only": False,
        "revision": REVISION,
        "game_version": real.GAME_VERSION,
        "build_info": real.engine.build_info(),
        "train": len(train),
        "exam": len(exam),
        "runs": len(results),
        "unique_source_seeds": len({(r["split"], r["seed"]) for r in results}),
        "snapshot_repair_records": sum(
            "repair2" in r["metadata"]["private_snapshot"] for r in train + exam
        ),
        "mechanism_groups": len(
            {r["metadata"]["mechanism_group"] for r in train + exam}
        ),
        "variation_groups": len(
            {r["metadata"]["variation_group"] for r in train + exam}
        ),
        "workers_limit": 32,
        "threads_per_worker": 1,
        "ascension_counts": {
            s: dict(Counter(r["metadata"]["ascension"] for r in rs))
            for s, rs in (("train", train), ("exam", exam))
        },
        "role_counts": {
            s: dict(Counter(r["metadata"]["character"] for r in rs))
            for s, rs in (("train", train), ("exam", exam))
        },
        "initial_usable_identities": len(initial["usable_card_ids"]),
        "coverage_definition": "每题card_ids与完整hand_card_ids的并集去重计数；primary_card_id单独计数并用于rarity配额",
        "primary_identities_at_least_three": sum(
            primary_counts[k] >= 3 for k in initial["usable_card_ids"]
        ),
        "normally_hand_reachable_identities": sum(
            initial.get("reachability_records", {}).get(k, {}).get("status")
            not in {"choice_only", "multiplayer_only", "excluded_event"}
            for k in initial["usable_card_ids"]
        ),
        "normally_hand_reachable_at_least_three": sum(
            counts[k] >= 3
            and initial.get("reachability_records", {}).get(k, {}).get("status")
            not in {"choice_only", "multiplayer_only", "excluded_event"}
            for k in initial["usable_card_ids"]
        ),
        "choice_only_coverage": {
            k: counts[k]
            for k in initial["usable_card_ids"]
            if initial.get("reachability_records", {}).get(k, {}).get("status")
            == "choice_only"
        },
        "protocol_applicable_identities": len(
            initial.get("protocol_applicable_ids", initial["usable_card_ids"])
        ),
        "protocol_inapplicable_ids": sorted(initial.get("protocol_inapplicable", {})),
        "applicable_identities_at_least_three": sum(
            counts[k] >= 3
            for k in initial.get("protocol_applicable_ids", initial["usable_card_ids"])
        ),
        "target_primary_count": 3,
        "identities_at_least_three": sum(
            counts[k] >= 3 for k in initial["usable_card_ids"]
        ),
        "identity_coverage": coverage,
        "below_three_ids": deficit,
        "coverage_shortfalls": [
            {
                "card_id": k,
                "count": counts[k],
                "reason": coverage[k]["reason"],
                "evidence": coverage[k]["acquisition_references"],
            }
            for k in deficit
        ],
        "rarity_quotas": {
            s: {
                rarity: {
                    "available_identities": n,
                    "target": _rarity_targets(
                        len(rs),
                        initial.get(
                            "protocol_applicable_ids", initial["usable_card_ids"]
                        ),
                    )[rarity],
                    "actual": sum(
                        database()[r["metadata"]["primary_card_id"]]["rarity"] == rarity
                        for r in rs
                    ),
                }
                for rarity, n in Counter(
                    database()[k]["rarity"]
                    for k in initial.get(
                        "protocol_applicable_ids", initial["usable_card_ids"]
                    )
                ).items()
            }
            for s, rs in (("train", train), ("exam", exam))
        },
        "rarity_target_weights": dict(
            Counter(
                database()[k]["rarity"]
                for k in initial.get(
                    "protocol_applicable_ids", initial["usable_card_ids"]
                )
            )
        ),
        "primary_rarity_counts": {
            s: dict(
                Counter(
                    database()[r["metadata"]["primary_card_id"]]["rarity"] for r in rs
                )
            )
            for s, rs in (("train", train), ("exam", exam))
        },
        "hand_slot_rarity_counts": {
            s: dict(
                Counter(
                    database()[k]["rarity"]
                    for r in rs
                    for k in r["metadata"]["hand_card_ids"]
                )
            )
            for s, rs in (("train", train), ("exam", exam))
        },
        "question_types": dict(
            Counter(r["metadata"]["question_type"] for r in train + exam)
        ),
        "multi_source": {
            s: sum(r["metadata"]["source_count"] >= 2 for r in rs)
            for s, rs in (("train", train), ("exam", exam))
        },
        "scale_exceptions": dict(
            Counter(
                r["metadata"].get("scale_exception", "typical") for r in train + exam
            )
        ),
        "train_seeds": sorted({r["metadata"]["source_seed"] for r in train}),
        "exam_seeds": sorted({r["metadata"]["source_seed"] for r in exam}),
        "rejections": dict(sum((Counter(r["rejected"]) for r in results), Counter())),
        "run_failures": [
            {k: r[k] for k in ("seed", "character", "split", "stopped_reason")}
            for r in results
            if r["stopped_reason"]
        ],
    }
    _dump(output / "real_stats.json", stats)
    return stats


def _handoff(output: Path, stats: Record, stage: str) -> None:
    path = ROOT / "datagen/knowledge/combo/FULL_REAL_HANDOFF.md"
    path.write_text(
        f"# 第三层全量交接\n\n更新时间：{datetime.now(UTC).isoformat()}\n\n阶段：{stage}\n输出：`{output}`\n\n"
        f"- 候选缓存{stats['runs']}份，来自{stats['unique_source_seeds']}个整局种子（含合法选择分支及原动作重放补题）；训练{stats['train']}、闭卷{stats['exam']}。\n"
        f"- 原可用身份{stats['initial_usable_identities']}，达到至少3训练题的身份{stats['identities_at_least_three']}。\n"
        f"- 低于3的身份及获取证据逐项保留在`real_stats.json::identity_coverage`，没有从可用清单删除。\n"
        "- 仅CPU正常先古对局；私有wire目录700、文件600；自然训练/固定JSON闭卷，未使用LLM。\n"
        "- `replay_record`重放合法前缀，最大题重新完整求解。\n"
    )


def generate(
    output_dir: Path, workers: int = 32, train_count: int = 6000, exam_count: int = 300
) -> Record:
    if not 1 <= workers <= 32 or min(train_count, exam_count) < 1:
        raise ValueError("workers必须1—32，数量必须为正")
    output_dir.mkdir(parents=True, exist_ok=True)
    private = output_dir / "real_private"
    private.mkdir(exist_ok=True)
    private.chmod(0o700)
    (output_dir / "real_candidates").mkdir(exist_ok=True)
    initial = _initial_availability(output_dir)
    results = [
        json.loads(p.read_text())
        for p in sorted((output_dir / "real_candidates").glob("*.json"))
    ]
    seen_specs = {(r["split"], r["character"], r["seed"]) for r in results}
    train, exam = _select(
        [r for run in results for r in run["rows"]], train_count, exam_count, initial
    )
    offset = {
        s: {
            role: sum(r["split"] == s and r["character"] == role for r in results)
            for role in CHARACTERS
        }
        for s in ("train", "exam")
    }
    # 正式默认补覆盖至少40局/角色；小规模验收只做最少必要对局。
    minimum_games = 40 if train_count >= 6000 else 1
    max_games = int(
        os.environ.get(
            "FULL_REAL_GAMES_PER_ROLE", "120" if train_count >= 6000 else "8"
        )
    )
    last_handoff = 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        while True:
            counts = Counter(r["metadata"]["primary_card_id"] for r in train)
            enough = len(train) == train_count and len(exam) == exam_count
            coverage_effort = all(
                offset["train"][role] >= minimum_games for role in CHARACTERS
            )
            coverage_complete = all(counts[k] >= 3 for k in initial["usable_card_ids"])
            if enough and coverage_effort and (train_count < 6000 or coverage_complete):
                break
            specs = []
            bases = (
                (("exam", 84000000), ("train", 74000000))
                if train_count >= 6000
                else (("exam", 82000000), ("train", 72000000))
            )
            for split, base in bases:
                for ci, role in enumerate(CHARACTERS):
                    needed = len(
                        [
                            r
                            for r in (exam if split == "exam" else train)
                            if r["metadata"]["character"] == role
                        ]
                    ) < ((exam_count if split == "exam" else train_count) // 5)
                    if split == "exam" and not needed:
                        continue
                    if (
                        split == "train"
                        and not needed
                        and offset[split][role] >= minimum_games
                        and (train_count < 6000 or coverage_complete)
                    ):
                        continue
                    if offset[split][role] >= max_games:
                        continue
                    for _ in range(max(1, workers // 10)):
                        n = offset[split][role]
                        seed = base + ci * 100000 + n
                        offset[split][role] += 1
                        if (split, role, seed) in seen_specs:
                            continue
                        targets = {
                            k: max(0, 3 - counts[k]) for k in initial["usable_card_ids"]
                        }
                        specs.append(
                            {
                                "output": str(output_dir),
                                "split": split,
                                "character": role,
                                "seed": seed,
                                "ascension": n % 11,
                                "targets": targets,
                            }
                        )
                        seen_specs.add((split, role, seed))
            if not specs:
                break
            results.extend(pool.map(_collect_game, specs))
            candidates = [r for run in results for r in run["rows"]]
            train, exam = _select(candidates, train_count, exam_count, initial)
            print(
                json.dumps(
                    {
                        "runs": len(results),
                        "train": len(train),
                        "exam": len(exam),
                        "candidates": len(candidates),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if time.monotonic() - last_handoff > 1800:
                stats = _stats(output_dir, results, train, exam, initial)
                _write_rows(output_dir, train, exam)
                _handoff(output_dir, stats, "采样与覆盖补充进行中")
                last_handoff = time.monotonic()
    train_hands = {hand_key(r["metadata"]["hand_card_ids"]) for r in train}
    selected_keys = {
        (
            r["metadata"]["seed"],
            len(r["metadata"]["action_prefix"]),
            r["metadata"]["primary_card_id"],
            r["metadata"]["question_type"],
        )
        for r in exam
    }
    reserve = [
        r
        for run in results
        if run["split"] == "exam"
        for r in run["rows"]
        if len(r["metadata"]["hand_card_ids"]) >= 5
        and hand_key(r["metadata"]["hand_card_ids"]) not in train_hands
        and (
            r["metadata"]["seed"],
            len(r["metadata"]["action_prefix"]),
            r["metadata"]["primary_card_id"],
            r["metadata"]["question_type"],
        )
        not in selected_keys
    ]
    _write_rows(output_dir, train, exam, reserve[: max(600, exam_count * 3)])
    stats = _stats(output_dir, results, train, exam, initial)
    _handoff(
        output_dir,
        stats,
        "本轮生成完成"
        if len(train) == train_count and len(exam) == exam_count
        else "数量不足，保留缓存待继续补充",
    )
    return finalize_cached(output_dir, train_count, exam_count)


def finalize_cached(
    output_dir: Path, train_count: int = 6000, exam_count: int = 300
) -> Record:
    """只重选已完成真实缓存，不跑Teacher；补协议表、冲突题及备用闭卷。"""
    initial = _initial_availability(output_dir)
    results = [
        json.loads(p.read_text())
        for p in sorted((output_dir / "real_candidates").glob("*.json"))
    ]
    _attach_combat_relic_evidence(results)
    candidates = _expanded_rows(results)
    train, exam = _select(candidates, train_count, exam_count, initial)
    train_hands = {hand_key(r["metadata"]["hand_card_ids"]) for r in train}
    keys = {
        (
            r["metadata"]["seed"],
            len(r["metadata"]["action_prefix"]),
            r["metadata"]["primary_card_id"],
            r["metadata"]["question_type"],
        )
        for r in exam
    }
    reserve = [
        r
        for r in candidates
        if r["split"] == "exam"
        and len(r["metadata"]["hand_card_ids"]) >= 5
        and sum(k not in formula.BASIC for k in r["metadata"]["hand_card_ids"]) >= 2
        and hand_key(r["metadata"]["hand_card_ids"]) not in train_hands
        and (
            r["metadata"]["seed"],
            len(r["metadata"]["action_prefix"]),
            r["metadata"]["primary_card_id"],
            r["metadata"]["question_type"],
        )
        not in keys
    ]
    per_role = max(180, exam_count * 3 // 5)
    reserve = [
        r
        for role in CHARACTERS
        for r in [x for x in reserve if x["metadata"]["character"] == role][:per_role]
    ]
    _sync_prefix_explanations(train + exam + reserve)
    _write_rows(output_dir, train, exam, reserve)
    stats = _stats(output_dir, results, train, exam, initial)
    stats["exam_reserve"] = len(reserve)
    stats["exam_reserve_roles"] = dict(
        Counter(r["metadata"]["character"] for r in reserve)
    )
    _dump(output_dir / "real_stats.json", stats)
    _handoff(output_dir, stats, "缓存重选完成，待终检")
    return stats


def replay_record(row: Record) -> Record:
    """从本轮新种子正常开局重放全部合法前缀，再执行或重新完整求解。"""
    expected = row["answer"]
    try:
        m = row["metadata"]
        env = real.SpireEnv().reset(
            m["source_seed"],
            character=m["source_character"],
            ascension=m.get("ascension", 0),
            game_version=real.GAME_VERSION,
            mode=m.get("mode", "parity"),
        )
        choice_before = None
        for index, action in enumerate(m["action_prefix"]):
            if action not in env.legal_actions():
                raise ValueError("来源前缀动作不合法")
            if m.get("choice_effect", {}).get("prefix_before") == index:
                current = real.engine.state_to_dict(env.combat_state())
                choice_before = formula.powers(current["player"]).get(
                    m["choice_effect"]["card_id"], 0
                )
            env.step(action)
        state = env.combat_state()
        if state is None:
            raise ValueError("来源重放终点不在战斗")
        actual_hand = [
            canonical(card["id"])
            for card in real.engine.state_to_dict(state)["deck"]["hand"]
        ]
        if actual_hand != m["hand_card_ids"]:
            raise ValueError("来源真实初手与metadata各槽身份不同")
        if m["question_type"] == "choice_effect":
            effect = m["choice_effect"]
            if choice_before != effect["before"]:
                raise ValueError("选择前原生状态量与证据不同")
            after = formula.powers(real.engine.state_to_dict(state)["player"]).get(
                effect["card_id"], 0
            )
            actual = {"新增层数": after - effect["before"]}
        elif m["question_type"] == "inactive_relics":
            left = turns.enumerate_turn(
                state,
                max_nodes=100000,
                max_seconds=15,
                known_draw=False,
                use_potions=False,
            )
            right = turns.enumerate_turn(
                real._rebuild(state, m["inactive_relic_id"]),
                max_nodes=100000,
                max_seconds=15,
                known_draw=False,
                use_potions=False,
            )
            equal = (
                left["global_complete"]
                and right["global_complete"]
                and c._signature(left) == c._signature(right)
            )
            actual = expected if equal else {"不起作用的遗物": []}
        elif (
            m["question_type"] == "conflict"
            and m.get("conflict_mode") == "preceding_card_reduces_followup"
        ):
            start = m["measure_from"]
            child = _honest_path(state, m["test_actions"][:start])
            following = m["test_actions"][start]
            card = real.engine.state_to_dict(child)["deck"]["hand"][
                following["card_index"]
            ]
            initial = real.engine.state_to_dict(state)
            index = next(
                i
                for i, item in enumerate(initial["deck"]["hand"])
                if item["stable_idx"] == card["stable_idx"]
            )
            direct = {**following, "card_index": index}
            resolution = _resolve(state, direct, limit=1)[0][0]
            without = c.execute(state, resolution)[m["asked_quantity"]]
            with_prefix = _measure(
                c.execute(state, m["test_actions"]), m["asked_quantity"], start
            )
            actual = {"减少量": without - with_prefix}
        elif m["question_type"] == "conflict":
            before = c.execute(state, m["test_actions"])
            after = c.execute(
                real._rebuild(state, "FIDDLE"), m["test_actions"], allow_draw=True
            )
            if after["drawn"] != m["counterfactual_draw_count"]:
                raise ValueError("去小提琴后的确定抽牌数量不同")
            actual = {"抽牌数": before["drawn"], "冲突遗物": "小提琴"}
        elif m["question_type"].startswith("turn_"):
            search = turns.enumerate_turn(
                state,
                minimum_block=m.get("minimum_block", 0),
                max_nodes=100000,
                max_seconds=15,
                known_draw=False,
                use_potions=False,
            )
            if not search["global_complete"]:
                return {
                    "ok": False,
                    "expected": expected,
                    "actual": None,
                    "reason": "完整树未收敛：" + str(search["stop_reason"]),
                }
            actual = {"最大伤害": search["maximum_damage"]}
        else:
            _honest_path(state, m["test_actions"])
            result = c.execute(state, m["test_actions"])
            key = next(iter(expected))
            if m["question_type"] == "counterfactual":
                altered = real._rebuild(state, m["removed_relic"])
                alternative = c.execute(altered, m["test_actions"])
                keys = list(expected)
                actual = {
                    keys[0]: result[m["asked_quantity"]],
                    keys[1]: alternative[m["asked_quantity"]],
                }
            else:
                actual = {
                    key: _measure(result, m["asked_quantity"], m.get("measure_from", 0))
                }
        return {"ok": expected == actual, "expected": expected, "actual": actual}
    except (ValueError, RuntimeError, KeyError, StopIteration, IndexError) as exc:
        return {
            "ok": False,
            "expected": expected,
            "actual": None,
            "reason": type(exc).__name__ + ": " + str(exc),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第三层真实对局全量生成")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--train-count", type=int, default=6000)
    parser.add_argument("--exam-count", type=int, default=300)
    args = parser.parse_args()
    summary = generate(args.output, args.workers, args.train_count, args.exam_count)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "train",
                    "exam",
                    "runs",
                    "identities_at_least_three",
                    "multi_source",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
