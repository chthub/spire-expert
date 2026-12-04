"""五角色真实局面题：完整回合搜索、逐源移除及原生分段伤害核验。"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from datagen.knowledge.combo import real, real_rarity, turns
from datagen.knowledge.combo import real_formula as formula
from datagen.knowledge.combo.turn_support import canonical
from sim.observation import ObservationBuilder

Record = dict[str, Any]
ENGINE = real.engine
REVISION = 3
METRIC = {"damage": "damage", "block": "block", "draw": "drawn"}


def execute(state: Any, actions: list[Record], *, allow_draw: bool = False) -> Record:
    """仅clone真实状态；逐段trace必须完整；未知牌身份不进入对外证据。"""
    current = state.clone()
    initial = ENGINE.state_to_dict(current)
    if len(initial["deck"]["hand"]) > 10:
        raise ValueError("手牌超过10张")
    steps, card_ids, history_sources, expressions = [], [], [], []
    total_draw = 0
    text = ObservationBuilder().text
    for requested in actions:
        legal = next((a for a in current.legal_actions() if a == requested), None)
        if legal is None:
            raise ValueError("动作在此实例不合法")
        before = ENGINE.state_to_dict(current)
        ENGINE.set_damage_trace(True)
        try:
            verdict = current.apply_step(legal)
            trace = ENGINE.take_damage_trace()
            dropped = ENGINE.damage_trace_dropped()
        finally:
            ENGINE.set_damage_trace(False)
        after = ENGINE.state_to_dict(current)
        if dropped or verdict not in {"advanced", "pending_choice", "combat_won"}:
            raise ValueError("伤害trace缺失或引擎拒绝动作")
        if len(after["deck"]["hand"]) > 10 or before["turn"] != after["turn"]:
            raise ValueError("超出真实手牌或回合边界")
        old_draw = {c["stable_idx"] for c in before["deck"]["draw_pile"]}
        new_draw = {c["stable_idx"] for c in after["deck"]["draw_pile"]}
        drawn = len(old_draw - new_draw)
        total_draw += drawn
        if drawn and not allow_draw:
            raise ValueError("动作访问未知抽牌，不生成确定性数值题")
        uid_to_index = {e["uid"]: i for i, e in enumerate(before["encounter"])}
        safe_trace = [
            {
                **{k: v for k, v in h.items() if k != "target_uid"},
                "target_index": uid_to_index.get(h["target_uid"]),
            }
            for h in trace
        ]
        damage = sum(e["hp"] for e in before["encounter"]) - sum(
            e["hp"] for e in after["encounter"]
        )
        if (
            sum(h["hp_loss"] for h in trace if h["target_uid"] in uid_to_index)
            != damage
        ):
            raise ValueError("敌方生命变化缺少完整伤害来源")
        calculation = None
        if requested["action"] == "play":
            card = before["deck"]["hand"][requested["card_index"]]
            card_ids.append(canonical(card["id"]))
            if damage:
                calculation = formula.attack_formula(
                    before, after, requested, trace, text
                )
                expressions.append(calculation["text"])
                history_sources.extend(calculation["intrinsic_sources"])
            elif after["player"]["block"] > before["player"]["block"]:
                b, pp = card["base_block"], formula.powers(before["player"])
                if card["id"] == "SACRIFICE":
                    osty = before["player"].get("osty", {})
                    if not osty.get("alive"):
                        raise ValueError("献祭缺少活着的奥斯提")
                    b = 3 * osty["max_hp"]
                raw = max(0, b + pp.get("DEXTERITY", 0))
                value = raw * (0.75 if pp.get("FRAIL", 0) > 0 else 1)
                expr = (
                    (
                        f"（{b}＋敏捷{pp['DEXTERITY']}）"
                        if b
                        else f"敏捷{pp['DEXTERITY']}"
                    )
                    if pp.get("DEXTERITY", 0)
                    else str(b)
                )
                if card["id"] == "SACRIFICE":
                    term = f"奥斯提最大生命{before['player']['osty']['max_hp']}×3"
                    expr = (
                        f"（{term}＋敏捷{pp['DEXTERITY']}）"
                        if pp.get("DEXTERITY", 0)
                        else term
                    )
                if pp.get("FRAIL", 0) > 0:
                    expr += "×脆弱0.75"
                relics = {r["id"]: r for r in before["player"]["relics"]}
                if "VAMBRACE" in relics and relics["VAMBRACE"].get("counter", 0) == 0:
                    value *= 2
                    expr += "×臂甲2"
                gained = after["player"]["block"] - before["player"]["block"]
                if int(value) == gained and gained > 0:
                    arithmetic = (
                        f"＝{gained}"
                        if value == int(value)
                        else f"＝{value:g}，向下取整为{gained}"
                    )
                    expressions.append(
                        text.name("cards", card["id"]) + f"：{expr}{arithmetic}点格挡"
                    )
                elif (
                    card["id"] == "COLLISION_COURSE"
                    and gained == 4
                    and "REGALITE" in relics
                ):
                    expressions.append("首次生成碎屑触发君王矿石，获得4点格挡")
                else:
                    raise ValueError("格挡公式尚未覆盖")
        steps.append(
            {
                "action": legal,
                "damage": damage,
                "card_id": canonical(
                    before["deck"]["hand"][requested["card_index"]]["id"]
                )
                if requested["action"] == "play"
                else None,
                "player_hp_before": before["player"]["hp"],
                "player_hp_after": after["player"]["hp"],
                "strength_before": formula.powers(before["player"]).get("STRENGTH", 0),
                "strength_after": formula.powers(after["player"]).get("STRENGTH", 0),
                "block_before": before["player"]["block"],
                "block_after": after["player"]["block"],
                "hand_size_before": len(before["deck"]["hand"]),
                "hand_size_after": len(after["deck"]["hand"]),
                "damage_trace": safe_trace,
                "damage_trace_dropped": dropped,
                "calculation": calculation["text"] if calculation else None,
            }
        )
    if current.pending_choice():
        raise ValueError("序列尚有未完成选择")
    end = ENGINE.state_to_dict(current)
    return {
        "damage": sum(e["hp"] for e in initial["encounter"])
        - sum(e["hp"] for e in end["encounter"]),
        "block": end["player"]["block"] - initial["player"]["block"],
        "final_block": end["player"]["block"],
        "energy": end["player"]["energy"],
        "drawn": total_draw,
        "steps": steps,
        "card_ids": sorted(set(card_ids)),
        "expressions": expressions,
        "intrinsic_sources": list({s["id"]: s for s in history_sources}.values()),
    }


def _same_execution(left: Record, right: Record) -> bool:
    return left == right


def _source_probes(state: Any) -> list[Record]:
    wire = ENGINE.state_to_dict(state)
    text = ObservationBuilder().text
    probes = [
        {
            "kind": "遗物",
            "id": r["id"],
            "name": text.name("relics", r["id"]),
            "owner": "玩家",
            "removed_relic": r["id"],
            "removed_power": None,
        }
        for r in wire["player"]["relics"]
    ]
    for index, owner in [(None, wire["player"]), *enumerate(wire["encounter"])]:
        for p in owner["powers"]:
            if p["amount"]:
                probes.append(
                    {
                        "kind": "状态",
                        "id": p["name"],
                        "name": text.name("powers", p["name"]),
                        "owner": "玩家"
                        if index is None
                        else real._enemy_name(wire, index),
                        "removed_relic": None,
                        "removed_power": (index, p["name"]),
                    }
                )
    return probes


def sources_for(
    state: Any, actions: list[Record], baseline: Record, quantity: str
) -> tuple[list[Record], list[Record]]:
    key = METRIC[quantity]
    active, comparisons = [], []
    for probe in _source_probes(state):
        try:
            rebuilt = real._rebuild(
                state, probe["removed_relic"], probe["removed_power"]
            )
            alternative = execute(rebuilt, actions, allow_draw=quantity == "draw")
        except (ValueError, RuntimeError, KeyError):
            continue
        evidence = {
            "method": "current_moment_single_removal",
            "baseline": baseline[key],
            "without": alternative[key],
            "engine_result": alternative,
            "removed_relic": probe["removed_relic"],
            "removed_power": probe["removed_power"],
        }
        affected = baseline[key] != alternative[key]
        row = {
            "kind": probe["kind"],
            "id": probe["id"],
            "name": probe["name"],
            "owner": probe["owner"],
            "affected": affected,
            "evidence": evidence,
        }
        comparisons.append(row)
        if affected:
            active.append(row)
    # 基础/升级不计来源；同一状态只计一次，已有力量与其历史提供者不双计。
    active.extend(baseline["intrinsic_sources"])
    unique = {(s["kind"], s["owner"], s["id"]): s for s in active}
    return list(unique.values()), comparisons


def _context(snapshot: Record, history: list[str]) -> str:
    return real._public_question(snapshot, snapshot["wire"], history)


def _metadata(
    snapshot: Record,
    result: Record,
    actions: list[Record],
    sources: list[Record],
    kind: str,
) -> Record:
    return {
        **snapshot["metadata"],
        "question_type": kind,
        "test_actions": actions,
        "card_ids": result["card_ids"],
        "hand_card_ids": real_rarity.hand_ids(snapshot),
        "relic_ids": sorted({s["id"] for s in sources if s["kind"] == "遗物"}),
        "active_relic_ids": sorted({s["id"] for s in sources if s["kind"] == "遗物"}),
        "influence_sources": sources,
        "source_count": len(sources),
        "trivial": not sources,
        "engine_result": result,
        "roundtrip_matches_original": True,
        "all_card_values_preserved": True,
        "counterfactual_semantics": "remove_at_current_moment",
        "known_draw": False,
        "use_potions": False,
        "private_snapshot": snapshot["metadata"].get(
            "private_snapshot",
            f"real_private/{snapshot['metadata']['split']}_{snapshot['metadata']['character']}_{snapshot['metadata']['seed']}.json",
        ),
    }


def _row(
    snapshot: Record,
    context: str,
    question: str,
    answer: Record,
    answer_text: str,
    metadata: Record,
) -> Record:
    if len(answer_text.split("。")) > 4:
        raise ValueError("解释超过三句")
    if snapshot["metadata"]["split"] == "exam":
        question += "只输出JSON，键为：" + "、".join(answer) + "。"
    return {
        "layer": 3,
        "split": snapshot["metadata"]["split"],
        "question": context + "\n" + question,
        "answer": answer,
        "answer_text": answer_text,
        "metadata": metadata,
    }


def _math(result: Record) -> str:
    if not result["expressions"]:
        raise ValueError("没有具体数值算式")
    return "；".join(result["expressions"]) + "。"


def single_candidates(state: Any, snapshot: Record, history: list[str]) -> list[Record]:
    context = _context(snapshot, history)
    wire = ENGINE.state_to_dict(state)
    seen, candidates = set(), []
    for action in state.legal_actions():
        if action["action"] != "play":
            continue
        card = wire["deck"]["hand"][action["card_index"]]
        if card["id"] not in formula.FOCUS or card["id"] in formula.BASIC:
            continue
        key = (card["id"], card["upgraded"], action.get("target_index"))
        if key in seen:
            continue
        seen.add(key)
        try:
            result = execute(state, [action])
            if result["damage"] <= 0 and result["block"] <= 0:
                continue
            rebuilt = execute(real._rebuild(state), [action])
            if not _same_execution(result, rebuilt):
                continue
            quantity = "damage" if result["damage"] else "block"
            sources, comparisons = sources_for(state, [action], result, quantity)
            labels, _ = real._action_labels(wire, [action], state)
            m = _metadata(snapshot, result, [action], sources, "single")
            m.update(
                asked_quantity=quantity,
                source_comparisons=comparisons,
                roundtrip_result=rebuilt,
            )
            noun, verb = ("伤害", "造成") if quantity == "damage" else ("格挡", "获得")
            row = _row(
                snapshot,
                context,
                f"现在打出{labels[0]}，会{verb}多少{noun}？",
                {noun: result[quantity]},
                f"会{verb}{result[quantity]}点{noun}。" + _math(result),
                m,
            )
            candidates.append(row)
            for source in sources:
                if source["kind"] != "遗物":
                    continue
                other = source["evidence"]["engine_result"]
                cm = {
                    **m,
                    "question_type": "counterfactual",
                    "removed_relic": source["id"],
                    "counterfactual_result": other,
                }
                candidates.append(
                    _row(
                        snapshot,
                        context,
                        f"打出{labels[0]}会{verb}多少{noun}？如果没有{source['name']}呢？",
                        {
                            f"有遗物时{noun}": result[quantity],
                            f"无遗物时{noun}": other[quantity],
                        },
                        f"有{source['name']}时{verb}{result[quantity]}点{noun}，没有它时{verb}{other[quantity]}点。"
                        + _math(result).rstrip("。")
                        + "；没有它时"
                        + _math(other),
                        cm,
                    )
                )
            if quantity == "damage" and sources:
                names = {
                    "遗物": [s["name"] for s in sources if s["kind"] == "遗物"],
                    "状态": [s["name"] for s in sources if s["kind"] != "遗物"],
                }
                desc = "、".join([*names["遗物"], *names["状态"]])
                candidates.append(
                    _row(
                        snapshot,
                        context,
                        f"只打出{labels[0]}，哪些遗物和状态在影响它的伤害？",
                        names,
                        f"影响伤害的是{desc}。" + _math(result),
                        {**m, "question_type": "influence"},
                    )
                )
        except (ValueError, RuntimeError, KeyError, IndexError):
            continue
    return candidates


def _search(state: Any, minimum_block: int = 0, seconds: float = 0.6) -> Record:
    return turns.enumerate_turn(
        state,
        minimum_block=minimum_block,
        known_draw=False,
        use_potions=False,
        max_nodes=30000,
        max_seconds=seconds,
        max_plays=20,
    )


def maximum_candidates(
    state: Any, snapshot: Record, history: list[str]
) -> list[Record]:
    search = _search(state)
    if (
        not search["global_complete"]
        or not search["optimal"]
        or search["maximum_damage"] <= 0
    ):
        return []
    candidates = []
    roots = [(0, search["optimal"], "turn_maximum_damage")]
    for minimum in sorted({o["block"] for o in search["outcomes"] if o["block"] > 0}):
        feasible = [o for o in search["outcomes"] if o["block"] >= minimum]
        if feasible:
            best = min(feasible, key=lambda o: (-o["damage"], len(o["actions"])))
            if 0 < best["damage"] < search["maximum_damage"]:
                roots.append((minimum, best, "turn_constrained_maximum_damage"))
                break
    context = _context(snapshot, history)
    for minimum, best, kind in roots:
        try:
            result = execute(state, best["actions"])
            if not snapshot["metadata"].get("scale_exception") and not set(
                result["card_ids"]
            ) & (formula.FOCUS - formula.BASIC):
                continue
            if result["damage"] != best["damage"]:
                raise ValueError("真实clone与穷举最优解不同")
            if execute(real._rebuild(state), best["actions"]) != result:
                continue
            source_rows, comparisons = sources_for(
                state, best["actions"], result, "damage"
            )
            # 初筛只确定路径贡献；最终纳入时再对全树目标验证独立贡献。
            m = _metadata(snapshot, result, best["actions"], source_rows, kind)
            m.update(
                search=search,
                minimum_block=minimum,
                source_comparisons=comparisons,
                unconditioned_maximum_damage=search["maximum_damage"],
            )
            prefix = (
                f"不用药水，从现在开始，至少保住{minimum}点格挡时，这回合最多能造成多少伤害？"
                if minimum
                else "不用药水，从现在开始，这回合最多能造成多少伤害？"
            )
            labels = "、".join(best["sequence"])
            candidates.append(
                _row(
                    snapshot,
                    context,
                    prefix,
                    {"最大伤害": best["damage"]},
                    f"最多造成{best['damage']}点伤害，顺序可以是{labels}。"
                    + _math(result),
                    m,
                )
            )
        except (ValueError, RuntimeError, KeyError):
            continue
    return candidates


def conflict_candidate(
    state: Any, snapshot: Record, history: list[str]
) -> Record | None:
    wire = ENGINE.state_to_dict(state)
    if not any(r["id"] == "FIDDLE" for r in wire["player"]["relics"]):
        return None
    for action in state.legal_actions():
        if action["action"] != "play":
            continue
        card = wire["deck"]["hand"][action["card_index"]]
        if card["id"] != "COOLHEADED":
            continue
        try:
            result = execute(state, [action])
            other = execute(real._rebuild(state, "FIDDLE"), [action], allow_draw=True)
            expected = 2 if card["upgraded"] else 1
            if result["drawn"] != 0 or other["drawn"] != expected:
                continue
            if execute(real._rebuild(state), [action]) != result:
                continue
            source = {
                "kind": "遗物",
                "id": "FIDDLE",
                "name": "小提琴",
                "owner": "玩家",
                "evidence": {
                    "method": "current_moment_single_removal",
                    "baseline": 0,
                    "without": expected,
                    "path": "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/cards.rs:card_effect_draw_blocked",
                },
            }
            m = _metadata(snapshot, result, [action], [source], "conflict")
            m.update(
                asked_quantity="draw",
                counterfactual_draw_count=expected,
                roundtrip_result=result,
                no_draw_identity_revealed=True,
            )
            label = real._hand_name(snapshot["public"]["手牌"], action["card_index"])
            return _row(
                snapshot,
                _context(snapshot, history),
                f"现在打出{label}能抽几张牌？哪件遗物让它的抽牌效果失效？",
                {"抽牌数": 0, "冲突遗物": "小提琴"},
                f"抽不到牌，冲突的遗物是小提琴。{label}原本抽{expected}张，但小提琴将回合中的抽牌次数限制为0，{expected}×0＝0。",
                m,
            )
        except (ValueError, RuntimeError, KeyError):
            continue
    return None


def _scan_run(run: Record) -> Record:
    m = run["metadata"]
    env = real.SpireEnv().reset(
        m["seed"],
        character=m["character"],
        game_version=real.GAME_VERSION,
        mode=m.get("mode", "parity"),
    )
    by_index = {len(s["metadata"]["action_prefix"]): s for s in run["snapshots"]}
    history: list[str] = []
    previous = False
    rows, rejected = [], Counter()
    max_attempts = 0
    for index, action in enumerate(m["action_prefix"]):
        if env.in_combat and not previous:
            history = []
        previous = env.in_combat
        snapshot = by_index.get(index)
        if snapshot:
            state = env.combat_state()
            if state is None:
                raise ValueError("取样复现未进入战斗")
            if real._without_instance_ids(
                ENGINE.state_to_dict(state)
            ) != real._without_instance_ids(snapshot["wire"]):
                raise ValueError("真实快照复现不一致")
            try:
                singles = single_candidates(state, snapshot, history)
                rows.extend(singles)
            except (ValueError, RuntimeError, KeyError) as exc:
                rejected[str(exc)] += 1
            try:
                if max_attempts < 28 and any(
                    c["id"] in formula.FOCUS - formula.BASIC
                    for c in snapshot["wire"]["deck"]["hand"]
                ):
                    rows.extend(maximum_candidates(state, snapshot, history))
                    max_attempts += 1
            except (ValueError, RuntimeError, KeyError) as exc:
                rejected[str(exc)] += 1
            try:
                conflict = conflict_candidate(state, snapshot, history)
                if conflict:
                    rows.append(conflict)
            except (ValueError, RuntimeError, KeyError) as exc:
                rejected[str(exc)] += 1
        if action not in env.legal_actions():
            raise ValueError("复现路径动作不合法")
        if env.in_combat:
            history.append(real._public_history(env.combat_state(), action))
        env.step(action)
    return {
        "rows": rows,
        "rejected": dict(rejected),
        "revision": REVISION,
        "character": m["character"],
        "split": m["split"],
        "seed": m["seed"],
    }


def scan(output_dir: Path) -> tuple[list[Record], list[Record]]:
    runs = real._collect(output_dir)
    directory = output_dir / "real_v3_candidates"
    directory.mkdir(exist_ok=True)
    paths = [
        directory / f"v{REVISION}_{r['metadata']['split']}_{r['metadata']['seed']}.json"
        for r in runs
    ]
    missing = [
        (run, path) for run, path in zip(runs, paths, strict=True) if not path.exists()
    ]
    if missing:
        with ProcessPoolExecutor(max_workers=real.WORKERS) as pool:
            for (_, path), result in zip(
                missing, pool.map(_scan_run, [r for r, _ in missing]), strict=True
            ):
                path.write_text(json.dumps(result, ensure_ascii=False))
    rows = [row for p in paths for row in json.loads(p.read_text())["rows"]]
    return runs, rows


def replay(metadata: Record) -> Any:
    env = real.SpireEnv().reset(
        metadata["seed"],
        character=metadata["character"],
        game_version=real.GAME_VERSION,
        mode=metadata.get("mode", "parity"),
    )
    for action in metadata["action_prefix"]:
        if action not in env.legal_actions():
            raise ValueError("复现前缀动作不合法")
        env.step(action)
    state = env.combat_state()
    if state is None:
        raise ValueError("复现终点不在战斗")
    return state


def _signature(search: Record) -> dict[str, int]:
    return {
        json.dumps(o["actions"], sort_keys=True): o["damage"]
        for o in search["outcomes"]
    }


def verify_maximum(row: Record) -> Record:
    """重新求完整基准树、重建树和各来源完整CF树；换优序但最优值不变不计贡献。"""
    row = json.loads(json.dumps(row))
    m = row["metadata"]
    state = replay(m)
    minimum = m["minimum_block"]
    search = _search(state, minimum, seconds=4)
    roundtrip = _search(real._rebuild(state), minimum, seconds=4)
    if not search["global_complete"] or not roundtrip["global_complete"]:
        raise ValueError("最终完整树未收敛")
    if search["maximum_damage"] != roundtrip["maximum_damage"]:
        raise ValueError("原始clone与重建树的最大值不同")
    result = execute(state, search["optimal"]["actions"])
    rebuilt_result = execute(real._rebuild(state), search["optimal"]["actions"])
    if result != rebuilt_result or result["damage"] != search["maximum_damage"]:
        raise ValueError("最优序原始执行/重建不同")
    active, comparisons = [], []
    for probe in _source_probes(state):
        try:
            alternative = _search(
                real._rebuild(state, probe["removed_relic"], probe["removed_power"]),
                minimum,
                seconds=4,
            )
            complete = (
                alternative["global_complete"]
                and alternative["maximum_damage"] is not None
            )
            value = alternative["maximum_damage"] if complete else None
            changed = complete and value != search["maximum_damage"]
            evidence = {
                "method": "global_optimum_single_removal",
                "baseline": search["maximum_damage"],
                "without": value,
                "global_complete": complete,
                "removed_relic": probe["removed_relic"],
                "removed_power": probe["removed_power"],
                "minimum_block": minimum,
                "nodes": alternative["nodes"],
                "optimal_actions": alternative["optimal"]["actions"]
                if complete
                else None,
            }
            entry = {
                "kind": probe["kind"],
                "id": probe["id"],
                "name": probe["name"],
                "owner": probe["owner"],
                "affected": changed,
                "evidence": evidence,
            }
            comparisons.append(entry)
            if changed:
                active.append(entry)
        except (ValueError, RuntimeError, KeyError) as exc:
            comparisons.append(
                {
                    "id": probe["id"],
                    "owner": probe["owner"],
                    "affected": False,
                    "not_identified": str(exc),
                }
            )
    # 来源计数从头按真正的最优值变化生成；不沿用单条最优路径的来源或基础条件项。
    m.update(
        search=search,
        roundtrip_search=roundtrip,
        roundtrip_result=rebuilt_result,
        engine_result=result,
        test_actions=search["optimal"]["actions"],
        card_ids=result["card_ids"],
        influence_sources=active,
        source_count=len(active),
        relic_ids=sorted({s["id"] for s in active if s["kind"] == "遗物"}),
        active_relic_ids=sorted({s["id"] for s in active if s["kind"] == "遗物"}),
        source_comparisons=comparisons,
        trivial=not active,
        source_metric="global_maximum_damage",
    )
    row["answer"] = {"最大伤害": search["maximum_damage"]}
    row["answer_text"] = (
        f"最多造成{search['maximum_damage']}点伤害，顺序可以是{'、'.join(search['optimal']['sequence'])}。"
        + _math(result)
    )
    return row


def _verified_task(args: tuple[Record, str]) -> Record | None:
    row, directory = args
    m = row["metadata"]
    path = (
        Path(directory)
        / f"{m['seed']}_{len(m['action_prefix'])}_{m['question_type']}_{m.get('minimum_block', 0)}.json"
    )
    if path.exists():
        data = json.loads(path.read_text())
        return data.get("row")
    try:
        result = verify_maximum(row)
        path.write_text(json.dumps({"row": result}, ensure_ascii=False))
        return result
    except (ValueError, RuntimeError, KeyError) as exc:
        path.write_text(
            json.dumps({"row": None, "reason": str(exc)}, ensure_ascii=False)
        )
        return None


def inactive_candidate(base: Record) -> Record | None:
    """每条可停止合法路径都比较伤害，不能只拿一条优序或相等的最大值充数。"""
    state = replay(base["metadata"])
    original = _search(state, seconds=4)
    if not original["global_complete"]:
        return None
    candidates = {
        "BURNING_BLOOD",
        "POTION_BELT",
        "WHETSTONE",
        "REGAL_PILLOW",
        "BLOOD_VIAL",
        "STRAWBERRY",
        "THE_COURIER",
        "FISHING_ROD",
        "SHOVEL",
        "WAR_PAINT",
    }
    for relic in ENGINE.state_to_dict(state)["player"]["relics"]:
        if relic["id"] not in candidates:
            continue
        try:
            without = _search(real._rebuild(state, relic["id"]), seconds=4)
            if not without["global_complete"] or _signature(original) != _signature(
                without
            ):
                continue
            name = ObservationBuilder().text.name("relics", relic["id"])
            row = json.loads(json.dumps(base))
            m = row["metadata"]
            m.update(
                question_type="inactive_relics",
                relic_ids=[relic["id"]],
                active_relic_ids=[],
                influence_sources=[],
                source_count=0,
                trivial=True,
                inactive_relic_id=relic["id"],
                all_routes_comparison={
                    "global_complete": True,
                    "without_global_complete": True,
                    "every_legal_prefix_same_damage": True,
                    "same_action_path_set": True,
                    "compared_paths": len(original["outcomes"]),
                    "maximum_with": original["maximum_damage"],
                    "maximum_without": without["maximum_damage"],
                    "with_routes": original["outcomes"],
                    "without_routes": without["outcomes"],
                },
            )
            context = row["question"].rsplit("\n", 1)[0]
            question = f"不用药水，从现在到停止出牌，只看对敌人的伤害，{name}会在这回合任何一种出牌顺序中起作用吗？"
            if row["split"] == "exam":
                question += "只输出JSON，键为：不起作用的遗物。"
            row.update(
                question=context + "\n" + question,
                answer={"不起作用的遗物": [name]},
                answer_text=f"{name}不会改变这回合任何出牌顺序的伤害。最大伤害仍为{original['maximum_damage']}，"
                + _math(m["engine_result"]),
            )
            return row
        except (ValueError, RuntimeError, KeyError):
            continue
    return None


def _state_key(row: Record) -> tuple[Any, ...]:
    m = row["metadata"]
    return m["seed"], len(m["action_prefix"]), tuple(m["card_ids"]), m["question_type"]


def _choose(rows: list[Record], output_dir: Path) -> list[Record]:
    directory = output_dir / f"real_v3_verified_{REVISION}"
    directory.mkdir(exist_ok=True)
    maxima = [r for r in rows if r["metadata"]["question_type"].startswith("turn_")]
    grouped: dict[tuple[str, str, str], list[Record]] = {}
    for row in maxima:
        m = row["metadata"]
        grouped.setdefault(
            (row["split"], m["character"], m["question_type"]), []
        ).append(row)
    requests = []
    for choices in grouped.values():
        choices.sort(
            key=lambda r: (
                bool(
                    set(r["metadata"]["relic_ids"])
                    & {"RED_SKULL", "MUSIC_BOX", "MINIATURE_CANNON"}
                ),
                r["metadata"]["source_count"] >= 2,
                r["metadata"]["source_count"],
                len(r["metadata"]["card_ids"]),
            ),
            reverse=True,
        )
        requests.extend(choices[:5])
    with ProcessPoolExecutor(max_workers=real.WORKERS) as pool:
        verified = [
            r
            for r in pool.map(_verified_task, [(r, str(directory)) for r in requests])
            if r
        ]
    hand_by_root = {
        (r["metadata"]["seed"], len(r["metadata"]["action_prefix"])): r["metadata"][
            "hand_card_ids"
        ]
        for r in rows
    }
    for row in verified:
        m = row["metadata"]
        m["hand_card_ids"] = hand_by_root[m["seed"], len(m["action_prefix"])]
    pool_rows = [
        r
        for r in rows
        if not r["metadata"]["question_type"].startswith("turn_")
        and not (
            r["metadata"]["question_type"] == "single"
            and r["metadata"]["source_count"] == 0
        )
        and not (
            r["metadata"]["card_ids"] == ["TIMES_UP"]
            and not any(s["id"] == "DOOM" for s in r["metadata"]["influence_sources"])
        )
        and not (
            r["metadata"]["card_ids"] == ["MEMENTO_MORI"]
            and not any(
                s["id"] == "本回合弃牌数量" for s in r["metadata"]["influence_sources"]
            )
        )
    ] + verified
    for row in verified:
        if row["split"] == "exam" and row["metadata"]["character"] == "Regent":
            inactive = inactive_candidate(row)
            if inactive:
                pool_rows.append(inactive)
    for row in pool_rows:
        m = row["metadata"]
        m["hand_card_ids"] = hand_by_root[m["seed"], len(m["action_prefix"])]
    # 先保证稀少题型/真实遗物，再优先补齐真实手牌中的rarity；不改变手牌和合法分支。
    slots = [
        ("train", "Defect", "conflict", None),
        ("train", "Defect", "counterfactual", "VAMBRACE"),
        ("train", "Ironclad", "counterfactual", "THE_BOOT"),
        ("train", "Ironclad", "influence", "PAPER_PHROG"),
        ("exam", "Ironclad", "single", "PEN_NIB"),
        ("exam", "Defect", "turn_maximum_damage", "MINIATURE_CANNON"),
        ("exam", "Ironclad", "turn_maximum_damage", None),
        ("train", "Ironclad", "turn_constrained_maximum_damage", None),
        ("train", "Silent", "turn_constrained_maximum_damage", None),
        ("exam", "Silent", "turn_maximum_damage", None),
        ("train", "Regent", "turn_constrained_maximum_damage", None),
        ("exam", "Regent", "turn_constrained_maximum_damage", None),
        ("train", "Necrobinder", "turn_maximum_damage", None),
        ("exam", "Regent", "inactive_relics", None),
        ("train", "Silent", "single", None),
        ("train", "Silent", "single", None),
        ("exam", "Silent", "single", None),
        ("train", "Defect", "single", None),
        ("exam", "Defect", "single", None),
        ("train", "Regent", "single", None),
        ("train", "Regent", "single", None),
        ("train", "Necrobinder", "single", None),
        ("train", "Necrobinder", "single", None),
        ("exam", "Necrobinder", "single", None),
        ("exam", "Necrobinder", "single", None),
    ]
    chosen, used = [], set()
    for split, character, kind, required in slots:
        possible = [
            r
            for r in pool_rows
            if r["split"] == split
            and r["metadata"]["character"] == character
            and r["metadata"]["question_type"] == kind
            and _state_key(r) not in used
            and (required is None or required in r["metadata"]["relic_ids"])
            and (
                not (
                    split == "exam"
                    and character == "Regent"
                    and kind.startswith("turn_")
                )
                or r["metadata"].get("scale_exception") == "early_quest"
            )
        ]
        if not possible:
            raise ValueError(
                f"真实候选不足，继续采样/扩支持：{split}/{character}/{kind}/{required}"
            )
        cards = {
            k
            for r in chosen
            for k in r["metadata"]["card_ids"]
            if k not in formula.BASIC
        }
        relics = {k for r in chosen for k in r["metadata"]["relic_ids"]}

        seen_rarities = {
            real_rarity.database()[k]["rarity"]
            for r in chosen
            for k in r["metadata"]["hand_card_ids"]
        }

        def score(
            r: Record,
            cards: set[str] = cards,
            relics: set[str] = relics,
            split: str = split,
            character: str = character,
            seen_rarities: set[str] = seen_rarities,
        ) -> tuple[Any, ...]:
            m = r["metadata"]
            hand_rarities = {
                real_rarity.database()[k]["rarity"] for k in m["hand_card_ids"]
            }
            return (
                len(hand_rarities - seen_rarities),
                len(set(m["relic_ids"]) - relics),
                m["source_count"] >= 2,
                len((set(m["card_ids"]) - formula.BASIC) - cards),
                not any(
                    x["metadata"]["seed"] == m["seed"]
                    for x in chosen
                    if x["split"] == split and x["metadata"]["character"] == character
                ),
                m["source_count"],
                len(m["card_ids"]),
                m["floor"],
            )

        best = max(possible, key=score)
        chosen.append(best)
        used.add(_state_key(best))
    return chosen


def natural_sequence(state: Any, actions: list[Record]) -> list[str]:
    current = state.clone()
    labels = []
    text = ObservationBuilder().text
    for action in actions:
        wire = ENGINE.state_to_dict(current)
        if action["action"] == "play":
            public_hand = ObservationBuilder().observe_combat(current)["手牌"]
            label = real._hand_name(public_hand, action["card_index"])
            target = action.get("target_index")
            if target is not None and len(wire["encounter"]) > 1:
                label += "攻击" + real._enemy_name(wire, target)
        else:
            choice = current.pending_choice() or {}
            indices = action.get("selection", [action.get("index", 0)])
            cards = choice.get("cards", [])
            chosen = [
                text.name("cards", cards[i]["id"])
                for i in indices
                if 0 <= i < len(cards)
            ]
            verb = {
                "upgrade_in_hand": "升级",
                "discard_from_hand": "弃掉",
                "discard": "弃掉",
                "exhaust_from_hand": "消耗",
                "exhaust": "消耗",
                "put_back": "放回",
            }.get(str(choice.get("kind", "")), "选择")
            label = verb + "、".join(chosen) if chosen else "完成选择"
        labels.append(label)
        current.apply_step(next(a for a in current.legal_actions() if a == action))
    return labels


def _refresh_questions(selected: list[Record], runs: list[Record]) -> None:
    by_run = {
        (r["metadata"]["split"], r["metadata"]["character"], r["metadata"]["seed"]): r
        for r in runs
    }
    for row in selected:
        m = row["metadata"]
        run = by_run[(row["split"], m["character"], m["seed"])]
        snapshot = next(
            s
            for s in run["snapshots"]
            if len(s["metadata"]["action_prefix"]) == len(m["action_prefix"])
        )
        history = []
        for line in row["question"].splitlines():
            if line.startswith("本场此前："):
                history = [
                    item
                    for item in line.removeprefix("本场此前：").rstrip("。").split("；")
                    if "完成一次公开选牌" not in item
                ]
        state = replay(m)
        actual = execute(state, m["test_actions"])
        rebuilt = execute(real._rebuild(state), m["test_actions"])
        if actual != rebuilt or any(
            actual[key] != m["engine_result"][key]
            for key in ("damage", "block", "energy", "drawn")
        ):
            raise ValueError("发布前真实clone/重建测量不同")
        m.update(engine_result=actual, roundtrip_result=rebuilt)
        if m["question_type"] == "counterfactual":
            m["counterfactual_result"] = execute(
                real._rebuild(state, m["removed_relic"]), m["test_actions"]
            )
        if (
            not m["question_type"].startswith("turn_")
            and m["question_type"] != "inactive_relics"
        ):
            for comparison in m.get("source_comparisons", []):
                evidence = comparison.get("evidence", {})
                if "engine_result" in evidence:
                    alternative = real._rebuild(
                        state,
                        evidence.get("removed_relic"),
                        evidence.get("removed_power"),
                    )
                    evidence["engine_result"] = execute(alternative, m["test_actions"])
            for source in m["influence_sources"]:
                evidence = source["evidence"]
                if "engine_result" in evidence:
                    alternative = real._rebuild(
                        state,
                        evidence.get("removed_relic"),
                        evidence.get("removed_power"),
                    )
                    evidence["engine_result"] = execute(alternative, m["test_actions"])
        red = next((s for s in m["influence_sources"] if s["id"] == "RED_SKULL"), None)
        if red:
            triggers = [
                s
                for s in m["influence_sources"]
                if s["id"] == "THORNS"
                and s["evidence"].get("without") == red["evidence"].get("without")
            ]
            crossings = [
                s
                for s in actual["steps"]
                if s["strength_before"] == 0
                and s["strength_after"] == 3
                and s["player_hp_before"]
                > snapshot["wire"]["player"]["max_hp"] / 2
                >= s["player_hp_after"]
            ]
            if triggers and crossings:
                crossing = crossings[0]
                m["causal_chains"] = [
                    {
                        "counted_id": "RED_SKULL",
                        "upstream_ids_not_double_counted": ["THORNS"],
                        "player_hp_before": crossing["player_hp_before"],
                        "player_hp_after": crossing["player_hp_after"],
                        "strength_before": 0,
                        "strength_after": 3,
                        "without_maximum": red["evidence"]["without"],
                    }
                ]
                m["influence_sources"] = [
                    s for s in m["influence_sources"] if s not in triggers
                ]
                m["source_count"] = len(m["influence_sources"])
                for s in m["source_comparisons"]:
                    if s["id"] == "THORNS":
                        s.update(
                            counted=False,
                            not_counted_reason="THORNS -> HP threshold -> RED_SKULL -> STRENGTH; same causal chain",
                        )
                detail = f"荆棘反伤使生命{crossing['player_hp_before']}－{crossing['player_hp_before'] - crossing['player_hp_after']}＝{crossing['player_hp_after']}，红头骨因此提供3点力量"
                m["extra_plan_expressions"] = [detail]
        relevant = list(m["card_ids"])
        if (
            m["question_type"].startswith("turn_")
            or m["question_type"] == "inactive_relics"
        ):
            relevant = sorted(
                set(relevant) | {c["id"] for c in snapshot["wire"]["deck"]["hand"]}
            )
        context = real._public_question(
            snapshot, snapshot["wire"], history, relevant_card_ids=relevant
        )
        question = row["question"].rsplit("\n", 1)[-1]
        if m["question_type"].startswith("turn_"):
            minimum = m["minimum_block"]
            condition = f"至少保住{minimum}点格挡时，" if minimum else ""
            question = f"只出牌、不用药水，{condition}在结束回合前，从现在开始最多能打掉多少生命？"
            if row["split"] == "exam":
                question += "只输出JSON，键为：最大伤害。"
            value = row["answer"]["最大伤害"]
            sequence = natural_sequence(state, m["test_actions"])
            m["natural_sequence"] = sequence
            plan_math = json.loads(json.dumps(m["engine_result"]))
            expressions = iter(actual["expressions"])
            plan_math["expressions"] = []
            for index, step in enumerate(actual["steps"]):
                if step["calculation"] or step["block_after"] > step["block_before"]:
                    plan_math["expressions"].append(next(expressions))
                if (
                    index < len(actual["steps"]) - 1
                    and step["card_id"] == "FIGHT_ME"
                    and step["strength_after"] > step["strength_before"]
                ):
                    delta = step["strength_after"] - step["strength_before"]
                    plan_math["expressions"].append(
                        f"与我一战后力量{step['strength_before']}＋{delta}＝{step['strength_after']}"
                    )
                if (
                    m.get("extra_plan_expressions")
                    and step["strength_before"] == 0
                    and step["strength_after"] == 3
                    and step["player_hp_after"] < step["player_hp_before"]
                ):
                    plan_math["expressions"].extend(m["extra_plan_expressions"])
            plan_math["expressions"].extend(expressions)
            damage_parts = [
                str(s["damage"]) for s in actual["steps"] if s["damage"] > 0
            ]
            if len(damage_parts) > 1:
                plan_math["expressions"].append(
                    "合计" + "＋".join(damage_parts) + f"＝{value}"
                )
            block_clause = f"，还能留住{actual['final_block']}点格挡" if minimum else ""
            row["answer_text"] = (
                f"最多打掉{value}点生命{block_clause}，顺序可以是{'、'.join(sequence)}。"
                + _math(plan_math)
            )
        if m.get("scale_exception") == "early_quest":
            row["answer_text"] += (
                "多尼斯异鸟蛋留在手中；改打铸造后的君王之剑，就不能保住5点格挡。"
            )
        if (
            m["question_type"] in {"single", "counterfactual"}
            and m.get("asked_quantity") == "damage"
        ):
            question = question.replace("会造成多少伤害", "能打掉多少生命")
        if m["question_type"] == "single":
            quantity = m["asked_quantity"]
            conclusion = (
                f"会打掉{actual['damage']}点生命。"
                if quantity == "damage"
                else f"会获得{actual['block']}点格挡。"
            )
            row["answer_text"] = conclusion + _math(actual)
        elif m["question_type"] == "counterfactual":
            quantity = m["asked_quantity"]
            other = m["counterfactual_result"]
            name = ObservationBuilder().text.name("relics", m["removed_relic"])
            noun, verb = ("生命", "打掉") if quantity == "damage" else ("格挡", "获得")
            row["answer_text"] = (
                f"有{name}时{verb}{actual[quantity]}点{noun}，没有它时{verb}{other[quantity]}点。"
                + _math(actual).rstrip("。")
                + "；没有它时"
                + _math(other)
            )
        elif m["question_type"] == "inactive_relics":
            name = ObservationBuilder().text.name("relics", m["inactive_relic_id"])
            question = f"只出牌、不用药水，在结束回合前，{name}还会改变任何出牌路线能打掉的生命吗？"
            if row["split"] == "exam":
                question += "只输出JSON，键为：不起作用的遗物。"
            row["answer_text"] = (
                f"{name}不会再改变这回合任何出牌顺序的伤害。最多仍能打掉{m['engine_result']['damage']}点生命，"
                + _math(m["engine_result"])
            )
        elif m["question_type"] == "influence":
            name = "、".join(s["name"] for s in m["influence_sources"])
            row["answer_text"] = f"影响伤害的是{name}。" + _math(actual)
        row["question"] = context + "\n" + question
        m.update(
            hand_card_ids=real_rarity.hand_ids(snapshot),
            visible_counters=real._visible_counters(snapshot["wire"], relevant),
            damage_definition="enemy_hp_loss",
            mode=m.get("mode", "parity"),
            hand_description_source="native_instance_or_audited_conditional_formula",
        )


def generate(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs, rows = scan(output_dir)
    snapshot = real_rarity.early_quest_snapshot(output_dir, runs)
    early = maximum_candidates(replay(snapshot["metadata"]), snapshot, [])
    constrained = [
        r
        for r in early
        if r["metadata"]["question_type"] == "turn_constrained_maximum_damage"
    ]
    if not constrained:
        raise ValueError("早期任务牌帧未取得完整有代价的保甲最优题")
    row = verify_maximum(constrained[0])
    row["metadata"]["quest_role"] = "inert"
    rows.append(row)
    real_rarity.attach_hands(rows, runs)
    selected = _choose(rows, output_dir)
    _refresh_questions(selected, runs)
    train = [r for r in selected if r["split"] == "train"]
    exam = [r for r in selected if r["split"] == "exam"]
    exceptions = [
        r for r in selected if r["metadata"].get("scale_exception") == "early_quest"
    ]
    typical = [r for r in selected if not r["metadata"].get("scale_exception")]
    if (
        len(exceptions) != 1
        or len(typical) != 24
        or any(
            not (
                20 <= r["metadata"]["deck_size"] <= 40
                and 5 <= r["metadata"]["relic_count"] <= 20
            )
            for r in typical
        )
    ):
        raise ValueError("规模必须为24道典型题和1道早期任务牌例外")
    nonbasic = {
        k for r in selected for k in r["metadata"]["card_ids"] if k not in formula.BASIC
    }
    asked = {
        k
        for r in selected
        if not r["metadata"]["question_type"].startswith("turn_")
        and r["metadata"]["question_type"] != "inactive_relics"
        for k in r["metadata"]["card_ids"]
        if k not in formula.BASIC
    }
    relics = {k for r in selected for k in r["metadata"]["relic_ids"]}
    two = sum(r["metadata"]["source_count"] >= 2 for r in selected)
    trivial = sum(r["metadata"]["trivial"] for r in selected)
    maximum = sum(r["metadata"]["question_type"].startswith("turn_") for r in selected)
    if (
        len(train) != 15
        or len(exam) != 10
        or two < 13
        or trivial > 2
        or len(nonbasic) < 12
        or len(asked) < 12
        or len(relics) < 8
        or not 8 <= maximum <= 9
    ):
        raise ValueError(
            f"严格规模尚未满足，不回退基础牌：train={len(train)},exam={len(exam)},two={two},trivial={trivial},nonbasic={len(nonbasic)},asked={len(asked)},relics={len(relics)},max={maximum}"
        )
    for split, records in (("train", train), ("exam", exam)):
        for i, row in enumerate(records):
            row["id"] = f"combo_real_{split}_{i:03d}"
            row["messages"] = [
                {
                    "role": "system",
                    "content": real.SYSTEM
                    + ("只输出题目要求的JSON。" if split == "exam" else ""),
                },
                {"role": "user", "content": row["question"]},
                {
                    "role": "assistant",
                    "content": json.dumps(row["answer"], ensure_ascii=False)
                    if split == "exam"
                    else row["answer_text"],
                },
            ]
        real._dump(output_dir / f"real_{split}.jsonl", records)
    examples = [
        next(
            r
            for r in train
            if r["metadata"]["character"] == "Necrobinder"
            and r["metadata"]["question_type"].startswith("turn_")
        ),
        next(
            r
            for r in train
            if any(
                real_rarity.database()[k]["rarity"] == "Ancient"
                for k in r["metadata"]["hand_card_ids"]
            )
        ),
        next(
            r
            for r in train
            if any(
                real_rarity.database()[k]["rarity"] == "Status"
                for k in r["metadata"]["hand_card_ids"]
            )
        ),
        next(
            r
            for r in exam
            if any(
                real_rarity.database()[k]["rarity"] == "Event"
                for k in r["metadata"]["hand_card_ids"]
            )
        ),
    ]
    examples.append(exceptions[0])
    real._dump(output_dir / "real_examples.jsonl", examples)
    real._dump(
        output_dir / "real_rollouts.jsonl",
        [
            {
                "metadata": r["metadata"],
                "qualified_snapshots": sum(
                    not s["metadata"].get("scale_exception") for s in r["snapshots"]
                ),
            }
            for r in runs
        ],
    )
    stats = {
        "metadata": real._metadata(
            workers=real.WORKERS, threads_per_worker=1, curriculum_revision=REVISION
        ),
        "train": len(train),
        "exam": len(exam),
        "runs": len(runs),
        "qualified_snapshots": sum(
            not s["metadata"].get("scale_exception")
            for r in runs
            for s in r["snapshots"]
        ),
        "scale_exception_questions": sum(
            r["metadata"].get("scale_exception") == "early_quest" for r in selected
        ),
        "candidates": len(rows),
        "availability": real_rarity.availability(selected),
        "rarity_trajectory_audit": real_rarity.trajectory_audit(output_dir),
        "hand_card_ids": sorted(
            {k for r in selected for k in r["metadata"]["hand_card_ids"]}
        ),
        "two_source_questions": two,
        "trivial_questions": trivial,
        "maximum_questions": maximum,
        "card_ids": sorted({k for r in selected for k in r["metadata"]["card_ids"]}),
        "nonbasic_card_ids": sorted(nonbasic),
        "relic_ids": sorted(relics),
        "asked_card_ids": sorted(asked),
        "active_relic_ids": sorted(
            {k for r in selected for k in r["metadata"]["active_relic_ids"]}
        ),
        "coverage": {
            key: dict(Counter(str(r["metadata"][key]) for r in selected))
            for key in (
                "character",
                "question_type",
                "act",
                "source_count",
                "combat_entry",
            )
        },
        "split_character": {
            split: dict(Counter(r["metadata"]["character"] for r in records))
            for split, records in (("train", train), ("exam", exam))
        },
        "train_seeds": sorted({r["metadata"]["seed"] for r in train}),
        "exam_seeds": sorted({r["metadata"]["seed"] for r in exam}),
        "nonzero_counterfactuals": sum(
            r["metadata"]["question_type"] == "counterfactual" for r in selected
        ),
        "raw_combats_by_act": dict(
            Counter(str(c["act"]) for r in runs for c in r["metadata"]["combats"])
        ),
    }
    (output_dir / "real_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    return stats


if __name__ == "__main__":
    runs, rows = scan(real.OUTPUT_DIR)
    counts = Counter(
        (r["split"], r["metadata"]["character"], r["metadata"]["question_type"])
        for r in rows
    )
    print(
        json.dumps(
            {
                "runs": len(runs),
                "rows": len(rows),
                "types": {str(k): n for k, n in counts.items()},
                "two_sources": sum(r["metadata"]["source_count"] >= 2 for r in rows),
                "cards": sorted({k for r in rows for k in r["metadata"]["card_ids"]}),
                "relics": sorted({k for r in rows for k in r["metadata"]["relic_ids"]}),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
