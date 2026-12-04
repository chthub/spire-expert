"""116敌人的v0.111.0公开动作推演；记录覆盖分母，不把自然轨迹称穷举。"""

from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

from datagen.knowledge.batch2 import monster_source as src
from datagen.knowledge.batch2 import monster_support as s

Record = dict[str, Any]


def focused(env: Any, uid: int) -> Record:
    snap = s.snapshot(env)
    target = next((c for c in snap["enemies"] if c["uid"] == uid), None)
    if target is None:
        raise RuntimeError("敌人实体已移出可观察状态")
    # 被研究实体单列；原始全场站位保留，避免召唤者前插同伴后错读成机器人。
    snap["subject"] = target
    return snap


def legacy_step(step: Record) -> Record:
    out = copy.deepcopy(step)
    for side in ("before", "after"):
        snap = out.get(side)
        if snap is not None:
            snap["enemies"] = [snap["subject"]] + [
                e for e in snap["enemies"] if e["uid"] != snap["subject"]["uid"]
            ]
    return out


def rebuilt_uid(env: Any, subject: Record, hp: int | None = None) -> int:
    target_hp = subject["hp"] if hp is None else hp
    candidates = [
        c
        for c in s.wire(env)["encounter"]
        if c["kind"] == subject["kind"]
        and c["hp"] == target_hp
        and c["max_hp"] == subject["max_hp"]
    ]
    if len(candidates) != 1:
        raise RuntimeError("状态重建后无法唯一识别原敌人，停止该条件夹具")
    return candidates[0]["uid"]


def clean_action(env: Any, uid: int) -> Record:
    probe = env.clone()
    subject = focused(probe, uid)["subject"]
    s.patch(probe, player={"powers": [], "block": 0}, empty_deck=True)
    uid = rebuilt_uid(probe, subject)
    before = focused(probe, uid)
    s.end_turn(probe)
    after = focused(probe, uid) if probe.in_combat else None
    return {
        "before": before,
        "after": after,
        "hp_loss": before["player_hp"] - after["player_hp"] if after else None,
        "setup": "移除玩家状态和全部牌，玩家格挡为零；敌方已有状态与同伴不变",
    }


def prepare_context(
    ident: str, ascension: int, seed: int, mode: str
) -> tuple[Any, int, Record, list[Record]]:
    ids = [ident]
    if mode == "ally_death":
        ids.append("TORCH_HEAD_AMALGAM" if ident == "QUEEN" else "LEAF_SLIME_S")
    if mode == "reattach":
        ids += [
            x
            for x in (
                "DECIMILLIPEDE_SEGMENT_FRONT",
                "DECIMILLIPEDE_SEGMENT_MIDDLE",
                "DECIMILLIPEDE_SEGMENT_BACK",
            )
            if x != ident
        ][:2]
    deck = (
        ["BLUDGEON+1"] * 5
        if mode == "shell_break"
        else ["ANGER"] * 5
        if mode in {"damage", "wake", "shriek", "reattach", "stock", "ally_death"}
        else None
    )
    env = s.fixture(ids, ascension, seed, deck=deck)
    uid = s.wire(env)["encounter"][0]["uid"]
    opening = focused(env, uid)
    setups = []
    if mode == "blocked_attack":
        s.patch(env, player={"block": 100})
        uid = rebuilt_uid(env, opening["subject"])
    if mode == "shell_break":
        s.end_turn(env)
        s.end_turn(env)
    if mode in {"wake", "shriek", "reattach", "stock", "ally_death"}:
        target_index = 1 if mode == "ally_death" else 0
        actor = focused(env, uid)["subject"]
        target = s.snapshot(env)["enemies"][target_index]
        hp = (
            target["hp"]
            if mode == "wake"
            else target["powers"]["SHRIEK"] + 3
            if mode == "shriek"
            else 1
        )
        s.patch(env, enemy={"hp": hp, "block": 0}, enemy_index=target_index)
        uid = rebuilt_uid(env, actor, hp if target_index == 0 else None)
        target_uid = rebuilt_uid(env, target, hp)
        target_index = next(
            i for i, c in enumerate(s.wire(env)["encounter"]) if c["uid"] == target_uid
        )
        for _ in range(3 if mode == "wake" and ident == "SLUMBERING_BEETLE" else 1):
            before = s.snapshot(env)
            s.play(env, target_index)
            setups.append(
                {
                    "action": "未升级愤怒",
                    "before": before,
                    "after": s.snapshot(env) if env.in_combat else None,
                }
            )
    elif mode == "shell_break":
        before = s.snapshot(env)
        s.play(env)
        setups.append(
            {"action": "升级后的重锤", "before": before, "after": s.snapshot(env)}
        )
    return env, uid, opening, setups


def active_subject(env: Any, uid: int, ident: str, events: list[Record]) -> int | None:
    before = focused(env, uid)
    actor = before["subject"]
    if not actor["is_dead"]:
        return uid
    if ident.startswith("DECIMILLIPEDE_SEGMENT") and actor["move"] in {
        "DEAD",
        "REATTACH",
    }:
        return uid
    if ident == "AXEBOT":
        copies = [
            e
            for e in before["enemies"]
            if e["kind"] == actor["kind"] and not e["is_dead"]
        ]
        if len(copies) == 1:
            events.append({"trigger": "库存复活", "before": actor, "after": copies[0]})
            return copies[0]["uid"]
    if ident == "TEST_SUBJECT" and env.in_combat:
        s.end_turn(env)
        if not env.in_combat:
            return None
        after = focused(env, uid)["subject"]
        if not after["is_dead"]:
            assert after["hp"] > 0 and after["max_hp"] > actor["max_hp"]
            events.append(
                {
                    "trigger": "适应性复活",
                    "before": actor,
                    "after": after,
                    "internal_state": "RESPAWN",
                }
            )
            return uid
    return None


def probe(
    ident: str, ascension: int, seed: int, *, mode: str = "natural", turns: int = 12
) -> Record:
    env, uid, opening, setup_actions = prepare_context(ident, ascension, seed, mode)
    assert env.rm is not None
    phase_events: list[Record] = []
    if mode == "low_hp":
        hp = max(1, opening["subject"]["max_hp"] // 3)
        s.patch(env, enemy={"hp": hp})
        uid = rebuilt_uid(env, opening["subject"], hp)
    steps = []
    clean = []
    seen: set[str] = set()
    error = None
    for turn in range(turns):
        if not env.in_combat:
            break
        try:
            s.resolve_choices(env)
            active_uid = active_subject(env, uid, ident, phase_events)
            if active_uid is None:
                break
            uid = active_uid
            before = focused(env, uid)
            move = before["subject"]["move"]
            if mode == "damage" and turn in (1, 6):
                # 生命与格挡只设为题目明确前提；阶段转换仍由真实攻击事件触发。
                w = s.wire(env)
                index = next(i for i, e in enumerate(w["encounter"]) if e["uid"] == uid)
                if index != 0:
                    raise RuntimeError("伤害夹具目标已改变站位")
                hp = (
                    before["subject"]["powers"].get("PLOW", -2) + 3
                    if ident == "CEREMONIAL_BEAST"
                    else 1
                )
                s.patch(env, enemy={"hp": hp, "block": 0})
                uid = rebuilt_uid(env, before["subject"], hp)
                index = next(
                    i for i, c in enumerate(s.wire(env)["encounter"]) if c["uid"] == uid
                )
                actions = [
                    a
                    for a in env.legal_actions()
                    if a["action"] == "play_card" and a.get("target_index") == index
                ]
                if not actions:
                    raise RuntimeError("死亡／受伤夹具没有合法攻击")
                env.step(actions[0])
                if not env.in_combat:
                    break
                active_uid = active_subject(env, uid, ident, phase_events)
                if active_uid is None:
                    break
                uid = active_uid
                before = focused(env, uid)
                move = before["subject"]["move"]
            if move not in seen:
                seen.add(move)
                try:
                    measured = clean_action(env, uid)
                    measured.update(seed=seed, ascension=ascension, mode=mode)
                    clean.append(measured)
                except (ValueError, RuntimeError, StopIteration) as exc:
                    clean.append({"error": str(exc), "move": move})
            s.end_turn(env)
            after = focused(env, uid) if env.in_combat else None
            steps.append(
                {
                    "before": before,
                    "after": after,
                    "hp_loss": before["player_hp"] - after["player_hp"]
                    if after
                    else None,
                }
            )
        except (ValueError, RuntimeError, StopIteration) as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
    return {
        "kind": "engine_execution",
        "version": s.VERSION,
        "seed": seed,
        "ascension": ascension,
        "monsters": ident,
        "mode": mode,
        "opening": opening,
        "steps": steps,
        "clean_actions": clean,
        "setup_actions": setup_actions,
        "phase_events": phase_events,
        "error": error,
        "combat_ended": not env.in_combat,
    }


@lru_cache(maxsize=116)
def collect(ident: str) -> Record:
    graph = src.graph(ident)
    records = [probe(ident, a, 20) for a in range(11)]
    if any(n["type"] == "random" for n in graph["nodes"].values()):
        records.extend(
            probe(ident, a, seed) for a in (0, 9) for seed in (21, 22, 23, 24)
        )
    records.extend(
        probe(ident, a, 25, mode=mode)
        for a in range(11)
        for mode in ("low_hp", "damage")
    )
    extra_modes = {
        "QUEEN": "ally_death",
        "CORPSE_SLUG": "ally_death",
        "TERROR_EEL": "shriek",
        "BOWLBUG_ROCK": "blocked_attack",
        "TUNNELER": "shell_break",
        "AXEBOT": "stock",
        "LAGAVULIN_MATRIARCH": "wake",
        "SLUMBERING_BEETLE": "wake",
    }
    extra_mode = (
        "reattach"
        if ident.startswith("DECIMILLIPEDE_SEGMENT")
        else extra_modes.get(ident)
    )
    if extra_mode:
        records.extend(probe(ident, a, 26, mode=extra_mode) for a in range(11))
    declared = {key for key, n in graph["nodes"].items() if n["type"] == "move"}
    observed = {
        step["before"]["subject"]["move"] for r in records for step in r["steps"]
    }
    successful = []
    samples: dict[int, dict[str, Record]] = {a: {} for a in range(11)}
    checks = 0
    transition_checks = 0

    def next_moves(key: str) -> set[str]:
        node = graph["nodes"][key]
        if node["type"] == "move":
            return {key}
        return set().union(*(next_moves(b["target"]) for b in node["branches"]))

    for record in records:
        checks += 2
        assert record["version"] == s.VERSION and record["seed"] >= 20
        low, high = src.initial_hp_bounds(ident, record["ascension"])
        checks += 1
        assert low <= record["opening"]["subject"]["max_hp"] <= high, (
            ident,
            low,
            high,
            record["opening"],
        )
        for step in record["steps"]:
            checks += 1
            assert step["before"]["subject"]["kind"] == s.inventory_variants()[ident]
            before = step["before"]["subject"]
            after = step["after"]["subject"] if step["after"] else None
            if after is not None and not after["is_dead"]:
                allowed = next_moves(graph["nodes"][before["move"]]["next"])
                slumber_wake = (
                    ident == "SLUMBERING_BEETLE"
                    and before["move"] == "SNORE_MOVE"
                    and before["powers"].get("SLUMBER") == 1
                    and after["move"] == "ROLL_OUT_MOVE"
                )
                checks += 1
                transition_checks += 1
                assert after["move"] in allowed or slumber_wake, (
                    ident,
                    record["mode"],
                    before["move"],
                    after["move"],
                    allowed,
                )
        for action in record["clean_actions"]:
            if "error" in action:
                continue
            successful.append(action)
            move = action["before"]["subject"]["move"]
            samples[record["ascension"]].setdefault(move, action)
            for intent in action["before"]["subject"]["intents"]:
                if intent["kind"] == "Attack":
                    checks += 2
                    assert isinstance(intent["amount"], int)
                    assert intent.get("times", 1) >= 1
    return {
        "records": records,
        "samples": samples,
        "declared": sorted(declared),
        "observed": sorted(observed),
        "unexecuted": sorted(declared - observed),
        "unknown_observed": sorted(observed - declared),
        "errors": [
            {"mode": r["mode"], "ascension": r["ascension"], "reason": r["error"]}
            for r in records
            if r["error"]
        ],
        "transition_checks": transition_checks,
        "engine_checks": checks,
        "engine_passed": checks,
        "clean_action_count": len(successful),
    }
