"""从已保存的入场局面重打一整场老师战斗。用 python -m scripts.combat_decision_trace 运行。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import os
import random
from collections.abc import Sequence
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from statistics import mean
from typing import Any

ROOMS = {"monster": "普通战", "elite": "精英战", "boss": "首领战", "event": "事件战"}
SAMPLES = ("A_Ironclad_20_00", "A_Ironclad_22_08", "A_Ironclad_24_07")
TERMS = Path(__file__).resolve().parents[1] / "gamedb/v0.111.0/terms.json"
OVERRIDES = "c_puct=1.0,leaf_playouts=4"
SIMS = 1000
PROBE_LIMIT = 600
JsonObject = dict[str, Any]
ActionKey = tuple[Any, ...]


def configure() -> None:
    # 上游首次使用时缓存配置。只在独立进程入口调用，隔离继承的试验环境变量。
    for key in list(os.environ):
        if key.startswith(("STS2_RUNAI_", "STS2_ROLLOUT_", "STS2_MCTS_")):
            os.environ.pop(key)
    os.environ.update(STS2_RUNAI_HONEST="belief", STS2_RUNAI_MCTS_OVERRIDES=OVERRIDES,
                      RAYON_NUM_THREADS="1")


def read_entries(path: Path, keys: Sequence[str]) -> dict[str, tuple[JsonObject, str]]:
    found = {}
    paths = [path] if path.is_file() else sorted(path.glob("*/*/seed-*.jsonl"))
    for source in paths:
        with source.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                row = json.loads(line)
                if row["key"] in keys:
                    if row["key"] in found:
                        raise ValueError(f"入场编号重复：{row['key']}")
                    found[row["key"]] = (row, f"{source}:{line_no}")
    if missing := set(keys) - found.keys():
        raise ValueError(f"找不到入场局面：{sorted(missing)}")
    return found


def card_name(card: JsonObject) -> str:
    return card["name"] + ("+" if card.get("upgraded") else "")


class PublicView:
    """复用游戏牌面和意图渲染；原始状态只在进程内使用，不作为导出内容。"""

    def __init__(self) -> None:
        from sim.observation import ObservationBuilder

        self.builder = ObservationBuilder()
        db = json.loads(TERMS.read_text(encoding="utf-8"))
        self.terms = {(row["category"], row["id"]): row["zhs"] for row in db["terms"] if row["zhs"]}
        self.moves = {
            (group["zhs"], code): move["title_zhs"] or move["bestiary_zhs"]
            for group in db["move_map"] for move in group["moves"]
            for code in [move["engine_move"], move["state_id"], *move["engine_aliases"]]
        }

    def name(self, kind: str, ident: str) -> str:
        # 项目渲染器先做引擎别名归一；官方表有条目时用官方表。
        text = self.builder.text
        key = text._key(kind, ident)
        return self.terms.get((kind.removesuffix("s"), key)) or text.name(kind, ident)

    def snapshot(self, cs: Any, raw: JsonObject) -> JsonObject:
        view = self.builder._combat(cs)
        for relic, public in zip(raw["player"]["relics"], view["player"]["relics"], strict=True):
            if relic["id"] == "PENDULUM":
                # 摆动球确实显示计数。引擎省略零值；显示这里采用稳定的 0–2 进度。
                public["visible_count"] = relic.get("counter", 0)
        return view

    def event(self, raw: JsonObject, enemy_slots: dict[int, int]) -> JsonObject:
        """保留实战事件的结构化字段；引擎自由文本和实例编号不外传。"""
        event = {k: v for k, v in raw.items() if k not in {"text", "source"}}

        def creature(obj: JsonObject) -> JsonObject:
            if obj["kind"] == "player":
                return {"kind": "player", "name": "玩家"}
            if obj["kind"] == "monster":
                return {"kind": "monster", "name": self.name("monsters", obj["id"]),
                        "index": enemy_slots.get(obj["uid"])}
            return {"kind": obj["kind"], "name": "友方"}

        for key in ("dealer", "receiver", "monster", "creature", "applier"):
            if event.get(key):
                event[key] = creature(event[key])
        for key, kind in (("card", "cards"), ("power", "powers"), ("potion", "potions"),
                          ("relic", "relics"), ("orb", "orbs")):
            if isinstance(event.get(key), str):
                event[key] = self.name(kind, event[key])
        if "move_id" in event:
            event["move"] = self.moves.get((event["monster"]["name"], event.pop("move_id")))
        return event


def run_action(action: JsonObject) -> JsonObject:
    """统一老师给出的动作和战斗内动作（手牌／目标／选项编号保持原样）。"""
    match action["action"]:
        case "play_card":
            return {"action": "play", "card_index": action["hand_idx"], "target_index": action.get("target_index")}
        case "drink_potion":
            return {"action": "drink_potion", "slot": action["potion_slot"], "target_index": action.get("target_index")}
        case "combat_resolve_choice":
            opt = action["option"]
            return {"action": "choose", "selection": opt if isinstance(opt, list) else [] if opt is None else [opt]}
        case "end_turn":
            return action
        case _:
            raise ValueError(f"未识别的单人战斗动作：{action}")


def action_key(action: JsonObject) -> ActionKey:
    match action["action"]:
        case "play":
            return "play", action["card_index"], action.get("target_index")
        case "potion" | "drink_potion":
            return "potion", action["slot"], action.get("target_index")
        case "choose":
            return "choose", tuple(action.get("selection", [action["index"]] if "index" in action else []))
        case "end_turn":
            return ("end_turn",)
        case _:
            raise ValueError(f"未识别的搜索动作：{action}")


def enemy_name(enemy: JsonObject, multiple: bool) -> str:
    return f"{enemy['name']}〔{enemy['index'] + 1}〕" if multiple else enemy["name"]


def label(action: JsonObject, view: JsonObject, aliases: list[int]) -> str:
    key = action_key(action)
    if key[0] == "end_turn":
        return "结束回合"
    if key[0] == "choose":
        opts = view["pending_choice"]["options"]
        return "选 " + "、".join(f"{card_name(opts[i])}〔选项{i + 1}〕" for i in key[1]) if key[1] else "跳过选择"
    if key[0] == "play":
        indexes = sorted([key[1], *aliases])
        name = "打 " + card_name(view["hand"][key[1]]) + "〔手" + "/".join(str(i + 1) for i in indexes) + "〕"
    else:
        potion = next(p for p in view["player"]["potions"] if p["slot"] == key[1])
        name = f"用 {potion['name']}〔药{key[1] + 1}〕"
    if key[2] is not None:
        name += " → " + enemy_name(view["enemies"][key[2]], len(view["enemies"]) > 1)
    return name


def play_identity(action: JsonObject, raw: JsonObject) -> ActionKey | None:
    key = action_key(action)
    if key[0] != "play":
        return None
    c = raw["deck"]["hand"][key[1]]
    return tuple(c.get(k) for k in ("id", "upgraded", "base_cost", "cost_mods", "affliction")) + (key[2],)


def candidates(record: JsonObject, legal: list[JsonObject], raw: JsonObject, view: JsonObject) -> list[JsonObject]:
    search = record.get("combat_search") or {}
    roots: list[JsonObject] = [
        {**row, "in_search_output": True, "alias_hand_indices": []} for row in search.get("actions", [])
    ]
    emitted = {action_key(row["action"]): row for row in roots}
    chosen = action_key(run_action(record["action"]))
    for action in legal:
        key = action_key(action)
        if key in emitted:
            continue
        identity = play_identity(action, raw)
        matches = [row for row in roots if identity is not None and play_identity(row["action"], raw) == identity]
        if len(matches) == 1:
            matches[0]["alias_hand_indices"].append(key[1])
        else:
            roots.append({"action": action, "visits": 0, "in_search_output": False, "alias_hand_indices": []})
    for row in roots:
        row["label"] = label(row["action"], view, row["alias_hand_indices"])
        key = action_key(row["action"])
        row["chosen"] = key == chosen or (
            key[0] == chosen[0] == "play" and key[2] == chosen[2] and chosen[1] in row["alias_hand_indices"]
        )
        if not row["visits"]:
            for field in ("q", "mean_final_hp", "p_win", "p_tie", "p_loss"):
                row[field] = None
    if sum(row["chosen"] for row in roots) != 1:
        raise RuntimeError(f"出招与候选对不上：{record['action']}")
    return sorted(roots, key=lambda r: (not r["chosen"], r["q"] is None, -(r["q"] or 0), -r["visits"]))


def approx_rounds(cs: Any, action: JsonObject, turn: int, seeds: list[int]) -> JsonObject:
    """先从可见信息抽一个可能世界，再强制出招，之后只用推演网络。"""
    s: Any = import_module("sts2_rs")
    end_rounds = []
    for seed in seeds:
        branch = cs.belief_view(seed)
        branch.apply(action)
        result = s.playout(branch, policy="net", seed=seed ^ 0xABC95, max_steps=PROBE_LIMIT)
        if result["steps"] < PROBE_LIMIT or result["won"] or result["hp"] <= 0:
            end_rounds.append(result["round"] - turn)
    return {"samples": len(seeds), "resolved": len(end_rounds),
            "mean_rounds_left": mean(end_rounds) if end_rounds else None}


def compare(rows: list[JsonObject]) -> JsonObject:
    pick = rows[0]
    total = sum(r["visits"] for r in rows)
    share = pick["visits"] / total if total else None
    runner = next((row for row in rows[1:] if row["q"] is not None), None)
    gap = pick["q"] - runner["q"] if runner is not None and pick["q"] is not None else None
    if gap is None:
        verdict = "只有一个合法动作" if len(rows) == 1 else "无可比分数"
    elif abs(gap) <= 0.02:
        verdict = "比分接近"
    elif gap > 0.02 and share is not None and share >= 0.5:
        verdict = "数据明显偏向所选"
    elif gap < 0:
        verdict = "所选分数较低"
    else:
        verdict = "所选领先，访问未过半"
    return {"alternative_label": runner["label"] if runner else None, "q_gap": gap,
            "visit_share": share, "verdict": verdict}


def hp_loss(events: list[JsonObject]) -> int:
    return sum(max(0, event["hp_before"] - max(0, event["hp_after"])) for event in events
               if event["kind"] == "damage" and event["receiver"]["kind"] == "player")


def trace(row: JsonObject, source: str, search_seed: int, probe_samples: int) -> JsonObject:
    from sim.env import CombatTeacher

    s: Any = import_module("sts2_rs")
    if row.get("pending_choice_turn1"):
        raise ValueError("这份入场记录含开局选择；序列化状态无法完整恢复该选择前的现场")
    rm = s.RunManager(seed=int(row["rm"]["seed"]), character=row["character"],
                      ascension_level=int(row["rm"]["ascension"]), game_version=row["rm"]["game_version"])
    rm.debug_enter_combat(s.state_from_dict(row["state"]), row["room_type"] if row["room_type"] != "event" else "monster")
    rm.set_record_combat_log(True)
    # 与独立重打脚本一样直接复用老师的底层代理，无需战略环境或模型。
    agent = CombatTeacher(seed=search_seed, sims=SIMS, boss_sims=SIMS).agent
    public = PublicView()
    steps = []
    log_offset = 0
    extra = 0
    probes = random.Random(search_seed)
    while rm.phase() == "combat" and not rm.is_over():
        if len(steps) >= 3000:
            raise RuntimeError("3000 步内未结束战斗")
        cs = rm.combat_state()
        raw = s.state_to_dict(cs)
        view = public.snapshot(cs, raw)
        legal = [run_action(action) for action in rm.available_actions()]
        # 只有老师这次调用会推进实战；补测用战前副本，绝不反馈给老师。
        record = agent.step(rm)
        if not record:
            raise RuntimeError("战斗尚未结束，老师未给动作")
        rows = candidates(record, legal, raw, view)
        seeds = [probes.getrandbits(64) for _ in range(probe_samples)]
        if seeds:
            for candidate in rows:
                candidate["round_probe"] = approx_rounds(cs, candidate["action"], view["turn"], seeds)
        post_cs = rm.combat_state()
        if post_cs is None or rm.combat_log_dropped():
            raise RuntimeError("战后状态或事件有缺失，不能生成完整记录")
        post_raw = s.state_to_dict(post_cs)
        post = public.snapshot(post_cs, post_raw)
        slots = {enemy["uid"]: i for board in (raw, post_raw) for i, enemy in enumerate(board["encounter"])
                 if "uid" in enemy}
        log = rm.combat_log()
        events = [public.event(event, slots) for event in log[log_offset:]]
        log_offset = len(log)
        lost = hp_loss(events)
        hp_before, hp_after = view["player"]["hp"], max(0, post["player"]["hp"])
        simulations = sum(item["visits"] for item in rows)
        steps.append({
            "step": len(steps) + 1, "extra_turn_in_round": extra,
            "visible_before": view, "candidates": rows, "chosen_action": record["action"],
            "root_visits": simulations, "comparison": compare(rows),
            "actual_after": {"events": events, "visible": post, "phase": post_raw["phase"],
                             "hp_before": hp_before, "hp_after": hp_after, "hp_lost": lost,
                             "hp_recovered": hp_after - hp_before + lost},
        })
        if post["turn"] != view["turn"]:
            extra = 0
        elif (record["action"]["action"] == "end_turn" and post_raw["phase"] == "PlayerPlayPhase"
              and not post_cs.pending_choice()):
            extra += 1
    if not steps or steps[-1]["actual_after"]["phase"] not in {"Victory", "Defeat"}:
        raise RuntimeError("未得到战斗终局")
    first = steps[0]["visible_before"]
    last = steps[-1]["actual_after"]
    return {
        "schema_version": 1, "entry_key": row["key"], "entry_source": source, "run_seed": row["seed"],
        "character": first["player"]["name"], "ascension": row["rm"]["ascension"], "floor": row["floor"],
        "act": row["act"], "room_type": ROOMS[row["room_type"]],
        "encounter": public.name("encounters", row["encounter"]), "game_version": row["rm"]["game_version"],
        "deck": public.builder._deck([{**c, "upgraded": bool(c.get("upgrades"))} for c in row["spec"]["deck"]]),
        "search": {"mode": "beliefdraw", "seed": search_seed, "simulations_budget": SIMS,
                   "c_puct": 1.0, "leaf_playouts": 4, "potions_allowed": True,
                   "round_probe_samples_per_action": probe_samples, "round_probe_max_steps": PROBE_LIMIT,
                   "round_probe_method": "belief_view → 强制出招 → 内置推演网络，后续不搜索；终局回合号减当前回合号",
                   "display_order": "实选在首行；其余按原始平均分降序、同分按访问次数降序；无分排末"},
        "steps": steps,
        "result": {"won": last["phase"] == "Victory", "final_round": last["visible"]["turn"],
                   "player_turns": len({(d["visible_before"]["turn"], d["extra_turn_in_round"]) for d in steps}),
                   "final_hp": last["hp_after"],
                   "hp_lost": sum(d["actual_after"]["hp_lost"] for d in steps),
                   "hp_recovered": sum(d["actual_after"]["hp_recovered"] for d in steps)},
    }


def validate_log(data: JsonObject) -> None:
    """最小端到端检查：动作覆盖、样本守恒、实战状态衔接与血量对账。"""
    steps = data["steps"]
    for step in steps:
        before, after = step["visible_before"], step["actual_after"]
        assert step["candidates"][0]["chosen"]
        assert 0 <= step["root_visits"] <= SIMS
        assert all(row["visits"] == row.get("wins", 0) + row.get("losses", 0) + row.get("ties", 0)
                   and row.get("hp_n", 0) <= row["visits"] for row in step["candidates"])
        assert after["hp_recovered"] >= 0, (step["step"], after)
        for view in (before, after["visible"]):
            assert all(set(group) == {"name", "upgraded", "count"} for group in view["draw_pile"])
            assert view["draw_pile"] == sorted(view["draw_pile"], key=lambda c: (c["name"], c["upgraded"]))
    for a, b in pairwise(steps):
        assert a["actual_after"]["visible"] == b["visible_before"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="*", help="入场编号；省略时重打三场示例")
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_DECISION_TRACE_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'), help="入场目录或单份 JSONL")
    parser.add_argument("--output", type=Path, default=release_path('COMBAT_DECISION_TRACE_DATA_COMBAT_PRIOR_DECISION_TRACE', 'data/combat_prior/decision_trace'))
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--probe-samples", type=int, default=32, help="每候选另做多少次不参与选招的推演；0 关闭")
    args = parser.parse_args()
    if args.probe_samples < 0:
        parser.error("补测次数不能为负")
    keys = args.keys or list(SAMPLES)
    configure()
    entries = read_entries(args.entries, keys)
    args.output.mkdir(parents=True, exist_ok=True)
    for key in keys:
        print(f"重打 {key}", flush=True)
        row, source = entries[key]
        data = trace(row, source, args.search_seed, args.probe_samples)
        validate_log(data)
        (args.output / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
        print(f"{key}：{len(data['steps'])} 步；{data['result']}", flush=True)


if __name__ == "__main__":
    main()
