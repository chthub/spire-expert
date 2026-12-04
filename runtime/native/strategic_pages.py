"""用已有紧凑战略页渲染原生公开轨迹；保留失败及原生候选引用。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

W = Path(__file__).resolve().parents[1]
S = W.parent / "native-strategy"
sys.path[:0] = [str(S), str(W / "out/combat-runtime/python")]
from sim.actions import ActionMenu, parse_decision
from sim.compact_battle import BattleSummary
from sim.render import format_text
from sim.strategic_auto import automatic_transition_result
from sim.native_checkpoint import with_public_second_boss
from sim.native_strategic import NativeStrategicAdapter

BASE = Path(
    os.environ.get("AD_STRATEGIC_BASE", str(W / "out/strategic-pages/revision3"))
)
LOCAL = Path(
    os.environ.get("AD_STRATEGIC_RENDER_LOCAL", "local/local-strategic-render")
)
ADAPTER = None


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def artifact_hash():
    files = [
        Path(__file__),
        S / "sim/native_strategic.py",
        S / "sim/descriptions.py",
        S / "sim/strategic_auto.py",
        S / "sim/compact_flight_routes.py",
        S / "sim/reward_menu.py",
        S / "sim/compact_view.py",
        S / "sim/compact_battle.py",
        S / "sim/native_action_plan.py",
        S / "sim/native_targets.py",
        S / "sim/native_checkpoint.py",
        S / "sim/textfmt.py",
        S / "sim/actions.py",
    ]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def public_battles(raw, rows, result):
    events = defaultdict(list)
    for row in rows:
        for event in row["public_details"].get("hp_events_since_previous_page", []):
            events[event["entry"]].append(event)
    terminal = raw / "terminal-public.json"
    if terminal.exists():
        for event in json.loads(terminal.read_text()).get(
            "hp_events_since_previous_page", []
        ):
            events[event["entry"]].append(event)
    records = [json.loads(line) for line in (raw / "battles.jsonl").open()]
    entries = {r["index"]: r for r in records if r["kind"] == "entry"}
    outcomes = {r["index"]: r for r in records if r["kind"] == "outcome"}
    monsters = {}
    for entry in entries.values():
        floor = 0
        for act in entry.get("history", []):
            for history in act:
                floor += 1
                for room in history.get("rooms", []):
                    if room.get("monster_ids"):
                        monsters[
                            (floor, room.get("model_id", "").rsplit(".", 1)[-1])
                        ] = tuple(x.rsplit(".", 1)[-1] for x in room["monster_ids"])
    public, summaries = [], {}
    for index, entry in entries.items():
        out = outcomes.get(index)
        hp_events = events[index]
        loss = sum(max(0, e["hp_before"] - e["hp_after"]) for e in hp_events)
        # 事件流末尾若高于实际战后生命，说明存在漏记，留空而不拿净差替代。
        if out and (
            (hp_events and hp_events[-1]["hp_after"] > out["hp"])
            or (not hp_events and out["hp"] < entry["hp"])
        ):
            loss = None
        names = monsters.get((entry["floor"], entry["encounter"]), ())
        count = result.get("active_potions", {}).get(str(index), 0)
        summary = BattleSummary(
            names,
            out.get("rounds") if out else None,
            loss,
            (),
            entry["encounter"],
            count,
        )
        summaries[(entry["act"], entry["floor"])] = summary
        visible = {
            k: entry[k]
            for k in (
                "index",
                "character",
                "act",
                "floor",
                "room",
                "encounter",
                "parent_event",
                "hp",
                "max_hp",
            )
        }
        player = json.loads(entry["player_snapshot"])
        allowed = (
            "character_id",
            "current_hp",
            "max_hp",
            "gold",
            "max_energy",
            "max_potion_slot_count",
            "base_orb_slot_count",
        )
        visible["player"] = {k: player[k] for k in allowed if k in player}
        visible["player"]["deck"] = [
            {
                k: c[k]
                for k in ("id", "current_upgrade_level", "floor_added_to_deck")
                if k in c
            }
            for c in player["deck"]
        ]
        visible["player"]["relics"] = [
            {"id": r["id"]} for r in player.get("relics", [])
        ]
        visible["player"]["potions"] = [
            {k: p[k] for k in ("id", "slot_index") if k in p}
            for p in player.get("potions", [])
        ]
        visible["outcome"] = (
            {k: out[k] for k in ("won", "timed_out", "hp", "max_hp", "rounds")}
            if out
            else None
        )
        visible["hp_lost"] = loss
        visible["active_potions"] = count
        visible["enemy_ids"] = names
        visible["enemy_source"] = (
            "observed_room_history" if names else "public_encounter_name"
        )
        public.append(visible)
    return public, summaries


def render_game(job):
    global ADAPTER
    key, version = job
    raw = BASE / "raw" / key
    final = BASE / "rendered" / key
    if (final / "audit.json").exists():
        cached = json.loads((final / "audit.json").read_text())
        if cached.get("renderer_sha256") == version:
            return cached
    if ADAPTER is None:
        ADAPTER = NativeStrategicAdapter(
            W / "out/game/res/localization/zhs",
            vocabulary=tuple(
                (W / "upstream/game-v0.111.0/engine/catalog/vocab.txt")
                .read_text()
                .splitlines()
            ),
        )
    local = LOCAL / version[:10] / key
    local.mkdir(parents=True, exist_ok=True)
    result = json.loads((raw / "result.json").read_text())
    with gzip.open(raw / "decisions.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    checkpoints_file = raw / "pre-room-checkpoints.jsonl.gz"
    if checkpoints_file.exists():
        with gzip.open(checkpoints_file, "rt") as f:
            checkpoints = {c["before_step"]: c for c in map(json.loads, f)}
        rows = [
            with_public_second_boss(
                row, checkpoints.get(row.get("pre_room_checkpoint_step"))
            )
            for row in rows
        ]
    battles, summaries = public_battles(raw, rows, result)
    store(local / "battles-public.json", battles)
    counts, rendered, mapped, failures = Counter(), Counter(), Counter(), Counter()
    candidate_counts, candidate_mapped = Counter(), Counter()
    visits, history = set(), []
    last_room = None
    act = None
    examples = defaultdict(list)
    merged_shop_selection = set()
    with gzip.open(local / "pages.jsonl.gz", "wt", encoding="utf-8") as output:
        for ordinal, row in enumerate(rows):
            category = row["decision"]
            if category == "EVENT" and row["public_details"].get("context") == "NEOW":
                category = "ANCIENT"
            frame = {
                "key": key,
                "ordinal": ordinal,
                "step": row["step"],
                "source_schema": row["schema"],
                "actor": "AlphaDefect",
                "native_floor": row["state"]["run"]["floor"],
                "native_action": row["action"],
                "native_choices": row["state"]["choices"],
                "probabilities": row["probabilities"],
                "value": row["value"],
            }
            if row["map"]["act"] != act:
                act = row["map"]["act"]
                visits, history = set(), []
                last_room = None
            native_coord = row["state"]["run"].get("coord")
            coord = tuple(reversed(native_coord)) if native_coord else None
            if coord is not None:
                kind = next(p[2] for p in row["map"]["nodes"] if (p[1], p[0]) == coord)
                kind = {"Merchant": "Shop"}.get(kind, kind)
                resolved = {
                    "Monster": "monster",
                    "Elite": "monster",
                    "Boss": "monster",
                    "Merchant": "shop",
                    "Event": "event",
                    "Treasure": "treasure",
                }.get(row["state"]["run"].get("room"))
                if last_room is not None and last_room[0] != coord:
                    history.append(last_room)
                last_room = (coord, kind, resolved)
            summary = summaries.get((act, row["state"]["run"]["floor"]))
            try:
                page = ADAPTER.render(
                    row, visited=visits, history=history, battle=summary
                )
                category = page.category
                menu = ActionMenu(
                    row["decision"].lower(),
                    page.actions,
                    page.compact,
                    page.labels,
                    map_layout="compact",
                )
                bindings = []
                for i, action in enumerate(page.actions):
                    decision = parse_decision(
                        json.dumps({"动作": i + 1}, ensure_ascii=False), menu
                    )
                    assert decision.number == i + 1
                    assert 0 <= page.native_indices[i] < len(row["probabilities"])
                    issue = (
                        action.get("reason")
                        if action["action"] == "native_unmapped"
                        else None
                    )
                    if (
                        action["action"] == "shop_remove_card"
                        and action.get("deck_idx") is None
                    ):
                        issue = "原生先买移除服务、再选牌；我方动作合并付款与目标"
                    bindings.append(
                        {
                            "number": i + 1,
                            "text": page.labels[i],
                            "action": action,
                            "native_index": page.native_indices[i],
                            "native_indices": list(page.native_groups[i]),
                            "target_deck_indices": list(page.target_deck_indices[i]),
                            "native_probability": sum(
                                row["probabilities"][n] for n in page.native_groups[i]
                            ),
                            "probability_kind": "原生选择组概率；同组目标共享，不能相加",
                            "mapped": issue is None,
                            "reason": issue,
                        }
                    )
                selected = [b for b in bindings if row["action"] in b["native_indices"]]
                chosen = selected[0]
                if selected and all(
                    b["action"]["action"] in {"shop_remove_card", "compact_smith"}
                    for b in selected
                ):
                    if ordinal + 1 == len(rows):
                        raise ValueError("购买移除服务后缺少真实后续页")
                    following = rows[ordinal + 1]
                    native_pick = following["state"]["choices"][following["action"]]
                    if native_pick[0] in {"leave", "cancel"}:
                        chosen = None
                        frame["query_only"] = True
                    elif native_pick[0] == "select":
                        root = following["public_details"]["choices"][
                            following["action"]
                        ]["deck_index"]
                        chosen = next(
                            b for b in selected if root in b["target_deck_indices"]
                        )
                        targets = {
                            detail.get("deck_index"): probability
                            for detail, probability in zip(
                                following["public_details"]["choices"],
                                following["probabilities"],
                                strict=True,
                            )
                            if detail.get("deck_index") is not None
                        }
                        for binding in selected:
                            binding["conditional_probability"] = sum(
                                targets.get(root, 0)
                                for root in binding["target_deck_indices"]
                            )
                            binding["joint_probability"] = (
                                binding["native_probability"]
                                * binding["conditional_probability"]
                            )
                    else:
                        raise ValueError("购买移除服务后没有进入真实选牌页")
                    merged_shop_selection.add(ordinal + 1)
                    frame["native_continuation_step"] = following["step"]
                if ordinal in merged_shop_selection:
                    frame["merged_into_previous"] = True
                frame.update(
                    rendered=True,
                    category=category,
                    snapshot=page.compact,
                    text=page.text,
                    actions=bindings,
                    selected=chosen,
                    mapped=chosen is None or chosen["mapped"],
                    notes=page.notes,
                )
                frame["automatic"] = bool(row.get("automatic", False))
                frame["decision_input"] = not frame["automatic"]
                if frame["automatic"]:
                    result = automatic_transition_result(row["state"]["run"], row["execution_result"])
                    frame["diagnostic_snapshot"] = frame["snapshot"]
                    frame["snapshot"] = result
                    frame["text"] = format_text(result)
                rendered[category] += 1
                mapped[category] += chosen is None or chosen["mapped"]
                candidate_mapped[category] += len(
                    {
                        native
                        for b in bindings
                        if b["mapped"]
                        for native in b["native_indices"]
                    }
                )
                if chosen is not None and not chosen["mapped"]:
                    failures["映射:" + chosen["reason"]] += 1
                if len(examples[category]) < 3:
                    examples[category].append(frame)
            except Exception as exc:  # noqa: BLE001 -- 每帧错误分类保留，不冒充成功。
                reason = str(exc)
                frame.update(
                    rendered=False, mapped=False, category=category, reason=reason
                )
                failures["渲染:" + reason] += 1
            counts[category] += 1
            candidate_counts[category] += len(row["probabilities"])
            output.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n")
            if coord is not None:
                visits.add(coord)
    # 每类样例只是候选；全库样例汇总阶段再挑固定种子。
    store(local / "examples.json", dict(examples))
    audit = {
        "key": key,
        "renderer_sha256": version,
        "decisions": len(rows),
        "counts": dict(counts),
        "rendered": dict(rendered),
        "mapped": dict(mapped),
        "candidates": dict(candidate_counts),
        "candidate_mapped": dict(candidate_mapped),
        "failures": dict(failures),
        "result": result,
        "battles": len(battles),
    }
    store(local / "audit.json", audit)
    final.mkdir(parents=True, exist_ok=True)
    for path in local.iterdir():
        temporary = final / (path.name + ".tmp")
        shutil.copyfile(path, temporary)
        temporary.replace(final / path.name)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        choices=("source150", "low300", "production60", "custom", "smoke"),
        required=True,
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    assert 1 <= args.workers <= 48
    jobs = json.loads((BASE / f"{args.panel}-panel.json").read_text())
    if args.limit:
        jobs = jobs[: args.limit]
    version = artifact_hash()
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        audits = []
        for n, audit in enumerate(
            pool.map(render_game, [(j["key"], version) for j in jobs]), 1
        ):
            audits.append(audit)
            print(
                json.dumps(
                    {
                        "rendered_games": n,
                        "planned": len(jobs),
                        "last": audit["key"],
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    store(
        BASE / f"{args.panel}-render-audit.json",
        {
            "renderer_sha256": version,
            "seconds": time.monotonic() - started,
            "games": audits,
        },
    )


if __name__ == "__main__":
    main()
