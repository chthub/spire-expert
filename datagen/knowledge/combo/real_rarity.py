"""实战题的身份可用范围及已有合法轨迹核查；不构造牌或修改资源。"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datagen.knowledge.combo import real
from datagen.knowledge.combo.turn_support import ROOT, canonical, database

Record = dict[str, Any]
QUEST_IDS = {"BYRDONIS_EGG", "DOWSING", "LANTERN_KEY", "SPOILS_MAP"}


def hand_ids(snapshot: Record) -> list[str]:
    """保留真实手牌顺序和重复身份；不把牌组/其他牌堆并入。"""
    return [canonical(c["id"]) for c in snapshot["wire"]["deck"]["hand"]]


def early_quest_snapshot(output_dir: Path, runs: list[Record]) -> Record:
    """正常重放31300局至第23步，观测鸟蛋在手的真实早期帧；不改变任何资源。"""
    path = output_dir / "real_early_quest_cache.json"
    run = next(r for r in runs if r["metadata"]["seed"] == 31300)
    if path.exists():
        snapshot = json.loads(path.read_text())["snapshots"][0]
    else:
        m = run["metadata"]
        env = real.SpireEnv().reset(
            31300,
            character="Regent",
            game_version=real.GAME_VERSION,
            mode=m.get("mode", "parity"),
        )
        for action in m["action_prefix"][:23]:
            if action not in env.legal_actions():
                raise ValueError("早期任务牌来源前缀不合法")
            env.step(action)
        assert env.rm is not None
        state = env.combat_state()
        wire = real.engine.state_to_dict(state)
        observation = real.ObservationBuilder()
        public = observation.observe_combat(state)
        deck = real._cards(
            env.rm.master_deck_detailed(), env.rm.master_deck_enchantments()
        )
        public["完整牌组"] = observation._translate({"deck": observation._deck(deck)})[
            "牌组"
        ]
        snapshot = {
            "wire": wire,
            "public": public,
            "metadata": {
                **run["snapshots"][0]["metadata"],
                "action_prefix": m["action_prefix"][:23],
                "act": env.rm.act_index,
                "floor": env.floor,
                "turn": wire["turn"],
                "deck_size": len(env.rm.master_deck()),
                "relic_count": len(env.rm.relics()),
                "combat_entry": True,
                "combat_actions": 0,
                "observed_at": datetime.now(UTC).isoformat(),
                "scale_exception": "early_quest",
                "private_snapshot": path.name,
                "scale_exception_reason": "真实早期任务牌在手；仅本题豁免典型牌组/遗物规模门槛",
            },
        }
        if "BYRDONIS_EGG" not in hand_ids(snapshot):
            raise ValueError("早期真实帧没有任务牌")
        path.write_text(
            json.dumps({"metadata": m, "snapshots": [snapshot]}, ensure_ascii=False)
            + "\n"
        )
        path.chmod(0o600)
    if not any(
        s["metadata"].get("scale_exception") == "early_quest" for s in run["snapshots"]
    ):
        run["snapshots"].append(snapshot)
    return snapshot


def attach_hands(rows: list[Record], runs: list[Record]) -> None:
    index = {
        (r["metadata"]["seed"], len(s["metadata"]["action_prefix"])): hand_ids(s)
        for r in runs
        for s in r["snapshots"]
    }
    for row in rows:
        m = row["metadata"]
        m["hand_card_ids"] = index[m["seed"], len(m["action_prefix"])]


def availability(selected: list[Record]) -> Record:
    """复用单卡原生审计；排除仅已知牌序通过的形态，绝不据此声称整手完备。"""
    path = real.OUTPUT_DIR / "turns_support.json"
    report = json.loads(path.read_text())
    if report["build_info"] != real.engine.build_info():
        raise ValueError("共享单卡审计与当前引擎构建不一致")
    variants: dict[str, list[Record]] = {}
    for variant in report["variants"]:
        variants.setdefault(variant["card_id"], []).append(variant)
    observed = {
        k for row in selected for k in row["metadata"]["engine_result"]["card_ids"]
    }
    context_rows = {
        k: row["id"] for row in selected for k in row["metadata"]["hand_card_ids"]
    }
    roles, unavailable, restrictions, context_only = {}, {}, {}, {}
    for id_ in database():
        probes = variants.get(id_, [])
        passed = [
            v
            for v in probes
            if v["supported"]
            and v.get("role", "playable") == "playable"
            and "unplayable" not in v.get("native_card", {}).get("flags", [])
            and not v["source"].get("draw")
            and not v["source"].get("hidden_order_read")
            # 外层源码可通过helper抽牌；还须核对已留原生执行证据，不能只看正则标记。
            and any(
                len(e["deck"].get("draw_pile", [])) >= len(v["probe_layout"]["draw"])
                for e in v.get("execution", [])
            )
        ]
        inert = [
            v
            for v in probes
            if v.get("native_card")
            and "unplayable" in v["native_card"].get("flags", [])
            and (
                (
                    v["supported"]
                    and v.get("role") == "inert"
                    and v.get("inert_evidence", {}).get("complete")
                )
                or v.get("reason")
                in {"not_playable_in_probe", "missing_production_source"}
            )
        ]
        if id_ in observed or passed:
            roles[id_] = "playable"
            restrictions[id_] = (
                "至少一种确定执行形态已核对；数值题另验基础公式和trace，整手题逐局要求global_complete"
            )
        elif inert:
            roles[id_] = "inert"
            restrictions[id_] = (
                "原生已核对不可主动打出；仅作手牌占位、可见计数或合法弃牌/消耗目标，仍保留被动限制"
            )
        elif id_ in context_rows:
            roles[id_] = "inert"
            restrictions[id_] = (
                "真实题干手牌已核对；仅作本题不执行的占位/计数/选择对象，未取得不读取未知牌序且无随机分支的主动执行证据"
            )
            context_only[id_] = context_rows[id_]
        elif any(v["supported"] for v in probes):
            unavailable[id_] = "抽牌或取牌的无未知信息执行形态尚未核对"
        else:
            reasons = {v.get("reason", "") for v in probes}
            if any(str(r).startswith("unknown card id") for r in reasons):
                reason = "当前引擎未绑定身份"
            elif "重排后原生牌字段改变" in reasons:
                reason = "原生实例字段往返未通过"
            elif (
                "random_production_branch" in reasons or "runtime_randomness" in reasons
            ):
                reason = "存在未核对的随机执行分支"
            elif "missing_production_source" in reasons:
                reason = "缺少已核对的生产执行路径"
            elif "not_playable_in_probe" in reasons:
                reason = "原生审计未取得可执行或明确占位形态"
            else:
                reason = "尚无通过本层限制的原生形态证据"
            unavailable[id_] = reason
    return {
        "usable_card_ids": sorted(roles),
        "unavailable_reasons": unavailable,
        "roles": roles,
        "restrictions": restrictions,
        "context_only_evidence": context_only,
        "role_meaning": {
            "playable": "本层已核对至少一个主动执行形态",
            "inert": "仅有不可主动打出或本题不执行的占位/选择形态；不表示游戏中永远不能打",
        },
        "evidence": {
            "path": str(path.resolve().relative_to(ROOT)),
            "build_info": report["build_info"],
            "audit_code_sha256": report["audit_code_sha256"],
        },
        "scope": "按身份分区，可用含确定执行和不可出牌的题意占位；不等于所有局面均可完整求回合最大值",
    }


def _trajectory(path_string: str) -> Record:
    path = Path(path_string)
    run = json.loads(path.read_text())
    m = run["metadata"]
    env = real.SpireEnv().reset(
        m["seed"],
        character=m["character"],
        game_version=real.GAME_VERSION,
        mode=m.get("mode", "parity"),
    )
    hands, masters, events = Counter(), set(), set()
    combat_frames, scale_frames, quest_frames = 0, 0, []
    assert env.rm is not None
    for index in range(len(m["action_prefix"]) + 1):
        for name in env.rm.master_deck():
            masters.add(
                canonical(
                    re.sub(r"(?<!^)(?=[A-Z])", "_", name.split("+", 1)[0]).upper()
                )
            )
        if env.phase == "event" and (event := env.rm.current_event_name()):
            events.add(event)
        if env.in_combat:
            state = env.combat_state()
            wire = real.engine.state_to_dict(state)
            ids = [canonical(c["id"]) for c in wire["deck"]["hand"]]
            hands.update(ids)
            combat_frames += 1
            scale_frames += int(
                20 <= len(env.rm.master_deck()) <= 40
                and 5 <= len(env.rm.relics()) <= 20
            )
            if QUEST_IDS.intersection(ids):
                quest_frames.append(
                    {
                        "prefix_length": index,
                        "floor": env.floor,
                        "hand_card_ids": ids,
                        "deck_size": len(env.rm.master_deck()),
                        "relic_count": len(env.rm.relics()),
                        "qualified": 20 <= len(env.rm.master_deck()) <= 40
                        and 5 <= len(env.rm.relics()) <= 20,
                    }
                )
        if index == len(m["action_prefix"]):
            break
        action = m["action_prefix"][index]
        if action not in env.legal_actions():
            raise ValueError(f"真实轨迹不合法：{path.name}/{index}")
        env.step(action)
    return {
        "private_path": path.name,
        "seed": m["seed"],
        "split": m["split"],
        "character": m["character"],
        "legal_actions_replayed": len(m["action_prefix"]),
        "combat_frames": combat_frames,
        "scale_frames": scale_frames,
        "hand_card_ids": sorted(hands),
        "master_card_ids": sorted(masters),
        "events": sorted(events),
        "quest_frames": quest_frames,
        "master_quest_ids": sorted(masters & QUEST_IDS),
    }


def trajectory_audit(output_dir: Path) -> Record:
    """仅重放缓存的既有合法动作，不调用Teacher，不继续随机采样。"""
    path = output_dir / "real_rarity_trajectory.json"
    if path.exists():
        report = json.loads(path.read_text())
        if (
            report.get("revision") == 2
            and report["build_info"] == real.engine.build_info()
            and report["runs"] == 48
        ):
            report["quest_sample_reason"] = (
                "15个任务牌手牌帧均不达典型规模；本批允许其中1道真实早期任务牌整手题作为明确例外，不添加牌或资源"
            )
            report["scale_rule"] = (
                "quest_qualified_hand_frames仅按典型20—40牌、5—20遗物计数；早期任务牌例外单独登记"
            )
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            return report
    paths = sorted((output_dir / "real_private").glob("*.json"))
    with ProcessPoolExecutor(max_workers=real.WORKERS) as pool:
        records = list(pool.map(_trajectory, map(str, paths)))
    report = {
        "revision": 2,
        "build_info": real.engine.build_info(),
        "runs": len(records),
        "records": records,
        "legal_actions_replayed": sum(r["legal_actions_replayed"] for r in records),
        "combat_frames": sum(r["combat_frames"] for r in records),
        "scale_frames": sum(r["scale_frames"] for r in records),
        "quest_hand_frames": sum(len(r["quest_frames"]) for r in records),
        "quest_qualified_hand_frames": sum(
            f["qualified"] for r in records for f in r["quest_frames"]
        ),
        "quest_sample_reason": "15个任务牌手牌帧均不达典型规模；本批允许其中1道真实早期任务牌整手题作为明确例外，不添加牌或资源",
        "scale_rule": "quest_qualified_hand_frames仅按典型20—40牌、5—20遗物计数；早期任务牌例外单独登记",
        "master_quest_ids": sorted({k for r in records for k in r["master_quest_ids"]}),
        "scope": "检查48局完整已保存动作前缀的每一帧与主牌组；没有运行新Teacher或构造牌/资源",
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
