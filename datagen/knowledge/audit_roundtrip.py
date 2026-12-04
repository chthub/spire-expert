"""状态重建失真审计：原生建局 vs state_to_dict→state_from_dict 重建后的行为差分。

对每个场景（卡牌、遗物、药水、敌人×进阶），先原生建局（``build_scenario_state``，v0.111.0），
用确定性策略推进：每回合依次打出第一张可打出的牌（最多4张，待选项取第一个非空选择）、可用药水在第1回合先喝，
然后结束回合，共3个玩家回合。另在若干检查点（开局、第1回合出牌后、第1次结束回合后）把当时状态往返重建，
用完全相同的后续动作继续；比较最终 ``state_to_dict``（去掉 stable_idx 等纯编号字段）。不同即记为失真，并按字段路径归类。

运行：``uv run python -m datagen.knowledge.audit_roundtrip --out data/knowledge/v0/roundtrip_audit.json``（CPU 多进程）。
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from datagen.knowledge.engine_verify.harness import ENGINE, FixtureError, Fx

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
CHAR = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "regent": "Regent",
    "necrobinder": "Necrobinder",
}
BASIC = {
    "Ironclad": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"],
    "Silent": ["STRIKE_SILENT", "DEFEND_SILENT"],
    "Defect": ["STRIKE_DEFECT", "DEFEND_DEFECT"],
    "Regent": ["STRIKE_REGENT", "DEFEND_REGENT"],
    "Necrobinder": ["STRIKE_NECROBINDER", "DEFEND_NECROBINDER"],
}
TERMINAL = {"Victory", "Defeat"}


def gamedb(kind: str) -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    }


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {
            k: _clean(v)
            for k, v in sorted(x.items())
            if k not in ("stable_idx", "uid", "combat_id")
        }
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _diff(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}[len]"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += _diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [path]


def _resolve(cs: Any) -> None:
    for _ in range(10):
        if not cs.pending_choice():
            return
        legal = [a for a in cs.legal_actions() if a["action"] == "choose"]
        picks = [a for a in legal if a.get("selection")] or legal
        if not picks:
            return
        cs.apply_step(picks[0])


def _plan_step(cs: Any, turn_plays: int, drank: bool) -> tuple[Record | None, str]:
    legal = cs.legal_actions()
    if not drank:
        pots = [a for a in legal if a["action"] in ("potion", "drink_potion")]
        if pots:
            return pots[0], "potion"
    if turn_plays < 4:
        plays = [
            a
            for a in legal
            if a["action"] == "play" and a.get("target_index") in (None, 0)
        ]
        if plays:
            return plays[0], "play"
    ends = [a for a in legal if a["action"] == "end_turn"]
    return (ends[0] if ends else None), "end"


def run(
    cs: Any, actions: list[Record] | None = None, checkpoints: tuple[int, ...] = ()
) -> tuple[list[Record], dict[int, Any], Any]:
    """确定性推进3个玩家回合；返回动作序列、各检查点（第k个动作前、无待选项时）的状态克隆、最终状态。"""
    taken: list[Record] = []
    snaps: dict[int, Any] = {}
    turns, plays, drank = 0, 0, False
    step = 0
    while turns < 3 and step < 60:
        w = ENGINE.state_to_dict(cs)
        if w["phase"] in TERMINAL:
            break
        if step in checkpoints and not cs.pending_choice():
            snaps[step] = cs.clone()
        if actions is not None:
            if step >= len(actions):
                break
            act = actions[step]
        else:
            act, _ = _plan_step(cs, plays, drank)
            if act is None:
                break
        try:
            cs.apply_step(act)
        except Exception:  # noqa: BLE001  绑定的出错类型不统一，任一错误都视为序列在此中止
            break
        _resolve(cs)
        taken.append(act)
        step += 1
        if act["action"] in ("potion", "drink_potion"):
            drank = True
        if act["action"] == "play":
            plays += 1
        if act["action"] == "end_turn":
            turns += 1
            plays = 0
    return taken, snaps, cs


def _roundtrip(cs: Any) -> Any:
    return ENGINE.state_from_dict(ENGINE.state_to_dict(cs))


def scenario(spec: Record) -> Record:
    try:
        f = Fx.new(
            spec["character"],
            hand=spec["deck"],
            relics=spec.get("relics", ()),
            potions=spec.get("potions", ()),
            monsters=spec.get("monsters", ["BigDummy"]),
            ascension=spec.get("ascension", 0),
            seed=spec.get("seed", 1000),
            raw=True,
        )
    except FixtureError as exc:
        return {**spec, "status": "build_error", "error": str(exc)[:120]}
    base = f.cs.clone()
    actions, snaps, final = run(f.cs, None, checkpoints=(0, 2, 5))
    ref = _clean(ENGINE.state_to_dict(final))
    # 基线：不重建的克隆重放应完全一致（排除策略或随机性本身的不确定）。
    _, _, again = run(base.clone(), actions)
    if _clean(ENGINE.state_to_dict(again)) != ref:
        return {**spec, "status": "nondeterministic"}
    diverged: dict[str, list[str]] = {}
    for k, snap in sorted(snaps.items()):
        try:
            rebuilt = _roundtrip(snap)
        except Exception as exc:  # noqa: BLE001  重建失败本身就是要记录的结果
            diverged[f"cp{k}"] = [f"rebuild_error:{type(exc).__name__}"]
            continue
        _, _, out = run(rebuilt, actions[k:])
        got = _clean(ENGINE.state_to_dict(out))
        paths = _diff(ref, got)
        if paths:
            diverged[f"cp{k}"] = paths[:40]
    return {
        **spec,
        "status": "diverged" if diverged else "ok",
        "diverged": diverged,
        "actions": len(actions),
    }


def specs() -> list[Record]:
    out: list[Record] = []
    cards = gamedb("cards")
    for cid, row in sorted(cards.items()):
        ch = CHAR.get(row["character"], "Ironclad")
        for up in (False, True):
            name = cid + ("+" if up else "")
            out.append(
                {
                    "kind": "card",
                    "entity": cid,
                    "upgraded": up,
                    "character": ch,
                    "deck": [name] * 5 + BASIC[ch] * 5,
                }
            )
    for rid in sorted(gamedb("relics")):
        out.append(
            {
                "kind": "relic",
                "entity": rid,
                "character": "Ironclad",
                "relics": [rid],
                "deck": BASIC["Ironclad"] * 6,
            }
        )
    for pid in sorted(gamedb("potions")):
        out.append(
            {
                "kind": "potion",
                "entity": pid,
                "character": "Ironclad",
                "potions": [pid],
                "deck": BASIC["Ironclad"] * 6,
            }
        )
    monsters = ENGINE.list_registry_names("monster")
    for m in sorted(monsters):
        for asc in (0, 10):
            out.append(
                {
                    "kind": "monster",
                    "entity": m,
                    "ascension": asc,
                    "character": "Ironclad",
                    "monsters": [m],
                    "deck": BASIC["Ironclad"] * 6,
                }
            )
    return out


def categorize(path: str) -> str:
    if ".deck." in path or path.startswith(".deck"):
        if any(k in path for k in ("flags", "keyword")):
            return "牌实例关键词"
        if any(k in path for k in ("cost", "damage", "block")):
            return "牌实例数值"
        return "牌堆内容或顺序"
    if "powers" in path:
        return "能力层数或计数"
    if ".relics" in path:
        return "遗物计数／状态"
    if ".encounter" in path:
        if any(k in path for k in ("ai", "move_state", "intent")):
            return "敌人行为状态"
        return "敌人数值"
    if ".player" in path:
        return "玩家数值"
    if path.startswith(".rng"):
        return "随机数状态"
    return "其他:" + path.split("[")[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default=str(ROOT / "data/knowledge/v0/roundtrip_audit.json")
    )
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args(argv)
    todo = specs()
    with Pool(args.workers) as pool:
        results = pool.map(scenario, todo, chunksize=4)
    for r in results:
        cats: set[str] = set()
        for paths in (r.get("diverged") or {}).values():
            cats |= {categorize(p) for p in paths}
        r["categories"] = sorted(cats)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")
    from collections import Counter

    print(Counter((r["kind"], r["status"]) for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
