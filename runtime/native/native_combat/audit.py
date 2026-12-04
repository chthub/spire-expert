"""真实宿主已执行步骤的300点文本同源与结果段逐条对拍。"""

# ruff: noqa: BLE001 — 协议边界逐项记录异常，战斗失败整场退回。
from __future__ import annotations

import argparse
import gzip
import json
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from bridge import NativeCombat
from harness.combat import Step
from import_state import engine, imported

from scripts.combat_turn_preview import step_summary, tool_arguments


def logical(record):
    obs = record["observation"]
    candidate = obs["cand_ints"][record["native_action"]]
    kind, obj, target = candidate[:3]
    if kind == 1:
        return ("end_turn",)
    tokens = obs["tok_ints"]
    enemies = [i for i, t in enumerate(tokens) if t[0] == 2 and t[2] == 2]
    enemy = enemies.index(target) if target in enemies else None
    if kind == 2:
        hand = [i for i, t in enumerate(tokens) if t[0] == 4 and t[2] == 3]
        return ("play", hand.index(obj), enemy)
    if kind in (3, 4):
        potions = [i for i, t in enumerate(tokens) if t[0] == 6 and t[2] == 1]
        slot = potions.index(obj)
        return ("potion", slot, enemy) if kind == 3 else ("discard_potion", slot)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    failures = []
    for file in sorted(args.source.glob("*points.jsonl.gz")):
        with gzip.open(file, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                if (
                    not r.get("after")
                    or r["before"].get("native_choice")
                    or logical(r) is None
                ):
                    continue
                c = r["context"]
                groups[(c["character"], c["act"], c["room_type"])].append(r)
    selected = []
    for key, values in sorted(groups.items()):
        selected.extend(values[:6])
    for key, values in sorted(groups.items()):
        if len(selected) >= 300:
            break
        selected.extend(values[6 : 6 + min(300 - len(selected), len(values) - 6)])
    # 动作不在当前Rust可表达集合中时，保留拒绝原因并补取下一点。
    selected.extend(
        r
        for values in groups.values()
        for r in values
        if all(r is not chosen for chosen in selected)
    )
    counts = Counter()
    details = []
    with gzip.open(args.out / "points.jsonl.gz", "wt") as saved:
        for r in selected:
            if counts["pages"] >= 300:
                break
            key = logical(r)
            entry = {"point": counts["pages"], "context": r["context"], "action": key}
            try:
                direct = imported(r["before"], r["context"])
                native = NativeCombat(
                    r["before"],
                    r["context"],
                    lambda action, r=r: {
                        "board": r["after"],
                        "terminal": r["terminal"],
                    },
                )
                if key not in direct.actions:
                    counts["excluded_unavailable"] += 1
                    continue
                left = native.board.page.text(native.label(), opening=True)
                right = direct.board.page.text(direct.label(), opening=True)
                entry["page_equal"] = left == right
                counts["pages"] += 1
                counts["page_equal"] += left == right
                entry["page"] = left
                if key not in direct.actions:
                    entry["action_unavailable"] = True
                    counts["action_unavailable"] += 1
                else:
                    _name, _params, items = tool_arguments(
                        [cast(Step, SimpleNamespace(key=key, before=direct.board))]
                    )
                    simulated = direct.advance(key)
                    actual = native.advance(key)
                    a = step_summary(
                        native.preview.public, actual, items[0], actual.events
                    )
                    b = step_summary(
                        direct.preview.public, simulated, items[0], simulated.events
                    )
                    entry.update(
                        native_summary=a,
                        rust_summary=b,
                        result_equal=a == b,
                        native_events=actual.events,
                        rust_events=simulated.events,
                    )
                    missing = Counter(e["kind"] for e in simulated.events) - Counter(
                        e["kind"] for e in actual.events
                    )
                    entry["missing_event_counts"] = dict(missing)
                    counts["result_compared"] += 1
                    counts["result_equal"] += a == b
                    if a != b:

                        def hand(board):
                            return [
                                (
                                    c["id"],
                                    c.get("upgraded"),
                                    c.get("cost_override"),
                                    c.get("enchantment"),
                                )
                                for c in board.raw["deck"]["hand"]
                            ]

                        if hand(actual.after) != hand(simulated.after):
                            reason = "随机抽牌或生成牌／出牌后手牌不同"
                        elif [
                            (e["hp"], e["block"]) for e in actual.after.raw["encounter"]
                        ] != [
                            (e["hp"], e["block"])
                            for e in simulated.after.raw["encounter"]
                        ]:
                            reason = "敌方结算状态不同，需逐项核对规则／随机目标"
                        elif (
                            actual.after.raw["player"]["hp"]
                            != simulated.after.raw["player"]["hp"]
                        ):
                            reason = "玩家结算生命不同，需逐项核对规则／敌方随机行动"
                        else:
                            reason = "状态差缺少中间事件、重复次数或触发来源"
                        entry["reason"] = reason
                        counts[reason] += 1
            except Exception as error:
                entry.update(
                    error=type(error).__name__ + ":" + str(error),
                    traceback=traceback.format_exc(),
                )
                counts["errors"] += 1
                failures.append(entry)
            details.append(entry)
            saved.write(json.dumps(entry, ensure_ascii=False) + "\n")
    result = {
        "complete": counts["pages"] == 300,
        "engine_hash": engine.src_hash(),
        "counts": dict(counts),
        "strata": {"/".join(map(str, k)): len(v) for k, v in groups.items()},
        "failures": failures,
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "failures"}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
