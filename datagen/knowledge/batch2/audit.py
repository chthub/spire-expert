"""从已落盘标签抽取夹具，独立重新建局执行；只读比较，不替换标签。"""

from __future__ import annotations

import importlib
import json
from typing import Any

Record = dict[str, Any]


def _resources(snapshot: Record) -> str:
    return (
        f"生命{snapshot['hp']}，生命上限{snapshot['max_hp']}，"
        f"金币{snapshot['gold']}，牌组{len(snapshot['deck'])}张，"
        f"遗物{len(snapshot['relics'])}件，药水{len(snapshot['potions'])}瓶"
    )


def replay_spot_checks(
    domains: dict[str, Record], per_category: int = 2
) -> list[Record]:
    """每类重放两个不同实体的已登记执行结果，不对源码推断值伪造抽查。"""
    results: list[Record] = []
    for category, domain in domains.items():
        module = importlib.import_module(f"datagen.knowledge.batch2.{category}")
        checked = 0
        for entity in domain["entities"]:
            record: Record | None = None
            observed: Any = None
            expected: Any = None
            for evidence in entity["evidence"]:
                if isinstance(evidence.get("seed"), int) and evidence["seed"] < 20:
                    raise ValueError("独立重放不能使用评测保留种子0—19")
                if (
                    category == "monsters"
                    and "observed" in evidence
                    and "setup" in evidence
                ):
                    setup = evidence["setup"]
                    if not isinstance(setup, dict) or "enemy_strength" not in setup:
                        continue
                    record = evidence
                    replay = module.calculation(
                        entity["entity_id"],
                        evidence["ascension"],
                        evidence["seed"],
                        setup["enemy_strength"],
                        setup["player_block"],
                    )
                    expected, observed = evidence["observed"], replay["observed"]
                    break
                if (
                    category == "events"
                    and "event_actions" in evidence
                    and "after" in evidence
                ):
                    record = evidence
                    path = tuple(
                        action["option_id"] for action in evidence["event_actions"]
                    )
                    replay = module.execute(
                        entity["entity_id"],
                        path,
                        evidence["seed"],
                        **evidence["fixture"],
                    )
                    expected, observed = (
                        _resources(evidence["after"]),
                        _resources(replay["after"]),
                    )
                    # 资源数量以外还核对具体牌与遗物，比较在原始公开快照上进行。
                    for key in ("deck", "relics", "potions", "enchants"):
                        # 落盘JSON将牌组签名的tuple还原为list；按JSON值比较，仍核对顺序与全部字段。
                        if json.dumps(
                            evidence["after"][key], sort_keys=True
                        ) != json.dumps(replay["after"][key], sort_keys=True):
                            raise ValueError(
                                f"事件抽查实体结果不一致：{entity['entity_id']}/{key}"
                            )
                    break
                if (
                    category == "powers"
                    and "observed_answer" in evidence
                    and "parameters" in evidence
                ):
                    record = evidence
                    p = evidence["parameters"]
                    replay = module.run_case(
                        entity["entity_id"], p["amount"], p["count"], evidence["seed"]
                    )
                    expected, observed = evidence["observed_answer"], replay["answer"]
                    break
            if record is None:
                continue
            if expected != observed:
                raise ValueError(
                    f"独立重放与标签不一致：{category}/{entity['entity_id']}: {expected} != {observed}"
                )
            results.append(
                {
                    "category": category,
                    "entity_id": entity["entity_id"],
                    "name": entity["name"],
                    "expected": expected,
                    "observed": observed,
                    "seed": record["seed"],
                    "passed": True,
                }
            )
            checked += 1
            if checked == per_category:
                break
        if checked != per_category:
            raise ValueError(
                f"{category}缺少{per_category}个可独立重放的执行实体，实际{checked}个"
            )
    return results
