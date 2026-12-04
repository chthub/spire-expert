"""将合法原生基础规则夹具与源码核对合并报告，分开两个验证分母。"""

from __future__ import annotations

import json
from typing import Any

from datagen.knowledge import source
from datagen.knowledge.structure import general_checks


def audit_sampling(
    catalog: dict[str, Any], calculation_qa_count: int
) -> dict[str, Any]:
    topics = {row["id"]: row["title"] for row in catalog["rules"]}
    native = general_checks.audit()
    if not native["cases"]:
        raise ValueError("基础原生审计不得为空")
    cases = []
    for case in native["cases"]:
        if not set(case["topic_ids"]) <= topics.keys():
            raise ValueError(f"基础夹具引用未知规则：{case['id']}")
        observations = []
        for key, expected in case["expected"].items():
            actual = case["observed"][key]
            # 布尔值与整数分别比较，避免True被误当成1通过。
            passed = json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
                expected, sort_keys=True, allow_nan=False
            )
            observations.append(
                {
                    "key": key,
                    "actual": actual,
                    "expected": expected,
                    "status": "passed" if passed else "failed",
                }
            )
        cases.append(
            {
                **case,
                "observations": observations,
                "status": "passed"
                if all(o["status"] == "passed" for o in observations)
                else "failed",
                "record_ids": [
                    f"structure.rules.{ident}" for ident in case["topic_ids"]
                ],
                "execution_kind": "native_scenario_and_legal_actions",
            }
        )
    tested = {ident for case in cases for ident in case["topic_ids"]}
    observations = [item for case in cases for item in case["observations"]]
    source_results = []
    unique = {
        (citation["path"], citation["start_line"], citation["end_line"]): citation
        for row in catalog["rules"]
        for citation in row["sources"]
    }
    production = {}
    for (path, start, end), citation in unique.items():
        if path not in production:
            production[path] = source.production_rust(
                (source.ROOT / path).read_text()
            ).splitlines()
        quote = "\n".join(production[path][start - 1 : end])
        source_results.append(
            {
                "path": path,
                "start_line": start,
                "end_line": end,
                "status": "passed"
                if quote.strip() and quote == citation["quote"]
                else "failed",
            }
        )
    source_ok = all(item["status"] == "passed" for item in source_results)
    runtime_ok = all(case["status"] == "passed" for case in cases)
    record_ids = sorted(f"structure.rules.{ident}" for ident in tested)
    return {
        "game_version": catalog["game_version"],
        "status": "passed" if runtime_ok and source_ok else "failed",
        "sampled_records": len(record_ids),
        "passed_records": len(record_ids) if runtime_ok else 0,
        "record_denominator": len(topics),
        "record_ids": record_ids,
        "checks": len(observations),
        "passed_checks": sum(item["status"] == "passed" for item in observations),
        "source_checked_records": len(topics),
        "source_matched_records": len(topics) if source_ok else 0,
        "seeds": sorted({case["seed"] for case in cases}),
        "cases": cases,
        "runtime": {
            "status": "passed" if runtime_ok else "failed",
            "scenario_count": len(cases),
            "passed_scenario_count": sum(case["status"] == "passed" for case in cases),
            "check_count": len(observations),
            "passed_check_count": sum(
                item["status"] == "passed" for item in observations
            ),
            "topic_count": len(tested),
            "topic_denominator": len(topics),
            "tested_topics": [
                {"id": ident, "title": topics[ident]} for ident in sorted(tested)
            ],
            "untested_topics": [
                {"id": ident, "title": title}
                for ident, title in topics.items()
                if ident not in tested
            ],
            "scope": "本次需求的13个基础主题均执行明确夹具；其它主题仅核对生产来源。主题覆盖不代表该主题全部实体特例已执行。",
            "training_calculation_checks": {
                "checked_qa": 0,
                "qa_denominator": calculation_qa_count,
                "groups": [],
                "note": "本轮验证边界及新增9张手牌出牌场景，不将旧18道算术题记作逐题游戏执行。",
            },
        },
        "source_verification": {
            "status": "passed" if source_ok else "failed",
            "checked_source_spans": len(source_results),
            "matched_source_spans": sum(
                item["status"] == "passed" for item in source_results
            ),
            "topic_count": len(topics),
            "topic_denominator": len(topics),
            "scope": "只核验生产代码引用，和原生游戏执行单列。",
            "results": source_results,
        },
    }
