"""R1原full的CPU审阅辅助：先prepare结构链接，获准后sample40；不评分、不调用模型。

基础事实仅取同一完整评分目录的独立单点回答。自动标记均为候选，最终语义分类留空。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = release_path('FULL_ROUND1_AUDIT_OUTPUTS_SFT_KNOWLEDGE_FULL_R1_20261116', 'outputs/sft/knowledge-full-r1-20261116')
EXAM = ROOT / "input/exam.jsonl"
OUTPUT = ROOT / "games/error40"
SEED = 20261116
QUOTAS = {"基础事实": 8, "升级差": 10, "生命差": 6, "协议": 8, "自由字符串": 8}
CLASSES = (
    "没记住事实",
    "独立基础事实正确但计算/推导错",
    "仅格式/表述不符",
    "题目/金标自身有问题",
)
FIELDS = {
    "能量费用": "base_cost",
    "星星费用": "star_cost",
    "伤害基础值": "base_damage",
    "格挡基础值": "base_block",
}
OSTY = {
    "exam/monsters/OSTY/shared/full/identity/": "伙伴被称为敌人，属于语义质量候选。",
    "exam/monsters/OSTY/shared/full/attribute/type": "普通敌人与伙伴语义需核对，保持R1金标。",
    "exam/monsters/OSTY/shared/full/attribute/character": "所有角色需核对原生召唤可用性，不能仅凭metadata.shared改gold。",
    "exam/monsters/OSTY/shared/full/effect/base": "独立核验长自由文本完整性；本记录不自动判为坏金标。",
}
NUMERIC = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\Z")
Record = dict[str, Any]


def allowed(path: Path) -> None:
    if "full_v1" in str(path.resolve()):
        raise ValueError("本轮禁止读取full_v1")


def sha(path: Path) -> str:
    allowed(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_object(pairs: list[tuple[str, Any]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("重复JSON字段")
        result[key] = value
    return result


def parse(text: str) -> Any:
    def invalid(value: str) -> None:
        raise ValueError(f"禁止非有限JSON数值: {value}")

    return json.loads(text, object_pairs_hook=json_object, parse_constant=invalid)


def sources(path: Path) -> Iterator[Record]:
    allowed(path)
    seen = set()
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = parse(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise TypeError("每行必须有字符串id")
            if row["id"] in seen:
                raise ValueError(f"重复id: {row['id']}")
            seen.add(row["id"])
            yield {
                "path": str(path),
                "line": line_number,
                "raw_line": line,
                "record": row,
            }


def read_exam(path: Path) -> dict[str, Record]:
    result = {source["record"]["id"]: source for source in sources(path)}
    if not result:
        raise ValueError("冻结exam为空")
    for source in result.values():
        row = source["record"]
        if "answer_policy" in row.get("metadata", {}):
            raise ValueError("只支持R1原full，不接入新answer_policy")
        identity(row)
    return result


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_json(path: Path, value: Any) -> None:
    allowed(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def identity(item: Record) -> tuple[Any, ...]:
    metadata = item.get("metadata", {})
    for key in ("category", "entity_id", "character"):
        if key in metadata and metadata[key] != item[key]:
            raise ValueError(f"顶层和metadata身份不同: {item['id']}/{key}")
    return (
        item["category"],
        item["entity_id"],
        item["character"],
        metadata.get("game_version"),
    )


def basic_context(item: Record) -> Record | None:
    """从冻结单点原题解析字段/升级/进阶；不根据答案数值猜链接。"""
    field = None
    upgraded = None
    ascension = None
    if item["category"] == "cards" and item["question_type"] == "number":
        match = re.search(
            r"(未升级时|升级后)的(能量费用|星星费用|伤害基础值|格挡基础值)是多少？$",
            item["question"],
        )
        if match:
            field = FIELDS[match[2]]
            upgraded = match[1] == "升级后"
    elif item["question_type"] == "hp_max":
        match = re.fullmatch(
            r"进阶(\d+)时，.+初始生命最高可以是多少？", item["question"]
        )
        if match:
            field = "hp_max"
            ascension = int(match[1])
    if field is None:
        return None
    context = {
        "category": item["category"],
        "entity_id": item["entity_id"],
        "character": item["character"],
        "game_version": item.get("metadata", {}).get("game_version"),
        "field": field,
        "upgraded": upgraded,
        "ascension": ascension,
    }
    for key in ("field", "upgraded", "ascension"):
        metadata = item.get("metadata", {})
        if key in metadata and (
            type(metadata[key]) is not type(context[key])
            or metadata[key] != context[key]
        ):
            return None
    return context


def number(value: Any) -> Decimal | None:
    if type(value) in (int, float) or (
        isinstance(value, str) and NUMERIC.fullmatch(value.strip())
    ):
        result = Decimal(str(value).strip())
        if result.is_finite():
            return result
    return None


def fact_links(exam: dict[str, Record]) -> dict[str, Record]:
    index: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
    for source in exam.values():
        item = source["record"]
        context = basic_context(item)
        indices = item.get("metadata", {}).get("fact_indices", [])
        if (
            context
            and len(indices) == 1
            and type(indices[0]) is int
            and type(item["answer"]) in (int, float)
        ):
            key = (
                *identity(item),
                context["field"],
                context["upgraded"],
                context["ascension"],
                indices[0],
            )
            index[key].append(
                {"id": item["id"], "context": context, "fact_index": indices[0]}
            )
    result = {}
    for source in exam.values():
        item = source["record"]
        if item["question_type"] not in {"upgrade", "hp_change"}:
            continue
        link: Record = {
            "id": item["id"],
            "resolved": False,
            "endpoints": [],
            "issues": [],
        }
        if item["question_type"] == "upgrade":
            field = item["id"].rsplit("/", 1)[-1]
            expected = [(False, None), (True, None)]
            text = next(
                (name for name, value in FIELDS.items() if value == field), None
            )
            if text is None or f"升级后的{text}变化了多少？" not in item["question"]:
                link["issues"].append("升级字段/题干不匹配")
        else:
            field = "hp_max"
            match = re.fullmatch(
                r".+在进阶(\d+)的初始生命上限，比进阶(\d+)增加了多少？",
                item["question"],
            )
            expected = [(None, int(match[2])), (None, int(match[1]))] if match else []
            if not match:
                link["issues"].append("生命差题干无法唯一解析前后进阶")
        link["field"] = field
        indices = item.get("metadata", {}).get("fact_indices", [])
        expected_count = 2 if item["question_type"] == "upgrade" else 4
        if any(type(index_value) is not int for index_value in indices):
            link["issues"].append("缺合法fact_indices")
            indices = []
        if len(set(indices)) != expected_count:
            link["issues"].append("fact_indices数量与冻结差值模板不同")
        metadata = item.get("metadata", {})
        if "field" in metadata and metadata["field"] != field:
            link["issues"].append("目标metadata字段与差值题字段不同")
        for role, (upgraded, ascension) in zip(
            ("before", "after"), expected, strict=False
        ):
            found = [
                entry
                for fact_index in set(indices)
                for entry in index.get(
                    (*identity(item), field, upgraded, ascension, fact_index), []
                )
            ]
            if len(found) != 1:
                link["issues"].append(
                    f"{role}独立同字段单点题数为{len(found)}，不猜测或按答案挑选"
                )
            else:
                link["endpoints"].append({"role": role, **found[0]})
        link["resolved"] = len(link["endpoints"]) == 2 and not link["issues"]
        if link["resolved"]:
            before, after = [
                number(exam[entry["id"]]["record"]["answer"])
                for entry in link["endpoints"]
            ]
            if before is None or after is None:
                link["resolved"] = False
                link["issues"].append("基础gold不是有限数值")
            else:
                derived = after - before
                link["derived_difference"] = str(derived)
                link["gold_difference_consistent"] = number(item["answer"]) == derived
        result[item["id"]] = link
    return result


def singleton_value(scored: Record) -> Record:
    """只解整段唯一标量，不从理由、选项字母或等式中抽数字。"""
    if scored.get("truncated") or scored.get("finish_reason") not in (None, "stop"):
        return {"available": False, "reason": "输出未完整结束"}
    try:
        value = parse(scored["content"])
    except (ValueError, TypeError):
        return {"available": False, "reason": "整段不是单一JSON值"}
    key = None
    if isinstance(value, dict):
        if len(value) != 1 or next(iter(value)) not in {"答案", "answer", "result"}:
            return {
                "available": False,
                "reason": "额外字段或未知答案键，需人工核对整段",
            }
        key, value = next(iter(value.items()))
    if value is not None and type(value) not in (str, int, float, bool):
        return {"available": False, "reason": "非标量答案"}
    return {"available": True, "value": value, "key": key}


def numeric_reply(scored: Record, gold: Any) -> bool | None:
    scalar = singleton_value(scored)
    value = number(scalar.get("value")) if scalar["available"] else None
    expected = number(gold)
    return value == expected if value is not None and expected is not None else None


def calculation_signal(
    identifier: str,
    exam: dict[str, Record],
    scores: dict[str, Record],
    links: dict[str, Record],
) -> Record:
    link = links.get(identifier)
    if not link or not link["resolved"]:
        return {
            "candidate": False,
            "reason": "无两个唯一、同字段独立单点链接",
            "basics": [],
        }
    basics = [
        {
            **entry,
            "strict": scores[entry["id"]]["record"]["strict"],
            "loose": scores[entry["id"]]["record"]["loose"],
            "whole_numeric_match": numeric_reply(
                scores[entry["id"]]["record"], exam[entry["id"]]["record"]["answer"]
            ),
        }
        for entry in link["endpoints"]
    ]
    target_match = numeric_reply(
        scores[identifier]["record"], exam[identifier]["record"]["answer"]
    )
    candidate = (
        not scores[identifier]["record"]["strict"]["correct"]
        and all(entry["whole_numeric_match"] is True for entry in basics)
        and target_match is False
        and link["gold_difference_consistent"]
    )
    return {
        "candidate": candidate,
        "basics": basics,
        "target_whole_numeric_match": target_match,
        "reason": "仅当两个独立基础回复的完整标量数值都对、差值完整标量数值错且gold差值一致时标候选；不是最终语义分类。",
    }


def protocol_signal(item: Record, scored: Record) -> bool:
    error = scored["strict"].get("error") or {}
    scalar = singleton_value(scored)
    return (
        error.get("type") == "format_error"
        or scored["loose"]["correct"]
        or (
            type(item["answer"]) is bool
            and scalar.get("value") in ("是", "否", "true", "false")
        )
    )


def stratum(item: Record, scored: Record) -> str:
    if item["question_type"] == "upgrade":
        return "升级差"
    if item["question_type"] == "hp_change":
        return "生命差"
    if protocol_signal(item, scored):
        return "协议"
    if (
        isinstance(item["answer"], str)
        and not item.get("choices")
        and item["answer"] not in {"A", "B", "C", "D"}
    ):
        return "自由字符串"
    return "基础事实"


def load_full(
    directory: Path, exam_path: Path, exam: dict[str, Record]
) -> dict[str, Record]:
    allowed(directory)
    allowed(directory / "summary.json")
    summary = parse((directory / "summary.json").read_text())
    if (
        summary.get("complete") is not True
        or summary.get("expected") != len(exam)
        or summary.get("observed") != len(exam)
        or summary.get("input_sha256") != sha(exam_path)
    ):
        raise ValueError("需要与当前冻结exam SHA相符的完整同次全库评分")
    scored = {
        source["record"]["id"]: source
        for source in sources(directory / "summary.graded.jsonl")
    }
    if set(scored) != set(exam):
        raise ValueError("评分id集合与冻结全库不同")
    provenance = None
    for identifier, source in scored.items():
        row = source["record"]
        if canonical(row.get("item")) != canonical(
            exam[identifier]["record"]
        ) or not isinstance(row.get("content"), str):
            raise ValueError("评分题目快照/完整content与冻结exam不符")
        if any(
            type(row[mode].get("correct")) is not bool for mode in ("strict", "loose")
        ):
            raise ValueError("缺原始strict/loose布尔判定")
        actual = {
            key: row.get(key)
            for key in (
                "checkpoint",
                "snapshot",
                "generation",
                "kind",
                "source_adapter",
            )
        }
        if provenance is not None and actual != provenance:
            raise ValueError("同次全库混入不同checkpoint/生成配置")
        provenance = actual
    return scored


def balanced_take(ids: list[str], n: int, rng: random.Random, group) -> list[str]:
    groups: dict[str, list[str]] = defaultdict(list)
    for identifier in sorted(ids):
        groups[
            json.dumps(group(identifier), ensure_ascii=False, sort_keys=True)
        ].append(identifier)
    keys = sorted(groups)
    rng.shuffle(keys)
    for values in groups.values():
        rng.shuffle(values)
    chosen = []
    while len(chosen) < n and any(groups.values()):
        for key in keys:
            if groups[key] and len(chosen) < n:
                chosen.append(groups[key].pop())
    return chosen


def choose(
    exam: dict[str, Record], scores: dict[str, Record], links: dict[str, Record]
) -> tuple[list[str], Record]:
    rng = random.Random(SEED)
    pools: dict[str, list[str]] = {key: [] for key in QUOTAS}
    signals = {}
    for identifier in sorted(scores):
        row = scores[identifier]["record"]
        if row["strict"]["correct"]:
            continue
        pools[stratum(exam[identifier]["record"], row)].append(identifier)
        if identifier in links:
            signals[identifier] = calculation_signal(identifier, exam, scores, links)
    selected: list[str] = []
    allocation = {}

    def grouping(identifier: str):
        item = exam[identifier]["record"]
        return (
            item["category"],
            item["question_type"],
            type(item["answer"]).__name__,
            links.get(identifier, {}).get("field"),
            item["answer"] == 0 if identifier in links else None,
        )

    for name, quota in QUOTAS.items():
        pool = pools[name]
        priority = []
        if name in {"升级差", "生命差"}:
            priority = [
                identifier for identifier in pool if signals[identifier]["candidate"]
            ]
        elif name == "自由字符串":
            priority = [
                identifier
                for identifier in pool
                if exam[identifier]["record"]["question_type"]
                in {"effect", "upgrade_effect"}
            ]
        elif name == "协议":
            priority = [
                identifier
                for identifier in pool
                if type(exam[identifier]["record"]["answer"]) is bool
            ]
        take = balanced_take(
            priority, min(4 if name == "自由字符串" else 2, quota), rng, grouping
        )
        take += balanced_take(
            [identifier for identifier in pool if identifier not in take],
            quota - len(take),
            rng,
            grouping,
        )
        selected.extend(take)
        allocation[name] = {
            "pool": len(pool),
            "requested": quota,
            "initial_selected": len(take),
            "priority_selected": len(set(take) & set(priority)),
        }
    remaining = [
        identifier
        for pool in pools.values()
        for identifier in pool
        if identifier not in selected
    ]
    selected += balanced_take(remaining, 40 - len(selected), rng, grouping)
    for name, pool in pools.items():
        allocation[name]["selected"] = len(set(pool) & set(selected))
    return selected, {
        "seed": SEED,
        "requested": 40,
        "selected": len(selected),
        "shortfall": 40 - len(selected),
        "strict_failure_population": sum(map(len, pools.values())),
        "allocation": allocation,
        "population_estimate": False,
        "policy": "定向互斥分层：升级/生命差优先归相应层，协议信号其次，普通自由字符串再次，其余基础事实；层内字段/题型均衡。计算层优先最多2个两端基础数值正确候选；字符串层优先最多4个effect/upgrade_effect；协议层优先最多2个bool。短缺从剩余严格错题均衡补齐，不重复、不强凑错误类别。",
    }


def artifact(
    identifier: str,
    exam: dict[str, Record],
    scores: dict[str, Record],
    raw: dict[str, Record],
) -> Record:
    item, graded = exam[identifier]["record"], scores[identifier]["record"]
    return {
        "id": identifier,
        "question": item["question"],
        "choices": item.get("choices"),
        "gold": item["answer"],
        "complete_output": graded["content"],
        "strict": graded["strict"],
        "loose": graded["loose"],
        "exam_source": exam[identifier],
        "prediction_source": raw[identifier],
        "scored_source": scores[identifier],
    }


def review_row(
    identifier: str,
    exam: dict[str, Record],
    scores: dict[str, Record],
    raw: dict[str, Record],
    links: dict[str, Record],
) -> Record:
    item = exam[identifier]["record"]
    row = artifact(identifier, exam, scores, raw)
    row.update(
        stratum=stratum(item, scores[identifier]["record"]),
        fact_link=links.get(identifier),
        calculation_signal=calculation_signal(identifier, exam, scores, links)
        if identifier in links
        else None,
        basic_fact_responses=[
            {**entry, "response": artifact(entry["id"], exam, scores, raw)}
            for entry in links.get(identifier, {}).get("endpoints", [])
        ],
    )
    row["missing_basic_pair"] = (
        not links[identifier]["resolved"] if identifier in links else None
    )
    row["manual_review"] = {
        "class": None,
        "subreason": None,
        "secondary_flags": [],
        "evidence": [],
        "whole_reply_fact_or_derivation_conflict": None,
        "target_content_complete_correct": None,
        "basic_contents_complete_correct": None,
        "question_quality_issue": None,
        "notes": None,
    }
    row["review_rules"] = [
        "抽样层与最终四类归因分开；所有人工归因栏初始留空。",
        "不从正确gold推断模型记住；独立题回复仍须核对完整语义。",
        "完整回复存在事实/推导矛盾时，不能仅因loose通过归为仅格式/表述不符；保留secondary flags和证据。",
        "缺少独立基础事实配对时标缺失，优先复用同次全库回答，后续才考虑新追问；本程序不发追问。",
        "完整内容正确但精确字符串拒绝可归仅格式/表述不符下的文本改述，需逐项核对数值、条件、机制无遗漏。",
        "题问英文/中文名称时按指定语言判断；命名不可一概算同义正确。",
        "严格主分保持不变；自动候选不等于最终类别。",
    ]
    if type(item["answer"]) is bool:
        row["training_protocol_issue_reference"] = {
            "path": str(ROOT / "boolean_protocol_audit.json"),
            "scope": "用户已核验原R1：663/25971训练QA的JSON布尔completion是是/否字符串，metadata为bool；此处不重读QA。",
            "documented_example": {
                "id": "qa/cards/ABUNDANCE/event/full/rule/6",
                "completion": '{"答案": "否"}',
                "target": False,
            },
            "rule": "若整段内容正确但答案是字符串否而gold为false，归格式不符候选；不自动判事实金标错误。",
        }
    return row


def prepare(exam_path: Path = EXAM, output: Path = OUTPUT) -> Record:
    if output.resolve().is_relative_to(exam_path.parent.resolve()):
        raise ValueError("禁止向冻结输入写入")
    exam = read_exam(exam_path)
    links = fact_links(exam)
    counts = Counter(
        exam[identifier]["record"]["question_type"] for identifier in links
    )
    report = {
        "stage": "interface_only_no_sampling",
        "exam": str(exam_path),
        "exam_sha256": sha(exam_path),
        "exam_count": len(exam),
        "application_counts": dict(counts),
        "resolved_links": sum(link["resolved"] for link in links.values()),
        "unresolved": [link for link in links.values() if not link["resolved"]],
        "gold_difference_inconsistencies": [
            link
            for link in links.values()
            if link.get("gold_difference_consistent") is False
        ],
        "sampled": 0,
        "seed": SEED,
        "quotas": QUOTAS,
        "final_classes": list(CLASSES),
        "note": "只建立冻结题目结构链接，未读取任何模型评分目录、未取40、未作语义判断。",
    }
    write_json(output / "interface.json", report)
    write_json(output / "fact_links.json", links)
    return report


def sample(full_dir: Path, exam_path: Path = EXAM, output: Path = OUTPUT) -> Record:
    allowed(full_dir)
    if output.resolve().is_relative_to(
        full_dir.resolve()
    ) or output.resolve().is_relative_to(exam_path.parent.resolve()):
        raise ValueError("禁止向原评分目录或冻结输入写入")
    names = (
        "sample_manifest.json",
        "candidates40.jsonl",
        "review40.md",
        "osty_independent.json",
    )
    if any((output / name).exists() for name in names):
        raise ValueError("审阅文件已存在，禁止覆盖；请另指定新的output")
    exam = read_exam(exam_path)
    links = fact_links(exam)
    scores = load_full(full_dir, exam_path, exam)
    chosen, sampling = choose(exam, scores, links)
    needed = set(chosen) | (set(OSTY) & set(exam))
    for identifier in chosen:
        needed.update(
            entry["id"] for entry in links.get(identifier, {}).get("endpoints", [])
        )
    raw = {}
    seen = set()
    for source in sources(full_dir / "predictions.jsonl"):
        identifier, record = source["record"]["id"], source["record"]
        if identifier not in scores or any(
            key not in scores[identifier]["record"]
            or canonical(scores[identifier]["record"][key]) != canonical(value)
            for key, value in record.items()
        ):
            raise ValueError("原始prediction与评分原文不一致")
        seen.add(identifier)
        if identifier in needed:
            raw[identifier] = source
    if seen != set(exam):
        raise ValueError("原始prediction未覆盖完整冻结全库")
    rows = [review_row(identifier, exam, scores, raw, links) for identifier in chosen]
    osty = [
        {
            **artifact(identifier, exam, scores, raw),
            "quality_candidate_note": note,
            "manual_quality_verdict": None,
            "counts_in_40": identifier in chosen,
            "source_reference": str(ROOT / "osty_question_quality_candidates.json"),
        }
        for identifier, note in OSTY.items()
        if identifier in exam
    ]
    identity_row = next(iter(scores.values()))["record"]
    manifest = {
        **sampling,
        "status": "pending_manual_semantic_review",
        "exam": str(exam_path),
        "exam_sha256": sha(exam_path),
        "evaluation_identity": {
            key: identity_row.get(key)
            for key in (
                "checkpoint",
                "snapshot",
                "generation",
                "kind",
                "source_adapter",
            )
        },
        "full_dir": str(full_dir),
        "source_sha256": {
            name: sha(full_dir / name)
            for name in ("predictions.jsonl", "summary.graded.jsonl", "summary.json")
        },
        "selected_ids": chosen,
        "class_counts": {name: None for name in CLASSES},
        "example_rule": "人审后每类提供两例真实原题；40中为0写0，只有1例如实写1，不补造。未审阅时null不写成0。",
        "osty_rule": "4条独立质量候选另列，未强制纳入40；严格答对也保留，不能统称坏金标。",
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "candidates40.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "sample_manifest.json", manifest)
    write_json(output / "osty_independent.json", osty)
    (output / "review40.md").write_text(markdown(rows))
    return manifest


def markdown(rows: list[Record]) -> str:
    parts = [
        "# 40严格错题定向审阅表",
        "包含抽中的严格错题与同次独立基础回复；Osty独立质量候选另列。此样本不估计总体错误比例，自动程序不作最终语义分类。",
    ]
    for index, row in enumerate(rows, 1):
        parts += [
            f"\n## {index}. {row['id']}（{row['stratum']}）",
            row["question"],
            "\nchoices / gold：\n```json\n"
            + json.dumps(
                {"choices": row["choices"], "gold": row["gold"]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n```",
            "完整输出（JSON字符串保留所有字符）：\n```json\n"
            + json.dumps(row["complete_output"], ensure_ascii=False)
            + "\n```",
            "strict / loose：\n```json\n"
            + json.dumps(
                {"strict": row["strict"], "loose": row["loose"]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n```",
        ]
        for basic in row["basic_fact_responses"]:
            response = basic["response"]
            parts += [
                f"\n### 独立基础题 {basic['role']}: {basic['id']}",
                "```json\n"
                + json.dumps(
                    {
                        "context": basic["context"],
                        **{
                            key: response[key]
                            for key in (
                                "question",
                                "choices",
                                "gold",
                                "complete_output",
                                "strict",
                                "loose",
                            )
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n```",
            ]
        parts += [
            "\n人工类别：待审；子因：待审；完整语义核对：待审。原始行与完整messages见candidates40.jsonl。"
        ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "sample"))
    parser.add_argument("--exam", type=Path, default=EXAM)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--full-dir", type=Path, help="主指定的最终最佳完整全库评分目录；只读"
    )
    args = parser.parse_args()
    if args.command == "sample" and args.full_dir is None:
        parser.error("sample必须显式提供最终--full-dir；无自动搜索或默认模型")
    result = (
        prepare(args.exam, args.output)
        if args.command == "prepare"
        else sample(args.full_dir, args.exam, args.output)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
