"""生成给玩家阅读的机制知识样例；数值事实与答案依据保存在独立元数据中。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from datagen.knowledge import GAME_VERSION

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
COUNTS = {"cards": 595, "relics": 298, "potions": 64, "monsters": 115}
LABELS = {"cards": "卡牌", "relics": "遗物", "potions": "药水", "monsters": "敌人"}
KINDS = {"cards": "牌", "relics": "遗物", "potions": "药水", "monsters": "敌人"}
SYSTEM = "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
TYPE_LABELS = {
    "introduction": "介绍",
    "single_point": "单点与升级变化",
    "reverse": "效果反查",
    "application": "计算应用",
    "hidden": "隐藏机制",
    "numeric": "数值",
    "open": "开放问答",
}
SHOW_IDS = {
    "cards": ("MEMENTO_MORI", "PRECISE_CUT"),
    "relics": ("MUMMIFIED_HAND", "BURNING_BLOOD"),
    "potions": ("FLEX_POTION", "FIRE_POTION"),
    "monsters": ("NIBBIT", "AEONGLASS"),
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def templates(split: str) -> dict[str, list[str]]:
    return load_json(HERE / f"templates_{split}.json")


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json_text(row) + "\n" for row in rows), encoding="utf-8")


def token_counter(path: Path) -> Callable[[str], int]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def validate_fact_coverage(entity: dict[str, Any]) -> None:
    facts = entity["facts"]
    if not facts:
        raise ValueError(f"{entity['id']}事实为空")
    if entity["category"] == "cards":
        if {f.get("variant") for f in facts} != {"base", "upgraded"}:
            raise ValueError(f"{entity['id']}缺少基础或升级事实")
        variants, dimension = ("base", "upgraded"), "variant"
    elif entity["category"] == "monsters":
        if {f.get("ascension") for f in facts} != set(range(11)):
            raise ValueError(f"{entity['id']}必须覆盖进阶0—10")
        variants, dimension = tuple(range(11)), "ascension"
    else:
        return
    keys = []
    for variant in variants:
        selected = [f["key"] for f in facts if f.get(dimension) == variant]
        if len(selected) != len(set(selected)):
            raise ValueError(f"{entity['id']}存在重复事实key")
        keys.append(set(selected))
    if any(current != keys[0] for current in keys[1:]):
        raise ValueError(f"{entity['id']}各{dimension}事实字段不一致")


def qa_row(
    identifier: str,
    entity: dict[str, Any],
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    question_type: str,
    answer_value: Any = None,
) -> dict[str, Any]:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("训练回答必须是自然语言文本")
    return {
        "id": identifier,
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "metadata": {
            "game_version": GAME_VERSION,
            "category": entity["category"],
            "entity_id": entity["id"],
            "character": entity.get("character", "shared"),
            "question_type": question_type,
            "answer_sources": sources,
            "answer_value": answer_value,
            "template_split": "train",
        },
    }


def _sources(entity: dict[str, Any]) -> list[dict[str, Any]]:
    sources = [f["source"] for f in entity["facts"]]
    if entity.get("metadata_source"):
        sources.append(entity["metadata_source"])
    return list({json_text(source): source for source in sources}.values())


def _effect(entity: dict[str, Any], upgraded: bool = False) -> str:
    from datagen.knowledge.prose import reverse_effect

    value = reverse_effect(entity, upgraded=upgraded)
    value = value.replace(entity["name_zh"], "它").replace(entity["name_en"], "")
    return value.replace("\n", " ").strip()


def _choice_row(
    entity: dict[str, Any],
    key: str,
    question: str,
    correct: str,
    distractors: list[str],
    question_type: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    alternatives = list(dict.fromkeys(x for x in distractors if x != correct))
    if len(alternatives) < 3:
        raise ValueError(f"{entity['id']}的选择题缺少三个不同的真实干扰项")
    options = [correct] + alternatives[:3]
    seed = f"{entity['id']}/{key}"
    random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16)).shuffle(
        options
    )
    choices = dict(zip("ABCD", options, strict=True))
    return {
        "id": f"exam/{entity['id']}/{key}",
        "category": entity["category"],
        "entity_id": entity["id"],
        "character": entity.get("character", "shared"),
        "question_type": question_type,
        "question": question,
        "choices": choices,
        "answer": next(k for k, value in choices.items() if value == correct),
        "metadata": {
            "game_version": GAME_VERSION,
            "answer_sources": sources,
            "template_split": "exam",
        },
    }


def make_questions(
    entities: list[dict[str, Any]], cases: list[dict[str, Any]] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datagen.knowledge.prose import introduction, single_points

    for entity in entities:
        validate_fact_coverage(entity)
    if cases is None:
        from datagen.knowledge.applications import application_cases

        cases = application_cases()
    tt, et = templates("train"), templates("exam")
    seeds = {s["entity_id"]: s for s in load_json(HERE / "hidden_seeds.json")}
    train, exam = [], []
    for entity in entities:
        identity, category, name = entity["id"], entity["category"], entity["name_zh"]
        parameters = {"name": name, "kind": KINDS[category]}
        intro, sources = introduction(entity), _sources(entity)
        local = [
            qa_row(
                f"train/{identity}/intro/{i}",
                entity,
                t.format(**parameters),
                intro,
                sources,
                "introduction",
            )
            for i, t in enumerate(tt["introduction"])
        ]
        points = [
            p
            for p in single_points(entity)
            if not (type(p.get("answer")) in (int, float) and p["answer"] == 0)
        ]
        budget = 4 if category == "cards" else 3 if category == "monsters" else 2
        selected = points[:budget]
        if len(selected) == 1:
            selected = selected * 2
        for i, point in enumerate(selected):
            local.append(
                qa_row(
                    f"train/{identity}/point/{i}",
                    entity,
                    tt["single"][i // max(1, len(points)) % len(tt["single"])].format(
                        question=point["question"]
                    ),
                    point["answer_text"],
                    point["sources"],
                    "single_point",
                    point.get("answer"),
                )
            )
        for i in range(2):
            effect = _effect(entity, upgraded=bool(i and category == "cards"))
            answer = name + ("+" if i and category == "cards" else "")
            if i == 1:
                answer += f"（{entity['name_en']}）"
            local.append(
                qa_row(
                    f"train/{identity}/reverse/{i}",
                    entity,
                    tt["reverse"][i].format(effect=effect, **parameters),
                    f"这是{answer}。",
                    sources,
                    "reverse",
                )
            )
        applications = [
            c for c in cases if c["entity_id"] == identity and c["split"] == "train"
        ]
        if applications:
            case = applications[0]
            for i, t in enumerate(tt["application"]):
                local.append(
                    qa_row(
                        f"train/{identity}/application/{i}",
                        entity,
                        t.format(question=case["question"]),
                        case["answer_text"],
                        [case["source"]],
                        "application",
                        case["answer"],
                    )
                )
        seed = seeds.get(identity)
        if seed:
            local.append(
                qa_row(
                    f"train/{identity}/hidden",
                    entity,
                    tt["hidden"][0].format(question=seed["question"]),
                    seed["answer_text"],
                    [seed["source"]],
                    "hidden",
                )
            )
        if len(local) > 15:
            raise ValueError(f"{identity}超过每实体15条上限")
        train.extend(local)

        peers = [
            e for e in entities if e["category"] == category and e["id"] != identity
        ]
        peers.sort(key=lambda e: e.get("rarity") != entity.get("rarity"))
        exam.append(
            _choice_row(
                entity,
                "introduction",
                et["introduction"][0].format(name=name),
                _effect(entity),
                [_effect(e) for e in peers],
                "introduction",
                sources,
            )
        )
        numeric_points = [
            p
            for p in points
            if type(p.get("exam_value", p.get("answer"))) in (int, float)
            and p.get("exam_value", p.get("answer")) != 0
        ]
        for i, point in enumerate(numeric_points[: 2 if category == "cards" else 1]):
            context = point.get("exam_context", point.get("context", ""))
            label = point.get("exam_label", point.get("label", "主要数值"))
            question = et["numeric"][i % len(et["numeric"])].format(
                name=name, context=context, label=label
            )
            if question in {q["prompt"][1]["content"] for q in local}:
                question = f"{name}{context}，{label}有多少？"
            exam.append(
                {
                    "id": f"exam/{identity}/numeric/{i}",
                    "category": category,
                    "entity_id": identity,
                    "character": entity.get("character", "shared"),
                    "question_type": "numeric",
                    "question": question,
                    "answer": point.get("exam_value", point.get("answer")),
                    "metadata": {
                        "game_version": GAME_VERSION,
                        "answer_sources": point["sources"],
                        "template_split": "exam",
                    },
                }
            )
        if not numeric_points and seed:
            exam.append(
                {
                    "id": f"exam/{identity}/hidden",
                    "category": category,
                    "entity_id": identity,
                    "character": entity.get("character", "shared"),
                    "question_type": "hidden",
                    "question": et["hidden"][0].format(name=name),
                    "choices": seed["choices"],
                    "answer": seed["answer"],
                    "metadata": {
                        "answer_sources": [seed["source"]],
                        "game_version": GAME_VERSION,
                        "template_split": "exam",
                    },
                }
            )
        for case in [
            c for c in cases if c["entity_id"] == identity and c["split"] == "exam"
        ][:1]:
            exam.append(
                {
                    "id": f"exam/{identity}/application",
                    "category": category,
                    "entity_id": identity,
                    "character": entity.get("character", "shared"),
                    "question_type": "application",
                    "question": et["application"][0].format(scenario=case["question"]),
                    "answer": case["answer"],
                    "metadata": {
                        "game_version": GAME_VERSION,
                        "answer_sources": [case["source"]],
                        "template_split": "exam",
                    },
                }
            )
    train_questions = {q["prompt"][1]["content"] for q in train}
    if train_questions & {q["question"] for q in exam}:
        raise ValueError("训练与闭卷题出现相同题面")
    return train, exam


def open_questions(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from datagen.knowledge.prose import introduction

    rows = []
    for category in COUNTS:
        selected = [e for e in entities if e["id"] in SHOW_IDS[category]]
        for i, entity in enumerate(selected):
            question = templates("exam")["open"][i].format(
                name=entity["name_zh"], kind=KINDS[category]
            )
            rows.append(
                {
                    "id": f"open/{entity['id']}",
                    "category": category,
                    "entity_id": entity["id"],
                    "character": entity.get("character", "shared"),
                    "question_type": "open",
                    "auto_grade": False,
                    "question": question,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": question},
                    ],
                    "reference_answer": introduction(entity),
                    "metadata": {
                        "answer_sources": _sources(entity),
                        "template_split": "exam",
                    },
                }
            )
    return rows


def entity_document(
    entity: dict[str, Any], segments: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    from datagen.knowledge.prose import compact_document

    return compact_document(entity, segments)


def length_stats(values: list[int]) -> dict[str, int]:
    if not values:
        raise ValueError("长度统计要求非空输入")
    ordered = sorted(values)
    return {
        "n": len(values),
        "min": ordered[0],
        "median": ordered[len(values) // 2],
        "p95": ordered[math.ceil(len(values) * 0.95) - 1],
        "max": ordered[-1],
        "total": sum(values),
    }


def training_text(row: dict[str, Any]) -> str:
    return (
        row["text"]
        if row.get("loss_mode") == "full_text"
        else "\n".join(m["content"] for m in row["prompt"] + row["completion"])
    )


def _distribution(rows: list[dict[str, Any]], *, training: bool) -> dict[str, Any]:
    metadata = [r["metadata"] if training else r for r in rows]
    zeros = sum(
        type(r.get("answer_value") if training else r.get("answer")) in (int, float)
        and (r.get("answer_value") if training else r.get("answer")) == 0
        for r in metadata
    )
    return {
        "rows": len(rows),
        "by_category": dict(Counter(r["category"] for r in metadata)),
        "by_question_type": dict(Counter(r["question_type"] for r in metadata)),
        "per_entity": dict(Counter(r["entity_id"] for r in metadata)),
        "zero_answers": {
            "numerator": zeros,
            "denominator": len(rows),
            "fraction": zeros / len(rows),
        },
    }


def generate_preview(output: Path, preview: Path, tokenizer: Path) -> dict[str, Any]:
    from datagen.knowledge.applications import application_cases
    from datagen.knowledge.facts import sample_facts
    from datagen.knowledge.source import (
        engine_documents,
        extract_entity,
        public_source_budget,
    )

    count = token_counter(tokenizer)
    entities, cases = sample_facts(), application_cases()
    counts = Counter(e["category"] for e in entities)
    if counts != Counter(dict.fromkeys(COUNTS, 5)):
        raise ValueError("样例要求四类各5个实体")
    docs = [
        entity_document(e, extract_entity(e["category"], e["id"])) for e in entities
    ]
    engines, inventory = engine_documents(count)
    for doc in engines:
        doc.update(sample_type="engine_document", loss_mode="full_text")
        doc.setdefault("metadata", {"game_version": GAME_VERSION})
        if count(doc["text"]) > 6000:
            raise ValueError("公共引擎文档超过6000token")
    qa, exam = make_questions(entities, cases)
    manual = open_questions(entities)
    groups = {
        "entity_documents": docs,
        "engine_documents": engines,
        "qa": qa,
        "exam": exam,
        "open_exam": manual,
    }
    for key, rows in {**groups, "facts": entities, "applications": cases}.items():
        write_jsonl(output / "preview" / f"{key}.jsonl", rows)
    lengths = {
        key: length_stats(
            [
                count(training_text(r))
                if key in ("qa", "entity_documents", "engine_documents")
                else count(r["question"] + json_text(r.get("choices", {})))
                for r in rows
            ]
        )
        for key, rows in groups.items()
    }
    qa_hash = hashlib.sha256("".join(json_text(r) for r in qa).encode()).hexdigest()
    configs = {}
    for key, additions in {
        "qa_only": [],
        "qa_entity_code": docs,
        "qa_entity_engine_code": docs + engines,
    }.items():
        rows = qa + additions
        configs[key] = {
            "samples": len(rows),
            "tokens": sum(count(training_text(r)) for r in rows),
            "supervised_tokens": sum(
                count(r["text"])
                if r.get("loss_mode") == "full_text"
                else count(r["completion"][0]["content"])
                for r in rows
            ),
            "qa_sha256": qa_hash,
            "files": ["qa.jsonl"]
            + (["entity_documents.jsonl"] if additions else [])
            + (["engine_documents.jsonl"] if len(additions) > len(docs) else []),
            "stage": "preview",
            "trainer_ready": False,
        }
    estimates = {}
    for category, population in COUNTS.items():
        d = [r for r in docs if r["metadata"]["category"] == category]
        q = [r for r in qa if r["metadata"]["category"] == category]
        estimates[category] = {
            "sample_entities": 5,
            "entities": population,
            "qa_samples": round(len(q) * population / 5),
            "qa_tokens": round(
                sum(count(training_text(r)) for r in q) * population / 5
            ),
            "entity_documents": population,
            "entity_tokens": round(sum(count(r["text"]) for r in d) * population / 5),
        }
    engine_budget = public_source_budget(count)
    n = sum(e["qa_samples"] for e in estimates.values())
    t = sum(e["qa_tokens"] for e in estimates.values())
    de = sum(e["entity_tokens"] for e in estimates.values())
    engine_rows = engine_budget.get(
        "minimum_6000_token_documents", math.ceil(engine_budget["tokens"] / 6000)
    )
    projected = {
        "qa_only": {"samples": n, "tokens": t},
        "qa_entity_code": {"samples": n + sum(COUNTS.values()), "tokens": t + de},
        "qa_entity_engine_code": {
            "samples": n + sum(COUNTS.values()) + engine_rows,
            "tokens": t + de + engine_budget["tokens"],
        },
    }
    segments = [s for d in docs for s in d["metadata"]["sources"]]
    report = {
        "game_version": GAME_VERSION,
        "stage": "preview",
        "entity_counts": dict(counts),
        "length_tokens": lengths,
        "training_distribution": _distribution(qa, training=True),
        "exam_distribution": _distribution(exam, training=False),
        "open_exam_count": len(manual),
        "sample_configs": configs,
        "population_estimates": estimates,
        "projected_configs": projected,
        "entity_code": {
            "lines": sum(len(s["code"].splitlines()) for s in segments),
            "characters": sum(len(s["code"]) for s in segments),
            "tokens": sum(count(s["code"]) for s in segments),
        },
        "engine_inventory": inventory,
        "public_engine_budget": engine_budget,
        "tokenizer": str(tokenizer.relative_to(ROOT)),
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "token_count_scope": "正文，不含chat template和special tokens",
        "projection_method": "每类5个实体的均值乘该类目标实体数；公共代码按所列生产候选文件预算，篇数按6000token计算下界",
    }
    for filename, value in (
        ("report.json", report),
        ("config_manifests.json", configs),
    ):
        (output / "preview" / filename).write_text(
            json_text(value) + "\n", encoding="utf-8"
        )
    render_preview(preview, report, groups, entities)
    return report


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


def render_preview(
    path: Path,
    report: dict[str, Any],
    groups: dict[str, list[dict[str, Any]]],
    entities: list[dict[str, Any]],
) -> None:
    lines = [
        "# 机制知识数据样例 v0",
        "包含四类各5个实体的紧凑文档、自然语言训练问答、自动判分题和8道人工阅读开放题；本页每类展示2个完整例子、公共引擎文档展示2篇。其余样例保存在 `data/knowledge/v0/preview/`。机制讲解、派生问答与独立复核统计另列一节。本轮仅生成样例。",
        "## 统计",
    ]
    train, exam = report["training_distribution"], report["exam_distribution"]
    lines.append(
        _table(
            ["类别", "实体文档", "训练问答", "闭卷题", "开放题"],
            [
                [
                    LABELS[c],
                    report["entity_counts"][c],
                    train["by_category"].get(c, 0),
                    exam["by_category"].get(c, 0),
                    sum(r["category"] == c for r in groups["open_exam"]),
                ]
                for c in COUNTS
            ],
        )
    )
    all_types = list(
        dict.fromkeys(list(train["by_question_type"]) + list(exam["by_question_type"]))
    )
    lines.append(
        _table(
            ["题型", "训练问答", "闭卷题"],
            [
                [
                    TYPE_LABELS.get(k, k),
                    train["by_question_type"].get(k, 0),
                    exam["by_question_type"].get(k, 0),
                ]
                for k in all_types
            ],
        )
    )
    for title, distribution in (("训练问答", train), ("闭卷题", exam)):
        zero = distribution["zero_answers"]
        lines.append(
            f"{title}答案为0：{zero['numerator']}/{zero['denominator']}（分母为全部{title}，{zero['fraction']:.2%}）；按答案所指的数值统计，介绍段落中提及的0费不计作零答案。"
        )
    lines.append(
        _table(
            ["配置", "样例条数", "样例token", "全量估算条数", "全量估算token"],
            [
                [
                    k,
                    s["samples"],
                    s["tokens"],
                    report["projected_configs"][k]["samples"],
                    report["projected_configs"][k]["tokens"],
                ]
                for k, s in report["sample_configs"].items()
            ],
        )
    )
    lines.append(
        "全量实体与问答按每类5个样例的均值外推；公共引擎预算按已列文件的生产代码计数，估算篇数按每篇6000 token计算下界。三份配置复用同一份问答。token为本地Qwen3-4B tokenizer正文计数。"
    )
    lines.append(
        _table(
            ["文本", "篇数", "最短", "中位数", "P95", "最长", "token合计"],
            [
                [
                    {
                        "entity_documents": "实体文档",
                        "engine_documents": "公共引擎",
                        "qa": "训练问答",
                        "exam": "闭卷题",
                        "open_exam": "开放题",
                    }[k]
                ]
                + [v[f] for f in ("n", "min", "median", "p95", "max", "total")]
                for k, v in report["length_tokens"].items()
            ],
        )
    )
    lines.extend(
        [
            "## 统一系统提示",
            SYSTEM,
            "闭卷题库使用独立提示，要求只输出固定JSON；数值题答数字，选择题答字母。开放题使用普通中文回答，不自动判分。",
            "## 公共代码收录范围",
        ]
    )
    lines.append(
        f"本步收录 {len(groups['engine_documents'])} 篇、{report['length_tokens']['engine_documents']['total']} token；全量公共生产候选预算 {report['public_engine_budget']['tokens']} token。"
    )
    inventory = report["engine_inventory"]
    # 完整逐文件审计保存在report；正文列出覆盖数字和未收规则大文件。
    coverage = inventory.get("coverage", inventory.get("files", []))
    if isinstance(coverage, dict):
        coverage = coverage.get("files", [])
    lines.append("逐文件纳入数量、生产代码分母、覆盖比例和未收原因：")
    lines.append(
        _table(
            ["文件", "已收代码token／生产代码token", "覆盖比例", "其余代码安排"],
            [
                [
                    r["path"],
                    f"{r.get('code_tokens_included', 0)}／{r.get('production_tokens', 0)}",
                    f"{r['inclusion_ratio']:.2%}"
                    if r.get("production_tokens")
                    else "—（无生产代码）",
                    r.get("reason", ""),
                ]
                for r in coverage
            ],
        )
    )
    lines.extend(
        [
            "## 训练入口",
            "机制问答使用普通prompt/completion，回答区间计损失；文档直接分词、附EOS，全文计损失。现有train/sft需按sample_type分流校验与completion_mask构造。源码、引擎执行结果和版本覆盖依据仅保存在JSONL元数据。",
            "## 实体样例",
        ]
    )
    for category, identifiers in SHOW_IDS.items():
        lines.append("## " + LABELS[category])
        for identity in identifiers:
            doc = next(
                d
                for d in groups["entity_documents"]
                if d["metadata"]["entity_id"] == identity
            )
            lines.extend([doc["text"], "### 训练问答"])
            for i, row in enumerate(
                [r for r in groups["qa"] if r["metadata"]["entity_id"] == identity], 1
            ):
                lines.extend(
                    [
                        f"**{i}. {row['prompt'][1]['content']}**",
                        row["completion"][0]["content"],
                    ]
                )
            lines.append("### 闭卷题")
            for row in [r for r in groups["exam"] if r["entity_id"] == identity]:
                lines.append(row["question"])
                if row.get("choices"):
                    lines.append(
                        "\n".join(
                            f"- {key}. {value}" for key, value in row["choices"].items()
                        )
                    )
                lines.append("标准答案：`" + json_text({"答案": row["answer"]}) + "`")
            for row in [r for r in groups["open_exam"] if r["entity_id"] == identity]:
                lines.extend(
                    [
                        "### 开放题（人工阅读）",
                        row["question"],
                        "参考回答：" + row["reference_answer"],
                    ]
                )
    lines.append("## 公共引擎文档示例")
    for document in groups["engine_documents"][:2]:
        lines.extend(["### " + document["topic"], document["text"]])
    lines.extend(
        [
            "## 复现与许可",
            "`uv run python -m datagen.knowledge`\n\n`uv run pytest -q tests/test_knowledge_*.py`\n\n`uv run python -m eval.knowledge_exam --mock --input data/knowledge/v0/preview/exam.jsonl --output data/knowledge/v0/preview/mock_results.jsonl --concurrency 4`",
            "mock使用本地标准答案生成回复，服务端usage为null。引擎许可证和署名保存在同目录的LICENSE-engine.txt。",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
