"""重建原生基础知识v1：全量基础、多样问法、显式计算和格挡抵扣。

只读已发布full及原20实体事实；所有输出写入独立full_v1，绝不覆盖训练源。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datagen.knowledge import diverse_applications as applications
from datagen.knowledge import diversity, full, full_questions
from eval import knowledge_exam as exam_api

Record = dict[str, Any]
OUTPUT = full.ROOT / "data/knowledge/v0/full_v1"
SEED = 20261118
CALCULATION_POLICY = "calculation_last_line"


def read_rows(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def hashes(directory: Path) -> dict[str, str]:
    """校验源目录每个直接文件的字节，包含在训JSONL及旁文件。"""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def validate_json_answers(rows: list[Record]) -> Record:
    """真实监督正文与格式金标比对，布尔、数字、字符串不互换。"""
    checked = 0
    for row in rows:
        meta = row["metadata"]
        if meta.get("answer_format") != "json" and meta.get("format") != "json":
            continue
        expected = meta.get("format_answer_value", meta["answer_value"])
        grade = exam_api.grade_answer(row["completion"][0]["content"], expected)
        if not grade["correct"]:
            raise ValueError(f"JSON监督正文与原生类型/值不一致：{row['id']}")
        checked += 1
    return {
        "json_rows_checked": checked,
        "native_type_and_value_passed": checked,
        "mismatches": 0,
    }


def validate_calculations(rows: list[Record], cases: list[Record]) -> Record:
    applications_by_id = {
        case["id"]: case for case in cases if case["split"] == "train"
    }
    seen: set[str] = set()
    calculation_rows = []
    for row in rows:
        meta = row["metadata"]
        if meta.get("question_type") == "application":
            case_id = meta["case_id"]
            if case_id not in applications_by_id:
                raise ValueError(f"应用没有当前原生证据：{row['id']}")
            case = applications_by_id[case_id]
            if meta["answer_value"] != case["answer"]:
                raise ValueError(f"应用值与原生执行不符：{row['id']}")
            seen.add(case_id)
            calculation_rows.append(row)
        elif meta.get("answer_policy") == CALCULATION_POLICY:
            calculation_rows.append(row)
    if seen != set(applications_by_id):
        raise ValueError(
            f"有训练应用未进入正文：{sorted(set(applications_by_id) - seen)}"
        )
    for row in calculation_rows:
        text = row["completion"][0]["content"]
        meta = row["metadata"]
        has_operation = bool(re.search(r"[+\-＋－−×÷*/]|max|min|取整", text))
        # 固定药水值不受修正的规则可用12=12；真正应用必须有运算。
        if not re.search(r"[=＝]", text) or (
            not has_operation and meta.get("question_type") != "common_rule"
        ):
            raise ValueError(f"计算回答缺少算式：{row['id']}")
        if meta.get("format", meta.get("answer_format", "natural")) != "natural":
            raise ValueError(f"计算被变成短格式：{row['id']}")
        item = {
            "answer": meta["answer_value"],
            "answer_type": "number",
            "metadata": {"answer_policy": CALCULATION_POLICY},
        }
        if not exam_api.grade_question(text, item)["correct"]:
            raise ValueError(f"计算训练原文不能按自身末行协议判对：{row['id']}")
    return {
        "native_train_cases": len(applications_by_id),
        "represented_train_cases": len(seen),
        "calculation_rows": len(calculation_rows),
        "answers_with_derivation": len(calculation_rows),
        "missing_derivation": 0,
    }


def application_pairs(cases: list[Record]) -> Record:
    """原五卡数值场景按相同输入条件而非问题字符串分组。"""
    grouped: dict[str, set[bool]] = {}
    ids: dict[str, list[str]] = {}
    for case in cases:
        if (
            case["category"] != "cards"
            or case["entity_id"] not in applications.CARD_PATHS
        ):
            continue
        if "damage_before_block" in case["parameters"]:
            continue
        parameters = {
            key: value
            for key, value in case["parameters"].items()
            if key not in {"upgraded", "base_damage", "signed_base"}
        }
        key = json.dumps(
            [case["entity_id"], case["split"], parameters],
            ensure_ascii=False,
            sort_keys=True,
        )
        grouped.setdefault(key, set()).add(bool(case["upgraded"]))
        ids.setdefault(key, []).append(case["id"])
    missing = [
        ids[key] for key, variants in grouped.items() if variants != {False, True}
    ]
    if missing:
        raise ValueError(f"应用未做到相同条件升级配对：{missing}")
    return {
        "groups": len(grouped),
        "paired_groups": len(grouped),
        "unpaired_groups": [],
        "case_ids": ids,
    }


def random_samples(rows: list[Record], seed: int = SEED) -> tuple[list[Record], Record]:
    """固定种子分层不放回抽样，明确展示本次修复且保留普通记忆题。"""
    rng = random.Random(seed)
    selected: list[Record] = []
    taken: set[str] = set()
    predicates = [
        (
            "block_absorption",
            3,
            lambda m: "damage_before_block" in m.get("parameters", {}),
        ),
        (
            "application",
            3,
            lambda m: (
                m.get("question_type") == "application"
                and "damage_before_block" not in m.get("parameters", {})
            ),
        ),
        ("upgrade", 2, lambda m: m.get("question_type") == "upgrade"),
        (
            "memory",
            4,
            lambda m: (
                m.get("question_type") not in {"application", "upgrade"}
                and m.get("answer_policy") != CALCULATION_POLICY
            ),
        ),
    ]
    strata = {}
    for name, n, predicate in predicates:
        pool = [r for r in rows if r["id"] not in taken and predicate(r["metadata"])]
        if len(pool) < n:
            raise ValueError(f"随机抽样层不足：{name}: {len(pool)}/{n}")
        chosen = rng.sample(pool, n)
        strata[name] = {"population": len(pool), "sampled": n}
        selected.extend(chosen)
        taken.update(r["id"] for r in chosen)
    rng.shuffle(selected)
    return selected, {
        "seed": seed,
        "method": "按题型分层随机、不放回；各层按顺序扣除已选题",
        "strata": strata,
    }


def sample_markdown(rows: list[Record], receipt: Record) -> str:
    lines = [
        "# full_v1 训练问答原文随机12条",
        "",
        f"种子：{receipt['seed']}。{receipt['method']}。",
        "",
    ]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## {i}. `{row['id']}`", "", "```text"])
        for message in row["prompt"]:
            lines.extend([message["role"] + ":", message["content"], ""])
        lines.extend(["assistant:", row["completion"][0]["content"], "```", ""])
    return "\n".join(lines)


def data_card(report: Record) -> str:
    lines = [
        "# 原生基础知识 full_v1",
        "",
        "包括原full的1073实体、全量基础问答和源码，加上重生成的20实体多样问答、成对计算应用、公共规则及多组格挡抵扣；不合入结构知识或机制作者实验。",
        "",
        "旧full仅作只读输入，生成前后每个直接文件SHA256相同；当前训练读取不受覆盖影响。",
        "",
        "## 数量及正文token",
        "",
        "| 文件 | 条数 | tokens | 最大tokens |",
        "|---|---:|---:|---:|",
    ]
    for kind, stat in report["statistics"].items():
        lines.append(
            f"| {kind} | {stat['rows']} | {stat['tokens']} | {stat['max_tokens']} |"
        )
    lines.extend(
        ["", "## 训练配置", "", "| 配置 | 样本 | 正文tokens |", "|---|---:|---:|"]
    )
    for name, cfg in report["configs"].items():
        lines.append(f"| {name} | {cfg['samples']} | {cfg['tokens']} |")
    lines.extend(
        [
            "",
            "QA沿用prompt/completion、completion_only，文档沿用text、full_text；证据和审计只在metadata及旁文件。",
            "",
            "## 本次修复",
            "",
            "- 应用题所有正文先算式再结果，不参与短数字、判断、选择或JSON格式替换。",
            "- 计算考试metadata.answer_policy=calculation_last_line，只按末行数值评分；纯记忆数字与选择题保持原协议。训练侧应使用eval.knowledge_exam的item-aware评分接口。",
            "- 相同前提下对齐原版／升级版；合法不可升级与无法取得对应态的字段不伪造。完整统计见repair_audit.json。",
            "- 旧diverse的力量／格挡错标由源字段审计定位；旧全量和本版逐字段自查见repair_audit.json。",
            "- 新增原生合法场景验证的格挡吸收例，覆盖卡牌、药水与敌人，以及格挡不足、等额、过量、零格挡。",
            "",
            "原full仍有92个卡牌工厂变体字段及FOUL_POTION金币字段不可得，不用于数值QA；生产定义证据不冒充执行。原生审计复用来源及新增应用执行记录见audit.json/applications.jsonl；字段配对缺口详repair_audit.json。",
            "",
            "## 去重、分离与验收",
            "",
            "按完整问题／回答规范化去重，同题不同答案报错；不删除数字或否定词。训练和考试实际题面无交集。",
            "去重明细见report.json；文件hash、三种训练加载兼容及计算判分验证见validation.json。",
            "闭卷不进入任何训练manifest。最大单文档保留6000正文token上限。未修改train/，本生成器不启动训练。",
            "辅助paired_exam.jsonl及transfer_exam.jsonl克隆旧诊断题库，仅改计算输出协议，题面和金标不变；统计见exam_protocol_revision.json。",
            "",
            "## 随机样本",
            "",
            "random12.json及random12.md为固定种子按题型分层、不放回的真实训练行，未改写问答。",
            "",
            "## 复现",
            "",
            "```bash",
            "uv run python -m datagen.knowledge.full_v1",
            "```",
            "",
            "目录非空拒绝覆盖。输入来源和生成前后hash见source_provenance.json。",
        ]
    )
    return "\n".join(lines) + "\n"


def revised_benchmarks(output: Path, source: Path | None = None) -> Record:
    """只克隆辅助诊断题库的计算协议；旧题面、金标、文件均不修改。"""
    source = diversity.DEFAULT_OUTPUT / "preview" if source is None else source
    if source.resolve() == output.resolve():
        raise ValueError("新版诊断题库不能覆盖旧来源")
    names = ("paired_exam.jsonl", "transfer_exam.jsonl")
    if any((output / name).exists() for name in names):
        raise FileExistsError("不覆盖已有诊断题库")
    datasets = []
    for name in names:
        path = source / name
        before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        original = exam_api.load_questions(path)
        revised = exam_api.revise_calculation_protocol(original)
        for old, new in zip(original, revised, strict=True):
            if any(
                old.get(key) != new.get(key)
                for key in ("question", "answer", "choices")
            ):
                raise ValueError("协议修订改变题面或金标")
            exam_api.build_messages(new)
            content = (
                str(new["answer"])
                if new.get("metadata", {}).get("answer_policy") == CALCULATION_POLICY
                else json.dumps({"答案": new["answer"]}, ensure_ascii=False)
            )
            if not exam_api.grade_question(content, new)["correct"]:
                raise ValueError(f"修订诊断题协议失败：{new['id']}")
        full.write_jsonl(output / name, revised)
        exam_api.load_questions(output / name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before_hash:
            raise ValueError("诊断题来源发生变化")
        datasets.append(
            {
                "source": str(path),
                "source_sha256": before_hash,
                "output": str(output / name),
                "questions": len(revised),
                "policy_changed_questions": sum(
                    a != b for a, b in zip(original, revised, strict=True)
                ),
                "question_answer_choices_unchanged": True,
                "protocol_roundtrip_passed": len(revised),
            }
        )
    result = {"kind": "format_protocol_only", "datasets": datasets}
    full._json(output / "exam_protocol_revision.json", result)
    return result


def generate(
    output: Path = OUTPUT, source: Path = full.OUTPUT, *, seed: int = SEED
) -> Record:
    output, source = output.resolve(), source.resolve()
    if (
        output == source
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("full_v1必须与在训full分离")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"不覆盖任何既有产物：{output}")
    if (source / "BUILDING").exists():
        raise ValueError("源full尚未发布")
    before = hashes(source)
    output.mkdir(parents=True, exist_ok=True)
    (output / "BUILDING").write_text("修复版正在生成，未验收不得训练。\n")
    entities, added_evidence = full_questions.complete_numeric_upgrade_evidence(
        read_rows(source / "facts.jsonl")
    )
    count = full.token_counter(full.TOKENIZER)
    qa, exam = full_questions.make_questions(entities, seed=seed)
    diverse_entities, diverse_provenance = diversity._entities()
    cases = applications.application_cases() + applications.block_absorption_cases()
    rules = applications.common_rule_rows()
    diverse_qa, diverse_exam = diversity.make_questions(
        diverse_entities, cases, rule_rows=rules, seed=seed
    )
    for row in diverse_qa:
        row["metadata"]["source_dataset"] = "diverse_generator_rebuilt_for_full_v1"
    for row in qa + diverse_qa:
        if row["metadata"].get("answer_policy") == CALCULATION_POLICY:
            row["prompt"][0]["content"] += (
                "计算题先写算式和简短说明，最后一行只写数字结果。"
            )
    groups = {
        "qa": qa + diverse_qa,
        "exam": exam
        + [
            r
            for r in diverse_exam
            if r.get("metadata", {}).get("answer_policy") == CALCULATION_POLICY
        ],
        "entity_documents": read_rows(source / "entity_documents.jsonl"),
        "engine_documents": read_rows(source / "engine_documents.jsonl"),
    }
    dedup = {}
    for kind, rows in groups.items():
        groups[kind], dedup[kind] = full.deduplicate(
            rows, "qa" if kind == "qa" else "exam" if kind == "exam" else "document"
        )
    full.validate_schema(groups)
    full.validate_document_lengths(groups, count)
    train_questions = {r["prompt"][1]["content"] for r in groups["qa"]}
    if train_questions & {r["question"] for r in groups["exam"]}:
        raise ValueError("训练与闭卷存在相同实际题面")
    repairs = {
        "calculations": validate_calculations(groups["qa"], cases),
        "application_pairing": application_pairs(cases),
        "diverse_source": diverse_provenance,
        "numeric_evidence_completion": added_evidence,
        "numeric_upgrade_pairing": full_questions.audit_numeric_upgrade_pairs(
            entities, groups["qa"], groups["exam"]
        ),
        "old_full_field_semantics": full_questions.audit_question_semantics(
            entities, read_rows(source / "qa.jsonl"), read_rows(source / "exam.jsonl")
        ),
        "new_full_field_semantics": full_questions.audit_question_semantics(
            entities, groups["qa"], groups["exam"]
        ),
        "old_diverse_field_semantics": diversity.audit_field_semantics(
            diverse_entities, read_rows(diversity.DEFAULT_OUTPUT / "preview/qa.jsonl")
        ),
        "new_diverse_field_semantics": diversity.audit_field_semantics(
            diverse_entities, diverse_qa
        ),
    }
    repairs["json_answer_types"] = validate_json_answers(groups["qa"])
    repairs["old_full_json_answer_types"] = full_questions.audit_json_answer_types(
        read_rows(source / "qa.jsonl")
    )
    pairs = repairs["numeric_upgrade_pairing"]
    if any(v != pairs["teachable_pairs"] for v in pairs["covered_pairs"].values()):
        raise ValueError("全量可教学数值配对不完整")
    if (
        repairs["new_full_field_semantics"]["issues"]
        or repairs["new_full_field_semantics"]["fact_issues"]
    ):
        raise ValueError("全量字段语义自查未通过")
    if not repairs["new_diverse_field_semantics"]["passed"]:
        raise ValueError("多样字段语义自查未通过")
    report = copy.deepcopy(json.loads((source / "report.json").read_text()))
    report.update(
        stage="full_v1",
        publication_ready=False,
        training_started=False,
        statistics=full.statistics(groups, count),
        configs=full.manifests(groups, count),
        deduplication=dedup,
        seed=seed,
        qa_coverage=full_questions.coverage_report(
            entities, groups["qa"], groups["exam"]
        ),
    )
    for cfg in report["configs"].values():
        cfg.update(stage="full_v1", trainer_ready=False)
    for kind, rows in groups.items():
        full.write_jsonl(output / (kind + ".jsonl"), rows)
    full.write_jsonl(output / "facts.jsonl", entities)
    for name in (
        "inventory.json",
        "source_inventory.json",
        "audit.json",
        "LICENSE-engine.txt",
    ):
        (output / name).write_bytes((source / name).read_bytes())
    full.write_jsonl(output / "applications.jsonl", cases)
    full.write_jsonl(output / "common_rules.jsonl", rules)
    full._json(output / "repair_audit.json", repairs)
    full._json(output / "report.json", report)
    full._json(output / "config_manifests.json", report["configs"])
    samples, sampling = random_samples(groups["qa"], seed)
    full._json(output / "random12.json", samples)
    full._json(output / "random12_sampling.json", sampling)
    (output / "random12.md").write_text(sample_markdown(samples, sampling))
    (output / "DATA_CARD.md").write_text(data_card(report))
    revised_benchmarks(output)
    after = hashes(source)
    if before != after:
        raise ValueError("生成期间源full发生修改，停止发布")
    full._json(
        output / "source_provenance.json",
        {
            "source": str(source),
            "files_sha256_before": before,
            "files_sha256_after": after,
            "source_unchanged": True,
            "diverse_facts": diverse_provenance,
            "generator_sha256": {
                str(Path(__file__).relative_to(full.ROOT)): hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest()
            },
        },
    )
    validate_and_publish(output)
    return json.loads((output / "report.json").read_text())


def validate_and_publish(output: Path) -> Record:
    """独立复读落盘数据，验证训练原文和考试协议，再解除BUILDING。"""
    from train.sft.knowledge_data import load_rows

    if not (output / "BUILDING").exists():
        raise ValueError("仅验收尚未发布的构建，不重写发布版")
    groups = {
        key: read_rows(output / f"{key}.jsonl")
        for key in ("qa", "exam", "entity_documents", "engine_documents")
    }
    full.validate_schema(groups)
    count = full.token_counter(full.TOKENIZER)
    full.validate_document_lengths(groups, count)
    for key, rows in groups.items():
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"存在重复ID：{key}")
    questions = exam_api.load_questions(output / "exam.jsonl")
    calculation_exams = 0
    for item in questions:
        exam_api.build_messages(item)
        if item.get("metadata", {}).get("answer_policy") == CALCULATION_POLICY:
            content = f"0 + ({item['answer']}) = {item['answer']}\n{item['answer']}"
            calculation_exams += 1
        else:
            content = json.dumps({"答案": item["answer"]}, ensure_ascii=False)
        if not exam_api.grade_question(content, item)["correct"]:
            raise ValueError(f"考试协议自检失败：{item['id']}")
    loader_checks = {}
    for name in full.CONFIGS:
        rows, meta = load_rows(output, name)
        if meta["evaluation_files_loaded"]:
            raise ValueError("训练读入考试文件")
        loader_checks[name] = {"rows": len(rows), "exam_loaded": False}
    repairs = json.loads((output / "repair_audit.json").read_text())
    cases = read_rows(output / "applications.jsonl")
    observed = validate_calculations(groups["qa"], cases)
    validate_json_answers(groups["qa"])
    if observed != repairs["calculations"]:
        raise ValueError("落盘计算审计与生成时不同")
    block = [case for case in cases if "damage_before_block" in case["parameters"]]
    signatures = {
        split: {
            (
                c["parameters"]["direction"],
                c["parameters"]["damage_before_block"],
                c["parameters"]["block_before"],
            )
            for c in block
            if c["split"] == split
        }
        for split in ("train", "exam")
    }
    if signatures["train"] & signatures["exam"]:
        raise ValueError("格挡题的考试计算条件与训练重叠")
    provenance = json.loads((output / "source_provenance.json").read_text())
    if hashes(Path(provenance["source"])) != provenance["files_sha256_before"]:
        raise ValueError("发布前源full发生修改")
    report = json.loads((output / "report.json").read_text())
    report.update(publication_ready=True)
    for cfg in report["configs"].values():
        cfg["trainer_ready"] = True
    full._json(output / "report.json", report)
    full._json(output / "config_manifests.json", report["configs"])
    receipt = {
        "status": "passed",
        "schema": "preview_compatible",
        "source_full_unchanged": True,
        "train_loader": loader_checks,
        "calculation_training": observed,
        "exam_protocol": {
            "questions": len(questions),
            "calculation_last_line": calculation_exams,
            "passed": len(questions),
            "scope": "仅评分协议往返，不代表模型正确率",
        },
        "block_absorption": {
            "native_cases": len(block),
            "train": len(signatures["train"]),
            "exam": len(signatures["exam"]),
            "condition_intersection": 0,
        },
        "file_sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in (
                "qa.jsonl",
                "exam.jsonl",
                "entity_documents.jsonl",
                "engine_documents.jsonl",
                "facts.jsonl",
            )
        },
    }
    full._json(output / "validation.json", receipt)
    (output / "DATA_CARD.md").write_text(data_card(report))
    (output / "BUILDING").unlink()
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=full.OUTPUT)
    args = parser.parse_args()
    report = generate(args.output, args.source)
    print(
        json.dumps(
            {
                "status": "ready",
                "statistics": report["statistics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
