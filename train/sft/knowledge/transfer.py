"""只读审计：30轮C类错题所引用训练原题是否已经答对。

运行：uv run python -m train.sft.knowledge.transfer
不修改原始评分或errors30归因；原始key判定、人工复核key非exact后的结果、
以及reference_exact_match的保守下界分开报告。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from train.sft.knowledge.coverage import load_rows
from train.sft.knowledge.errors30 import HASHES, ROOT, snapshot_for

# 全部key pass但非exact训练回复已逐条阅读：LoRA7条、Full高学习率3条，
# Full低学习率与Code LoRA均0条。只改新增审查层，绝不回写Jude的training_judge。
NONEXACT_REVIEWS: dict[str, dict[str, tuple[bool, str]]] = {
    "lora_entity_lr2e-4": {},
    "full_qa_lr1e-5": {},
    "lora_qa_lr2e-4": {
        "train/MEMENTO_MORI/point/0": (
            True,
            "多记4点伤害是再增加4点伤害的用词偏差；未升级基础9、每弃一张额外4及本回合范围均正确，没有相反主张。",
        ),
        "train/REAVE/point/1": (
            True,
            "只把伤害为13改成伤害是13；升级状态、实体和数值均一致。",
        ),
        "train/MUMMIFIED_HAND/intro/0": (
            True,
            "句末免费打出缩为免费，保留打能力牌触发、一张随机手牌、本回合三个条件，属于动词省略而非机制变化。",
        ),
        "train/MUMMIFIED_HAND/intro/1": (
            True,
            "同一完整机制释义：只省略免费之后的打出，随机单张/能力触发/本回合时限均保留。",
        ),
        "train/MUMMIFIED_HAND/intro/2": (
            True,
            "只省略免费之后的打出，核心候选数量、随机性、触发类型和时限不变。",
        ),
        "train/AEONGLASS/intro/0": (
            True,
            "仅将6层凋萎存在之后的句号改逗号；生命A8、伤害/增益A9、段数及首次加大力度条件全部与参考相同。",
        ),
        "train/AEONGLASS/intro/2": (
            True,
            "仅一处句号改逗号，所有实体事实与数值/进阶条件完整保留。",
        ),
    },
    "full_qa_lr5e-5": {
        "train/ANGER/application/0": (
            False,
            "终值8正确，但把参考6+2=8改为6+2−8；所写计算式值为0，和宣称的8不一致，关键数值出现不代表完整推导正确。",
        ),
        "train/ANGER/application/1": (
            False,
            "明确写6+2−8=8，左边为0，等式错误；最终8碰巧正确，不能当作已完整答对训练计算题。",
        ),
        "train/MUMMIFIED_HAND/point/0": (
            False,
            "把基础费为正两处改为基础星费为正，排除了应同优先级的基础正能量费牌；候选池顺序规则实际改变，属于自动semantic rubric假阳性。",
        ),
    },
}

# 额外核对：所有C类证据中实际出现的key fail原题，均有可指出的内容错/漏。
# 这不把未审查的其他key fail样本当成已经人工定错。
C_KEY_FAIL_REVIEWS: dict[str, dict[str, str]] = {
    "lora_entity_lr2e-4": {
        "train/MEMENTO_MORI/point/0": "把基础版9伤害、弃牌系数4混成升级版11/5，原题即答错。",
        "train/PRECISE_CUT/application/0": "把减伤13−2×1=11改成13+2×1=16，符号、终值及算术均错误。",
        "train/FLEX_POTION/application/0": "把肌肉药水新增5写成2，已有2喝后答4而非7。",
    },
    "full_qa_lr1e-5": {
        "train/MUMMIFIED_HAND/intro/0": "将随机一张牌改成少一张牌，候选/免费效果语义改变，原题未完整答对。",
    },
    "lora_qa_lr2e-4": {
        "train/ANGER/intro/0": "费用0错写1；基础与升级伤害、复制品效果本身仍正确，不能据整题失败认定所有被考事实都未记住。",
        "train/PRECISE_CUT/intro/0": "费用0错写1；伤害13/16和其他手牌减2本身仍正确。",
        "train/REAVE/intro/0": "把能量费用写成1张灵魂，且遗漏生成灵魂和升级效果，回复不完整。",
        "train/MUMMIFIED_HAND/hidden": "将手牌候选规则答成优先稀有遗物，实体/候选类型错。",
        "train/MUMMIFIED_HAND/point/0": "候选池第三/第四级改成星费条件，且第一非空池误写为非X费或X费牌，核心顺序不正确。",
        "train/NIBBIT/intro/0": "省略切割的5格挡及A8变6；其他生命/伤害/哈气事实仍正确。",
        "train/FUZZY_WURM_CRAWLER/intro/0": "额外虚构A8酸液5伤害和A9吸入增加8力量，与参考的A0—8为4及始终+7冲突。",
    },
    "full_qa_lr5e-5": {},
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_training(
    run_name: str, training: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    expected_nonexact = {
        identifier
        for identifier, row in training.items()
        if row["training_judge"]["correct"]
        and not row["training_judge"]["reference_exact_match"]
    }
    if expected_nonexact != set(NONEXACT_REVIEWS[run_name]):
        raise ValueError(
            "key pass非exact样本集合改变，必须逐条追加语义审查，不能自动通过"
        )
    result = {}
    reviewed = []
    for identifier, source in training.items():
        judge = source["training_judge"]
        response = source["content"]
        reference = source["item"]["completion"][-1]["content"]
        exact = bool(judge["reference_exact_match"])
        if exact != (response.strip() == reference.strip()):
            raise ValueError("reference_exact_match与实际完整字符串比较不符")
        raw_key = bool(judge["correct"])
        manual = NONEXACT_REVIEWS[run_name].get(identifier)
        validated = raw_key if manual is None else manual[0]
        row = {
            "qa_id": identifier,
            "question": source["item"]["prompt"][-1]["content"],
            "reference": reference,
            "content": response,
            "training_judge_correct": raw_key,
            "reference_exact_match": exact,
            "key_pass_validated_after_review": validated,
            "manual_nonexact_review": manual is not None,
            "manual_review_reason": manual[1] if manual else None,
            "original_training_judge": judge,
            "original_key_false_positive": raw_key and not validated,
        }
        result[identifier] = row
        if manual:
            reviewed.append(row)
    return result, reviewed


def transfer_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_all = sum(row["all_evidence_qa_key_correct"] for row in rows)
    validated_all = sum(row["all_evidence_qa_validated_correct"] for row in rows)
    exact_all = sum(row["all_evidence_qa_reference_exact"] for row in rows)
    if not exact_all <= validated_all <= raw_all:
        raise ValueError("本批人工只否定key误判，exact下界应不超过复核后key证据数")
    return {
        "c_content_error_total": len(rows),
        "raw_training_judge": {
            "all_evidence_qa_correct_but_closed_book_wrong": raw_all,
            "some_evidence_qa_not_correct": len(rows) - raw_all,
        },
        "manual_validated_training_key": {
            "all_evidence_qa_correct_but_closed_book_wrong": validated_all,
            "some_evidence_qa_not_correct": len(rows) - validated_all,
        },
        "reference_exact_match_lower_bound": {
            "all_evidence_qa_exact_but_closed_book_wrong": exact_all,
            "some_evidence_qa_nonexact": len(rows) - exact_all,
        },
        "key_review_changes_all_pass_to_not_all_pass": raw_all - validated_all,
    }


def analyze_transfer(run_name: str, root: Path = ROOT) -> dict[str, Any]:
    source_dir = root / run_name / snapshot_for(run_name)
    hashes = {name: digest(source_dir / name) for name in HASHES[run_name]}
    if hashes != HASHES[run_name]:
        raise ValueError("原始30轮快照SHA256改变，不得复用旧训练原题语义审查")
    errors_path = root / "audit" / f"errors30_{run_name}.json"
    coverage_path = root / "audit" / "coverage.json"
    errors = json.loads(errors_path.read_text())
    coverage = json.loads(coverage_path.read_text())
    if errors["metadata"]["source_sha256"] != hashes:
        raise ValueError("errors30审查不属于同一份原始预测/评分")
    if errors["metadata"]["coverage_sha256"] != digest(coverage_path):
        raise ValueError("事实底表已变化，需先重做errors30逐题归因")
    facts = {row["question_id"]: row for row in coverage["questions"]}
    graded = load_rows(source_dir / "summary.graded.jsonl")
    training = {row["id"]: row for row in graded if row["set_name"] == "training_qa"}
    if len(training) != 198:
        raise ValueError("训练原题必须恰为198个唯一ID")
    training_review, nonexact_reviews = review_training(run_name, training)
    rows = []
    referenced_fail_ids = set()
    for error in errors["questions"]:
        if error["attribution"] != "c":
            continue
        if error["semantic_correct"]:
            raise ValueError("C类必须是语义内容错误，不纳入D格式错误")
        fact = facts[error["question_id"]]
        identifiers = fact["evidence_qa_ids"]
        if identifiers != error["evidence_qa_ids"] or not identifiers:
            raise ValueError("C类必须有同一coverage底表提供的非空QA证据")
        refs = [training_review[identifier] for identifier in identifiers]
        # 逐条训练证据用完整ID关联，绝不按实体名或数值撞匹配。
        all_key = all(row["training_judge_correct"] for row in refs)
        all_exact = all(row["reference_exact_match"] for row in refs)
        all_validated = all(row["key_pass_validated_after_review"] for row in refs)
        key_fail_ids = [
            row["qa_id"] for row in refs if not row["training_judge_correct"]
        ]
        validated_fail_ids = [
            row["qa_id"] for row in refs if not row["key_pass_validated_after_review"]
        ]
        referenced_fail_ids.update(key_fail_ids)
        row = {
            "question_id": error["question_id"],
            "scope": error["scope"],
            "entity_id": error["entity_id"],
            "question": error["question"],
            "choices": error["choices"],
            "answer": error["answer"],
            "closed_book_content": error["content"],
            "attribution": "c",
            "closed_book_error_reason": error["semantic_review_reason"],
            "needed_facts": fact["needed_facts"],
            "evidence_qa_ids": identifiers,
            "training_qa_evidence": refs,
            "all_evidence_qa_key_correct": all_key,
            "all_evidence_qa_reference_exact": all_exact,
            "all_evidence_qa_validated_correct": all_validated,
            "raw_key_failed_evidence_qa_ids": key_fail_ids,
            "validated_failed_evidence_qa_ids": validated_fail_ids,
            "diagnosis": "transfer_or_task_expression_failure"
            if all_validated
            else "evidence_qa_not_all_correct",
            "diagnosis_cn": "所引训练原题全部答对，仍在换问法/计算条件/选项任务下内容出错"
            if all_validated
            else "所引训练原题也有未完整答对者，暂不单归迁移失败",
        }
        rows.append(row)
    if len(rows) != errors["summary"]["counts"]["c"]:
        raise ValueError("C类分母与已交付归因结果不一致")
    if referenced_fail_ids != set(C_KEY_FAIL_REVIEWS[run_name]):
        raise ValueError("C证据中的key fail集合改变，需补充审查")
    for identifier in referenced_fail_ids:
        training_review[identifier]["manual_key_fail_review_reason"] = (
            C_KEY_FAIL_REVIEWS[run_name][identifier]
        )
    summary = transfer_summary(rows)
    by_scope = {
        scope: transfer_summary([row for row in rows if row["scope"] == scope])
        for scope in ("trained_entity", "public_engine")
    }
    examples = {}
    for name, predicate in {
        "validated_all_evidence_correct_but_closed_book_wrong": lambda row: row[
            "all_evidence_qa_validated_correct"
        ],
        "some_evidence_qa_not_correct_after_review": lambda row: (
            not row["all_evidence_qa_validated_correct"]
        ),
    }.items():
        candidates = [row for row in rows if predicate(row)]
        priority = {"exam/MEMENTO_MORI/application": 0, "exam/REAVE/introduction": 1}
        candidates.sort(key=lambda row: priority.get(row["question_id"], 2))
        examples[name] = {"available": len(candidates), "examples": candidates[:2]}
    original_training_counts = {
        "total": 198,
        "training_judge_correct": sum(
            row["training_judge_correct"] for row in training_review.values()
        ),
        "reference_exact_match": sum(
            row["reference_exact_match"] for row in training_review.values()
        ),
        "key_pass_nonexact_reviewed": len(nonexact_reviews),
        "key_nonexact_semantically_correct": sum(
            row["key_pass_validated_after_review"] for row in nonexact_reviews
        ),
        "key_nonexact_false_positive": sum(
            row["original_key_false_positive"] for row in nonexact_reviews
        ),
        "validated_key_pass_after_review": sum(
            row["key_pass_validated_after_review"] for row in training_review.values()
        ),
        "referenced_key_fail_reviewed": len(referenced_fail_ids),
    }
    return {
        "metadata": {
            "run": run_name,
            "epoch": 30,
            "global_step": errors["metadata"]["global_step"],
            "training_files": errors["metadata"]["training_files"],
            "attribution_scope": 107,
            "learning_curve_scope": 99,
            "public_engine_scope": 8,
            "source_directory": str(source_dir),
            "source_sha256": hashes,
            "errors30_sha256": digest(errors_path),
            "coverage_sha256": digest(coverage_path),
            "join": "每个C类内容错题使用coverage.evidence_qa_ids完整ID连接training_qa.training_judge.correct；每题所有已列QA都通过才计全部答对",
            "denominator": "计数单位是C类闭卷题；同一QA可能支持多题，每道闭卷题只计一次，未按QA数量加权",
            "review_policy": "全部key pass非exact原题逐条审查；exact相等作为保守直接证据；C证据中出现的key fail也逐条核对。未修改原始training_judge或errors30。",
            "lower_bound": "reference_exact_match下界要求该闭卷题的每条QA证据都与训练参考全文相等，不要求闭卷回复复述该原文",
            "diagnosis_limit": "原题未全通过是混合情况，部分整题错误出在费用等非当前闭卷所问字段，因此该组不能直接全归为没记住目标事实。",
            "nonexact_audit_reviewer": "审计助手逐条语义复核，未声称已由人类复审",
            "engine_documents_used": False,
            "new_model_calls": False,
        },
        "summary": summary,
        "by_scope": by_scope,
        "training_qa_summary": original_training_counts,
        "manual_key_pass_nonexact_reviews": nonexact_reviews,
        "manual_c_referenced_key_fail_reviews": [
            training_review[identifier] for identifier in sorted(referenced_fail_ids)
        ],
        "examples": examples,
        "questions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run", choices=list(NONEXACT_REVIEWS), action="append")
    args = parser.parse_args()
    reports = []
    for run_name in args.run or NONEXACT_REVIEWS:
        report = analyze_transfer(run_name, args.root)
        output = args.root / "audit" / f"transfer30_{run_name}.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        reduced = {
            "run": run_name,
            "output": str(output),
            "summary": report["summary"],
            "by_scope": report["by_scope"],
            "training_qa_summary": report["training_qa_summary"],
        }
        reports.append(reduced)
    summary_path = args.root / "audit" / "transfer30_summary.json"
    summary_path.write_text(
        json.dumps({"runs": reports}, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({"runs": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
