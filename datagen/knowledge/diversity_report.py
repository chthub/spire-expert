"""追加数据多样化工程集交付报告，不改历史实验章节。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from datagen.knowledge import structure as s

HEADING = "\n## 同20实体多样化短训工程集\n"


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_player_text(questions: list[dict[str, Any]]) -> None:
    """纯问答不泄露内部标识或夹具话术；代码证据保留在metadata。"""
    allowed = {"JSON", "MCTS", "PPO", "HTTP", "API"}
    for row in questions:
        content = "\n".join(m["content"] for m in row["prompt"] + row["completion"])
        identifiers = set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", content)) - allowed
        code_name = re.search(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", content)
        if identifiers or code_name or "ctx." in content or "夹具" in content:
            raise ValueError(f"训练正文含内部实现标识：{row['id']}")


def export_comparison_exams(directory: Path) -> dict[str, Any]:
    """保留原65题范围用于配对，另给10道条件留出题，不删原非卡应用题。"""
    baseline = rows(s.OUTPUT.parent / "exam.jsonl")
    explanations = rows(directory / "explanation_exam.jsonl")
    if len(baseline) != 65 or len(explanations) != 42:
        raise ValueError("配对题库范围应为65＋42，不能静默丢题")
    paired = baseline + explanations
    if len({r["id"] for r in paired}) != len(paired):
        raise ValueError("配对题库ID重复")
    s.jsonl(directory / "paired_exam.jsonl", paired)
    transfer = []
    cases = s.load(s.ROOT / "data/knowledge/v0/diverse/preview/application_cases.json")
    for case in cases:
        if case["split"] != "exam":
            continue
        transfer.append(
            {
                "id": "diverse/transfer/" + case["id"],
                "category": case["category"],
                "entity_id": case["entity_id"],
                "character": "shared",
                "question_type": "application",
                "question": "请独立计算并按规定格式给出结果：" + case["question"],
                "answer": case["answer"],
                "metadata": {
                    "game_version": "v0.111.0",
                    "answer_sources": [case["source"]],
                    "template_split": "exam",
                    "parameters": case["parameters"],
                    "upgraded": case["upgraded"],
                },
            }
        )
    if len(transfer) != 10:
        raise ValueError("五卡条件留出题必须为10条")
    s.jsonl(directory / "transfer_exam.jsonl", transfer)
    result = {
        "paired_exam.jsonl": {
            "questions": 107,
            "scope": "原65基本题不删；讲解42题中10题面修订，供本轮同题配对",
        },
        "transfer_exam.jsonl": {"questions": 10, "scope": "五卡训练之外的参数条件"},
        "exam.jsonl": {
            "questions": len(rows(directory / "exam.jsonl")),
            "scope": "新生成器辅助题，不替代旧65题的配对范围",
        },
    }
    s.save(directory / "evaluation_manifest.json", result)
    return result


def seal_reviewed_exams(directory: Path) -> dict[str, Any]:
    """仅按相同新指纹及独立题目检查封存审批，不沿用历史题面审批。"""
    path = directory / "explanation_exam.jsonl"
    approvals_path = directory / "independent_approvals.json"
    if not path.exists():
        return {"ready": False, "reason": "修订题尚未生成", "approved": 0}
    exams = rows(path)
    approvals = s.load(approvals_path) if approvals_path.exists() else {"approvals": []}
    indexed = {a["id"]: a for a in approvals["approvals"]}
    changed, approved, pending = 0, [], []
    for item in exams:
        revision = item["metadata"].get("quality_revision")
        if not revision:
            continue
        changed += 1
        approval = indexed.get(item["id"], {})
        review = approval.get("review", {})
        valid = (
            approval.get("fingerprint") == revision["new_fingerprint"]
            and review.get("id") == item["id"]
            and review.get("verdict") != "不成立"
            and all(
                review.get(key) is True
                for key in ("answer_valid", "not_leading", "unique_choice")
            )
        )
        if not valid:
            pending.append(item["id"])
            continue
        item["metadata"]["review"] = {
            "status": "approved_exam_scope",
            "kind": "exam",
            "fingerprint": revision["new_fingerprint"],
            "review_file": approval["review_file"],
            "raw_verdict": review.get("verdict"),
            "scope": "仅当前修订题与选项；历史完整声明的其它未改事实不在本轮重审批范围",
        }
        approved.append(item["id"])
    s.jsonl(path, exams)
    result = {
        "ready": changed > 0 and not pending,
        "revised": changed,
        "approved": len(approved),
        "pending": pending,
    }
    s.save(directory / "exam_review_validation.json", result)
    return result


def append_preview(preview: Path, directory: Path, report: dict[str, Any]) -> None:
    qa = rows(directory / "qa.jsonl")
    validate_player_text(qa)
    cases = s.load(s.ROOT / "data/knowledge/v0/diverse/preview/application_cases.json")
    entities = {e["id"]: e for e in rows(directory / "facts.jsonl")}
    by_card = defaultdict(list)
    for case in cases:
        if case["split"] == "train":
            by_card[case["entity_id"]].append(case["answer"])
    text = "\n本批只含原20实体的短训对照数据与4项公共规则补缺，不含前节的人工结构验收样例；全量尚未生成。用户已明确授权这份工程集用于训练侧短训，旧198条数据、旧审批和实验报告保留。\n"
    n, d = report["constrained"]["numerator"], report["constrained"]["denominator"]
    text += f"\n新增训练QA共{len(qa)}条，每实体26条；其中受格式约束{n}/{d}（分母为全部训练QA），自然长答{d - n}/{d}。介绍与单点问法各有10种可选模板，实际每实体抽取若干；英文名、语序和有信息前情均变化。五张数值牌各6道计算，升级／未升级成对，金标来自正常v0.111.0工厂和合法动作执行。\n"
    text += "\n### 原五卡的6个实测金标\n\n" + s.markdown_table(
        ["卡牌", "六个训练结果"],
        [[entities[k]["name_zh"], "、".join(map(str, v))] for k, v in by_card.items()],
    )
    text += "\n\n铭记死亡采用弃牌0、1、3张的升级配对；精确切击采用其它手牌0、3、8张，8张场景额外有5点力量。回响形态升级只移除虚无，不改变3点费用或1层效果；它的六题分别给出3—8点能量，考打出后剩余0—5点，未编造升级增益。\n"
    text += "\n### 输出格式与三组文件\n\n" + s.markdown_table(
        ["格式", "训练条数"], [[k, v] for k, v in report["formats"].items()]
    )
    text += "\n\n选择题只答字母、数值题只答数字、JSON唯一键为`答案`、判断只答`对`／`错`；格式指令分布在system与题面，具体措辞也变化。JSON数字保存为数值，不用带单位的句子替代。闭卷保留独立题面模板，同时训练已见相同JSON键名给法。\n\n"
    text += s.markdown_table(
        ["组别", "样本数", "正文token", "文件"],
        [
            [k, v["samples"], v["tokens"], "、".join(f"`{f}`" for f in v["files"])]
            for k, v in report["sample_configs"].items()
        ],
    )
    text += "\n\n三组共用同一份520条QA，实体文档20篇，第三组另含原13篇公共引擎文档。正文token为本地Qwen3-4B tokenizer长度，未含chat template与special tokens，也不是API使用量。配置与文件均在`data/knowledge/v0/diverse/preview/`；旧目录不覆写。原问答中灵魂插入位置、干瘪之手候选筛选、肌肉药水持续范围三条规则均保留，分别使用两种新问法。\n"
    text += "\n### 配对评测与独立条件留出\n\n`paired_exam.jsonl`为原65基本题＋修订42讲解题，共107题，保留原非卡应用题的评测覆盖；本轮短训各组共用这一份并重测step0。`transfer_exam.jsonl`另有五卡共10道训练条件以外的计算题。新生成器自带55题仍保存在`exam.jsonl`作为辅助，不拿不同题量直接比较旧实验。详细范围见`evaluation_manifest.json`。\n"
    text += "\n### 四个覆盖缺口\n\n- 精确切击保留负中间值，先计入力量再完成伤害结算：未升级、旁边8张牌、5力量，实测2；升级对照为5。\n- 格挡药水的格挡不受敏捷／脆弱影响：四种组合均为12；按无修正、仅脆弱、仅敏捷、两者都有的顺序，普通防御对应5、3、7、5，明确区分修正条件。\n- 公共伤害规则：先加力量，再乘易伤倍率1.5，最终向下取整；例如基础6、力量3且目标易伤时，实测13。\n- 虚弱0.75与易伤1.5合乘后只在最后取整；四组区分提前取整的实测值为10、11、14、19。\n\n18条规则讲解／计算均进入`qa_only`，不再依赖第三组源码才覆盖；精确切击与格挡药水实体文档也追加了对应生产调用与说明。\n"
    quality_path = directory / "quality_report.json"
    if quality_path.exists():
        quality = s.load(quality_path)
        text += "\n### 讲解题的题面线索检查\n\n完整复核42题，修订原报告的7题，另3题清除正确项独有算式；其余32题不改。过滤不依赖题目ID，检查题干直接给出所问条件、预告期限、仅做普通格挡减法及正确项独有推导。允许零弃牌作为‘求伤害’的条件，拒绝零弃牌直接问‘几次弃牌加成’。历史审批不改写；新题与原题、差异、旧新指纹及独审材料单独保存在`quality_report.json`、`review_input.json`。\n"
        text += (
            "\n独审状态以交付校验文件为准；质量guard不把正则检查当作完整语义证明。\n"
        )
        if quality["counts"]["all"] != 42:
            raise ValueError("讲解题库范围变化")
    text += "\n### 实际训练输入样例\n"
    for fmt in ("natural", "choice", "number", "json", "boolean"):
        candidates = [q for q in qa if q["metadata"]["format"] == fmt]
        candidate = next(
            (q for q in candidates if q["metadata"]["question_type"] == "application"),
            candidates[0],
        )
        text += f"\n#### {fmt}\n\n系统：{candidate['prompt'][0]['content']}\n\n问题：{candidate['prompt'][1]['content']}\n\n回答：{candidate['completion'][0]['content']}\n"
    text += "\n### 复现与验收入口\n\n```bash\nuv run python -m datagen.knowledge\nuv run python -m datagen.knowledge --rebuild-cases\nuv run pytest -q tests/test_knowledge_diverse_applications.py tests/test_knowledge_diversity.py tests/test_knowledge_exam_quality.py\nuv run python -m eval.knowledge_exam --mock --input data/knowledge/v0/diverse/preview/paired_exam.jsonl --output data/knowledge/v0/diverse/preview/mock_results.jsonl --concurrency 4\n```\n\n默认入口现生成新工程集，未来不会误走旧单问法入口。本轮未启动训练或模型性能评测；mock只检查数据读入与输出协议。本轮未执行全量生成。\n"
    s.replace_section(preview, HEADING, text)
    reader = "# 同20实体完整训练问答\n\n"
    for i, q in enumerate(qa, 1):
        reader += f"## 样例{i}\n\n系统：{q['prompt'][0]['content']}\n\n问题：{q['prompt'][1]['content']}\n\n回答：{q['completion'][0]['content']}\n\n"
    (directory / "sample_reader.md").write_text(reader)
