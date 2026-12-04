"""记忆实验的只读规格生成与独立 CPU 后处理；训练进程不得导入本模块。

uv run python -m train.sft.knowledge.retention prepare --data-dir DIR
uv run python -m train.sft.knowledge.retention score --data-dir DIR --input RAW.jsonl --output SUMMARY.json
raw 每行：set_name/id/content/finish_reason/epoch/global_step；可附 model/usage/messages。
输出汇总 JSON、同名前缀 .graded.jsonl、.md；允许重算覆盖，不修改原始生成记录。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from eval import knowledge_exam as exam

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "outputs/sft/knowledge-retention/input"
EXTRA_CLOSED_SETS = {"paired": "paired_exam.jsonl", "transfer": "transfer_exam.jsonl"}
RUBRIC_VERSION = "retention-v2"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            item = exam.strict_json(line)
            if not isinstance(item, dict):
                raise TypeError(f"{path}:{number} 必须为 JSON 对象")
            rows.append(item)
    return rows


def load_data(
    data_dir: Path, *, include_training: bool = True
) -> dict[str, list[dict[str, Any]]]:
    questions = exam.load_questions(data_dir / "exam.jsonl")
    explanation = data_dir / "explanation_exam.jsonl"
    if explanation.exists():
        questions += exam.load_questions(explanation)
    data = {"exam": questions}
    if include_training:
        data["training_qa"] = read_jsonl(data_dir / "qa.jsonl")
    for name, filename in EXTRA_CLOSED_SETS.items():
        path = data_dir / filename
        if path.exists():
            data[name] = exam.load_questions(path)
    for name, items in data.items():
        if len({item["id"] for item in items}) != len(items):
            raise ValueError(f"{name} 存在重复 id")
    return data


# 以下规则仅参与 CPU 后处理，不写入 eval-spec，也不由训练进程导入。
NUMERIC_TOKEN = re.compile(
    r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[零〇一二两三四五六七八九十百千万]+"
)
SEMANTIC_TERMS = (
    (r"生命", r"生命|血量|\bhp\b|health"),
    (r"伤害", r"伤害|damage"),
    (r"格挡", r"格挡|block"),
    (r"力量", r"力量|strength"),
    (r"敏捷", r"敏捷|dexterity"),
    (r"能量", r"能量|费用|energy"),
    (r"失去", r"失去|扣回|减去|移除|lose"),
    (r"减少", r"减少|降低|减去|reduce"),
    (r"增加", r"增加|提高|获得|increase|gain"),
    (r"回复", r"回复|恢复|治疗|heal|restore"),
    (r"免费", r"免费|0费|free"),
    (r"抽.*牌", r"抽.{0,10}(?:牌|张)|draw"),
    (r"抽牌堆", r"抽牌堆|draw pile"),
    (r"弃牌堆", r"弃牌堆|discard pile"),
    (r"能力牌", r"能力牌|power"),
    (r"灵魂", r"灵魂|soul"),
    (r"复制品", r"复制|副本|copy|copies"),
    (r"随机", r"随机|random"),
    (r"虚无", r"虚无|ethereal"),
    (r"移除虚无", r"(?:移除|去除|失去|不再有|remove).{0,8}(?:虚无|ethereal)"),
    (r"战斗开始", r"战斗开始|开战|start.{0,8}(?:combat|battle)"),
    (r"战斗结束", r"战斗结束|战斗胜利|战后|end.{0,8}(?:combat|battle)"),
    (r"回合结束", r"回合结束|回合末|end.{0,8}turn"),
    (r"升级后", r"升级|upgraded"),
)
MANUAL_RULES = {
    "train/REAVE/hidden": {
        "required_patterns": [
            r"随机|random",
            r"抽牌堆|draw pile",
            r"插入|放入|洗入|加入|insert",
        ],
        "forbidden_patterns": [
            r"(?:总是|一定|必定|固定)(?:放在|位于|在|到|于|放入)?(?:抽牌堆)?(?:底部|顶部)"
        ],
        "note": "必须说明随机插入抽牌堆；拒绝同时肯定固定顶部或底部。",
    },
    "train/MUMMIFIED_HAND/hidden": {
        "required_patterns": [
            r"优先|首先",
            r"基础(?:能量)?(?:费用|费).{0,6}(?:正|>0|大于0)",
            r"非X|非x|不是X|排除X",
            r"星(?:费|星).{0,8}(?:正|>0|大于0)",
            r"当前.{0,18}(?:支付|收费|消耗)",
            r"(?:找不到|没有|为空|不存在).{0,24}(?:再|扩大|放宽|逐级)",
        ],
        "forbidden_patterns": [
            r"所有手牌.{0,8}等概率",
            r"(?:不要求|不需要).{0,8}(?:支付|收费)",
        ],
        "note": "要求基础正费用、非X或正星费、当前收费及候选池逐级放宽。语义近似须人工抽查。",
    },
    "train/FLEX_POTION/hidden": {
        "required_patterns": [
            r"回合结束|回合末|end.{0,8}turn",
            r"力量|strength",
            r"扣回|失去|减少|移除|remove|lose",
        ],
        "forbidden_patterns": [r"永久|一直保留|不会.{0,8}(?:扣回|失去|移除)"],
        "note": "必须说明回合结束扣回临时力量，不能仅回答临时或输出数值。",
    },
    "train/ECHO_FORM/point/0": {
        "required_patterns": [r"升级|upgraded", r"(?:移除|去除|失去|不再有).{0,8}虚无"],
        "forbidden_patterns": [r"仍.{0,5}虚无|保留虚无|不会移除虚无"],
        "note": "升级移除虚无。",
    },
    "train/ECHO_FORM/point/1": {
        "required_patterns": [r"虚无|ethereal"],
        "forbidden_patterns": [r"(?:没有|不具备|移除|去除).{0,5}虚无"],
        "note": "基础版具有虚无；不能回答移除虚无。",
    },
    "train/MUMMIFIED_HAND/point/0": {
        "required_patterns": [
            r"基础(?:能量)?(?:费用|费).{0,4}正.{0,8}当前.{0,8}(?:收费|支付|需).{0,8}[、,;].*?当前.{0,8}(?:收费|支付|需).{0,8}[、,;].*?基础(?:能量)?(?:费用|费).{0,4}正.{0,8}[、,;].*?(?:全部|所有)手牌",
            r"第1个|首个|首先|第一个",
            r"非空|不为空",
        ],
        "forbidden_patterns": [r"所有手牌.{0,8}等概率"],
        "note": "四层候选池顺序及首个非空池；词法规则近似，允许人工逐题修订。",
    },
    "train/MUMMIFIED_HAND/point/1": {
        "required_patterns": [
            r"免费|0费",
            r"本回合|这个回合",
            r"打出",
            r"全局.{0,8}(?:费用|费).{0,8}修正",
        ],
        "forbidden_patterns": [r"永久|下回合|不受.{0,8}(?:费用|修正)"],
        "note": "本回合或直到打出，仍受全局费用修正。",
    },
}


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def numeric_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    # 一件遗物、一瓶药水为介绍语法，不是机制数值；一张牌等机制数量保留。
    text = re.sub(r"一(?:件|瓶)", "", text)
    return NUMERIC_TOKEN.sub(lambda match: str(exam._loose_number(match[0])), text)


def numeric_sequence(text: str) -> list[int | float]:
    normalized = numeric_text(text)
    values = []
    for match in NUMERIC_TOKEN.finditer(normalized):
        value = exam._loose_number(match[0])
        prefix = normalized[: match.start()].rstrip()
        if prefix.endswith("负") or (
            prefix.endswith("-") and not prefix[:-1].rstrip()[-1:].isdigit()
        ):
            value = -value
        values.append(value)
    return values


def entity_names(qa: list[dict[str, Any]]) -> dict[str, list[str]]:
    """从冻结 reverse completion 提取双语别名，不依赖外部数据库更新。"""
    names: dict[str, list[str]] = {}
    for item in qa:
        metadata = item.get("metadata", {})
        identity = metadata.get("entity_id")
        if not identity or metadata.get("question_type") != "reverse":
            continue
        text = item["completion"][0]["content"]
        aliases = names.setdefault(identity, [])
        chinese = re.match(r"这是([^。(（]+)", text)
        if chinese:
            aliases.append(chinese[1].rstrip("+＋ "))
        aliases.extend(re.findall(r"[（(]([A-Za-z][A-Za-z '\-]+)[）)]", text))
    return {
        identity: list(dict.fromkeys(aliases)) for identity, aliases in names.items()
    }


def condition_patterns(reference: str) -> list[str]:
    patterns = []
    for match in re.finditer(
        r"进阶\s*(\d+)\s*(?:[—–~至到-]\s*(\d+)|(起|及以上|以上))",
        numeric_text(reference),
    ):
        lower, upper = match[1], match[2]
        if upper:
            patterns.append(rf"(?:进阶|ascension)\s*{lower}\s*[—–~至到-]\s*{upper}")
        else:
            patterns.append(rf"(?:进阶|ascension)\s*{lower}\s*(?:起|及以上|以上|\+)")
    return patterns


STATE_MARKERS = {
    "upgrade": r"升级后|升级之后|升级以后|upgraded",
    "turn_end": r"回合结束|回合末|end.{0,8}turn",
    "combat_start": r"战斗开始|开战|start.{0,8}(?:combat|battle)",
    "combat_end": r"战斗结束|战斗胜利|战后|end.{0,8}(?:combat|battle)",
}


def condition_offsets(text: str) -> dict[str, list[int]]:
    normalized = numeric_text(text)
    return {
        name: [
            len(numeric_sequence(normalized[: match.start()]))
            for match in re.finditer(pattern, normalized, re.IGNORECASE)
        ]
        for name, pattern in STATE_MARKERS.items()
        if re.search(pattern, normalized, re.IGNORECASE)
    }


def build_rubrics(qa: list[dict[str, Any]]) -> dict[str, Any]:
    names = entity_names(qa)
    rubrics = {}
    for item in qa:
        reference = item["completion"][0]["content"]
        metadata = item.get("metadata", {})
        value = metadata.get("answer_value")
        question_type = metadata.get("question_type")
        manual = MANUAL_RULES.get(item["id"])
        if manual:
            kind = "semantic"
        elif type(value) in (int, float):
            kind = "scalar"
        elif question_type == "reverse":
            kind = "name"
        else:
            kind = "ordered_numeric_and_terms"
        required = [
            pattern
            for trigger, pattern in SEMANTIC_TERMS
            if re.search(trigger, reference)
        ]
        if manual:
            required = manual["required_patterns"]
        rubrics[item["id"]] = {
            "id": item["id"],
            "kind": kind,
            "entity_id": metadata.get("entity_id"),
            "question_type": question_type,
            "question": item["prompt"][-1]["content"],
            "reference": reference,
            "answer_value": value,
            "names": names.get(metadata.get("entity_id"), []),
            "require_name": question_type in ("reverse", "introduction"),
            "require_upgrade": question_type == "reverse" and "+" in reference,
            "forbid_upgrade": question_type == "reverse"
            and metadata.get("category") == "cards"
            and "+" not in reference,
            "ordered_numeric_sequence": numeric_sequence(reference),
            "condition_patterns": condition_patterns(reference),
            "condition_offsets": condition_offsets(reference),
            "required_patterns": required,
            "forbidden_patterns": manual.get("forbidden_patterns", [])
            if manual
            else [],
            "automatic_approximation": kind != "scalar",
            "note": manual["note"]
            if manual
            else (
                "提取唯一结果断言；不得用中间值命中标准答案。"
                if kind == "scalar"
                else "名称＋完整有序数值序列＋必要语义词与进阶条件；非逐字匹配仅为可复核近似。"
            ),
        }
    return {
        "schema_version": 1,
        "rubric_version": RUBRIC_VERSION,
        "entity_names": names,
        "rubrics": rubrics,
        "counts_by_kind": dict(Counter(row["kind"] for row in rubrics.values())),
        "rules": [
            "reference_exact_match 为 completion 去首尾空白后的完整字符串相等，独立辅助报告。",
            "scalar 不按目标数值是否出现判对；只接受唯一结果断言，或完全相同数值序列与必要词（无矛盾断言）。",
            "复杂文本对全部数值含进阶边界按出现顺序逐个比较；中文数字归一化；不使用无序数集合。",
            "进阶区间与阈值必须明确对应；有相同数值但进阶条件反转仍失败。",
            "名称反推题只接受一个已知实体，基础与升级标记分开；介绍题必须出现本实体中英文名称之一。",
            "hidden 与无数值机制题使用专门必需词及矛盾词规则，不能因无数值自动通过。",
            "所有非 exact 自动结果均建议人工抽查；同义改写、额外说明及语序变化可能产生假阴性，语义矛盾可能漏检。",
        ],
    }


def write_rubrics(data_dir: Path) -> dict[str, Any]:
    bundle = build_rubrics(load_data(data_dir)["training_qa"])
    (data_dir / "training-rubrics.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle


def load_rubrics(data_dir: Path, qa: list[dict[str, Any]]) -> dict[str, Any]:
    path = data_dir / "training-rubrics.json"
    bundle = (
        exam.strict_json(path.read_text(encoding="utf-8"))
        if path.exists()
        else build_rubrics(qa)
    )
    if set(bundle["rubrics"]) != {item["id"] for item in qa}:
        raise ValueError("training-rubrics 与训练原题 id 不一致，须重建或逐题补齐")
    for item in qa:
        if (
            bundle["rubrics"][item["id"]]["reference"]
            != item["completion"][0]["content"]
        ):
            raise ValueError(
                f"{item['id']} 的 rubric reference 与冻结 completion 不一致"
            )
    return bundle


def matched_entities(content: str, names: dict[str, list[str]]) -> list[str]:
    text = unicodedata.normalize("NFKC", content).casefold()
    found = []
    for identity, aliases in names.items():
        for alias in aliases:
            value = unicodedata.normalize("NFKC", alias).casefold()
            pattern = (
                rf"(?<![a-z]){re.escape(value)}(?![a-z])"
                if value.isascii()
                else re.escape(value)
            )
            if re.search(pattern, text):
                found.append(identity)
                break
    return found


def judge_training(
    content: str, rubric: dict[str, Any], names: dict[str, list[str]]
) -> dict[str, Any]:
    reference = rubric["reference"]
    exact = content.strip() == reference.strip()
    try:
        text = numeric_text(content)
    except (ValueError, OverflowError):
        return {
            "status": "unparseable_numeric",
            "correct": False,
            "reference_exact_match": exact,
            "rubric_id": rubric["id"],
            "rubric_kind": rubric["kind"],
            "review_required": True,
            "error": "回复含无法归一化的数值，拒绝当作目标值",
        }
    required = rubric["required_patterns"]
    missing = [
        pattern for pattern in required if not re.search(pattern, text, re.IGNORECASE)
    ]
    forbidden = []
    for pattern in rubric["forbidden_patterns"]:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            # “不是固定在底部”是正确否定；“随机，但实际固定在底部”仍冲突。
            if not re.search(
                r"不|并非", text[max(0, match.start() - 4) : match.start()]
            ):
                forbidden.append(match[0])
    if re.search(r"(?:以上|上述|前面).{0,8}(?:错误|不对)|实际反过来|答案相反", text):
        forbidden.append("明确推翻前述结论")
    if rubric["kind"] == "ordered_numeric_and_terms" and re.search(
        r"(?:不会|不能|没有|不)(?:获得|造成|提供|回复|增加|减少|抽|生成)|(?:不是|并非|不为|不等于|非)\s*\d",
        text,
    ):
        forbidden.append("明确否定参考答案中的效果或数值，需人工复核")
    observed_names = matched_entities(content, names)
    name_ok = not rubric["require_name"] or rubric["entity_id"] in observed_names
    name_assertions = []
    if rubric["kind"] == "name":
        name_ok = name_ok and observed_names == [rubric["entity_id"]]
        upgraded = any(
            re.search(
                rf"{re.escape(alias)}\s*\+|(?:升级版|升级后的|upgraded)\s*{re.escape(alias)}|{re.escape(alias)}\s*(?:升级版|升级后)",
                text,
                re.IGNORECASE,
            )
            for alias in rubric["names"]
        )
        if (rubric["require_upgrade"] and not upgraded) or (
            rubric.get("forbid_upgrade") and upgraded
        ):
            name_ok = False
        for match in re.finditer(
            r"(?:这是|名称[是为]|叫做|名字[是为]|答案[是为]|(?:实际|其实)[是为])\s*([^。;,\n(（]+)",
            text,
        ):
            asserted = matched_entities(match[1], names)
            name_assertions.append({"text": match[1], "entities": asserted})
            if asserted != [rubric["entity_id"]]:
                name_ok = False
    for alias in rubric["names"]:
        if re.search(
            rf"(?:不是|并非|不叫)\s*{re.escape(alias)}", content, re.IGNORECASE
        ):
            name_ok = False
    actual_sequence = numeric_sequence(content)
    conditions_ok = all(
        len(re.findall(pattern, text, re.IGNORECASE)) >= count
        for pattern, count in Counter(rubric["condition_patterns"]).items()
    )
    actual_offsets = condition_offsets(content)
    conditions_ok = conditions_ok and all(
        actual_offsets.get(key) == offsets
        for key, offsets in rubric.get("condition_offsets", {}).items()
    )
    extraction = None
    if rubric["kind"] == "scalar":
        try:
            extraction = exam.extract_loose_answer(
                content, "number", question=rubric.get("question", "")
            )
        except (ValueError, OverflowError):
            extraction = {
                "extraction_status": "invalid_numeric",
                "parsed_answer": None,
                "evidence": [],
            }
        numeric_ok = extraction[
            "extraction_status"
        ] == "extracted" and exam.answers_equal(
            extraction["parsed_answer"], rubric["answer_value"]
        )
        # 首回合等上下文包含额外数字时，仅允许完整有序序列一致的回退，禁止矛盾结果断言。
        if extraction["extraction_status"] == "no_answer" and not re.search(
            r"(?:\d|[一二三四五六七八九十])\s*(?:或|或者|/)\s*(?:\d|[一二三四五六七八九十])",
            text,
        ):
            numeric_ok = (
                actual_sequence == rubric["ordered_numeric_sequence"] and not missing
            )
        correct = numeric_ok and not forbidden
    elif rubric["kind"] == "name":
        correct = name_ok and not forbidden
    elif rubric["kind"] == "semantic":
        correct = name_ok and not missing and not forbidden
    else:
        correct = (
            name_ok
            and actual_sequence == rubric["ordered_numeric_sequence"]
            and conditions_ok
            and not missing
            and not forbidden
        )
        if not rubric["ordered_numeric_sequence"] and not required:
            correct = exact  # 没有覆盖的纯文本只报 exact，不能因空数值序列通过。
    claimed_result = None
    if extraction is not None and extraction["extraction_status"] == "extracted":
        value = extraction["parsed_answer"]
        if isinstance(value, (int, float)):
            claimed_result = value
    arithmetic = exam.check_answer_arithmetic(
        content,
        rubric.get("question", ""),
        claimed_result=claimed_result,
    )
    return {
        "status": "graded",
        "correct": bool(correct or exact) and not arithmetic["contradictory"],
        "arithmetic": arithmetic,
        "reference_exact_match": exact,
        "rubric_id": rubric["id"],
        "rubric_kind": rubric["kind"],
        "review_required": not exact,
        "missing_patterns": missing,
        "contradictions": forbidden,
        "name_ok": name_ok,
        "observed_entities": observed_names,
        "name_assertions": name_assertions,
        "observed_numeric_sequence": actual_sequence,
        "conditions_ok": conditions_ok,
        "observed_condition_offsets": actual_offsets,
        "scalar_extraction": extraction,
    }


def prepare_spec(
    data_dir: Path, output: Path | None = None, *, closed_only: bool = False
) -> dict[str, Any]:
    data = load_data(data_dir, include_training=not closed_only)
    spec = {
        "schema_version": 1,
        "eval_batch_size": 4,
        "sets": {
            name: [
                {
                    "id": item["id"],
                    "messages": exam.build_messages(item)
                    if name != "training_qa"
                    else item["prompt"],
                    "max_new_tokens": 512 if name == "training_qa" else 1024,
                }
                for item in items
            ]
            for name, items in data.items()
        },
        "score_command": [
            sys.executable,
            "-m",
            "train.sft.knowledge.retention",
            "score",
            "--data-dir",
            str(data_dir.resolve()),
            "--input",
            "{input}",
            "--output",
            "{output}",
        ],
    }
    target = output or data_dir / "eval-spec.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return spec


def metric(values: list[bool]) -> dict[str, Any]:
    total = len(values)
    correct = sum(values)
    return {
        "correct": correct,
        "total": total,
        "accuracy_denominator": total,
        "accuracy": correct / total if total else None,
    }


def score_records(
    data_dir: Path, records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_data(data_dir)
    index = {name: {item["id"]: item for item in items} for name, items in data.items()}
    rubric_bundle = (
        None  # closed-only 不读取或构建原题 rubric；首次评分 training_qa 才加载。
    )
    rows: list[dict[str, Any]] = []
    seen = set()
    for raw in records:
        if raw.get("record_type") in ("summary", "metadata"):
            continue
        name = raw["set_name"]
        identifier = raw["id"]
        if name not in index or identifier not in index[name]:
            raise ValueError(f"未知评测条目：{name}/{identifier}")
        content = raw["content"]
        if not isinstance(content, str):
            raise TypeError("content 必须为字符串，空回复用空字符串")
        key = (
            raw.get("model", "model"),
            raw.get("epoch"),
            raw.get("global_step"),
            raw.get("phase") or "evaluation",
            name,
            identifier,
        )
        if key in seen:
            raise ValueError(f"同一评测快照题目重复：{key}")
        seen.add(key)
        item = index[name][identifier]
        expected_messages = (
            exam.build_messages(item) if name != "training_qa" else item["prompt"]
        )
        if "messages" in raw and raw["messages"] != expected_messages:
            raise ValueError(f"{identifier} 的实际 messages 与冻结题库不符")
        row = {
            **raw,
            "model": key[0],
            "phase": key[3],
            "item": item,
            "truncated": raw.get("finish_reason")
            in ("length", "max_new_tokens", "max_length"),
            "incomplete_finish": raw.get("finish_reason") not in (None, "stop", "eos"),
            "scope": "public_engine"
            if item.get("category") == "engine"
            else ("entity" if name != "training_qa" else "training_qa"),
        }
        if name != "training_qa":
            strict = exam.grade_answer(content, item["answer"])
            loose = exam.grade_answer_loose(
                content, item["answer"], item.get("choices"), question=item["question"]
            )
            if row["incomplete_finish"]:
                strict.update(
                    correct=False,
                    error={
                        "type": "truncated"
                        if row["truncated"]
                        else "incomplete_finish",
                        "message": "回复未正常结束",
                    },
                )
            row.update(
                strict=strict,
                loose=loose,
                attribution="D"
                if not strict["correct"] and loose["correct"]
                else (
                    "strict_correct"
                    if strict["correct"]
                    else "content_incorrect_or_unresolved"
                ),
            )
        else:
            if rubric_bundle is None:
                rubric_bundle = load_rubrics(data_dir, data["training_qa"])
            rubric = rubric_bundle["rubrics"][identifier]
            judge = judge_training(content, rubric, rubric_bundle["entity_names"])
            strict = {"correct": judge["reference_exact_match"]}
            if row["incomplete_finish"]:
                judge["status"] = "content_evaluated_after_incomplete_finish"
                strict["correct"] = False
            row.update(training_judge=judge, rubric=rubric, strict=strict, loose=judge)
        rows.append(row)
    snapshots: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        snapshots.setdefault(
            (row["model"], row.get("epoch"), row.get("global_step"), row["phase"]), []
        ).append(row)
    summaries = []
    for (model, epoch, step, phase), snapshot in snapshots.items():
        result: dict[str, Any] = {
            "model": model,
            "epoch": epoch,
            "global_step": step,
            "phase": phase,
            "sets": {},
        }
        for name in data:
            selected = [row for row in snapshot if row["set_name"] == name]
            groups = {"all": selected}
            if name != "training_qa":
                groups.update(
                    {
                        scope: [row for row in selected if row["scope"] == scope]
                        for scope in ("entity", "public_engine")
                    }
                )
            scopes = {}
            for scope, group in groups.items():
                expected = (
                    len(data[name])
                    if scope == "all"
                    else sum(
                        (item.get("category") == "engine") == (scope == "public_engine")
                        for item in data[name]
                    )
                )
                stats: dict[str, Any] = {
                    "expected": expected,
                    "observed": len(group),
                    "complete": len(group) == expected,
                    "truncated": sum(row["truncated"] for row in group),
                    "incomplete_finish": sum(row["incomplete_finish"] for row in group),
                }
                if name == "training_qa" and not group:
                    stats.update(status="not_scheduled", ungraded=0)
                else:
                    for mode in ("strict", "loose"):
                        stats[mode] = metric([row[mode]["correct"] for row in group])
                    if name != "training_qa":
                        stats["semantic_review_required"] = sum(
                            row["loose"].get("review_required", False) for row in group
                        )
                        recovered = [row for row in group if row["attribution"] == "D"]
                        stats["strict_incorrect_loose_correct"] = len(recovered)
                        stats["recovered_by_strict_error"] = dict(
                            Counter(row["strict"]["error"]["type"] for row in recovered)
                        )
                    else:
                        stats.update(
                            status="complete" if stats["complete"] else "partial",
                            reference_exact_match=stats["strict"],
                            key_values_and_names=stats["loose"],
                            review_required=sum(
                                row["training_judge"]["review_required"]
                                for row in group
                            ),
                        )
                scopes[scope] = stats
            result["sets"][name] = scopes
        summaries.append(result)
    summary = {
        "schema_version": 1,
        "strict_is_primary": True,
        "rubric_version": rubric_bundle["rubric_version"]
        if rubric_bundle is not None
        else RUBRIC_VERSION,
        "loose_grader_version": exam.LOOSE_GRADER_VERSION,
        "training_strict_definition": "冻结 completion 去首尾空白的完整字符串相等；key_values_and_names 为可复核近似",
        "D_definition": "旧字段D仅表示严格错误且自动提取答案相符；人工全文语义D由独立audit提供。自动闭卷不审查算式或游戏推理，原题key另检验算式自洽与rubric。",
        "automatic_attribution_only": True,
        "expected_counts": {name: len(items) for name, items in data.items()},
        "records": len(rows),
        "snapshots": summaries,
    }
    return rows, summary


def summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 记忆实验实时评测",
        "",
        "闭卷严格为主指标；未完成快照按已生成题计分，并另列预期题数，不将缺失生成伪记为错误。",
        "training_qa 严格列为 reference exact match，宽松列为关键值/名称 rubric 近似；中间未安排训练原题时不计零分。",
        "",
        "截断记录保持严格失败；有唯一明确内容答案时宽松可计正确，截断题数单列。",
        "| 模型/阶段 | epoch | step | 集合/范围 | 已生成/预期 | 严格正确/分母 | 宽松正确/分母 | 截断题数 |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for snapshot in summary["snapshots"]:
        for name, scopes in snapshot["sets"].items():
            for scope, stats in scopes.items():
                if stats.get("status") == "not_scheduled":
                    lines.append(
                        f"| {snapshot['model']}/{snapshot.get('phase', 'evaluation')} | {snapshot['epoch']} | {snapshot['global_step']} | {name}/{scope} | 未安排 | 未安排 | 未安排 | — |"
                    )
                    continue
                scores = [
                    f"{stats[mode]['correct']}/{stats[mode]['accuracy_denominator']}"
                    if mode in stats
                    else "待 rubric"
                    for mode in ("strict", "loose")
                ]
                lines.append(
                    f"| {snapshot['model']}/{snapshot.get('phase', 'evaluation')} | {snapshot['epoch']} | {snapshot['global_step']} | {name}/{scope} | {stats['observed']}/{stats['expected']} | {scores[0]} | {scores[1]} | {stats['truncated']} |"
                )
    return "\n".join(lines) + "\n"


def audit_previous(source_root: Path) -> dict[str, Any]:
    models = {}
    for model in ("lora", "full"):
        format_rows, recovered = [], []
        paths = sorted((source_root / f"{model}_eval").glob("*.results.jsonl"))
        if not paths:
            raise ValueError(f"缺少上轮 {model} 逐题日志")
        for path in paths:
            for row in read_jsonl(path):
                if row.get("record_type") != "question":
                    continue
                item, content = row["item"], row["content"] or ""
                strict = exam.grade_answer(content, item["answer"])
                loose = exam.grade_answer_loose(
                    content,
                    item["answer"],
                    item.get("choices"),
                    question=item["question"],
                )
                result = {
                    "id": item["id"],
                    "question": item["question"],
                    "choices": item.get("choices"),
                    "answer": item["answer"],
                    "content": content,
                    "strict": strict,
                    "loose": loose,
                    "source": str(path),
                }
                if strict["error"] and strict["error"]["type"] == "format_error":
                    format_rows.append(result)
                if not strict["correct"] and loose["correct"]:
                    recovered.append(result)
        models[model] = {
            "format_errors": len(format_rows),
            "content_correct_among_format_errors": sum(
                row["loose"]["correct"] for row in format_rows
            ),
            "strict_incorrect_loose_correct": len(recovered),
            "recovered_by_strict_error": dict(
                Counter(row["strict"]["error"]["type"] for row in recovered)
            ),
            "format_rows": format_rows,
            "all_recovered_rows": recovered,
        }
    return {
        "schema_version": 1,
        "source_root": str(source_root),
        "strict_is_primary": True,
        "loose_grader_version": exam.LOOSE_GRADER_VERSION,
        "models": models,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser(
        "audit-previous", help="重判上轮 LoRA/full 逐题日志，单列格式错误及全部D类"
    )
    audit.add_argument(
        "--source-root",
        type=Path,
        default=ROOT / "outputs/sft/knowledge-preview-validation",
    )
    audit.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA.parent / "previous-format-errors.json",
    )
    prepare = commands.add_parser(
        "prepare", help="生成纯输入 spec，不含答案或 completion"
    )
    prepare.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    prepare.add_argument("--output", type=Path)
    prepare.add_argument(
        "--closed-only",
        action="store_true",
        help="只写 exam 及存在的 paired/transfer；不读取 QA 或生成原题 rubric",
    )
    rubrics = commands.add_parser(
        "rubrics", help="落盘逐题训练原题 rubric，支持人工审阅修订"
    )
    rubrics.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    score = commands.add_parser("score", help="独立后处理，允许对已有 records 反复重算")
    score.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    score.add_argument("--input", type=Path, required=True)
    score.add_argument(
        "--output",
        type=Path,
        required=True,
        help="汇总 JSON；逐题结果写同名前缀 .graded.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "audit-previous":
            report = audit_previous(args.source_root)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        model: {
                            key: value
                            for key, value in stats.items()
                            if not key.endswith("rows")
                        }
                        for model, stats in report["models"].items()
                    },
                    ensure_ascii=False,
                )
            )
        elif args.command == "rubrics":
            bundle = write_rubrics(args.data_dir)
            print(
                json.dumps(
                    {
                        "rubrics": len(bundle["rubrics"]),
                        "counts_by_kind": bundle["counts_by_kind"],
                    },
                    ensure_ascii=False,
                )
            )
        elif args.command == "prepare":
            spec = prepare_spec(
                args.data_dir, args.output, closed_only=args.closed_only
            )
            print(
                json.dumps(
                    {
                        "sets": {
                            name: len(items) for name, items in spec["sets"].items()
                        }
                    },
                    ensure_ascii=False,
                )
            )
        else:
            targets = [
                args.output,
                args.output.with_suffix(".graded.jsonl"),
                args.output.with_suffix(".md"),
            ]
            if len({path.resolve() for path in targets}) != len(targets):
                raise ValueError("汇总 JSON、逐题及 Markdown 输出路径不能重叠")
            if any(
                path.resolve() == args.input.resolve()
                or (path.exists() and path.samefile(args.input))
                for path in targets
            ):
                raise ValueError("任何输出都不能覆盖原始 records")
            start = time.perf_counter()
            rows, summary = score_records(args.data_dir, read_jsonl(args.input))
            summary["scoring_seconds"] = time.perf_counter() - start
            summary["source_input"] = str(args.input.resolve())
            summary["data_dir"] = str(args.data_dir.resolve())
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            graded = args.output.with_suffix(".graded.jsonl")
            graded.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    for row in rows
                ),
                encoding="utf-8",
            )
            args.output.with_suffix(".md").write_text(
                summary_markdown(summary), encoding="utf-8"
            )
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
