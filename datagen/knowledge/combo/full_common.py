"""全量数据的离线格式、身份归并和泄漏检查；不导入模拟器。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge.combo import SYSTEM
from datagen.knowledge.combo.pool_stats import normalize_card

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "data/knowledge/v0/full_combo"
PREVIEW_OUTPUT = ROOT / "data/knowledge/v0/preview_combo"
PREFIXES = {1: "pairs", 2: "turns", 3: "real", 4: "identify"}
ROLES = ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent")
Record = dict[str, Any]
FORMAT_SEED = 76161116


@cache
def catalog() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / "gamedb/v0.111.0/cards.json").read_text())
    }


def ensure_reference(output: Path) -> None:
    path = output / "availability_reference.json"
    if path.exists():
        return
    source = json.loads((PREVIEW_OUTPUT / "summary.json").read_text())
    reference: Record = {
        "game_version": source["game_version"],
        "source": "已通过的人工预览准入清单，正式覆盖检查不因本次采样失败而缩小",
        "layers": {},
    }
    for layer, prefix in PREFIXES.items():
        owner = "pairs" if layer == 4 else prefix
        audit = source[owner]["availability"]
        reference["layers"][str(layer)] = {
            key: audit[key]
            for key in ("usable_card_ids", "unavailable_reasons", "roles")
        }
    path.write_text(
        json.dumps(reference, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def json_line(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def read_rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}必须为JSON对象")
                yield row


def digest(value: Any) -> str:
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode()).hexdigest()


def question_key(row: Record) -> str:
    return str(
        row["metadata"].get("canonical_question_hash")
        or digest((row["layer"], re.sub(r"\s+", " ", row["question"]).strip()))
    )


def hand_ids(row: Record) -> list[str]:
    meta = row["metadata"]
    if "hand_card_ids" not in meta:
        raise ValueError(f"缺少完整初始手牌槽：{row['id']}")
    return [
        normalize_card(identifier, catalog()) for identifier in meta["hand_card_ids"]
    ]


def hand_key(row: Record) -> str:
    """升级合并、数量保留、不计顺序，也不以角色不同绕过手牌留出。"""
    return digest(sorted(hand_ids(row)))


def appeared_ids(row: Record) -> set[str]:
    meta = row["metadata"]
    return set(hand_ids(row)) | {
        normalize_card(i, catalog()) for i in meta.get("card_ids", [])
    }


def scene_key(row: Record) -> str:
    meta = row["metadata"]
    explicit = meta.get("scene_signature") or meta.get("state_signature")
    if explicit:
        return digest(explicit)
    return digest(
        {
            "character": meta.get("character"),
            "hand": hand_key(row),
            "fixture": meta.get("fixture"),
            "numeric_parameters": meta.get("numeric_parameters"),
            "source_seed": meta.get("source_seed", meta.get("seed")),
            "prefix": meta.get("prefix", meta.get("action_prefix")),
            "initial_state": meta.get("initial_state"),
        }
    )


def _json_option(row: Record) -> Record:
    keys = "、".join(str(k) for k in row["answer"])
    question = row["question"]
    if not re.search(r"(?:只|仅)?(?:输出|回答)JSON", question):
        question += f"\n只输出JSON，键为：{keys}。不要附加解释。"
    return {"question": question, "answer": row["answer"]}


def _letter_option(row: Record) -> Record | None:
    if set(row["answer"]) != {"选项"}:
        return None
    letter = row["answer"]["选项"]
    question = row["question"]
    if letter in ("甲", "乙", "丙", "丁"):
        pairs = tuple(zip("甲乙丙丁", "ABCD", strict=True))
        if not all(f"{left}：" in question for left, _ in pairs):
            return None
        for left, right in pairs:
            question = question.replace(f"{left}：", f"{right}：")
        letter = dict(pairs)[letter]
    if letter not in tuple("ABCD"):
        return None
    return {
        "question": question + "\n只输出一个选项字母（A/B/C/D），不要解释。",
        "answer": letter,
    }


def format_row(row: Record) -> Record:
    """保留answer引擎标签；response_answer与messages是实际格式目标。"""
    row = dict(row)
    meta = row["metadata"] = dict(row["metadata"])
    row["messages"] = [dict(message) for message in row.get("messages", [])]
    if row["messages"]:
        row["messages"][0] = {"role": "system", "content": SYSTEM}
    if "response_format" in meta and "response_answer" in row:
        return row
    meta["canonical_question_hash"] = question_key(row)
    options = row.pop("format_options", {})
    score = int(digest((FORMAT_SEED, row["id"]))[:16], 16) / 2**64
    selected = row["split"] == "exam" or score < 0.3
    style = "natural"
    actual: Any = row["answer_text"]
    if selected:
        style = "json"
        option = options.get("json") or _json_option(row)
        if row["split"] == "train":
            if number := options.get("number"):
                if isinstance(number.get("answer"), int) and not isinstance(
                    number["answer"], bool
                ):
                    key = number.get("answer_key")
                    if key is None:
                        key = next(
                            (
                                k
                                for k in ("总伤害", "最大伤害", "伤害", "结果")
                                if k in row["answer"]
                            ),
                            None,
                        )
                        if key is None and len(row["answer"]) == 1:
                            key = next(iter(row["answer"]))
                    if key in row["answer"]:
                        if number["answer"] != row["answer"][key]:
                            raise ValueError(
                                f"数字格式目标与引擎标签不一致：{row['id']}"
                            )
                        meta["response_answer_key"] = key
                        style, option = "number", number
            elif row["layer"] == 4 and (
                letter := options.get("letter") or _letter_option(row)
            ):
                style, option = "letter", letter
            elif len(row["answer"]) == 1 and not any(
                term in row["question"]
                for term in ("顺序", "哪些", "解释", "原因", "为什么")
            ):
                value = next(iter(row["answer"].values()))
                if isinstance(value, int) and not isinstance(value, bool):
                    style = "number"
                    meta["response_answer_key"] = next(iter(row["answer"]))
                    option = {
                        "question": row["question"] + "\n只回答一个整数，不要解释。",
                        "answer": value,
                    }
        row["question"] = option["question"]
        actual = option["answer"]
    response = (
        json.dumps(actual, ensure_ascii=False, allow_nan=False)
        if style == "json"
        else str(actual)
    )
    meta["response_format"] = style
    meta["format_instruction"] = style != "natural"
    row["response_answer"] = actual
    row["messages"] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": response},
    ]
    return row


def validate_row(row: Record) -> None:
    meta = row["metadata"]
    if meta.get("preview_only") is not False or meta.get("game_version") != "v0.111.0":
        raise ValueError(f"正式数据版本或preview_only错误：{row['id']}")
    if row["layer"] not in PREFIXES or row["split"] not in {"train", "exam"}:
        raise ValueError("未知层或划分")
    if not row["question"].strip() or "hand_card_ids" not in meta:
        raise ValueError("缺少题目或完整初手字段")
    if (
        not isinstance(row["answer"], dict)
        or not row["answer"]
        or not row["answer_text"].strip()
    ):
        raise ValueError(f"缺少引擎标签或中文解答：{row['id']}")
    messages = row["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"] or not messages[
        0
    ]["content"].startswith(SYSTEM):
        raise ValueError(f"messages结构错误：{row['id']}")
    if messages[1]["content"] != row["question"]:
        raise ValueError(f"question/messages不一致：{row['id']}")
    style = meta["response_format"]
    content = messages[2]["content"]
    if style == "json":
        if json.loads(content) != row["response_answer"]:
            raise ValueError("JSON响应不一致")
        if (
            not isinstance(row["response_answer"], dict)
            or not row["response_answer"]
            or any(
                k not in row["answer"] or v != row["answer"][k]
                for k, v in row["response_answer"].items()
            )
        ):
            raise ValueError("JSON格式目标与引擎标签不一致")
    elif style == "natural":
        if (
            content != row["answer_text"]
            or row["response_answer"] != row["answer_text"]
        ):
            raise ValueError("自然语言响应不一致")
    elif style == "number":
        if content != str(row["response_answer"]) or not re.fullmatch(
            r"-?\d+", content
        ):
            raise ValueError("数字格式错误")
        if row["response_answer"] != row["answer"].get(meta.get("response_answer_key")):
            raise ValueError("数字格式目标与引擎标签不一致")
    elif style == "letter":
        if content != row["response_answer"] or content not in tuple("ABCD"):
            raise ValueError("选项字母格式错误")
        expected = row["answer"].get("选项")
        if not isinstance(expected, str):
            raise ValueError("引擎标签缺少选项字符串")
        expected = dict(zip("甲乙丙丁", "ABCD", strict=True)).get(expected, expected)
        if content != expected:
            raise ValueError("字母格式目标与引擎标签不一致")
    else:
        raise ValueError(f"未知格式：{style}")
    visible = (row["question"] + row["answer_text"]).replace("JSON", "")
    if re.search(r"[（(]升级[）)]", visible):
        raise ValueError(f"升级牌名须统一X+：{row['id']}")
    if re.search(
        r"[＋+](?:活力|敏捷|力量|集中)0(?![\d.])|(?<!\d)1击共", row["answer_text"]
    ):
        raise ValueError(f"冗余算式：{row['id']}")
    if any(
        term in visible for term in ("非最终预览", "完成一次公开选牌", "目标牌未升级")
    ):
        raise ValueError(f"未清理附注：{row['id']}")
    if any(
        word not in {"max", "min", "floor", "ceil"}
        for word in re.findall(r"[A-Za-z_]{3,}", visible)
    ):
        raise ValueError(f"未本地化内容：{row['id']}")
    hand_ids(row)
    if (primary := meta.get("primary_card_id")) and normalize_card(
        primary, catalog()
    ) not in appeared_ids(row):
        raise ValueError(f"主牌未出现在实际手牌或题意中：{row['id']}")
    json.dumps(row, ensure_ascii=False, allow_nan=False)
