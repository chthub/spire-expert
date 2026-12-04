"""闭卷知识评测：JSONL 逐题结果，末行 summary；仅依赖标准库。

示例：uv run python -m eval.knowledge_exam --mock --input questions.jsonl \
    --output results.jsonl --concurrency 4
真实调用需 --model 与至少一个 --base-url（含 /v1）；多个地址按输入顺序轮询。
mock 的标准答案只用于本地生成回复，所有模式的请求都只包含 question / choices。
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import ssl
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

SYSTEM_PROMPT = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
    '只输出完整 JSON：{"答案":...}；选择题答选项字母，数值题答数字。'
)
CALCULATION_LAST_LINE = "calculation_last_line"
JSON_OBJECT = "json_object"
ANSWER_POLICIES = (CALCULATION_LAST_LINE, JSON_OBJECT)
# 是非题：训练与题库统一用 JSON 布尔；评分把“是/否/true/false”视为同一答案。
YES_NO_ALIASES = {
    "是": True,
    "否": False,
    "true": True,
    "false": False,
    # 题面问“会不会／能不能”时的等价作答（仅布尔金标、yes_no_equivalent 时生效）。
    "会": True,
    "不会": False,
    "能": True,
    "不能": False,
}
# 分项报告的题目元数据维度（缺省时不输出该分项）。
METADATA_DIMENSIONS = ("source_class", "exam_skill", "template_seen")
CALCULATION_SYSTEM_PROMPT = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
    "计算题可以先写一行算式，最后一行只给出一个有限数值。"
    "最后一行可以写成“答案：16”或“16 点”，不要写公式、多个数值或 JSON。"
    "评分只取最后一个非空行的数值。"
)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
LOOSE_GRADER_VERSION = "retention-extract-v2"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复 JSON 字段：{key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise ValueError(f"无效 JSON 数值：{value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON 数值超出有限范围")
    return number


def strict_json(text: str) -> Any:
    """拒绝重复键、NaN、Infinity、溢出以及 JSON 前后的非空白文本。"""
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
        parse_float=_finite_float,
    )


def _answer_policy(item: dict[str, Any]) -> str | None:
    """显式 policy 只适用于原生数值题；缺省沿用原有严格 JSON 协议。"""
    metadata = item.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError("metadata 必须为对象")
    if "answer_policy" not in metadata:
        return None
    policy = metadata["answer_policy"]
    if policy not in ANSWER_POLICIES:
        raise ValueError("未知 metadata.answer_policy")
    if policy == JSON_OBJECT:
        if (
            not isinstance(item.get("answer"), dict)
            or not item["answer"]
            or "choices" in item
        ):
            raise ValueError("json_object 仅适用于无 choices、answer 为非空对象的题目")
        return policy
    if (
        item.get("answer_type") != "number"
        or type(item.get("answer")) not in (int, float)
        or (type(item["answer"]) is float and not math.isfinite(item["answer"]))
        or "choices" in item
        or item.get("question_type") in ("choice", "multiple_choice", "选择", "选择题")
    ):
        raise ValueError(
            "calculation_last_line 仅适用于无 choices、answer_type=number、"
            "answer 为原生有限数字的非选择题"
        )
    return policy


def load_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    ids: set[tuple[type, Any]] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = strict_json(line)
                if not isinstance(item, dict):
                    raise TypeError("题目必须为 JSON 对象")
                required = {
                    "id",
                    "category",
                    "question_type",
                    "character",
                    "question",
                    "answer",
                }
                if missing := required - item.keys():
                    raise ValueError(f"缺少字段：{', '.join(sorted(missing))}")
                identifier = item["id"]
                if type(identifier) not in (str, int) or identifier == "":
                    raise ValueError("id 必须为非空字符串或整数")
                identity = (type(identifier), identifier)
                if identity in ids:
                    raise ValueError("id 重复")
                for key in ("category", "question_type", "question"):
                    if not isinstance(item[key], str) or not item[key].strip():
                        raise ValueError(f"{key} 必须为非空字符串")
                if item["character"] is not None and (
                    not isinstance(item["character"], str)
                    or not item["character"].strip()
                ):
                    raise ValueError("character 必须为非空字符串或 null（通用题）")
                if "choices" in item and not isinstance(item["choices"], dict):
                    raise ValueError("choices 必须为对象")
                if "system_prompt" in item and (
                    not isinstance(item["system_prompt"], str)
                    or not item["system_prompt"].strip()
                ):
                    raise ValueError("system_prompt 必须为非空字符串")
                _answer_policy(item)
                ids.add(identity)
                questions.append(item)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"第 {line_number} 行：{exc}") from exc
    if not questions:
        raise ValueError("输入题库为空")
    return questions


def build_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """白名单构造输入；不传答案、角色标签、来源或其他元数据。"""
    user = {"question": item["question"]}
    if "choices" in item:
        user["choices"] = item["choices"]
    system = SYSTEM_PROMPT
    if item.get("question_type") == "mechanism_explanation":
        from datagen.knowledge import MECHANISM_EXAM_SYSTEM

        system = MECHANISM_EXAM_SYSTEM
    if "system_prompt" in item:
        system = item["system_prompt"]
    if _answer_policy(item) == CALCULATION_LAST_LINE:
        # policy 决定计算题输出协议，避免沿用题目中的旧 JSON 指令。
        system = CALCULATION_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(user, ensure_ascii=False, allow_nan=False),
        },
    ]


def revise_calculation_protocol(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """深复制旧考试，仅修订无选项、原生有限数值 application 的输出协议。

    不改题面、金标、选项、原 system_prompt 或已有审稿证据；metadata 中记录
    exam_protocol_revision，原审稿只作历史证据，不表示新协议经过重新审稿。
    不读写文件；重复调用保持结果不变。已符合目标协议的题目直接保留。
    """
    revised = deepcopy(items)
    for item in revised:
        answer = item.get("answer")
        if (
            item.get("question_type") != "application"
            or type(answer) not in (int, float)
            or (type(answer) is float and not math.isfinite(answer))
            or "choices" in item
        ):
            continue
        metadata = item.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("metadata 必须为对象")
        if (
            metadata.get("answer_policy") == CALCULATION_LAST_LINE
            and item.get("answer_type") == "number"
        ):
            continue
        previous_system = build_messages(item)[0]["content"]
        metadata["exam_protocol_revision"] = {
            "kind": "format_protocol_only",
            "description": "仅修订输出与评分协议；题面、金标和选项不变。",
            "previous_answer_policy": {
                "present": "answer_policy" in metadata,
                "value": metadata.get("answer_policy"),
            },
            "previous_answer_type": {
                "present": "answer_type" in item,
                "value": item.get("answer_type"),
            },
            "previous_system_prompt": previous_system,
            "original_review": deepcopy(metadata.get("review")),
            "review_scope": "原审稿保留为历史证据；本次格式协议修订未重新审稿。",
            "previous_revision": deepcopy(metadata.get("exam_protocol_revision")),
        }
        metadata["answer_policy"] = CALCULATION_LAST_LINE
        item["answer_type"] = "number"
    return revised


def yes_no_value(value: Any) -> bool | None:
    """是非答案归一：布尔原样返回；“是/否/true/false”（去空白与句末标点）映射为布尔。"""
    if type(value) is bool:
        return value
    if isinstance(value, str):
        return YES_NO_ALIASES.get(value.strip().rstrip("。.!！").casefold())
    return None


def answers_equal(actual: Any, expected: Any, *, yes_no: bool = False) -> bool:
    """递归精确比较；数值无容差，bool 与数字分开，数组保留顺序。

    yes_no=True 时是非答案按 yes_no_value 等价：布尔金标接受“是/否/true/false”
    字符串，“是/否”字符串金标也接受布尔；数字 0/1 仍不算布尔。缺省沿用旧协议。
    """
    if type(actual) in (int, float) and type(expected) in (int, float):
        return actual == expected
    if yes_no and (
        type(expected) is bool
        or (isinstance(expected, str) and expected in ("是", "否"))
    ):
        left, right = yes_no_value(actual), yes_no_value(expected)
        if left is not None and right is not None:
            return left == right
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            answers_equal(actual[key], value, yes_no=yes_no)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            answers_equal(a, b, yes_no=yes_no)
            for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def yes_no_enabled(item: dict[str, Any]) -> bool:
    """题目元数据 yes_no_equivalent=true 时，严格分也把“是/否/true/false”视为同一答案。"""
    metadata = item.get("metadata")
    return isinstance(metadata, dict) and metadata.get("yes_no_equivalent") is True


def answer_key(item: dict[str, Any]) -> str:
    """英文题库（metadata.language=en）的 JSON 字段为 answer，其余为“答案”。"""
    metadata = item.get("metadata")
    return (
        "answer"
        if isinstance(metadata, dict) and metadata.get("language") == "en"
        else "答案"
    )


def grade_answer(
    content: str, expected: Any, *, yes_no: bool = False, key: str = "答案"
) -> dict[str, Any]:
    try:
        parsed = strict_json(content)
        if not isinstance(parsed, dict) or set(parsed) != {key}:
            raise ValueError("回复必须为仅含唯一答案字段的 JSON 对象")
    except (ValueError, TypeError, RecursionError):
        return {
            "correct": False,
            "parsed_answer": None,
            "error": {
                "type": "format_error",
                "message": "回复不符合完整 JSON 答案格式",
            },
        }
    correct = answers_equal(parsed[key], expected, yes_no=yes_no)
    return {
        "correct": correct,
        "parsed_answer": parsed[key],
        "error": None
        if correct
        else {"type": "wrong_answer", "message": "答案与标准答案不符"},
    }


_LAST_LINE_NUMBER = re.compile(
    r"(?:答案\s*[:：]\s*)?"
    r"(?P<number>[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
    r"\s*(?:点|层|次|张|个|滴|枚|回合|点伤害|点格挡|点生命|点能量)?"
)


def grade_question(content: str, item: dict[str, Any]) -> dict[str, Any]:
    """按题目协议严格评分；计算题只取最后非空行，前置算式不参与主分数。

    保留 grade_answer(content, expected) 的旧行为。调用方应保存完整 content，
    无需也不应在模型端或存档前截取末行。
    """
    policy = _answer_policy(item)
    if policy is None:
        return grade_answer(
            content, item["answer"], yes_no=yes_no_enabled(item), key=answer_key(item)
        )
    if policy == JSON_OBJECT:
        return grade_json_object(content, item["answer"])
    last_line = next(
        (line.strip() for line in reversed(content.splitlines()) if line.strip()), ""
    )
    try:
        match = _LAST_LINE_NUMBER.fullmatch(last_line)
        if match is None:
            raise ValueError("末行不是单个数值")
        token = match["number"]
        actual = (
            int(token) if re.fullmatch(r"[+-]?[0-9]+", token) else _finite_float(token)
        )
    except (ValueError, OverflowError):
        return {
            "correct": False,
            "parsed_answer": None,
            "error": {
                "type": "format_error",
                "message": "最后非空行必须只含单个有限数值，可带答案前缀或单位",
            },
        }
    correct = answers_equal(actual, item["answer"])
    return {
        "correct": correct,
        "parsed_answer": actual,
        "error": None
        if correct
        else {"type": "wrong_answer", "message": "答案与标准答案不符"},
    }


def grade_json_object(content: str, expected: dict[str, Any]) -> dict[str, Any]:
    """组合题：回复须为完整 JSON 对象，键集合与金标一致、各值精确相等。"""
    try:
        parsed = strict_json(content)
        if not isinstance(parsed, dict) or set(parsed) != set(expected):
            raise ValueError("回复必须为键集合与题目要求一致的 JSON 对象")
    except (ValueError, TypeError, RecursionError):
        return {
            "correct": False,
            "parsed_answer": None,
            "error": {
                "type": "format_error",
                "message": "回复不是题目要求键的完整 JSON 对象",
            },
        }
    correct = answers_equal(parsed, expected, yes_no=True)
    return {
        "correct": correct,
        "parsed_answer": parsed,
        "error": None
        if correct
        else {"type": "wrong_answer", "message": "答案与标准答案不符"},
    }


_MARKUP = re.compile(r"[*_`#]+")
_FINAL_MARK = r"(?:最终答案|正确答案|正确选项|最终选择|答案|应选|应该选|故选|所以选|因此选|选择|(?<![不可候任挑落])选(?!项))"
_CHOICE_FINAL = re.compile(
    _FINAL_MARK
    + r"\s*(?:是|为|应为|应该是)?\s*[:：]?\s*[（(「“\"'【\[]?\s*([A-Da-d])(?![A-Za-z0-9])"
)
_CHOICE_STRONG = re.compile(
    r"(?:最终答案|正确答案|正确选项|最终选择|故选|所以选|因此选)\s*(?:是|为|应为|应该是)?\s*[:：]?\s*"
    r"[（(「“\"'【\[]?\s*([A-Da-d])(?![A-Za-z0-9])"
)
_NUMBER_FINAL = re.compile(
    r"(?:最终答案|最终结果|答案|结果|合计|总计|一共|总共)\s*(?:是|为|应为)?\s*[:：]?\s*(-?\d+(?:\.\d+)?)"
)
_YES_NO_FINAL = re.compile(
    r"(?:最终答案|答案|结论)\s*(?:是|为)?\s*[:：]?\s*[“\"']?(不成立|成立|正确|错误|true|false|是|否|对|错)"
)
_YES_NO_LEAD = re.compile(
    r"^(不成立|成立|不会|不能|不是|是|否|对|错|会|能)(?:[。，,！!；;：:\s]|$)"
)
_YES_WORDS = {
    "是": True,
    "对": True,
    "成立": True,
    "正确": True,
    "true": True,
    "会": True,
    "能": True,
}
_NO_WORDS = {
    "否": False,
    "错": False,
    "不成立": False,
    "错误": False,
    "false": False,
    "不会": False,
    "不能": False,
    "不是": False,
}


def _clean_reply(content: str) -> str:
    text = unicodedata.normalize("NFKC", content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return _MARKUP.sub("", text).strip()


def final_choice(content: str) -> str | None:
    """回答里明确写出的最终选项字母（含加粗、“答案是 C”“选 C”“C.”等）；多个不同字母时返回 None。"""
    text = _clean_reply(content)
    letters = {
        m.upper() for m in re.findall(r'"(?:答案|answer)"\s*:\s*"([A-Da-d])"', text)
    }
    strong = {m.upper() for m in _CHOICE_STRONG.findall(text)}
    if len(letters | strong) == 1:
        return (letters | strong).pop()
    letters |= {m.upper() for m in _CHOICE_FINAL.findall(text)}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in {lines[0], lines[-1]} if lines else set():
        m = re.fullmatch(r"[（(]?([A-Da-d])[)）]?[\.、．。!！]?", line)
        if m:
            letters.add(m[1].upper())
    return letters.pop() if len(letters) == 1 else None


def final_number(content: str) -> int | float | None:
    """明确的最终数值：“答案：16 点”或末行唯一数值（可带单位与句号）。"""
    text = _clean_reply(content)
    values = {_loose_number(m) for m in _NUMBER_FINAL.findall(text)}
    if len(values) == 1:
        return values.pop()
    if values:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        m = re.fullmatch(
            r"[^\d\-+]{0,12}?(-?\d+(?:\.\d+)?)\s*(?:点|层|张|个|次|段|颗|金币|点伤害|点格挡|点能量|点生命)?[。.!！]?",
            lines[-1],
        )
        if m:
            return _loose_number(m[1])
    return None


def final_yes_no(content: str) -> bool | None:
    text = _clean_reply(content)
    found = set()
    for word in _YES_NO_FINAL.findall(text):
        found.add(_YES_WORDS.get(word, _NO_WORDS.get(word)))
    if not found:
        m = _YES_NO_LEAD.match(text)
        if m:
            found.add(_YES_WORDS.get(m[1], _NO_WORDS.get(m[1])))
    found.discard(None)
    return found.pop() if len(found) == 1 else None


def _final_result(value: Any, expected: Any, *, yes_no: bool = False) -> dict[str, Any]:
    correct = answers_equal(value, expected, yes_no=yes_no)
    return {
        "correct": correct,
        "parsed_answer": value,
        "extraction_status": "final_marker",
        "evidence": [],
        "error": None
        if correct
        else {"type": "wrong_answer", "message": "宽松答案不匹配"},
    }


def grade_question_loose(content: str, item: dict[str, Any]) -> dict[str, Any]:
    """按题目协议的宽松分：计算题末行与严格一致；JSON 对象题允许代码块包裹；
    是非题接受单独的“是/否/true/false”或其 JSON；其余沿用 grade_answer_loose。"""
    policy = _answer_policy(item)
    if policy == CALCULATION_LAST_LINE:
        strict = grade_question(content, item)
        if strict["correct"]:
            return {**strict, "extraction_status": "strict", "evidence": []}
        number = final_number(content)
        if number is not None:
            return _final_result(number, item["answer"])
        return grade_answer_loose(
            content, item["answer"], question=item.get("question", "")
        )
    if policy == JSON_OBJECT:
        text = content.strip()
        fence = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE
        )
        result = grade_json_object(fence[1] if fence else text, item["answer"])
        if not result["correct"]:
            try:
                wrapped = strict_json(fence[1] if fence else text)
                if (
                    isinstance(wrapped, dict)
                    and set(wrapped) == {"答案"}
                    and isinstance(wrapped["答案"], dict)
                ):
                    result = grade_json_object(
                        json.dumps(wrapped["答案"], ensure_ascii=False), item["answer"]
                    )
            except (ValueError, TypeError, RecursionError):
                pass
        return {
            **result,
            "extraction_status": "extracted" if result["correct"] else "no_answer",
        }
    expected = item["answer"]
    if yes_no_value(expected) is not None:
        strict = grade_answer(content, expected, yes_no=True)
        if strict["correct"]:
            return {**strict, "extraction_status": "strict", "evidence": []}
        text = content.strip()
        fence = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE
        )
        text = fence[1] if fence else text
        value: Any = None
        try:
            parsed = strict_json(text)
            value = (
                parsed.get("答案")
                if isinstance(parsed, dict) and set(parsed) == {"答案"}
                else parsed
            )
        except (ValueError, TypeError, RecursionError):
            value = text
        if yes_no_value(value) is None:
            final = final_yes_no(content)
            if final is not None:
                return _final_result(final, expected, yes_no=True)
        correct = yes_no_value(value) is not None and answers_equal(
            value, expected, yes_no=True
        )
        return {
            "correct": correct,
            "parsed_answer": yes_no_value(value),
            "extraction_status": "extracted"
            if yes_no_value(value) is not None
            else "no_answer",
            "evidence": [],
            "error": None
            if correct
            else {"type": "wrong_answer", "message": "宽松答案不匹配或无法唯一提取"},
        }
    strict = grade_answer(content, expected)
    if strict["correct"]:
        return {**strict, "extraction_status": "strict", "evidence": []}
    if item.get("choices") or (
        isinstance(expected, str) and expected in ("A", "B", "C", "D")
    ):
        letter = final_choice(content)
        if letter is not None:
            return _final_result(letter, expected)
    elif type(expected) in (int, float):
        number = final_number(content)
        if number is not None:
            return _final_result(number, expected)
    elif isinstance(expected, str):
        text = equivalent_text(_answer_text(content))
        if text and text == equivalent_text(expected):
            return {
                "correct": True,
                "parsed_answer": _answer_text(content),
                "extraction_status": "equivalent_text",
                "evidence": [],
                "error": None,
            }
        gold_pair = upgrade_pair(expected)
        if gold_pair is not None:
            pair = reply_upgrade_pair(content)
            correct = pair is not None and all(
                equivalent_text(a) == equivalent_text(b)
                for a, b in zip(pair, gold_pair, strict=True)
            )
            if correct and pair is not None:
                # 只加不减：不成立时仍走原有宽松提取，旧题库其他形式的判分不变。
                return {
                    "correct": True,
                    "parsed_answer": list(pair),
                    "extraction_status": "upgrade_pair",
                    "evidence": [],
                    "error": None,
                }
    return grade_answer_loose(
        content, expected, item.get("choices"), question=item.get("question", "")
    )


# 文字题的等价措辞：升级效果题“原本”与“升级前”同义；忽略空白、加粗与句末标点。
_EQUIVALENT_WORDS = (("原本", "升级前"), ("升级以后", "升级后"), ("未升级时", "升级前"))


def _answer_text(content: str) -> str:
    text = _clean_reply(content)
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    text = fence[1] if fence else text
    # 单键 JSON 未闭合（如 {"答案": "获得2点力量。 后直接结束，或缺右引号）时先补全再取值。
    candidates = [text]
    if text.endswith("}") and not text.endswith('"}'):
        candidates.append(text[:-1] + '"}')
    candidates += [text + "}", text + '"}']
    for candidate in candidates:
        try:
            parsed = strict_json(candidate)
        except (ValueError, TypeError, RecursionError):
            continue
        if (
            isinstance(parsed, dict)
            and set(parsed) == {"答案"}
            and isinstance(parsed["答案"], str)
        ):
            return parsed["答案"]
        break
    return text


_UPGRADE_GOLD = re.compile(
    r"升级前[:：](?P<before>.*?)升级后[:：](?P<after>.*)", re.DOTALL
)
_UPGRADE_TEXT = re.compile(
    r"^\s*(?:原本|升级前|未升级[时前]?)(?:效果)?\s*[:：]\s*(?P<before>.*?)\s*"
    r"(?:升级后|升级以后)(?:效果)?\s*[:：]\s*(?P<after>.*?)\s*$",
    re.DOTALL,
)
_UPGRADE_BEFORE_KEYS = frozenset(
    {"升级前", "原本", "未升级", "未升级时", "未升级前", "升级前效果", "before", "upgrade_before",
     "before_upgrade", "unupgraded"}
)  # fmt: skip
_UPGRADE_AFTER_KEYS = frozenset(
    {"升级后", "升级以后", "升级后效果", "after", "upgrade_after", "after_upgrade",
     "upgraded"}
)  # fmt: skip


def upgrade_pair(expected: str) -> tuple[str, str] | None:
    """金标形如“升级前：…升级后：…”时拆成两半，否则 None。"""
    match = _UPGRADE_GOLD.fullmatch(expected.strip())
    return (match["before"], match["after"]) if match else None


def _lenient_json(text: str) -> Any:
    """严格 JSON；失败时只尝试补全末尾缺失的右引号与右花括号（最多 2 个）。"""
    for suffix in ("", "}", "}}", '"}', '"}}'):
        try:
            return strict_json(text + suffix)
        except (ValueError, TypeError, RecursionError):
            continue
    raise ValueError("无法解析 JSON")


def _pair_from_dict(value: dict[str, Any]) -> tuple[str, str] | None:
    before = [
        v for k, v in value.items() if k.strip().casefold() in _UPGRADE_BEFORE_KEYS
    ]
    after = [v for k, v in value.items() if k.strip().casefold() in _UPGRADE_AFTER_KEYS]
    if len(value) != 2 or len(before) != 1 or len(after) != 1:
        return None
    if not isinstance(before[0], str) or not isinstance(after[0], str):
        return None
    return before[0], after[0]


def reply_upgrade_pair(content: str) -> tuple[str, str] | None:
    """升级对比题的宽松提取：两键 JSON、嵌套在“答案”下的两键 JSON，或“升级前：…升级后：…”纯文本
    （含 JSON 字符串答案）。只有一半或无法唯一拆分时返回 None。"""
    # 不用 _clean_reply：它会去掉键名里的下划线（upgrade_before）。
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    text = fence[1] if fence else text
    try:
        parsed: Any = _lenient_json(text)
    except ValueError:
        parsed = text
    if isinstance(parsed, dict) and set(parsed) == {"答案"}:
        parsed = parsed["答案"]
    if isinstance(parsed, dict) and (pair := _pair_from_dict(parsed)) is not None:
        return pair
    if isinstance(parsed, str):
        match = _UPGRADE_TEXT.fullmatch(parsed)
        if match:
            return match["before"], match["after"]
    # 键值错位的 JSON（如 {"升级前": "X。升级后": "Y"}）：去掉 JSON 记号后按纯文本两半拆分。
    flat = re.sub(r"\s*[:：]\s*", "：", re.sub(r'[{}"]', "", text)).strip()
    flat = re.sub(r"^(?:答案|answer)：", "", flat)
    match = _UPGRADE_TEXT.fullmatch(flat)
    return (match["before"], match["after"]) if match else None


def equivalent_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for old, new in _EQUIVALENT_WORDS:
        text = text.replace(old, new)
    return re.sub(r"[\s*`“”\"'。，,.;；:：、!！]+", "", text)


_NUMBER_TOKEN = (
    r"[-+负]?(?:\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[零〇一二两三四五六七八九十百千万]+)"
)


def _loose_number(token: str) -> int | float:
    if re.fullmatch(r"[-+]?\d+", token):
        return int(token)
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("非有限数值")
        return int(value) if value.is_integer() else value
    if token.startswith(("-", "+", "负")):
        return (-1 if token[0] in ("-", "负") else 1) * _loose_number(token[1:])
    digits = dict(
        zip(
            "零〇一二两三四五六七八九",
            (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9),
            strict=True,
        )
    )
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    if not any(char in units for char in token):
        return int("".join(str(digits[char]) for char in token))
    result = section = current = 0
    for char in token:
        if char in digits:
            current = digits[char]
        elif char == "万":
            result += (section + current) * 10000
            section = current = 0
        elif char in units:
            section += (current or 1) * units[char]
            current = 0
        else:
            raise ValueError("无效数值") from None
    return result + section + current


def _numeric_normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    unsigned = _NUMBER_TOKEN.replace("[-+负]?", "负?", 1)
    return re.sub(unsigned, lambda match: str(_loose_number(match[0])), text)


def _fraction_expression(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _fraction_expression(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _fraction_expression(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        lhs, rhs = _fraction_expression(node.left), _fraction_expression(node.right)
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if isinstance(node.op, ast.Div):
            return lhs / rhs
    raise ValueError("只验证普通加减乘除，不执行任意代码")


def check_answer_arithmetic(
    content: str, question: str = "", *, claimed_result: float | None = None
) -> dict[str, Any]:
    text = _numeric_normalize(content).replace("×", "*").replace("÷", "/")
    checks = []
    question_numbers = set(re.findall(r"\d+(?:\.\d+)?", _numeric_normalize(question)))
    anchors = set()
    for match in re.finditer(
        r"(?<![A-Za-z0-9_.])([+\-()\d.*/ \t]+)=\s*([-+]?\d+(?:\.\d+)?)", text
    ):
        expression = match[1].strip()
        if len(expression) > 256 or not re.search(r"\d", expression):
            continue
        if (
            not re.search(r"[+*/]|\d\s*-", expression)
            and match.start()
            and re.match(r"[\u4e00-\u9fff]", text[match.start() - 1])
            and text[match.start() - 1] not in "为是"
        ):
            continue
        try:
            actual = _fraction_expression(ast.parse(expression, mode="eval"))
            stated = Fraction(match[2])
        except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
            continue
        checks.append(
            {"expression": expression, "stated": match[2], "valid": actual == stated}
        )
        anchors.update(re.findall(r"\d+(?:\.\d+)?", expression))
    if claimed_result is not None:
        for match in re.finditer(
            r"计算(?:为|是)\s*([+\-()\d.*/ \t]+)(?:[。;；\n]|$)", text
        ):
            expression = match[1].strip()
            if len(expression) > 256 or not re.search(r"[+*/]|\d\s*-", expression):
                continue
            try:
                actual = _fraction_expression(ast.parse(expression, mode="eval"))
                checks.append(
                    {
                        "expression": expression,
                        "stated": str(claimed_result),
                        "valid": actual == Fraction(str(claimed_result)),
                        "source": "calculation_vs_claimed_result",
                    }
                )
            except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
                continue
    return {
        "checks": checks,
        "contradictory": any(not check["valid"] for check in checks),
        "unanchored": bool(
            checks and question_numbers and not anchors.intersection(question_numbers)
        ),
    }


def _option_canonical(text: str) -> str:
    """完整选项文本只忽略空白及标点，不做游戏语义改写。"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\s，。；：！？,.;:!?“”\"'`]+", "", text)


def _choice_inferences(
    content: str, choices: dict[str, Any], question: str
) -> list[dict[str, Any]]:
    """仅把唯一最终数值映射到全部选项的简单数值首句，不做语义推理。"""
    if not question:
        return []
    option_values = {}
    for letter, option in choices.items():
        if not isinstance(option, str):
            return []
        first = re.split(r"[，,。;；\n]", unicodedata.normalize("NFKC", option))[
            0
        ].strip()
        match = re.fullmatch(rf"({_NUMBER_TOKEN})\s*(?:点|层|次|张|个)?", first)
        if not match:
            return []
        option_values[letter] = _loose_number(match[1])
    parsed = extract_loose_answer(content, "number", question=question)
    if parsed["extraction_status"] != "extracted":
        return []
    matches = [
        letter
        for letter, value in option_values.items()
        if answers_equal(value, parsed["parsed_answer"])
    ]
    if len(matches) != 1:
        return []
    return [
        {
            "value": matches[0],
            "text": str(parsed["parsed_answer"]),
            "source": "unique_numeric_option",
        }
    ]


def extract_loose_answer(
    content: str,
    kind: str,
    choices: dict[str, Any] | None = None,
    *,
    question: str = "",
) -> dict[str, Any]:
    """仅按回复提取单个断言，不读取标准答案；不能确定时拒绝猜测。"""
    text = unicodedata.normalize("NFKC", content).replace("−", "-")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    evidence: list[dict[str, Any]] = []
    uncertain = "<think>" in text
    if kind == "choice":
        for match in re.finditer(r"(?<![A-Za-z0-9_])([A-D])(?![A-Za-z0-9_])", text):
            evidence.append(
                {"value": match[1].upper(), "text": match[0], "source": "option"}
            )
        if text.strip(" \n。.!`\"'") in ("a", "b", "c", "d"):
            evidence.append(
                {
                    "value": text.strip(" \n。.!`\"'").upper(),
                    "text": text,
                    "source": "lowercase_option",
                }
            )
        for match in re.finditer(
            r"(?:答案|选项|选|answer)[\"'\s:：是为]*([a-d])(?=[\s。.!\"'}]|$)", text
        ):
            evidence.append(
                {
                    "value": match[1].upper(),
                    "text": match[0],
                    "source": "lowercase_option",
                }
            )
        compact = _option_canonical(text)
        for letter, option in (choices or {}).items():
            if not isinstance(option, str) or not option.strip():
                continue
            option_text = _option_canonical(option)
            if question and re.fullmatch(
                r"[-+]?\d+(?:\.\d+)?(?:[—–~至到-]\d+(?:\.\d+)?)?(?:点|层|次|张|个)?",
                option_text,
            ):
                continue  # 数值选项必须通过结果断言映射，不能在后续解释里搜到数字就选中。
            for option_match in re.finditer(re.escape(option_text), compact):
                if (
                    re.match(r"[-+]?\d", option_text)
                    and option_match.start()
                    and compact[option_match.start() - 1] in "0123456789.+-"
                ):
                    continue
                if (
                    option_text[-1:].isdigit()
                    and option_match.end() < len(compact)
                    and compact[option_match.end()] in "0123456789."
                ):
                    continue
                prefix = compact[
                    max(0, option_match.start() - 12) : option_match.start()
                ]
                if re.search(
                    r"(?:不是|并非|不选|不选择|排除|错误(?:选项)?是)[^。;]{0,6}$",
                    prefix,
                ):
                    uncertain = True
                evidence.append(
                    {"value": letter, "text": option, "source": "complete_option_text"}
                )
        if choices:
            evidence.extend(_choice_inferences(text, choices, question))
    elif kind == "number":
        # 公共题干只用于选择目标字段/单位，不参与标准答案候选选择。
        field_patterns = []
        for trigger, field in (
            ("敏捷", r"敏捷"),
            ("力量", r"力量(?:总数)?"),
            ("生命", r"(?:初始)?生命(?:下限|上限)?"),
            ("伤害|扣血", r"(?:基础|实际|最终)?(?:伤害|扣血)"),
            ("格挡", r"格挡(?:总数)?"),
            ("抽.*牌|几张", r"(?:额外)?抽(?:牌数)?"),
            ("能量|费用", r"(?:能量)?费用|能量消耗"),
        ):
            if re.search(trigger, question):
                field_patterns.append(
                    rf"(?:{field})\s*(?:是|为|有|增加|获得|提供|变成|回复到|恢复到)?\s*({_NUMBER_TOKEN})"
                )
        if re.search(r"进阶几|进阶多少", question):
            field_patterns = [rf"进阶\s*({_NUMBER_TOKEN})\s*(?:开始|起)"]
        for field_pattern in field_patterns:
            for match in re.finditer(field_pattern, text):
                evidence.append(
                    {
                        "value": _loose_number(match[1]),
                        "text": match[0],
                        "source": "target_field_assertion",
                    }
                )
        if (not question or re.search(r"能量|费用|耗费|消耗", question)) and re.search(
            r"不消耗能量|无需(?:支付)?能量|免费|零费|0费", text
        ):
            evidence.append(
                {"value": 0, "text": "不消耗能量/免费", "source": "explicit_zero_cost"}
            )
        # JSON 字段及最终结果断言独立取值，遇到相互矛盾的断言即拒绝。
        pattern = (
            r"(?:[\"']?(?:答案|answer|最终答案|最终结果|结果)[\"']?\s*[:：=是为]\s*[\"']?|"
            r"(?:最终|最后|因此|所以|合计|总计|总共|实际伤害|实际扣血|实际失去的生命|"
            r"敌人失去的生命|这次扣血)[^。;\n\d零〇一二两三四五六七八九十百千万]{0,18}?)"
            f"(?P<value>{_NUMBER_TOKEN})"
        )
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        for match in matches:
            if re.search(r"不是|并非|不为|不等于", match[0]):
                continue
            evidence.append(
                {
                    "value": _loose_number(match["value"]),
                    "text": match[0],
                    "source": "assertion",
                }
            )
        # 首个非计算分句是直接回答；后面的基数、加成、操作次数不逐个收集。
        first = next(
            (
                part.strip(" `json{}\t")
                for part in re.split(r"[。;\n]", text)
                if part.strip(" `json{}\t")
            ),
            "",
        )
        first = re.sub(
            rf"第(?:{_NUMBER_TOKEN})(?:个)?(?:回合|张牌|张|次)(?:开始时)?", "", first
        )
        first = first.replace("唯一", "仅有")
        if not re.search(r"进阶几|进阶多少", question):
            first = re.sub(rf"(?:单人|在)?进阶\s*(?:{_NUMBER_TOKEN})(?:时)?", "", first)
        clause = next(
            (
                part
                for part in re.split(r"[,，]", first)
                if re.search(_NUMBER_TOKEN, part)
                and not re.fullmatch(
                    r"\s*(?:在)?(?:进阶\d+|第[\d一二三四五六七八九十]+回合)(?:时)?\s*",
                    part,
                )
            ),
            "",
        )
        if not re.search(
            r"[=+*×÷]|计算|中间|假设|先|基础值|原先|此前|不是|并非|不为|不等于|错误|不对",
            clause,
        ):
            numbers = list(re.finditer(_NUMBER_TOKEN, clause))
            if len(numbers) == 1:
                evidence.append(
                    {
                        "value": _loose_number(numbers[0][0]),
                        "text": clause,
                        "source": "first_clause",
                    }
                )
        equations = list(re.finditer(f"=\\s*({_NUMBER_TOKEN})", text))
        if equations:
            last = equations[-1]
            # 后续明确结果断言可将此前等式标为中间步骤。
            if not any(match.start() > last.end() for match in matches):
                evidence.append(
                    {
                        "value": _loose_number(last[1]),
                        "text": last[0],
                        "source": "last_equation",
                    }
                )
    else:
        raise ValueError("宽松提取仅支持 choice 或 number")
    if kind == "number" and re.search(
        r"(?:以上|上述|前面|该答案|这个答案).{0,8}(?:错误|不对)|答案错误", text
    ):
        uncertain = True
    if kind == "number" and "=" not in text and re.search(r"\d+\s*/\s*\d+", text):
        uncertain = True
    values = list(dict.fromkeys(entry["value"] for entry in evidence))
    return {
        "parsed_answer": values[0] if len(values) == 1 and not uncertain else None,
        "extraction_status": "ambiguous"
        if uncertain
        else (
            "extracted"
            if len(values) == 1
            else ("ambiguous" if values else "no_answer")
        ),
        "evidence": evidence,
    }


def grade_answer_loose(
    content: str,
    expected: Any,
    choices: dict[str, Any] | None = None,
    *,
    question: str = "",
) -> dict[str, Any]:
    """宽松分数为附加指标，严格判分及现有请求协议保持不变。"""
    strict = grade_answer(content, expected)
    if strict["correct"]:
        return {**strict, "extraction_status": "strict", "evidence": []}
    if choices or (isinstance(expected, str) and expected in ("A", "B", "C", "D")):
        kind = "choice"
    elif type(expected) in (int, float):
        kind = "number"
    else:
        return {
            **strict,
            "extraction_status": "unsupported_answer_type",
            "evidence": [],
        }
    try:
        extracted = extract_loose_answer(
            content, kind, choices=choices, question=question
        )
    except (ValueError, KeyError, OverflowError):
        extracted = {
            "parsed_answer": None,
            "extraction_status": "invalid_numeric",
            "evidence": [],
        }
    correct = extracted["extraction_status"] == "extracted" and answers_equal(
        extracted["parsed_answer"], expected
    )
    return {
        **extracted,
        "review_required": extracted["extraction_status"]
        in ("no_answer", "ambiguous", "needs_semantic_review", "invalid_numeric"),
        "correct": correct,
        "error": None
        if correct
        else {
            "type": "wrong_answer"
            if extracted["extraction_status"] == "extracted"
            else "ambiguous_answer",
            "message": "宽松答案不匹配或无法唯一提取",
        },
    }


@dataclass(frozen=True)
class Completion:
    content: str
    usage: dict[str, Any] | None = None
    finish_reason: str | None = "stop"


class CompletionError(Exception):
    """可安全写入日志的请求或响应错误，不含密钥、响应正文。"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def request_completion(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
) -> Completion:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    cafile = Path("/etc/pki/tls/certs/ca-bundle.crt")
    context = ssl.create_default_context(
        cafile=str(cafile) if cafile.exists() else None
    )
    try:
        with urlopen(request, timeout=timeout, context=context) as response:
            body = strict_json(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise CompletionError("request_error", f"HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise CompletionError("request_error", "连接失败或请求超时") from None
    except (ValueError, UnicodeError, RecursionError):
        raise CompletionError("response_error", "接口响应不是有效 JSON") from None
    try:
        choice = body["choices"][0]
        content = choice["message"]["content"]
        usage = body.get("usage")
        finish_reason = choice.get("finish_reason")
        if not isinstance(content, str):
            raise TypeError("回复正文非文本")
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("usage 非对象")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise ValueError("finish_reason 非文本")
        return Completion(content, usage, finish_reason)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise CompletionError(
            "response_error", "接口响应缺少有效 choices/message/content 或元数据"
        ) from None


def mock_completion(item: dict[str, Any], mode: str) -> Completion:
    if mode == "error":
        raise CompletionError("request_error", "离线 mock 请求错误")
    if mode == "malformed":
        return Completion('```json\n{"答案":0}\n```')
    # 不模拟 token 数量；缺失 usage 显式保留为 null。
    if _answer_policy(item) == CALCULATION_LAST_LINE:
        answer = item["answer"] if mode == "perfect" else (0 if item["answer"] else 1)
        return Completion(json.dumps(answer, allow_nan=False))
    if _answer_policy(item) == JSON_OBJECT:
        answer = (
            item["answer"]
            if mode == "perfect"
            else {key: None for key in item["answer"]}
        )
        return Completion(json.dumps(answer, ensure_ascii=False, allow_nan=False))
    answer = (
        item["answer"]
        if mode == "perfect"
        else (not item["answer"] if type(item["answer"]) is bool else True)
    )
    return Completion(json.dumps({"答案": answer}, ensure_ascii=False, allow_nan=False))


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    errors: dict[str, int] = {}
    usage: dict[str, Any] = {}
    for row in rows:
        if row["error"]:
            kind = row["error"]["type"]
            errors[kind] = errors.get(kind, 0) + 1
    for field in TOKEN_FIELDS:
        values = [
            row["usage"][field]
            for row in rows
            if isinstance(row["usage"], dict)
            and type(row["usage"].get(field)) is int
            and row["usage"][field] >= 0
        ]
        usage[field] = sum(values) if values else None
        usage[f"{field}_reported_questions"] = len(values)
    correct = sum(row["correct"] for row in rows)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "accuracy_denominator": total,
        "errors": errors,
        "usage": usage,
        "elapsed_seconds_sum": sum(row["elapsed_seconds"] for row in rows),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _stats(rows)
    for dimension in ("category", "question_type", "character"):
        # 数组形式保留 null 与同名字符串的区别。
        groups: dict[Any, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(row["item"][dimension], []).append(row)
        summary[f"by_{dimension}"] = [
            {dimension: value, **_stats(group)} for value, group in groups.items()
        ]
    for dimension in METADATA_DIMENSIONS:
        meta_groups: dict[Any, list[dict[str, Any]]] = {}
        for row in rows:
            metadata = row["item"].get("metadata")
            if isinstance(metadata, dict) and dimension in metadata:
                meta_groups.setdefault(metadata[dimension], []).append(row)
        if meta_groups:
            summary[f"by_{dimension}"] = [
                {dimension: value, **_stats(group)}
                for value, group in meta_groups.items()
            ]
    return summary


def run_exam(
    questions: list[dict[str, Any]],
    *,
    concurrency: int = 1,
    base_urls: list[str] | None = None,
    model: str = "mock",
    api_key: str = "",
    mock: str | None = None,
    timeout: float = 120,
    max_tokens: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if concurrency < 1:
        raise ValueError("concurrency 必须大于 0")
    if mock not in (None, "perfect", "wrong", "malformed", "error"):
        raise ValueError("未知 mock 模式")
    if not mock and not base_urls:
        raise ValueError("真实调用需要至少一个 base-url")
    urls = base_urls or []

    def evaluate(index_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, item = index_item
        endpoint = urls[index % len(urls)] if urls and not mock else None
        messages = build_messages(item)
        row: dict[str, Any] = {
            "record_type": "question",
            "index": index,
            "item": item,
            "messages": messages,
            "base_url": endpoint,
            "model": model,
            "mock": mock,
            "content": None,
            "usage": None,
            "finish_reason": None,
            "correct": False,
            "parsed_answer": None,
            "error": None,
        }
        start = time.perf_counter()
        try:
            completion = (
                mock_completion(item, mock)
                if mock
                else request_completion(
                    messages,
                    base_url=str(endpoint),
                    model=model,
                    api_key=api_key,
                    timeout=timeout,
                    max_tokens=max_tokens,
                )
            )
            row.update(
                content=completion.content,
                usage=completion.usage,
                finish_reason=completion.finish_reason,
            )
            if completion.finish_reason not in (None, "stop"):
                raise CompletionError("response_error", "回复未正常结束（截断或拒答）")
            row.update(grade_question(completion.content, item))
        except CompletionError as exc:
            row["error"] = {"type": exc.kind, "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 — 单题异常不能中止整批评测
            # 不写任意异常正文，避免 SDK／传输异常带出 Authorization。
            row["error"] = {"type": "internal_error", "message": type(exc).__name__}
        row["elapsed_seconds"] = time.perf_counter() - start
        return row

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(evaluate, enumerate(questions)))
    summary = summarize(rows)
    summary["wall_seconds"] = time.perf_counter() - start
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="闭卷知识评测（无检索）。输出 JSONL：逐题记录，末行 summary；错误题计入正确率分母。"
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="输入题库 JSONL；额外字段仅存档"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="输出 JSONL（覆盖），末行汇总"
    )
    parser.add_argument("--concurrency", type=int, default=1, help="并发请求数，默认 1")
    parser.add_argument(
        "--base-url",
        action="append",
        default=[],
        help="含 /v1 的接口地址，可重复；按题目顺序轮询",
    )
    parser.add_argument("--model", help="模型名；真实调用必填")
    parser.add_argument(
        "--api-key-file", type=Path, help="纯文本 API key 文件；不保存到日志"
    )
    parser.add_argument(
        "--mock",
        nargs="?",
        const="perfect",
        choices=("perfect", "wrong", "malformed", "error"),
        help="完全离线；省略模式时 perfect，不读取密钥文件",
    )
    parser.add_argument(
        "--timeout", type=float, default=120, help="单次请求超时秒数，默认 120；无重试"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=1024, help="最大输出 token 数，默认 1024"
    )
    args = parser.parse_args(argv)
    if (
        args.concurrency < 1
        or args.max_tokens < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("concurrency、max-tokens、timeout 必须为正数且有限")
    if not args.mock and (not args.base_url or not args.model):
        parser.error("真实调用必须指定 --base-url 和 --model")
    if not args.mock:
        for url in args.base_url:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                parser.error("base-url 必须为不含凭据、查询参数及片段的 HTTP(S) 地址")
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("输入和输出路径不能相同")
        if args.output.exists() and args.input.samefile(args.output):
            raise ValueError("输入和输出不能指向同一文件")
        questions = load_questions(args.input)
        api_key = ""
        if not args.mock and args.api_key_file:
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
            if not api_key or "\n" in api_key or "\r" in api_key:
                raise ValueError("密钥文件必须包含一行非空 API key")
        rows, summary = run_exam(
            questions,
            concurrency=args.concurrency,
            base_urls=args.base_url,
            model=args.model or "mock",
            api_key=api_key,
            mock=args.mock,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
        )
        system_prompts = list(
            dict.fromkeys(row["messages"][0]["content"] for row in rows)
        )
        config = {
            "model": args.model or "mock",
            "mock": args.mock,
            "base_urls": [] if args.mock else args.base_url,
            "concurrency": args.concurrency,
            "timeout": args.timeout,
            "max_tokens": args.max_tokens,
            "system_prompt": system_prompts[0] if len(system_prompts) == 1 else None,
            "system_prompts": system_prompts,
        }
        with args.output.open("w", encoding="utf-8") as output:
            for record in [
                *rows,
                {"record_type": "summary", "config": config, "summary": summary},
            ]:
                output.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
