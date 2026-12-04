"""稳健性题库（robust_v1）的输入构造与判分：题面为纯文本，作答形式由 ``grading`` 规定。

与 ``eval.knowledge_exam`` 的区别：用户消息直接是题面文本（不包 JSON），system 有多种写法或缺省；
作答形式包括短答、数值带单位、乱序 3／5 选 1（含“以上都不对”）、先理由后结论、自定义键 JSON、
逐行“名称：数值”、【】括注与填空。严格分要求按题面规定的形式作答；宽松分只要能从回复中唯一取出
答案即可。两种口径都只读回复与题目的 ``grading``，不读其他题的金标。

接口与 ``eval.knowledge_exam`` 对齐（``load_questions``／``build_messages``／``grade_question``／
``grade_question_loose``／``summarize``／``LOOSE_GRADER_VERSION``），可直接交给
``train.sft.knowledge_fast_eval`` 的 ``--grader robust``。

单独运行：uv run python -m eval.robust_exam --input data/knowledge/v0/robust_v1/exam.jsonl \
    --output results.jsonl --base-url http://127.0.0.1:18101/v1 --model qwen3-4b-instruct-2507
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from eval.knowledge_exam import (
    CompletionError,
    request_completion,
    strict_json,
)

LOOSE_GRADER_VERSION = "robust-v1"
KINDS = ("text", "number", "choice", "yes_no", "multi", "list", "set")
WRAPPERS = ("plain", "unit", "bracket", "reason", "json", "kv_lines")
METADATA_DIMENSIONS = (
    "robust_group",
    "style",
    "answer_form",
    "system_variant",
    "language",
    "holdout_card",
    "handcrafted",
    "source_class",
    "exam_skill",
)
_YES_LEXICON = (
    "不成立", "不正确", "不可以", "不会", "不能", "不是", "不对", "没有", "不行",
    "成立", "正确", "可以", "会", "能", "是", "对", "有", "行", "否", "错误", "错",
    "yes", "no", "true", "false", "correct", "incorrect",
)  # fmt: skip
_NEGATIVE = frozenset(
    {"不成立", "不正确", "不可以", "不会", "不能", "不是", "不对", "没有", "不行", "否",
     "错误", "错", "no", "false", "incorrect"}
)  # fmt: skip
_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_MARKERS = r"(?:最终答案|最终结论|正确答案|答案|结论|结果|answer|final answer)"


# ---------------------------------------------------------------- 读题与输入


def load_questions(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = strict_json(line)
            if not isinstance(item, dict):
                raise TypeError("题目必须为 JSON 对象")
            for key in ("id", "question", "answer", "grading", "category"):
                if key not in item:
                    raise ValueError(f"缺少字段 {key}")
            if item["id"] in seen:
                raise ValueError("id 重复")
            validate_grading(item["grading"], item["answer"])
            seen.add(item["id"])
            items.append(item)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"第 {number} 行：{exc}") from exc
    if not items:
        raise ValueError("题库为空")
    return items


def validate_grading(spec: Any, answer: Any) -> None:
    if not isinstance(spec, dict):
        raise TypeError("grading 必须为对象")
    kind, wrapper = spec.get("kind"), spec.get("wrapper")
    if kind not in KINDS or wrapper not in WRAPPERS:
        raise ValueError(f"未知 grading：{kind}/{wrapper}")
    if kind == "choice":
        labels = spec.get("labels")
        if not isinstance(labels, list) or answer not in labels:
            raise ValueError("choice 的金标必须是 labels 之一")
    if kind == "yes_no" and (
        type(answer) is not bool or len(spec.get("words", [])) != 2
    ):
        raise ValueError("yes_no 需布尔金标与两个作答词")
    if kind == "number" and (
        type(answer) not in (int, float) or not math.isfinite(answer)
    ):
        raise ValueError("number 金标须为有限数")
    if kind == "text" and not spec.get("accepted"):
        raise ValueError("text 需 accepted")
    if kind == "multi" and not isinstance(answer, dict):
        raise ValueError("multi 金标须为对象")
    if wrapper == "unit" and not spec.get("unit"):
        raise ValueError("unit 需 unit")
    if wrapper == "json" and not spec.get("json_keys"):
        raise ValueError("json 需 json_keys")


def build_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """题面直接作为用户消息；system_prompt 缺省或为 null 时不发 system。"""
    messages: list[dict[str, str]] = []
    if item.get("system_prompt"):
        messages.append({"role": "system", "content": item["system_prompt"]})
    messages.append({"role": "user", "content": item["question"]})
    return messages


# ---------------------------------------------------------------- 归一化与基本解析


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def clean_reply(content: str) -> str:
    text = unicodedata.normalize("NFKC", content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return re.sub(r"[*`#]+", "", text).strip()


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\s“”\"'‘’「」『』《》。，,.;；:：、!！?？()（）]+", "", text)


def _strip_end(text: str) -> str:
    return text.strip().rstrip("。.!！").strip()


def _to_number(token: str) -> int | float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("非有限数")
    return (
        int(value) if value.is_integer() and re.fullmatch(r"[-+]?\d+", token) else value
    )


def _numbers_equal(actual: Any, expected: Any) -> bool:
    return (
        type(actual) in (int, float)
        and type(expected) in (int, float)
        and type(actual) is not bool
        and actual == expected
    )


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------- 严格：裸值


def _strict_value(text: str, spec: dict[str, Any], answer: Any) -> bool:
    """回复（已去首尾空白与句末标点）恰好是题目要求的裸答案。"""
    kind = spec["kind"]
    text = _strip_end(text)
    if kind == "number":
        return bool(re.fullmatch(_NUMBER, text)) and _numbers_equal(
            _to_number(text), answer
        )
    if kind == "choice":
        return nfkc(text) == nfkc(answer)
    if kind == "yes_no":
        words = [w.casefold() for w in spec["words"]]
        low = text.casefold()
        return low in words and (low == words[0]) is answer
    if kind == "text":
        return norm_text(text) in {norm_text(a) for a in spec["accepted"]}
    if kind == "set":
        return _parse_set(text, spec) == frozenset(answer)
    if kind == "list":
        tokens = text.split()
        return all(re.fullmatch(_NUMBER, t) for t in tokens) and [
            _to_number(t) for t in tokens
        ] == list(answer)
    return False


def _parse_set(text: str, spec: dict[str, Any]) -> frozenset[str] | None:
    text = _strip_end(text)
    if norm_text(text) in {norm_text(w) for w in spec.get("empty_words", ["没有"])}:
        return frozenset()
    parts = [p.strip() for p in re.split(r"[、,，/和及与]+", text) if p.strip()]
    if not parts:
        return None
    return frozenset(parts)


def grade_question(content: str, item: dict[str, Any]) -> dict[str, Any]:
    """严格分：形式必须完全符合题面要求。"""
    spec, answer = item["grading"], item["answer"]
    text = clean_reply(content)
    ok = False
    parsed: Any = None
    try:
        ok, parsed = _strict_wrapped(text, spec, answer)
    except (ValueError, TypeError, RecursionError, OverflowError):
        ok = False
    return {
        "correct": ok,
        "parsed_answer": parsed,
        "error": None
        if ok
        else {"type": "wrong_or_format", "message": "未按题面要求的形式给出正确答案"},
    }


def _strict_wrapped(text: str, spec: dict[str, Any], answer: Any) -> tuple[bool, Any]:
    wrapper = spec["wrapper"]
    if wrapper == "plain":
        return _strict_value(text, spec, answer), text
    if wrapper == "unit":
        unit = re.escape(spec["unit"])
        match = re.fullmatch(rf"({_NUMBER})\s?{unit}", _strip_end(text))
        if not match:
            return False, None
        return _numbers_equal(_to_number(match[1]), answer), match[1]
    if wrapper == "bracket":
        inner = re.findall(r"【([^【】]*)】", text)
        if len(inner) != 1:
            return False, None
        return _strict_value(inner[0], spec, answer), inner[0]
    if wrapper == "reason":
        lines = _lines(text)
        if len(lines) < 2:
            return False, None
        match = re.fullmatch(
            r"(?:结论|Conclusion)\s*[:：]\s*(.+)", lines[-1], re.IGNORECASE
        )
        if not match:
            return False, None
        return _strict_value(match[1], spec, answer), match[1]
    if wrapper == "json":
        parsed = strict_json(text)
        keys = spec["json_keys"]
        if not isinstance(parsed, dict) or set(parsed) != set(keys):
            return False, parsed
        if spec["kind"] == "multi":
            return _multi_equal(parsed, answer, spec, strict=True), parsed
        return _json_value_equal(parsed[keys[0]], spec, answer, strict=True), parsed
    if wrapper == "kv_lines":
        values: dict[str, str] = {}
        for line in _lines(text):
            match = re.fullmatch(r"(.+?)\s*[:：]\s*(.+)", line)
            if not match or match[1].strip() in values:
                return False, None
            values[match[1].strip()] = _strip_end(match[2])
        if set(values) != set(answer):
            return False, values
        return _multi_equal(values, answer, spec, strict=True), values
    return False, None


def _json_value_equal(
    value: Any, spec: dict[str, Any], answer: Any, *, strict: bool
) -> bool:
    kind = spec["kind"]
    if kind == "number":
        if (
            isinstance(value, str)
            and not strict
            and re.fullmatch(_NUMBER, value.strip())
        ):
            value = _to_number(value.strip())
        return _numbers_equal(value, answer)
    if kind == "yes_no":
        if type(value) is bool:
            return value is answer
        return isinstance(value, str) and _strict_value(value, spec, answer)
    if kind == "list":
        return (
            isinstance(value, list)
            and len(value) == len(answer)
            and all(_numbers_equal(a, b) for a, b in zip(value, answer, strict=True))
        )
    if kind == "set":
        if isinstance(value, list):
            return frozenset(map(str, value)) == frozenset(answer)
        return isinstance(value, str) and _parse_set(value, spec) == frozenset(answer)
    return isinstance(value, str) and _strict_value(value, spec, answer)


def _multi_equal(
    values: dict[str, Any],
    answer: dict[str, Any],
    spec: dict[str, Any],
    *,
    strict: bool,
) -> bool:
    if set(values) != set(answer):
        return False
    for key, expected in answer.items():
        value = values[key]
        if type(expected) is bool:
            sub = {"kind": "yes_no", "words": spec.get("words", ["是", "否"])}
            if type(value) is bool:
                if value is not expected:
                    return False
            elif not (isinstance(value, str) and _strict_value(value, sub, expected)):
                return False
        else:
            if isinstance(value, str):
                token = _strip_end(value)
                unit = spec.get("unit")
                if unit and not strict or unit and token.endswith(unit):
                    token = token.removesuffix(unit).strip()
                if not re.fullmatch(_NUMBER, token):
                    return False
                value = _to_number(token)
            if not _numbers_equal(value, expected):
                return False
    return True


# ---------------------------------------------------------------- 宽松：从回复唯一取出答案


def _candidates(text: str, spec: dict[str, Any]) -> list[str]:
    """按优先级给出可能承载最终答案的片段：结论行、【】、末行、首行、全文。"""
    out: list[str] = []
    for match in re.finditer(
        rf"{_MARKERS}\s*(?:是|为|应为|:|：)\s*(.+)", text, re.IGNORECASE
    ):
        out.append(match[1].strip())
    out += [m.strip() for m in re.findall(r"【([^【】]*)】", text)]
    lines = _lines(text)
    if lines:
        out += [lines[-1], lines[0]]
    out.append(text)
    del spec
    return out


def _loose_number(text: str, spec: dict[str, Any]) -> int | float | None:
    unit = spec.get("unit") or ""
    units = "|".join(
        re.escape(u)
        for u in sorted(
            {unit, "点", "层", "张", "次", "段", "金币", "回合", "点伤害", "点格挡", "点能量",
             "点生命", "points", "point", "damage", "block", "energy"} - {""},
            key=len,
            reverse=True,
        )
    )  # fmt: skip
    values: set[int | float] = set()
    for match in re.finditer(
        rf"{_MARKERS}\s*(?:是|为|应为|:|：|=)?\s*[“\"【]?({_NUMBER})",
        text,
        re.IGNORECASE,
    ):
        values.add(_to_number(match[1]))
    if len(values) == 1:
        return values.pop()
    if values:
        return None
    lines = _lines(text)
    for line in (lines[-1:] if lines else []) + re.findall(r"【([^【】]*)】", text):
        match = re.fullmatch(
            rf"[^\d\-+]{{0,16}}?({_NUMBER})\s*(?:{units})?\s*[。.!！]?",
            line.strip(),
            re.IGNORECASE,
        )
        if match:
            return _to_number(match[1])
    if lines and len(lines) == 1:
        tokens = re.findall(_NUMBER, lines[0])
        if len(tokens) == 1:
            return _to_number(tokens[0])
    return None


def _loose_choice(text: str, spec: dict[str, Any]) -> str | None:
    labels: list[str] = [nfkc(label) for label in spec["labels"]]
    alt = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    found: set[str] = set()
    for match in re.finditer(
        rf"(?:{_MARKERS}|选择|应选|选项|选)\s*(?:是|为|:|：)?\s*[（(【\[“\"]?\s*({alt})(?![A-Za-z0-9])",
        text,
        re.IGNORECASE,
    ):
        found.add(_label_of(match[1], labels))
    if len(found) == 1:
        return found.pop()
    if found:
        return None
    lines = _lines(text)
    for line in {lines[0], lines[-1]} if lines else set():
        match = re.fullmatch(
            rf"[（(【\[]?\s*({alt})\s*[)）】\]]?[.。、:：!！]?(?:\s.*)?",
            line,
            re.IGNORECASE,
        )
        if match and (len(line) <= 3 or not re.search(r"[A-Za-z]{2}", line[:2])):
            found.add(_label_of(match[1], labels))
    if len(found) == 1:
        return found.pop()
    if found:
        return None
    options: dict[str, str] = spec.get("options") or {}
    compact = norm_text(text)
    hits = [
        label
        for label, option in options.items()
        if norm_text(option)
        and norm_text(option) in compact
        and not (re.fullmatch(_NUMBER, option.strip()))
    ]
    # 选项文字互为子串时（如“以上都不对”）只认最长且唯一的命中。
    hits = [
        h
        for h in hits
        if not any(
            h != o and norm_text(options[h]) in norm_text(options[o]) for o in hits
        )
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def _label_of(token: str, labels: list[str]) -> str:
    for label in labels:
        if token.casefold() == label.casefold():
            return label
    return token


def _choice_equal(value: Any, answer: Any) -> bool:
    return (
        isinstance(value, str)
        and nfkc(value).casefold() == nfkc(str(answer)).casefold()
    )


def _polarity(token: str, words: list[str] | None = None) -> bool | None:
    low = token.casefold()
    if words:
        if low == words[1].casefold():
            return False
        if low == words[0].casefold():
            return True
    if low in _NEGATIVE:
        return False
    if low in {w.casefold() for w in _YES_LEXICON}:
        return True
    return None


def _loose_yes_no(text: str, spec: dict[str, Any]) -> bool | None:
    own = list(spec["words"])
    if re.search(r"也可能是|或者|还是说|要么|不确定|不知道", text):
        return None  # 两种说法并列的犹豫回答不判
    words = sorted({*_YES_LEXICON, *own}, key=len, reverse=True)
    alt = "|".join(re.escape(w) for w in words)
    found: set[bool] = set()
    for match in re.finditer(
        rf"(?:{_MARKERS}|判断)\s*(?:是|为|:|：)\s*[“\"【]?({alt})(?![A-Za-z])",
        text,
        re.IGNORECASE,
    ):
        value = _polarity(match[1], own)
        if value is not None:
            found.add(value)
    if len(found) == 1:
        return found.pop()
    if found:
        return None
    for segment in [*re.findall(r"【([^【】]*)】", text), text]:
        match = re.match(rf"\s*[“\"]?({alt})(?![A-Za-z])", segment, re.IGNORECASE)
        if match:
            return _polarity(match[1], own)
    lines = _lines(text)
    if lines:
        match = re.fullmatch(rf"[“\"]?({alt})[”\"]?[。.!！]?", lines[-1], re.IGNORECASE)
        if match:
            return _polarity(match[1], own)
    return None


def _loose_text(text: str, spec: dict[str, Any]) -> str | None:
    accepted = {norm_text(a): a for a in spec["accepted"]}
    space = spec.get("answer_space") or []
    for candidate in _candidates(text, spec):
        stripped = re.sub(
            r"^(?:它|这张牌|这个|英文名|中文名|名字|名称|它的名字|it is|it's|the answer is)?\s*(?:是|叫做|叫|为|:|：)\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        )
        for value in (candidate, stripped):
            key = norm_text(value)
            if key in accepted:
                return accepted[key]
        quoted = re.findall(r"[“\"「『《]([^”\"」』》]+)[”\"」』》]", candidate)
        keys = {norm_text(q) for q in quoted} & set(accepted)
        if len(keys) == 1 and len(quoted) == 1:
            return accepted[keys.pop()]
    if space and not re.search(r"也可能|或者|还是|以为|不确定|要么|不知道", text):
        # 闭集答案（牌堆名、结局等）：最终答案片段里恰好出现一个候选值；回复犹豫或改口时不猜。
        marked = re.findall(
            rf"{_MARKERS}\s*(?:是|为|应为|:|：)\s*(.+)", text, re.IGNORECASE
        )
        if marked:
            hits = _space_hits(marked[-1], space)
            return hits[0] if len(hits) == 1 else None
        for candidate in _candidates(text, spec)[:-1]:
            hits = _space_hits(candidate, space)
            if len(hits) == 1:
                return hits[0]
        hits = _space_hits(text, space)
        if len(hits) == 1:
            return hits[0]
    return None


def _space_hits(text: str, space: list[str]) -> list[str]:
    compact = norm_text(text)
    hits = [s for s in space if norm_text(s) in compact]
    return [
        h
        for h in hits
        if not any(h != o and norm_text(h) in norm_text(o) for o in hits)
    ]


def _loose_multi(
    text: str, spec: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any] | None:
    if re.search(r"也可能是|或者|还是说|要么|以为是|不确定", text):
        return None  # 并列两套数值或改口的回答不判
    body = text
    fence = re.search(r"\{.*\}", text, re.DOTALL)
    if fence:
        try:
            parsed = strict_json(fence[0])
            if isinstance(parsed, dict):
                inner = parsed.get("答案", parsed.get("answer", parsed))
                if isinstance(inner, dict):
                    mapping = _key_map(inner, spec, answer)
                    if mapping is not None:
                        return mapping
        except (ValueError, TypeError, RecursionError):
            pass
    values: dict[str, Any] = {}
    aliases: dict[str, list[str]] = spec.get("aliases") or {}
    for key in answer:
        names = [key, *aliases.get(key, [])]
        alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        found = set()
        for match in re.finditer(
            rf"[\"“]?(?:{alt})[\"”]?\s*(?:是|为|:|：|=)\s*[\"“]?({_NUMBER}|true|false|是|否|会|不会|能|不能)",
            body,
            re.IGNORECASE,
        ):
            token = match[1]
            if re.fullmatch(_NUMBER, token):
                found.add(_to_number(token))
            else:
                found.add(_polarity(token))
        if len(found) != 1:
            return None
        values[key] = found.pop()
    return values


def _key_map(
    parsed: dict[str, Any], spec: dict[str, Any], answer: dict[str, Any]
) -> dict[str, Any] | None:
    aliases: dict[str, list[str]] = spec.get("aliases") or {}
    out: dict[str, Any] = {}
    for key in answer:
        names = {norm_text(n) for n in [key, *aliases.get(key, [])]}
        hits = [v for k, v in parsed.items() if norm_text(str(k)) in names]
        if len(hits) != 1:
            return None
        value = hits[0]
        if isinstance(value, str) and re.fullmatch(_NUMBER, value.strip()):
            value = _to_number(value.strip())
        elif isinstance(value, str):
            value = _polarity(_strip_end(value))
        out[key] = value
    return out


def _loose_set(text: str, spec: dict[str, Any]) -> frozenset[str] | None:
    universe = spec.get("universe") or []
    empty = [norm_text(w) for w in spec.get("empty_words", ["没有"])] + [
        "无",
        "none",
        "没有关键词",
    ]
    for candidate in _candidates(text, spec):
        parsed = _parse_set(candidate, spec)
        if parsed is not None and (not universe or parsed <= set(universe)):
            return parsed
        if norm_text(candidate) in empty:
            return frozenset()
    return None


def extract_loose(content: str, item: dict[str, Any]) -> Any:
    """宽松提取：返回唯一取出的答案值，取不出返回 None。"""
    spec, answer = item["grading"], item["answer"]
    text = clean_reply(content)
    kind = spec["kind"]
    conclusion = re.findall(r"(?:结论|Conclusion)\s*[:：]\s*(.+)", text, re.IGNORECASE)
    brackets = re.findall(r"【([^【】]*)】", text)
    if conclusion:
        text_focus = conclusion[-1]
    elif brackets and spec["wrapper"] == "bracket":
        text_focus = brackets[-1]
    else:
        text_focus = text
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match and kind != "multi":
        try:
            parsed = strict_json(json_match[0])
            if isinstance(parsed, dict) and len(parsed) == 1:
                (value,) = parsed.values()
                if (
                    kind == "number"
                    and type(value) in (int, float)
                    and type(value) is not bool
                ):
                    return value
                if kind == "yes_no" and type(value) is bool:
                    return value
                if isinstance(value, str):
                    text_focus = value
                elif kind == "list" and isinstance(value, list):
                    return value
        except (ValueError, TypeError, RecursionError):
            pass
    if kind == "number":
        return _loose_number(text_focus, spec)
    if kind == "choice":
        return _loose_choice(text_focus, spec)
    if kind == "yes_no":
        return _loose_yes_no(text_focus, spec)
    if kind == "text":
        return _loose_text(text_focus, spec)
    if kind == "set":
        return _loose_set(text_focus, spec)
    if kind == "list":
        lines = _lines(text_focus)
        if not lines:
            return None
        tokens = re.findall(_NUMBER, lines[-1])
        return [_to_number(t) for t in tokens] or None
    if kind == "multi":
        return _loose_multi(text, spec, answer)
    return None


def grade_question_loose(content: str, item: dict[str, Any]) -> dict[str, Any]:
    strict = grade_question(content, item)
    if strict["correct"]:
        return {**strict, "extraction_status": "strict"}
    try:
        value = extract_loose(content, item)
    except (ValueError, TypeError, RecursionError, OverflowError):
        value = None
    spec, answer = item["grading"], item["answer"]
    kind = spec["kind"]
    if value is None:
        correct = False
    elif kind == "number":
        correct = _numbers_equal(value, answer)
    elif kind == "set":
        correct = value == frozenset(answer)
        value = sorted(value)
    elif kind == "list":
        correct = (
            isinstance(value, list)
            and len(value) == len(answer)
            and all(_numbers_equal(a, b) for a, b in zip(value, answer, strict=True))
        )
    elif kind == "multi":
        correct = isinstance(value, dict) and all(
            (value.get(k) is v) if type(v) is bool else _numbers_equal(value.get(k), v)
            for k, v in answer.items()
        )
    elif kind == "text":
        correct = norm_text(str(value)) in {norm_text(a) for a in spec["accepted"]}
    elif kind == "choice":
        correct = _choice_equal(value, answer)
    else:
        correct = value == answer
    return {
        "correct": correct,
        "parsed_answer": value,
        "extraction_status": "extracted" if value is not None else "no_answer",
        "error": None
        if correct
        else {"type": "wrong_answer", "message": "宽松答案不匹配或无法唯一提取"},
    }


# ---------------------------------------------------------------- 金标回复（自评与反向检查）


def gold_reply(item: dict[str, Any]) -> str:
    """按题面要求的形式写出金标回复。"""
    spec, answer = item["grading"], item["answer"]
    kind, wrapper = spec["kind"], spec["wrapper"]

    def bare(value: Any) -> str:
        if kind == "yes_no":
            return spec["words"][0 if value else 1]
        if kind == "text":
            return spec["accepted"][0]
        if kind == "set":
            return (
                "、".join(spec.get("order") or sorted(value))
                if value
                else spec.get("empty_words", ["没有"])[0]
            )
        if kind == "list":
            return " ".join(str(v) for v in value)
        return str(value)

    if wrapper == "plain":
        return bare(answer)
    if wrapper == "unit":
        return f"{answer}{spec['unit']}"
    if wrapper == "bracket":
        return f"【{bare(answer)}】"
    if wrapper == "reason":
        return f"依据略。\n结论：{bare(answer)}"
    if wrapper == "json":
        keys = spec["json_keys"]
        if kind == "multi":
            return json.dumps(answer, ensure_ascii=False)
        value: Any = answer
        if kind == "yes_no":
            value = answer if spec.get("json_bool") else bare(answer)
        elif kind in ("text", "choice") or kind == "set":
            value = bare(answer)
        return json.dumps({keys[0]: value}, ensure_ascii=False)
    if wrapper == "kv_lines":
        unit = spec.get("unit") or ""
        return "\n".join(
            f"{k}：{(spec.get('words', ['是', '否'])[0 if v else 1]) if type(v) is bool else f'{v}{unit}'}"
            for k, v in answer.items()
        )
    raise ValueError(f"未知 wrapper：{wrapper}")


# ---------------------------------------------------------------- 汇总与运行


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _stats(rows)
    for dimension in ("category", "question_type"):
        groups: dict[Any, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(row["item"].get(dimension), []).append(row)
        summary[f"by_{dimension}"] = [
            {dimension: k, **_stats(v)} for k, v in groups.items()
        ]
    for dimension in METADATA_DIMENSIONS:
        groups = {}
        for row in rows:
            metadata = row["item"].get("metadata") or {}
            if dimension in metadata:
                groups.setdefault(metadata[dimension], []).append(row)
        if groups:
            summary[f"by_{dimension}"] = [
                {dimension: k, **_stats(v)} for k, v in groups.items()
            ]
    return summary


def run_exam(
    items: list[dict[str, Any]],
    *,
    base_urls: list[str],
    model: str,
    api_key: str = "",
    concurrency: int = 8,
    timeout: float = 120,
    max_tokens: int = 1024,
    mock: str | None = None,
) -> list[dict[str, Any]]:
    def evaluate(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, item = pair
        messages = build_messages(item)
        row: dict[str, Any] = {"id": item["id"], "messages": messages, "content": None}
        start = time.perf_counter()
        try:
            if mock:
                content, finish = (
                    (gold_reply(item) if mock == "perfect" else "不知道"),
                    "stop",
                )
            else:
                completion = request_completion(
                    messages,
                    base_url=base_urls[index % len(base_urls)],
                    model=model,
                    api_key=api_key,
                    timeout=timeout,
                    max_tokens=max_tokens,
                )
                content, finish = completion.content, completion.finish_reason
                row["usage"] = completion.usage
            row.update(content=content, finish_reason=finish)
        except CompletionError as exc:
            row["error"] = {"type": exc.kind, "message": str(exc)}
        row["elapsed_seconds"] = time.perf_counter() - start
        return row

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(evaluate, enumerate(items)))


def grade_rows(
    items: list[dict[str, Any]], raw: list[dict[str, Any]]
) -> dict[str, Any]:
    lookup = {item["id"]: item for item in items}
    strict_rows, loose_rows = [], []
    for row in raw:
        item = lookup[row["id"]]
        ok = row.get("content") is not None and row.get("finish_reason") in (
            None,
            "stop",
        )
        strict = grade_question(row["content"], item) if ok else {"correct": False}
        loose = grade_question_loose(row["content"], item) if ok else {"correct": False}
        row["strict"], row["loose"] = strict, loose
        strict_rows.append({"item": item, "correct": strict["correct"]})
        loose_rows.append({"item": item, "correct": loose["correct"]})
    return {
        "loose_grader_version": LOOSE_GRADER_VERSION,
        "strict": summarize(strict_rows),
        "loose": summarize(loose_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", action="append", default=[])
    parser.add_argument("--model")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mock", choices=("perfect", "wrong"))
    args = parser.parse_args(argv)
    if not args.mock and (not args.base_url or not args.model):
        parser.error("真实调用需要 --base-url 与 --model")
    items = load_questions(args.input)[: args.limit]
    api_key = (
        args.api_key_file.read_text(encoding="utf-8").strip()
        if args.api_key_file
        else ""
    )
    raw = run_exam(
        items,
        base_urls=args.base_url,
        model=args.model or "mock",
        api_key=api_key,
        concurrency=args.concurrency,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        mock=args.mock,
    )
    summary = grade_rows(items, raw)
    with args.output.open("w", encoding="utf-8") as out:
        for row in raw:
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        out.write(
            json.dumps({"record_type": "summary", **summary}, ensure_ascii=False) + "\n"
        )
    print(json.dumps({"strict": summary["strict"]["correct"], "loose": summary["loose"]["correct"],
                      "total": len(items)}, ensure_ascii=False))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
