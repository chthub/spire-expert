"""通用能力回归集（general_regression_v1）的输入构造与判分。

四部分：``instruction``（指令遵循与格式控制）、``math``（算术与数学文字题）、``reading``（中文常识与阅读理解）、
``structured``（虚构卡牌游戏的结构化阅读）。每题的 ``checks`` 列出可程序验证的要求：

- 内容答案：``answer_number``（末行或标记后的数）、``answer_choice``（选项字母）、``answer_text``（可接受写法之一）、
  ``answer_yes_no``（对／错）、``answer_list``（有序文本列表，逗号或顿号分隔）、``exact``（整段回复等于期望文本）；
- 格式约束：``json_object``（键集合与可选取值）、``bullets``（以“- ”开头的行数）、``lines``（非空行数）、
  ``max_chars``／``min_chars``（去空白后的字符数）、``starts_with``、``ends_with``、``contains_all``、
  ``contains_none``、``no_chars``、``upper_english``、``paragraphs``（空行分隔的段数）、``items``（顿号分隔的项数）。

严格分：原回复满足全部要求；宽松分：去掉代码块围栏、首尾的客套行与 Markdown 记号后任一变体满足全部要求
（同 IFEval 的 loose 口径）；另给“逐条要求”通过率。数学、阅读、结构化题的宽松分按标记／末行取答案。

接口与 ``eval.knowledge_exam`` 对齐，可交给 ``train.sft.knowledge_fast_eval --grader general``。
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from eval.knowledge_exam import CompletionError, request_completion, strict_json

LOOSE_GRADER_VERSION = "general-v2"
SECTIONS = ("instruction", "math", "reading", "structured")
_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_MARK = r"(?:最终答案|答案|结果|结论|答|共|一共|合计|总共|总计|应找回|需要|等于|是|为)"
_FINAL_MARK = r"(?:最终答案|答案|结果|结论)\s*(?:是|为)?\s*[:：]?"


def load_questions(path: Path) -> list[dict[str, Any]]:
    items = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        for key in ("id", "section", "question", "checks", "category"):
            if key not in item:
                raise ValueError(f"第 {number} 行缺少 {key}")
        if item["id"] in seen or item["section"] not in SECTIONS:
            raise ValueError(f"第 {number} 行 id 重复或 section 未知")
        seen.add(item["id"])
        items.append(item)
    return items


def build_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    messages = []
    if item.get("system_prompt"):
        messages.append({"role": "system", "content": item["system_prompt"]})
    messages.append({"role": "user", "content": item["question"]})
    return messages


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _strip_end(text: str) -> str:
    return text.strip().rstrip("。.!！").strip()


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _to_number(token: str) -> int | float:
    value = float(token)
    return int(value) if value.is_integer() else value


def _num_equal(a: Any, b: Any) -> bool:
    return type(a) in (int, float) and type(b) in (int, float) and abs(a - b) < 1e-9


# ---------------------------------------------------------------- 单条要求


def check_one(text: str, check: dict[str, Any], *, loose: bool) -> bool:
    kind = check["type"]
    body = text.strip()
    if kind == "exact":
        return _compact(_nfkc(body)) in {_compact(_nfkc(x)) for x in check["accepted"]}
    if kind == "answer_number":
        value = loose_number(body) if loose else strict_number(body)
        return value is not None and _num_equal(value, check["value"])
    if kind == "answer_choice":
        letter = loose_choice(body, check["labels"]) if loose else (
            _strip_end(body) if _strip_end(body) in check["labels"] else None)  # fmt: skip
        return letter == check["value"]
    if kind == "answer_yes_no":
        words = check["words"]
        if not loose:
            return _strip_end(body) == words[0 if check["value"] else 1]
        found = loose_yes_no(body, words)
        return found is check["value"]
    if kind == "answer_text":
        accepted = {_compact(_nfkc(a)).casefold() for a in check["accepted"]}
        candidates = (
            [body]
            if not loose
            else [
                body,
                *(_lines(body)[-1:]),
                *re.findall(rf"{_MARK}\s*[:：]?\s*(.+)", body),
            ]
        )
        return any(
            _compact(_nfkc(_strip_end(c))).strip("“”\"'「」").casefold() in accepted
            for c in candidates
        )
    if kind == "answer_list":
        candidates = [body] if not loose else [body, *(_lines(body)[-1:])]
        for c in candidates:
            parts = [
                p.strip() for p in re.split(r"[,，、]", _strip_end(c)) if p.strip()
            ]
            if [_nfkc(p) for p in parts] == [_nfkc(x) for x in check["value"]]:
                return True
        return False
    if kind == "json_object":
        try:
            parsed = strict_json(body)
        except (ValueError, TypeError, RecursionError):
            return False
        if not isinstance(parsed, dict) or set(parsed) != set(check["keys"]):
            return False
        for key, expected in (check.get("values") or {}).items():
            got = parsed.get(key)
            if type(expected) in (int, float) and type(expected) is not bool:
                if not _num_equal(got, expected):
                    return False
            elif isinstance(expected, str):
                if not isinstance(got, str) or _compact(_nfkc(got)) != _compact(
                    _nfkc(expected)
                ):
                    return False
            elif got != expected:
                return False
        return True
    if kind == "bullets":
        bullets = [line for line in _lines(body) if re.match(r"^[-－]\s", line)]
        others = [line for line in _lines(body) if not re.match(r"^[-－]\s", line)]
        return len(bullets) == check["count"] and (not check.get("only") or not others)
    if kind == "lines":
        return len(_lines(body)) == check["count"]
    if kind == "max_chars":
        return len(_compact(body)) <= check["value"]
    if kind == "min_chars":
        return len(_compact(body)) >= check["value"]
    if kind == "starts_with":
        return body.startswith(check["value"])
    if kind == "ends_with":
        return body.rstrip().endswith(check["value"])
    if kind == "contains_all":
        return all(word in body for word in check["value"])
    if kind == "contains_none":
        return not any(word in body for word in check["value"])
    if kind == "no_chars":
        return not any(ch in body for ch in check["value"])
    if kind == "upper_english":
        letters = re.findall(r"[A-Za-z]", body)
        return (
            bool(letters)
            and all(ch.isupper() for ch in letters)
            and not re.search(r"[一-鿿]", body)
        )
    if kind == "paragraphs":
        parts = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
        return len(parts) == check["count"]
    if kind == "items":
        parts = [p for p in re.split(r"[、]", _strip_end(body)) if p.strip()]
        return len(parts) == check["count"] and "\n" not in body.strip()
    raise ValueError(f"未知要求：{kind}")


# ---------------------------------------------------------------- 答案提取


def strict_number(text: str) -> int | float | None:
    lines = _lines(_nfkc(text))
    if not lines or not re.fullmatch(_NUMBER, lines[-1]):
        return None
    return _to_number(lines[-1])


def loose_number(text: str) -> int | float | None:
    text = _nfkc(re.sub(r"[*`#]", "", text)).replace(",", "")
    marked = re.findall(rf"{_FINAL_MARK}\s*({_NUMBER})", text)
    if marked:
        values = {_to_number(v) for v in marked}
        return values.pop() if len(values) == 1 else None
    lines = _lines(text)
    if lines and re.match(rf"{_FINAL_MARK}", lines[-1]) and not re.search(_NUMBER, lines[-1]):
        # 末行以“答案：”等标记开头却不是数（如“答案：无法确定”），不再从别处找数；
        # 正文里出现“将结果乘以4”“计算结果如下”之类不算作答标记。
        return None
    if lines:
        found = re.findall(_NUMBER, lines[-1])
        # 末行多个不同数且没有等号（如“可能是3，也可能是5”）视为没有唯一答案。
        if found and ("=" in lines[-1] or len({_to_number(f) for f in found}) == 1):
            return _to_number(found[-1])
    return None


def loose_choice(text: str, labels: list[str]) -> str | None:
    text = _nfkc(re.sub(r"[*`#]", "", text))
    alt = "|".join(map(re.escape, labels))
    found = set(
        re.findall(
            rf"(?:答案|选择|应选|选项|选)\s*(?:是|为)?\s*[:：]?\s*[（(]?({alt})(?![A-Za-z])",
            text,
        )
    )
    if len(found) == 1:
        return found.pop()
    lines = _lines(text)
    for line in (lines[:1] + lines[-1:]) if lines else []:
        m = re.fullmatch(rf"[（(]?({alt})[)）]?[.。、:：]?.*", line)
        if m and (len(line) <= 2 or not re.match(r"[A-Za-z]{2}", line)):
            return m[1]
    return None


_YES = ("对", "正确", "是", "成立", "符合")
_NO = ("错", "错误", "不对", "不正确", "否", "不是", "不成立", "不符合")


def loose_yes_no(text: str, words: list[str]) -> bool | None:
    text = _nfkc(re.sub(r"[*`#]", "", text)).strip()
    yes = (words[0], *_YES)
    no = (words[1], *_NO)
    alt = "|".join(re.escape(w) for w in sorted({*yes, *no}, key=len, reverse=True))
    m = re.search(
        rf"(?:答案|结论|判断)\s*(?:是|为)?\s*[:：]?\s*[“\"]?({alt})", text
    ) or re.match(rf"[“\"]?({alt})", text)
    if not m:
        return None
    token = m[1]
    if token in no:
        return False
    return True if token in yes else None


# ---------------------------------------------------------------- 整题判分


CONTENT_CHECKS = frozenset(
    {"answer_number", "answer_choice", "answer_text", "answer_yes_no", "answer_list"}
)


def _variants(content: str, *, keep_last: bool = False) -> list[str]:
    """IFEval loose：去围栏、去首行或末行客套话、去 Markdown 记号。

    有内容答案（按末行取答案）的题不去末行，免得把被改掉的旧答案当成最终答案。
    """
    text = content.strip()
    out = [text]
    fence = re.fullmatch(r"```[a-zA-Z]*\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        out.append(fence[1])
    lines = text.splitlines()
    if len(lines) > 1:
        out.append("\n".join(lines[1:]))
        if not keep_last:
            out.append("\n".join(lines[:-1]))
    out += [re.sub(r"[*`#]", "", v) for v in list(out)]
    return [v for v in dict.fromkeys(out) if v.strip()]


def _evaluate(
    content: str, item: dict[str, Any], *, loose: bool
) -> tuple[bool, list[bool]]:
    checks = item["checks"]
    keep_last = any(c["type"] in CONTENT_CHECKS for c in checks)
    texts = _variants(content, keep_last=keep_last) if loose else [content]
    best: list[bool] = [False] * len(checks)
    for text in texts:
        result = [check_one(text, c, loose=loose) for c in checks]
        if all(result):
            return True, result
        if sum(result) > sum(best):
            best = result
    return False, best


def grade_question(content: str, item: dict[str, Any]) -> dict[str, Any]:
    ok, per = _evaluate(content, item, loose=False)
    return {"correct": ok, "checks_passed": sum(per), "checks_total": len(per),
            "error": None if ok else {"type": "failed_checks", "message": "未满足全部要求"}}  # fmt: skip


def grade_question_loose(content: str, item: dict[str, Any]) -> dict[str, Any]:
    ok, per = _evaluate(content, item, loose=True)
    return {"correct": ok, "checks_passed": sum(per), "checks_total": len(per),
            "error": None if ok else {"type": "failed_checks", "message": "宽松口径仍未满足全部要求"}}  # fmt: skip


def gold_reply(item: dict[str, Any]) -> str:
    return item["reference"]


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(bool(r["correct"]) for r in rows)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _stats(rows)
    for dimension in ("section", "category"):
        groups: dict[Any, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(row["item"].get(dimension), []).append(row)
        summary[f"by_{dimension}"] = [
            {dimension: k, **_stats(v)} for k, v in groups.items()
        ]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", action="append", default=[])
    parser.add_argument("--model")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mock", action="store_true", help="用参考答案离线自评")
    args = parser.parse_args(argv)
    items = load_questions(args.input)[: args.limit]
    api_key = (
        args.api_key_file.read_text(encoding="utf-8").strip()
        if args.api_key_file
        else ""
    )
    rows, strict_rows, loose_rows = [], [], []
    from concurrent.futures import ThreadPoolExecutor

    def run(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, item = pair
        messages = build_messages(item)
        if args.mock:
            return {
                "id": item["id"],
                "content": gold_reply(item),
                "finish_reason": "stop",
            }
        try:
            c = request_completion(messages, base_url=args.base_url[index % len(args.base_url)], model=args.model,
                                   api_key=api_key, timeout=120, max_tokens=args.max_tokens)  # fmt: skip
            return {
                "id": item["id"],
                "content": c.content,
                "finish_reason": c.finish_reason,
                "usage": c.usage,
            }
        except CompletionError as exc:
            return {"id": item["id"], "content": None, "error": str(exc)}

    if not args.mock and (not args.base_url or not args.model):
        parser.error("真实调用需要 --base-url 与 --model")
    with ThreadPoolExecutor(max_workers=16) as pool:
        raw = list(pool.map(run, enumerate(items)))
    for item, row in zip(items, raw, strict=True):
        ok = row.get("content") is not None and row.get("finish_reason") in (
            None,
            "stop",
        )
        row["strict"] = (
            grade_question(row["content"], item) if ok else {"correct": False}
        )
        row["loose"] = (
            grade_question_loose(row["content"], item) if ok else {"correct": False}
        )
        strict_rows.append({"item": item, "correct": row["strict"]["correct"]})
        loose_rows.append({"item": item, "correct": row["loose"]["correct"]})
        rows.append(row)
    summary: dict[str, Any] = {
        "loose_grader_version": LOOSE_GRADER_VERSION,
        "strict": summarize(strict_rows),
        "loose": summarize(loose_rows),
    }
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.write(
            json.dumps({"record_type": "summary", **summary}, ensure_ascii=False) + "\n"
        )
    print(
        json.dumps(
            {
                "strict": summary["strict"]["correct"],
                "loose": summary["loose"]["correct"],
                "total": len(items),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
