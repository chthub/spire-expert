"""游戏本体本地化（v0.111.1 导出）的读取与格式归一。

来源：gamedb/raw/game_loc/v0.111.1/本地化全量.jsonl（见同目录 README.md）。每行 table、key、en、zh_cn；
缺键为 null。英文与模拟器 v0.111.0 自带英文本地化逐键逐字相同（gamedb/compare_game_loc.py 复核）。

- ``load()``：{(table, key): {"eng": ..., "zhs": ...}}。
- ``nested(table, lang)``：把扁平键按“.”还原成层级字典（同一路径既是叶子又有子键时，叶子放在 "!" 下）。
- ``canon(text)``：比对用归一：SmartFormat（游戏原格式）与 ICU（spire-codex 转写格式）的占位符、
  格式器、复数／条件分支标记、能量图标写法、撇号转义都抹平，只保留可见文字与变量名。
"""

from __future__ import annotations

import json
import re
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
VERSION = "v0.111.1"
DIR = ROOT / "raw" / "game_loc" / VERSION
JSONL = DIR / "本地化全量.jsonl"
MOVES = DIR / "敌人招式可见性.json"


@lru_cache(maxsize=1)
def load() -> dict[tuple[str, str], dict[str, str | None]]:
    out: dict[tuple[str, str], dict[str, str | None]] = {}
    with JSONL.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["table"], r["key"])] = {"eng": r["en"], "zhs": r["zh_cn"]}
    return out


def text(table: str, key: str, lang: str) -> str | None:
    row = load().get((table, key))
    return None if row is None else row[lang]


@cache
def nested(table: str, lang: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for (t, key), row in sorted(load().items()):
        if t != table or row[lang] is None:
            continue
        node = root
        parts = key.split(".")
        for p in parts[:-1]:
            child = node.get(p)
            if not isinstance(child, dict):
                child = {} if child is None else {"!": child}
                node[p] = child
            node = child
        leaf = parts[-1]
        if isinstance(node.get(leaf), dict):
            node[leaf]["!"] = row[lang]
        else:
            node[leaf] = row[lang]
    return root


@lru_cache(maxsize=1)
def moves() -> dict[str, Any]:
    return json.loads(MOVES.read_text(encoding="utf-8"))


def _icu_self_refs(
    t: str, marker: str = " \x01", min_depth: int = 2
) -> str:  # marker 为正则
    """分支内引用外层变量自身（ICU 第二层、SmartFormat 第一层花括号内的 {X}）统一写成 {}。"""
    out, i = [], 0
    for m in re.finditer(r"\{(\w+?)(?:_cond)?" + marker, t):
        if m.start() < i:
            continue
        depth, j, buf = 0, m.start(), []
        while j < len(t):
            ch = t[j]
            if ch == "{" and depth >= min_depth and t.startswith("{" + m[1] + "}", j):
                buf.append("{}")
                j += len(m[1]) + 2
                continue
            depth += (ch == "{") - (ch == "}")
            buf.append(ch)
            if depth == 0:
                break
            j += 1
        out.append(t[i : m.start()])
        out.append("".join(buf))
        i = j + 1
    out.append(t[i:])
    return "".join(out)


def canon(s: str | None) -> str | None:
    """格式无关的比对键（见模块说明）。数值、措辞差异保留。"""
    if s is None:
        return None
    t = (
        s.replace("''", "'")
        .replace("'<'", "<")
        .replace("'{'", "{")
        .replace("'}'", "}")
        .replace("’", "'")
    )
    t = re.sub(r"#%(\w+)%_", r"__\1__", t)
    # 能量图标：[E] 连写 n 个 ≡ energyIcons(n)
    t = re.sub(r"(?:\[E\])+", lambda m: f"{{energyPrefix{len(m[0]) // 3}}}", t)
    t = re.sub(
        r"\{energyPrefix:energyIcons\((\d*)\)\}",
        lambda m: f"{{energyPrefix{m[1] or 1}}}",
        t,
    )
    t = re.sub(r"\{(\w+):list:[^{}]*\{\}[^{}]*\}", r"{\1}", t)
    # ICU：{X, select|plural, 标签 {..} 标签 {..}}；标签只出现在关键字或上一分支之后
    t = re.sub(r"\{\w+:plural:([^{}|]*)\|\1\}", r"\1", t)  # 中文两个复数分支同字
    t = re.sub(r"\{\w+:plural:\|\}", "", t)
    t = re.sub(r",\s*(?:select|plural)\s*,\s*", " \x01", t)
    # ICU 分支里引用外层变量自身 ≡ SmartFormat 的 {}
    t = _icu_self_refs(t)
    t = re.sub(r"(\x01|\}\s*)(?:[A-Za-z_]\w*|=\d+)\s*\{", r"\1{", t)
    t = t.replace("#", "")
    # SmartFormat：{X:formatter(...):分支|分支}
    t = re.sub(
        r":(diff|energyIcons|starIcons|abs|percentLess|percentMore|inverseDiff|n)\([^)]*\)",
        "",
        t,
    )
    t = re.sub(r"(?<=[{:])(cond|plural|choose\([^)]*\)|list|show)(?=:)", "", t)
    t = re.sub(r"(?<=:)[<>=!]=?-?\d*\?", "", t)
    t = re.sub(r"\|[<>=!]=?-?\d*\?", "|", t)
    t = re.sub(r"_cond\b", "", t)
    t = re.sub(r"(\w)_(StringValue)", r"\1.\2", t)
    t = re.sub(r"\w+\.StringValue", "", t)
    t = re.sub(r"\{_?(\d)\b", r"{\1", t)
    t = re.sub(r"\{([A-Za-z_.0-9]+):+", r"{\1 ", t)
    t = _icu_self_refs(t, " (?!\x01)", 1).replace("\x01", "")
    t = re.sub(r"[{}|:]", "", t)
    return re.sub(r"\s+", "", t)


def strip_markup(s: str) -> str:
    return re.sub(r"\[/?[a-z_]+(?:=[^\]]*)?\]", "", s or "")
