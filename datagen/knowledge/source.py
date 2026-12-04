"""v0.111.0 机制源码候选抽取（CPU、无游戏运行或模型依赖）。

接口：extract_entity(category, id)；engine_documents(token_count)。
源码片段保留原文件闭区间行号；code 去全部 Rust 注释及测试项。轻量词法
扫描器识别嵌套块注释、普通/raw/byte/C 字符串、字符与生命周期，不用正则去注释。
版本条件仅在完整条件可求值时裁剪；版本判断和覆盖关系保存在 version_note。
公共文档按 engine_topics.json 组织主题，只渲染职责、短路径与生产代码。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any, NotRequired, TypedDict

ROOT = Path(__file__).resolve().parents[2]
BASE = "third_party/spire-mentor/sts2-rs/crates/"
CORE = BASE + "sts2-core/src/"
CONTENT = BASE + "sts2-content/src/"
TARGET_VERSION = (0, 111, 0)


class Source(TypedDict):
    path: str
    start_line: int
    end_line: int
    code: str
    version_status: str
    version_note: str
    version_branches: dict[str, int]
    unit_kind: NotRequired[str]
    parent_signature: NotRequired[str]
    part: NotRequired[int]
    parts: NotRequired[int]


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    kind: str = "code"


def scan_rust(text: str) -> list[Token]:
    """返回非空白 token（含 comment/literal 分类）；遇到未闭合字面量立即失败。"""
    out: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        start = i
        if text[i].isspace():
            i += 1
            continue
        if text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
            out.append(Token(text[start:i], start, i, "comment"))
            continue
        if text.startswith("/*", i):
            depth = 1
            i += 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth += 1
                    i += 2
                elif text.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth:
                raise ValueError("未闭合 Rust 块注释")
            out.append(Token(text[start:i], start, i, "comment"))
            continue
        raw = re.match(r'(?:br|cr|r)(#*)"', text[i : i + 260])
        if raw:
            closing = '"' + raw[1]
            end = text.find(closing, i + raw.end())
            if end < 0:
                raise ValueError("未闭合 Rust raw string")
            i = end + len(closing)
            out.append(Token(text[start:i], start, i, "literal"))
            continue
        quote = i + 1 if text[i] in "bc" and i + 1 < n and text[i + 1] == '"' else i
        if text[quote] == '"':
            i = quote + 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            else:
                raise ValueError("未闭合 Rust 字符串")
            out.append(Token(text[start:i], start, i, "literal"))
            continue
        char = i + 1 if text.startswith("b'", i) else i
        if text[char] == "'" and char + 1 < n:
            end = char + 2
            if text[char + 1] == "\\":
                end = char + 3
                if end < n and text[char + 2] == "u" and text[end] == "{":
                    close = text.find("}", end + 1)
                    if close < 0:
                        raise ValueError("未闭合 Rust unicode 字符")
                    end = close + 1
                elif text[char + 2 : char + 3] == "x":
                    end += 2
            if end < n and text[end] == "'":
                i = end + 1
                out.append(Token(text[start:i], start, i, "literal"))
                continue
            # 'a / 'static / '_ / 'label: 是生命周期/标签，不能吞掉后续源码。
        if text[i].isalpha() or text[i] == "_":
            i += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
        elif text[i : i + 2] in ("::", "=>", ">=", "<=", "==", "!=", "&&", "||", "->"):
            i += 2
        else:
            i += 1
        out.append(Token(text[start:i], start, i))
    return out


def _blank(text: str) -> str:
    return "".join("\n" if c == "\n" else " " for c in text)


def strip_comments(text: str) -> str:
    """用空白替换注释，保持字符偏移、换行与 token 间隔。"""
    parts, last = [], 0
    for t in scan_rust(text):
        if t.kind == "comment":
            parts.extend((text[last : t.start], _blank(t.text)))
            last = t.end
    return "".join(parts) + text[last:]


def _tokens(text: str) -> list[Token]:
    return [t for t in scan_rust(text) if t.kind != "comment"]


def _pairs(tokens: list[Token]) -> dict[int, int]:
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for i, t in enumerate(tokens):
        if t.kind != "code":
            continue
        if t.text in ("(", "[", "{"):
            stack.append(i)
        elif t.text in (")", "]", "}"):
            if (
                not stack
                or tokens[stack[-1]].text != {")": "(", "]": "[", "}": "{"}[t.text]
            ):
                raise ValueError(f"Rust 分隔符不匹配：{t.start}")
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
    if stack:
        raise ValueError("Rust 分隔符未闭合")
    return pairs


def _item_end(ts: list[Token], pairs: dict[int, int], start: int) -> int:
    i = start
    while i < len(ts):
        if ts[i].text == ";":
            return i
        if ts[i].text == "{":
            return pairs[i]
        if ts[i].text in ("(", "["):
            i = pairs[i]
        i += 1
    raise ValueError("无法定位测试项结束边界")


def _cfg_value(expr: str) -> bool | None:
    if expr == "test":
        return False
    if expr.startswith("not(") and expr.endswith(")"):
        v = _cfg_value(expr[4:-1])
        return None if v is None else not v
    for op in ("any", "all"):
        if expr.startswith(op + "(") and expr.endswith(")"):
            inner = expr[len(op) + 1 : -1]
            parts = re.split(r",(?![^()]*\))", inner)
            vals = [_cfg_value(p) for p in parts if p]
            if op == "all":
                return False if False in vals else (None if None in vals else True)
            return True if True in vals else (None if None in vals else False)
    return None


def strip_tests(text: str) -> str:
    """删除 #[test] / #[*::test] 函数和仅测试 cfg 项，保留后续生产项。"""
    ts = _tokens(text)
    pairs = _pairs(ts)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(ts):
        if ts[i].text != "#" or i + 1 >= len(ts) or ts[i + 1].text != "[":
            i += 1
            continue
        first, drop = i, False
        while i + 1 < len(ts) and ts[i].text == "#" and ts[i + 1].text == "[":
            end = pairs[i + 1]
            attr = "".join(t.text for t in ts[i + 2 : end])
            if attr == "test" or re.fullmatch(r"\w+(?:::\w+)*::test(?:\(.*\))?", attr):
                drop = True
            if attr.startswith("cfg(") and attr.endswith(")"):
                drop |= _cfg_value(attr[4:-1]) is False
            i = end + 1
        if drop:
            end = _item_end(ts, pairs, i)
            spans.append((ts[first].start, ts[end].end))
            i = end + 1
    for a, b in reversed(spans):
        text = text[:a] + _blank(text[a:b]) + text[b:]
    return text


def production_rust(text: str) -> str:
    text = strip_comments(text)
    ts = _tokens(text)
    pairs = _pairs(ts)
    spans = []
    for i, token in enumerate(ts):
        if token.text != "#":
            continue
        j = i + 1
        if j < len(ts) and ts[j].text == "!":
            j += 1
        if j + 1 < len(ts) and ts[j].text == "[" and ts[j + 1].text == "doc":
            spans.append((token.start, ts[pairs[j]].end))
    for a, b in reversed(spans):
        text = text[:a] + _blank(text[a:b]) + text[b:]
    return strip_tests(text)


def _condition_value(expr: str) -> bool | None:
    expr = expr.replace("sts2_core::", "").replace("crate::", "")
    m = re.fullmatch(
        r"(?:state\.game_version|version|game_version)(>=|<=|==|!=|>|<)GameVersion::V(\d+)_(\d+)_(\d+)",
        expr,
    )
    if m:
        v = tuple(map(int, m.groups()[1:]))
        return {
            ">=": TARGET_VERSION >= v,
            "<=": TARGET_VERSION <= v,
            "==": TARGET_VERSION == v,
            "!=": TARGET_VERSION != v,
            ">": TARGET_VERSION > v,
            "<": TARGET_VERSION < v,
        }[m[1]]
    m = re.fullmatch(r"(!)?is_v0(111|113)\((?:version|state\.game_version)\)", expr)
    if m:
        value = TARGET_VERSION >= (0, int(m[2]), 0)
        return not value if m[1] else value
    return None


def specialize_v0111(text: str) -> tuple[str, int]:
    """只消去完整、纯版本 if 条件；保留作用域/表达式块，绝不猜测复合条件。"""
    count = 0
    while True:
        ts = _tokens(text)
        try:
            pairs = _pairs(ts)
        except ValueError:
            # 人工审阅的 match/时序窄片段可不平衡；不猜测其外围分支。
            return text, count
        changed = False
        for i, t in enumerate(ts):
            if t.text != "if" or t.kind != "code":
                continue
            j = i + 1
            while j < len(ts) and ts[j].text != "{":
                j += 1
            if j == len(ts):
                continue
            expr = "".join(x.text for x in ts[i + 1 : j])
            value = _condition_value(expr)
            if value is None:
                continue
            end = pairs[j]
            final = end
            alternative: str | None = None
            if end + 1 < len(ts) and ts[end + 1].text == "else":
                k = end + 2
                if ts[k].text != "{":
                    # else-if 的完整边界需递归语法；不裁剪外层，内层可独立裁剪。
                    continue
                final = pairs[k]
                alternative = text[ts[k].start : ts[final].end]
            replacement = (
                text[ts[j].start : ts[end].end] if value else (alternative or "")
            )
            text = text[: t.start] + replacement + text[ts[final].end :]
            count += 1
            changed = True
            break
        if not changed:
            return text, count


def version_branch_count(text: str) -> int:
    """分母为片段中含显式版本字段/常量/谓词的 if 条件，不含普通游戏条件。"""
    ts = _tokens(text)
    count = 0
    for i, token in enumerate(ts):
        if token.kind != "code" or token.text != "if":
            continue
        j = i + 1
        while j < len(ts) and ts[j].text != "{":
            j += 1
        expr = ts[i + 1 : j]
        if any(
            t.kind == "code"
            and (
                t.text in ("game_version", "version", "is_v0111", "is_v0113", "v0111")
                or t.text.startswith("V0_")
            )
            for t in expr
        ):
            count += 1
    return count


def _version_decisions(text: str) -> list[str]:
    normalized = "".join(t.text for t in _tokens(text) if t.kind == "code")
    pattern = r"(?:state\.game_version|(?<!\w)version|(?<!\w)game_version)(?:>=|<=|==|!=|>|<)(?:sts2_core::|crate::)?GameVersion::V\d+_\d+_\d+|!?is_v0(?:111|113)\((?:version|state\.game_version)\)"
    decisions = []
    for match in re.finditer(pattern, normalized):
        value = _condition_value(match[0])
        if value is not None:
            decisions.append(f"{match[0]} = {str(value).lower()}")
    return list(dict.fromkeys(decisions))


def _compact(text: str) -> str:
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip()


_PINNED = {
    CORE
    + "combat_loop.rs": "c8c13d2b6d781e7e461994fcf86ca67e8499b4d7ecf4eb79124643457b6d0fc3",
    CORE
    + "hooks.rs": "b27bc11e04b7ff0c0b229c3c037b3e04500d894a6bf89b460ef7a7f5364f53a2",
    CORE
    + "monsters.rs": "dbab167b80c57cba3a24d1d346365fe6e3af5e79dfef9d33be73d096f66a7e86",
    CONTENT
    + "cards/v0111.rs": "d0e1e02a8368b5d459363d330566425d539e6812ac3fdc04b073f4af282fef5e",
    CONTENT
    + "monsters/forecast.rs": "3095098c1407c8c0bd7b109c422c502c3a203bff8af19a14e649e8092fdb72cc",
    CONTENT
    + "monster_dispatch.rs": "0941fc5344b8baf2ccf077d6163b9ff9773380b00f3662fe5deb24abddaa771c",
    CONTENT
    + "ascension_scaling.rs": "038914ef8ff88fe26da0a5d1c334356b803c14d0c76f4f7370f949c1b8c3df36",
}


@lru_cache(maxsize=64)
def _file(path: str) -> str:
    raw = (ROOT / path).read_text()
    if path in _PINNED and sha256(raw.encode()).hexdigest() != _PINNED[path]:
        raise ValueError(f"上游源码已改变，必须重新审阅行号：{path}")
    return production_rust(raw)


def _source(path: str, a: int, b: int, note: str = "") -> Source:
    original = _file(path)
    if not 1 <= a <= b <= len(original.splitlines()):
        raise ValueError((path, a, b))
    code = "\n".join(original.splitlines()[a - 1 : b])
    candidates = version_branch_count(code)
    code, count = specialize_v0111(code)
    remaining = version_branch_count(code)
    parameters = any(
        t.kind == "code" and t.text in ("game_version", "version")
        for t in _tokens(code)
    )
    decisions = _version_decisions(code)
    status = (
        "contains_other_versions"
        if remaining or decisions
        else ("version_parameter_fixed" if parameters else "v0.111.0")
    )
    message = "目标 v0.111.0；本片段为去注释、去测试后的生产代码。"
    if count:
        message += f" 已求值裁剪 {count} 个完整版本条件。"
    if remaining or decisions:
        message += (
            " 含其他版本条件；v0.111.0 判断："
            + (
                "；".join(decisions)
                if decisions
                else "版本参数固定 GameVersion::V0_111_0，复合条件的其余部分由游戏状态决定"
            )
            + "。"
        )
    elif parameters:
        message += " version/state.game_version 传参固定为 GameVersion::V0_111_0。"
    return {
        "path": path,
        "start_line": a,
        "end_line": b,
        "code": _compact(code),
        "version_status": status,
        "version_note": message + (" " + note if note else ""),
        "version_branches": {
            "candidate_if_count": candidates,
            "directly_evaluated_if_count": count,
            "remaining_if_count": remaining,
            "removed_with_parent_if_count": candidates - count - remaining,
        },
    }


def _whole(path: str, note: str = "") -> Source:
    return _source(path, 1, len(_file(path).splitlines()), note)


def _fn(path: str, name: str, note: str = "") -> Source:
    return _symbol(path, f"fn:{name}", note)


def _lines(path: str, needle: str, note: str = "") -> list[Source]:
    """用于已知单行注册/表项。多行语法必须显式范围或 _fn。"""
    return [
        _source(path, i, i, note)
        for i, line in enumerate(_file(path).splitlines(), 1)
        if needle in line
    ]


SUPPORTED_ENTITIES = {
    "cards": ("MEMENTO_MORI", "PRECISE_CUT", "REAVE", "ANGER", "ECHO_FORM"),
    "relics": (
        "MUMMIFIED_HAND",
        "BURNING_BLOOD",
        "ANCHOR",
        "VAJRA",
        "BAG_OF_PREPARATION",
    ),
    "potions": (
        "FLEX_POTION",
        "FIRE_POTION",
        "DEXTERITY_POTION",
        "BLOCK_POTION",
        "STRENGTH_POTION",
    ),
    "monsters": (
        "SHRINKER_BEETLE",
        "NIBBIT",
        "FUZZY_WURM_CRAWLER",
        "LAGAVULIN_MATRIARCH",
        "AEONGLASS",
    ),
}

# 闭区间来自调查报告人工审阅，提取前核对关键标识；函数主体另按词法边界定位。
# 窄片段为所在 match/调用时序的原始片段，不伪装成可独立编译的函数。
_RANGES: dict[tuple[str, str], list[tuple[str, int, int, str]]] = {
    ("cards", "ECHO_FORM"): [
        (CORE + "combat_loop.rs", a, b, "回响的初始计数、快照与额外解析时序。")
        for a, b in [
            (83, 106),
            (149, 213),
            (706, 716),
            (7663, 7665),
            (8958, 8972),
            (8987, 8991),
            (10076, 10080),
            (10406, 10444),
            (10481, 10485),
        ]
    ],
    ("relics", "VAJRA"): [(CORE + "hooks.rs", 3685, 3692, "Strength 加算监听分支。")],
    ("potions", "FLEX_POTION"): [
        (CORE + "hooks.rs", 7355, 7391, "拥有者回合末移除临时力量及自身。"),
        (CORE + "hooks.rs", 3685, 3692, "Strength 加算监听分支。"),
    ],
    ("monsters", "SHRINKER_BEETLE"): [
        (CORE + "hooks.rs", 4185, 4196, "Shrink 的伤害乘算分支。"),
        (CORE + "hooks.rs", 8603, 8626, "无限 Shrink 不递减。"),
    ],
    ("monsters", "AEONGLASS"): [
        (
            CORE + "hooks.rs",
            16180,
            16254,
            "WitheringPresence 的卡牌计数与 Wither 生成。",
        ),
        (
            CONTENT + "monsters/forecast.rs",
            125,
            139,
            "预测用执行数值；不代替真实行动执行。",
        ),
    ],
    ("monsters", "LAGAVULIN_MATRIARCH"): [
        (CORE + "hooks.rs", 18352, 18404, "Asleep 回合末与唤醒。"),
        (CORE + "hooks.rs", 18495, 18546, "Asleep 受伤与移除时的行动切换。"),
    ],
}


def _ranges(category: str, ident: str) -> list[Source]:
    return [
        _source(p, a, b, note) for p, a, b, note in _RANGES.get((category, ident), [])
    ]


def extract_entity(category: str, id: str) -> list[Source]:
    """返回已审阅样例的主实现＋专用片段；未知 ID 显式 KeyError，绝不静默空列表。"""
    category = {
        "card": "cards",
        "relic": "relics",
        "potion": "potions",
        "monster": "monsters",
        "enemy": "monsters",
        "enemies": "monsters",
    }.get(category, category)
    ident = id.upper()
    if ident not in SUPPORTED_ENTITIES.get(category, ()):
        raise KeyError(f"尚未审阅的实体：{category}/{ident}；支持 {SUPPORTED_ENTITIES}")
    result: list[Source] = []
    if category == "cards":
        character = {
            "MEMENTO_MORI": "silent",
            "PRECISE_CUT": "silent",
            "REAVE": "necrobinder",
            "ANGER": "ironclad",
            "ECHO_FORM": "defect",
        }[ident]
        result.append(_whole(CONTENT + f"cards/{character}/{ident.lower()}.rs"))
        if ident == "REAVE":
            result[0]["version_status"] = "contains_other_versions"
            result[0]["version_note"] += (
                " 含其他版本基础 spec/upgrade 数值 9/11，v0.111.0 应用后附 v0111_spec/upgrade_delta_for 覆盖：伤害 10/13。"
            )
            result += [
                _source(
                    CONTENT + "cards/v0111.rs",
                    202,
                    202,
                    "v0111_spec 的生效覆盖；s 为原 spec。",
                ),
                _source(
                    CONTENT + "cards/v0111.rs",
                    327,
                    327,
                    "upgrade_delta_for 的 v0.111 覆盖。",
                ),
                _whole(CONTENT + "cards/status/soul.rs"),
                _fn(CONTENT + "cards/status_specs_generated.rs", "soul"),
            ]
    elif category == "relics":
        result.append(_whole(CORE + f"relic_effects/{ident.lower()}.rs"))
        result += _lines(
            CORE + "relic_effects/mod.rs",
            f"        {ident.lower()}::install();",
            "战斗钩子安装入口。",
        )
        if ident == "BURNING_BLOOD":
            result.append(
                _fn(
                    CONTENT + "relics/ironclad.rs",
                    "burning_blood",
                    "起始遗物静态规格。",
                )
            )
        else:
            spec_file = CONTENT + (
                "relics/rare.rs" if ident == "MUMMIFIED_HAND" else "relics/common.rs"
            )
            factory = "rare_factory" if ident == "MUMMIFIED_HAND" else "relic_factory"
            result += _lines(
                spec_file,
                f"{factory}!(pub {ident.lower()},",
                "实体静态规格；Noop 为规格占位标记，真实效果由前附战斗钩子执行。"
                if ident == "MUMMIFIED_HAND"
                else "实体静态规格。",
            )
            constant = {
                "ANCHOR": "ANCHOR_BLOCK",
                "VAJRA": "VAJRA_STRENGTH",
                "BAG_OF_PREPARATION": "BAG_OF_PREPARATION_EXTRA_CARDS",
            }.get(ident)
            if constant:
                result += _lines(spec_file, f"pub const {constant}:", "实体规格常量。")
    elif category == "potions":
        result.append(_whole(CONTENT + f"potions/dispatch/{ident.lower()}.rs"))
        variant = "".join(x.title() for x in ident.split("_"))
        result += _lines(
            CONTENT + "potions/all.rs",
            f"PotionKind::{variant} =>",
            "饮用规格/目标注册。",
        )
    else:
        result += _enemy(ident)
    result += _ranges(category, ident)
    return [r for r in result if r["code"]]


def _table_rows(path: str, variant: str) -> list[Source]:
    text = _file(path)
    ts = _tokens(text)
    pairs = _pairs(ts)
    offsets = {t.start: i for i, t in enumerate(ts)}
    rows = []
    for m in re.finditer(r"\(\s*MonsterKind::" + variant + r"\s*,", text):
        declarations = list(re.finditer(r"\bconst\s+(\w+)\s*:", text[: m.start()]))
        if not declarations:
            continue
        table = declarations[-1][1]
        if table.startswith("V0113_"):
            continue
        end = ts[pairs[offsets[m.start()]]].end
        a, b = text.count("\n", 0, m.start()) + 1, text.count("\n", 0, end - 1) + 1
        rows.append(
            _source(
                path,
                a,
                b,
                f"表 {table} 的实体专用行；基础进阶表先应用，V0111 表后覆盖。",
            )
        )
    return rows


def _enemy(ident: str) -> list[Source]:
    variants = {
        "SHRINKER_BEETLE": "ShrinkerBeetle",
        "NIBBIT": "Nibbit",
        "FUZZY_WURM_CRAWLER": "FuzzyWurmCrawler",
        "LAGAVULIN_MATRIARCH": "LagavulinMatriarch",
        "AEONGLASS": "Aeonglass",
    }
    variant = variants[ident]
    file = (
        "act1_weak.rs"
        if ident in ("SHRINKER_BEETLE", "NIBBIT", "FUZZY_WURM_CRAWLER")
        else ("act3_glory.rs" if ident == "AEONGLASS" else "act1_underdocks.rs")
    )
    path = CONTENT + "monsters/" + file
    result = [_fn(path, "create_" + ident.lower() + "_ai")]
    helpers = {
        "SHRINKER_BEETLE": ["shrinker_beetle_shrink_effect", "shrink_seated"],
        "NIBBIT": ["nibbit_hiss_effect", "nibbit_slice_effect"],
        "FUZZY_WURM_CRAWLER": ["fuzzy_wurm_inhale_effect"],
        "AEONGLASS": [
            "aeonglass_creature_id",
            "aeonglass_wither_upgrade_count",
            "aeonglass_set_wither_upgrade_count",
            "aeonglass_bump_existing_withers",
            "aeonglass_ebb_effect",
            "aeonglass_increasing_intensity_effect",
        ],
        "LAGAVULIN_MATRIARCH": [
            "lagavulin_asleep",
            "lagavulin_soul_siphon_effect",
            "lagavulin_matriarch_slash2_effect",
        ],
    }[ident]
    result += [_fn(path, name) for name in helpers]
    # 每个敌人已经人工审阅的 HP / dispatch / scaling 原始片段。
    hp = {
        "SHRINKER_BEETLE": (873, 876),
        "NIBBIT": (867, 870),
        "FUZZY_WURM_CRAWLER": (880, 883),
        "LAGAVULIN_MATRIARCH": (1461, 1464),
        "AEONGLASS": (1275, 1281),
    }[ident]
    result.append(
        _source(
            CORE + "monsters.rs",
            *hp,
            "hp_roll 内的 HP 范围；ToughEnemies 从 A8 生效，DeadlyEnemies 从 A9 生效。这五个样例的 HP 在 v0.111.0 沿用此分支；版本覆盖入口在同文件 hp_roll_for。",
        )
    )
    result += _table_rows(CONTENT + "ascension_scaling.rs", variant)
    if ident == "SHRINKER_BEETLE":
        result.append(_fn(CORE + "damage.rs", "remove_shrink_from_dead_applier"))
    if ident == "AEONGLASS":
        result[0]["version_status"] = "contains_other_versions"
        result[0]["version_note"] += (
            " 基础 AI 工厂的 EBB 伤害 26 为旧版；v0.111.0 由后附 V0111_ATTACK_VALUES 覆盖为 A0—A8 22、A9—A10 26。"
        )
        result += [
            _source(
                CORE + "monsters.rs",
                2217,
                2234,
                "出生时 WitheringPresence 和 Artifact。",
            ),
            _fn(CORE + "card_effects.rs", "match_generated_wither_to_aeonglass"),
        ]
    dispatch = {
        "NIBBIT": (229, 235),
        "SHRINKER_BEETLE": (236, 236),
        "FUZZY_WURM_CRAWLER": (237, 237),
        "AEONGLASS": (461, 461),
        "LAGAVULIN_MATRIARCH": (557, 557),
    }[ident]
    result.append(
        _source(CONTENT + "monster_dispatch.rs", *dispatch, "生效 AI 工厂与站位参数。")
    )
    if ident == "LAGAVULIN_MATRIARCH":
        result += _lines(
            CORE + "monsters.rs",
            "MonsterKind::LagavulinMatriarch => &",
            "出生时 Plating(12)、Asleep(3)。",
        )
        result += [
            _fn(CORE + "hooks.rs", "tick_asleep_and_maybe_wake"),
            _fn(CORE + "hooks.rs", "asleep_wake_on_unblocked_damage"),
        ]
    return result


TOPICS_PATH = Path(__file__).with_name("engine_topics.json")
MAX_ENGINE_TOKENS = 6000


@lru_cache(maxsize=96)
def _catalog(path: str) -> dict[str, list[tuple[int, int]]]:
    """按词法分隔符定位完整定义；保留同名方法，调用方必须明确选 impl 或唯一函数。"""
    text = _file(path)
    ts = _tokens(text)
    pairs = _pairs(ts)
    result: dict[str, list[tuple[int, int]]] = {}
    for i, t in enumerate(ts[:-1]):
        if t.kind != "code" or t.text not in (
            "fn",
            "impl",
            "struct",
            "enum",
            "const",
            "type",
        ):
            continue
        name = ts[i + 1].text
        if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in ("fn", "mut"):
            continue
        if t.text == "impl":
            j = i + 1
            while j < len(ts) and ts[j].text != "{":
                j += 1
            header = "".join(x.text for x in ts[i + 1 : j])
            if header != name:
                continue
        try:
            end = _item_end(ts, pairs, i)
        except ValueError:
            continue
        a = text.count("\n", 0, t.start) + 1
        b = text.count("\n", 0, ts[end].end - 1) + 1
        result.setdefault(f"{t.text}:{name}", []).append((a, b))
    return result


def _symbol(path: str, symbol: str, note: str = "") -> Source:
    hits = _catalog(path).get(symbol, [])
    if len(hits) != 1:
        raise ValueError(f"定义定位不唯一：{path}:{symbol}: {len(hits)}")
    return _source(path, *hits[0], note)


def _topic_manifest() -> list[dict[str, Any]]:
    topics = json.loads(TOPICS_PATH.read_text())
    if not 8 <= len(topics) <= 15 or len({t["id"] for t in topics}) != len(topics):
        raise ValueError("主题清单必须包含 8—15 个不同主题")
    return topics


def _long_path(path: str) -> str:
    if path.startswith("core/"):
        return CORE + path[5:]
    if path.startswith("content/"):
        return CONTENT + path[8:]
    raise ValueError(f"非公共规则来源路径：{path}")


def _short_path(path: str) -> str:
    return path.replace(CORE, "core/").replace(CONTENT, "content/")


def _topic_sources(topic: dict[str, Any]) -> list[Source]:
    sources = []
    seen = set()
    for entry in topic["sources"]:
        path = _long_path(entry["path"])
        symbols = list(entry["symbols"])
        if entry.get("all_constants"):
            symbols += [k for k in _catalog(path) if k.startswith("const:")]
        for symbol in symbols:
            if (path, symbol) in seen:
                continue
            seen.add((path, symbol))
            sources.append(_symbol(path, symbol))
    return sources


def _count(token_count: Callable[[str], int], text: str) -> int:
    n = token_count(text)
    if not isinstance(n, int) or n < 0:
        raise ValueError("token_count 必须返回非负整数真实计数")
    return n


def _split_function(
    source: Source, token_count: Callable[[str], int], limit: int
) -> list[Source]:
    """超长函数仅在函数体顶层完整分号语句后分段；嵌套块保持原样。"""
    if _count(token_count, source["code"]) <= limit:
        return [source]
    code = source["code"]
    ts = _tokens(code)
    pairs = _pairs(ts)
    first = 0
    while first < len(ts) and ts[first].text != "fn":
        first += 1
    if first == len(ts):
        raise ValueError(f"超长非函数定义需另选完整定义：{source['path']}")
    body = first + 1
    while body < len(ts):
        if ts[body].text == "{":
            break
        if ts[body].text in ("(", "["):
            body = pairs[body]
        body += 1
    end = pairs[body]
    boundaries = [ts[body].end]
    i = body + 1
    while i < end:
        if ts[i].text in ("(", "[", "{"):
            i = pairs[i] + 1
            continue
        if ts[i].text == ";":
            boundaries.append(ts[i].end)
        i += 1
    boundaries.append(ts[end].start)
    statements = [code[a:b] for a, b in pairwise(boundaries) if code[a:b].strip()]
    groups: list[str] = []
    current = ""
    for statement in statements:
        if _count(token_count, statement) > limit:
            raise ValueError(
                f"完整顶层语句超过 {limit} tokens，需重新选择主题：{source['path']}"
            )
        if current and _count(token_count, current + statement) > limit:
            groups.append(current)
            current = ""
        current += statement
    if current:
        groups.append(current)
    parts = []
    for i, group in enumerate(groups, 1):
        part = source.copy()
        part["code"] = _compact(group)
        part["unit_kind"] = "function_body_statements"
        part["parent_signature"] = code[: ts[body].start].strip()
        part["part"] = i
        part["parts"] = len(groups)
        # 行号仍为原函数闭区间，精确分段由 part / parts 与原始语句顺序记录。
        parts.append(part)
    return parts


def _render_engine(topic: dict[str, Any], sources: list[Source]) -> str:
    sections = []
    for source in sources:
        heading = _short_path(source["path"])
        if source.get("unit_kind") == "function_body_statements":
            signature = " ".join(source.get("parent_signature", "").split())
            heading += f"\n父函数：{signature}；第{source.get('part')}/{source.get('parts')}段。"
        sections.append(f"{heading}\n\n```rust\n{source['code']}\n```")
    return topic["description"] + "\n\n" + "\n\n".join(sections)


def _build_engine_documents(token_count: Callable[[str], int]) -> list[dict[str, Any]]:
    docs = []
    for topic in _topic_manifest():
        parts = []
        for source in _topic_sources(topic):
            parts.extend(_split_function(source, token_count, MAX_ENGINE_TOKENS - 300))
        groups: list[list[Source]] = []
        current: list[Source] = []
        for source in parts:
            proposal = current + [source]
            if _count(token_count, _render_engine(topic, proposal)) > MAX_ENGINE_TOKENS:
                if not current:
                    raise ValueError(
                        f"{topic['id']} 超过 6000 tokens；禁止截断生产定义"
                    )
                groups.append(current)
                current = []
            current.append(source)
        if current:
            groups.append(current)
        for i, sources in enumerate(groups, 1):
            text = _render_engine(topic, sources)
            count = _count(token_count, text)
            if count > MAX_ENGINE_TOKENS:
                raise ValueError(f"{topic['id']} 超过 6000 tokens；禁止截断生产定义")
            statuses = {s["version_status"] for s in sources}
            status = (
                "contains_other_versions"
                if "contains_other_versions" in statuses
                else (
                    "version_parameter_fixed"
                    if "version_parameter_fixed" in statuses
                    else "v0.111.0"
                )
            )
            docs.append(
                {
                    "id": topic["id"] if len(groups) == 1 else f"{topic['id']}_{i}",
                    "topic": topic["topic"],
                    "text": text,
                    "sources": sources,
                    "tokens": count,
                    "version_status": status,
                }
            )
    if not 8 <= len(docs) <= 15:
        raise ValueError(f"样例篇数 {len(docs)} 超出 8—15，请调整主题清单")
    return docs


_CORE_RULE_FILES = (
    "damage.rs",
    "hooks.rs",
    "card_effects.rs",
    "cards.rs",
    "combat_loop.rs",
    "energy_cost.rs",
    "monster_ai.rs",
    "monsters.rs",
    "card_rewards.rs",
    "runstate.rs",
    "run_manager.rs",
    "run_effects.rs",
    "events.rs",
    "potions.rs",
    "relics.rs",
    "enchantment_hooks.rs",
    "monster_power_effects.rs",
    "enemy_death_effects.rs",
    "card_mechanics.rs",
    "card_afflictions.rs",
    "afflictions.rs",
    "encounters.rs",
    "ascension.rs",
    "characters.rs",
    "acts.rs",
    "lib.rs",
)
_EXCLUDED_FUNCTION = re.compile(
    r"(^(?:debug_|trace_|emit_|wire_|restore_wire_|from_wire_|to_wire_|from_python_|to_python_|serialize|deserialize|parse_|peek_intents|forecast_|peek_random_|roll_move.*seeded)"
    r"|(?:mcts|clairvoyant|belief|fingerprint|ordered_hash)"
    r"|^(?:clone|eq|hash|fmt|describe_dealer|describe_dealer_for_trace|replay_enemy_side)$)"
)


def _public_paths() -> list[str]:
    paths = [CORE + name for name in _CORE_RULE_FILES if (ROOT / CORE / name).is_file()]
    paths += [
        CONTENT + name
        for name in (
            "run_callbacks.rs",
            "run_bridge.rs",
            "monster_dispatch.rs",
            "ascension_scaling.rs",
            "events/mod.rs",
            "events/dispatch.rs",
            "potions/dispatch/mod.rs",
        )
        if (ROOT / CONTENT / name).is_file()
    ]
    paths += [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / CORE / "powers").glob("*.rs"))
    ]
    paths += [
        CORE + "relic_effects/" + name
        for name in ("mod.rs", "channels.rs", "helpers.rs", "prelude.rs")
    ]
    return sorted(set(paths))


def _candidate_code(path: str) -> tuple[str, int]:
    """文件范围为规则白名单；再去掉名称明确的诊断、序列化、预测和搜索专用函数。"""
    text = _file(path)
    excluded = []
    for name, spans in _catalog(path).items():
        if name.startswith("fn:") and _EXCLUDED_FUNCTION.search(name[3:]):
            excluded.extend(spans)
    lines = text.splitlines()
    omitted = {i for a, b in excluded for i in range(a - 1, b)}
    return _compact(
        "\n".join(line for i, line in enumerate(lines) if i not in omitted)
    ), len(excluded)


def _unique_sources(sources: list[Source]) -> list[Source]:
    unique: dict[tuple[str, int, int, str], Source] = {}
    for s in sources:
        unique[(s["path"], s["start_line"], s["end_line"], s["code"])] = s
    # 完整 impl 已包含的方法无需重复计入覆盖分子。
    values = list(unique.values())
    return [
        s
        for s in values
        if not any(
            other["path"] == s["path"]
            and other["start_line"] <= s["start_line"]
            and other["end_line"] >= s["end_line"]
            and (other["start_line"], other["end_line"])
            != (s["start_line"], s["end_line"])
            for other in values
        )
    ]


_FILE_SCOPE_REASONS = {
    CORE
    + "run_manager.rs": "负责整局阶段推进、战斗退出后的奖励界面及跨幕切换；本轮奖励主题只收概率计算，后续按房间转换、奖励领取、商店和事件路由抽取。",
    CORE
    + "runstate.rs": "保存整局资源和待领奖励，执行入房、跨幕、遗物获得、篝火及牌组修改；这些整局状态规则本轮未收，后续按奖励发放、入房钩子和牌组持久变化抽取。",
    CORE
    + "lib.rs": "包含战斗状态类型、动作分发、选择恢复、状态操作和内容工厂注册；本轮未收，后续从 apply、选择恢复和状态操作中筛选通用规则，另列注册接口。",
    CORE
    + "relic_effects/channels.rs": "定义遗物事件上下文、监听器注册与拥有者筛选，并分发伤害、状态、奖励等遗物钩子；本轮机制函数只调用这些通道，后续补公共注册、筛选、分发及对应上下文。",
    CORE
    + "hooks.rs": "本步收伤害修正、格挡、费用主题；其余出牌前后、回合末、死亡和状态施加后的钩子尚待按触发时序补充。",
    CORE
    + "combat_loop.rs": "本步收回合开始、回合结束、出牌、战斗结束主题；其余敌方行动执行、自动出牌和选择恢复入口待后续分专题抽取。",
}


def source_inventory(
    sources: list[Source],
    token_count: Callable[[str], int],
) -> list[dict[str, Any]]:
    by_path: dict[str, list[Source]] = {}
    for s in _unique_sources(sources):
        by_path.setdefault(s["path"], []).append(s)
    rows = []
    for path in sorted(set(_public_paths()) | set(by_path)):
        production = _compact(_file(path))
        chosen = sorted(
            by_path.get(path, []), key=lambda s: (s["start_line"], s.get("part", 0))
        )
        code = "\n\n".join(s["code"] for s in chosen)
        production_tokens = _count(token_count, production)
        included_tokens = _count(token_count, code) if code else 0
        rows.append(
            {
                "path": path,
                "short_path": _short_path(path),
                "status": "included" if chosen else "not_selected",
                "included_code_lines": sum(len(s["code"].splitlines()) for s in chosen),
                "included_chars": sum(len(s["code"]) for s in chosen),
                "included_tokens": included_tokens,
                "production_code_lines": len(production.splitlines()),
                "production_chars": len(production),
                "production_tokens": production_tokens,
                "inclusion_ratio": included_tokens / production_tokens
                if production_tokens
                else None,
                "ratio_denominator": "该源文件去注释、去测试后的全部生产代码 tokens；分子为样例实际纳入的去重片段 tokens",
                "reason": "仅含注释，无生产代码"
                if not production_tokens
                else _FILE_SCOPE_REASONS.get(
                    path,
                    "按主题收录表列完整定义；其余规则待后续主题。"
                    if chosen
                    else "样例主题未覆盖",
                ),
            }
        )
    return rows


def engine_documents(
    token_count: Callable[[str], int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """主题样例；正文只有职责、短路径及生产代码，版本与覆盖均放 metadata。"""
    docs = _build_engine_documents(token_count)
    sources = [s for d in docs for s in d["sources"]]
    rows = source_inventory(sources, token_count)
    inventory = {
        "target_version": "v0.111.0",
        "documents": [
            {
                "id": d["id"],
                "topic": d["topic"],
                "code_lines": sum(len(s["code"].splitlines()) for s in d["sources"]),
                "code_chars": sum(len(s["code"]) for s in d["sources"]),
                "code_tokens": _count(
                    token_count, "\n\n".join(s["code"] for s in d["sources"])
                ),
                "document_tokens": d["tokens"],
                "version_status": d["version_status"],
            }
            for d in docs
        ],
        "files": rows,
        "coverage": [
            {
                "path": r["short_path"],
                "code_tokens_included": r["included_tokens"],
                "production_tokens": r["production_tokens"],
                "inclusion_ratio": r["inclusion_ratio"],
                "reason": r["reason"],
            }
            for r in rows
        ],
        "coverage_totals": {
            "code_tokens_included": sum(r["included_tokens"] for r in rows),
            "production_tokens": sum(r["production_tokens"] for r in rows),
            "ratio_denominator": "files 所列公共规则源文件去注释、去测试后的全部生产 tokens",
        },
        "version_branches": version_inventory(sources),
        "scope": "本轮仅生成主题样例；全量候选规则预算由 public_source_budget 单独统计。",
        "license": {
            "path": "third_party/spire-mentor/sts2-rs/LICENSE",
            "notice": (ROOT / "third_party/spire-mentor/sts2-rs/LICENSE").read_text(),
        },
    }
    return docs, inventory


def version_inventory(engine_sources: list[Source] | None = None) -> dict[str, Any]:
    sources = [
        s
        for cat, ids in SUPPORTED_ENTITIES.items()
        for ident in ids
        for s in extract_entity(cat, ident)
    ]
    if engine_sources is not None:
        sources += engine_sources
    unique = _unique_sources(sources)
    counts = {
        key: sum(s["version_branches"][key] for s in unique)
        for key in (
            "candidate_if_count",
            "directly_evaluated_if_count",
            "remaining_if_count",
            "removed_with_parent_if_count",
        )
    }
    return {
        "denominator": "去重来源片段中显式版本 if 条件数量；固定版本传参另计。",
        **counts,
        "source_segments": len(unique),
        "contains_other_versions_segments": sum(
            s["version_status"] == "contains_other_versions" for s in unique
        ),
        "version_parameter_fixed_segments": sum(
            s["version_status"] == "version_parameter_fixed" for s in unique
        ),
        "status_note": "Reave 基础spec、Aeonglass 基础AI与保留条件的目标版本判断放在每段 version_note；正文只显示生产代码。",
    }


def public_source_budget(token_count: Callable[[str], int]) -> dict[str, Any]:
    """扩展规则范围的统计；仅导出数量，不导出全量候选源码。"""
    docs = _build_engine_documents(token_count)
    selected = source_inventory([s for d in docs for s in d["sources"]], token_count)
    by_path = {r["path"]: r for r in selected}
    rows = []
    for path in _public_paths():
        code, excluded = _candidate_code(path)
        n = _count(token_count, code)
        rows.append(
            {
                "path": path,
                "code_chars": len(code),
                "code_lines": len(code.splitlines()),
                "tokens": n,
                "production_tokens": by_path[path]["production_tokens"],
                "sample_included_tokens": by_path[path]["included_tokens"],
                "excluded_tool_functions": excluded,
                "minimum_6000_token_documents": (n + 5999) // 6000,
            }
        )
    total = sum(r["tokens"] for r in rows)
    return {
        "scope": "公共规则核心文件、powers 与 relic_effects 公共框架；逐文件去注释和测试，排除名称明确的诊断、序列化、预测及搜索专用函数；本轮只生成样例。",
        "version_status": "contains_other_versions",
        "files": rows,
        "tokens": total,
        "excluded_files": [{"path": CORE + "coop.rs", "reason": "多人规则非本批范围"}],
        "sample_documents": len(docs),
        "sample_document_tokens": sum(d["tokens"] for d in docs),
        "sample_included_code_tokens": sum(r["included_tokens"] for r in selected),
        "minimum_6000_token_documents": sum(
            r["minimum_6000_token_documents"] for r in rows
        ),
        "document_estimate_note": "逐文件 ceil(候选tokens/6000) 之和，是候选代码按长度的篇数下界；主题边界、文档头和共享上下文会增加篇数。",
    }
