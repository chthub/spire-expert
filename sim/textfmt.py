"""游戏本地化模板的解析与渲染。

spire-codex 提供的本地化表用 ICU MessageFormat 的一个子集：
  {Var}                                   直接取值
  {Var, select, true {甲} other {乙}}      按值选择分支
  {Var, plural, =1 {一次} other {#次}}     按数量选择分支，# 代表该数量
分支里可以再嵌套。文本里还有 [gold]…[/gold] 这类颜色标记和 [E]（能量图标）。

同一套代码渲染中文和英文，所以两种语言的数值一定一致。
"""

from __future__ import annotations

import re
from typing import Any

_TAG = re.compile(
    r"\[/?(?:gold|blue|red|green|purple|orange|pink|aqua|sine|jitter|b|i|center|rainbow[^\]]*|font_size[^\]]*|thinky_dots)\]"
)


class Unresolved(Exception):
    pass


def _find_close(s: str, i: int) -> int:
    """s[i] == '{'，返回与之配对的 '}' 的下标。"""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f"花括号不配对: {s!r}")


def _branches(body: str) -> dict[str, str]:
    """解析 'true {甲} other {乙}' → {'true': '甲', 'other': '乙'}。"""
    out, i = {}, 0
    while i < len(body):
        if body[i].isspace():
            i += 1
            continue
        j = body.index("{", i)
        key = body[i:j].strip()
        k = _find_close(body, j)
        out[key] = body[j + 1 : k]
        i = k + 1
    return out


def _as_key(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def render_icu(
    template: str, ctx: dict[str, Any], missing: list[str] | None = None
) -> str:
    """渲染 ICU 模板。ctx 里没有的变量原样保留为 {Var}，并记入 missing。"""
    out, i = [], 0
    while i < len(template):
        ch = template[i]
        if ch == "'" and template[i : i + 2] == "''":  # ICU 里两个单引号表示一个
            out.append("'")
            i += 2
            continue
        if ch != "{":
            out.append(ch)
            i += 1
            continue
        k = _find_close(template, i)
        inner = template[i + 1 : k]
        i = k + 1
        parts = inner.split(",", 2)
        name = parts[0].strip()
        if len(parts) == 1:
            if name in ctx:
                out.append(_as_key(ctx[name]))
            else:
                if missing is not None:
                    missing.append(name)
                out.append("{" + name + "}")
            continue
        kind, br = parts[1].strip(), _branches(parts[2])
        if name not in ctx:
            if missing is not None:
                missing.append(name)
            # 条件变量缺失时走 other 分支（例如不在战斗中的 InCombat）
            out.append(render_icu(br.get("other", ""), ctx, missing))
            continue
        val = ctx[name]
        if kind == "select":
            chosen = br.get(_as_key(val), br.get("other", ""))
            out.append(render_icu(chosen, ctx, missing))
        elif kind == "plural":
            n = val
            chosen = br.get(f"={n}")
            if chosen is None and n == 1 and "one" in br:
                chosen = br["one"]
            if chosen is None:
                chosen = br.get("other", "")
            out.append(render_icu(chosen.replace("#", str(n)), ctx, missing))
        else:
            raise ValueError(f"不支持的 ICU 类型 {kind!r}: {inner!r}")
    return "".join(out)


def _split_top(s: str, sep: str) -> list[str]:
    """只在最外层按 sep 切分（忽略花括号和圆括号里面的）。"""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "{(":
            depth += 1
        elif ch in "})":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


_FMT = re.compile(r"^(\w+)\(([^)]*)\)(?::(.*))?$", re.DOTALL)


def render_smart(
    template: str,
    ctx: dict[str, Any],
    missing: list[str] | None = None,
    _cur: Any = None,
) -> str:
    """渲染游戏原始的 SmartFormat 模板（引擎自带的英文本地化用这种写法）。

    支持：{X} {X:diff()} {X:inverseDiff()} {X:energyIcons()} {X:starIcons()}
          {X:plural:单|复} {X:show:真|假} {X:choose(A|B):甲|乙|其他} {X:真|假}，以及嵌套。
    """
    out, i = [], 0
    while i < len(template):
        ch = template[i]
        if ch != "{":
            out.append(ch)
            i += 1
            continue
        k = _find_close(template, i)
        inner = template[i + 1 : k]
        i = k + 1
        head = _split_top(inner, ":")
        name, rest = head[0].strip(), ":".join(head[1:]) if len(head) > 1 else None
        if name == "":
            val, known = _cur, True
        else:
            known = name in ctx
            val = ctx.get(name)
            if not known and missing is not None:
                missing.append(name)
        if rest is None:
            out.append(_as_key(val) if known else "{" + name + "}")
            continue
        m = _FMT.match(rest)
        fmt, arg, opts = (
            (m.group(1), m.group(2), m.group(3)) if m else (None, None, rest)
        )
        if (
            fmt is None
            and rest.split(":", 1)[0] in ("plural", "show", "cond")
            and not re.match(r"^cond:\s*(<=|>=|<|>|=)\s*-?\d+\?", rest)
        ):
            fmt, opts = rest.split(":", 1)
        if fmt in ("percentMore", "percentLess") and known:
            # 倍率 → 百分比：1.5 表示“多 50%”，0.5 表示“少 50%”
            pct = (val - 1) * 100 if fmt == "percentMore" else (1 - val) * 100
            out.append(str(round(pct)))
        elif fmt == "abs" and known:
            out.append(str(abs(val)))
        elif fmt in ("diff", "inverseDiff", "percentMore", "percentLess", "abs"):
            out.append(_as_key(val) if known else "{" + name + "}")
        elif fmt == "energyIcons":
            # 括号里的数字是图标个数：变量没有数值时（如 energyPrefix）就用它
            if known and isinstance(val, (int, float)):
                out.append(f"{val}[E]")
            else:
                out.append(f"{arg}[E]" if arg and arg != "1" else "[E]")
        elif fmt == "starIcons":
            out.append(f"{val}[star]" if known and val != "" else "[star]")
        else:
            options = _split_top(opts or "", "|")
            cond = (
                re.match(
                    r"^cond:\s*(<=|>=|<|>|=)\s*(-?\d+)\?(.*)$", opts or "", re.DOTALL
                )
                if fmt is None
                else None
            )
            if cond:
                op, num, body = cond.group(1), int(cond.group(2)), cond.group(3)
                options = _split_top(body, "|")
                n = val if isinstance(val, (int, float)) else 0
                hit = {
                    "<": n < num,
                    ">": n > num,
                    "<=": n <= num,
                    ">=": n >= num,
                    "=": n == num,
                }[op]
                pick = options[0] if hit else (options[1] if len(options) > 1 else "")
            elif fmt == "plural":
                pick = options[0] if val == 1 or len(options) == 1 else options[1]
            elif fmt == "choose":
                keys = arg.split("|")
                idx = (
                    keys.index(_as_key(val))
                    if known and _as_key(val) in keys
                    else len(keys)
                )
                pick = options[idx] if idx < len(options) else ""
            elif fmt in (None, "show", "cond"):
                truthy = bool(val) and val != "false"
                pick = (
                    options[0] if truthy else (options[1] if len(options) > 1 else "")
                )
            else:
                raise ValueError(f"不支持的 SmartFormat 格式 {fmt!r}: {inner!r}")
            out.append(render_smart(pick, ctx, missing, val))
    return "".join(out)


def strip_markup(text: str, lang: str) -> str:
    """去掉颜色标记，把能量/星星图标换成文字。

    图标有两种写法：模板渲染出来的 "2[E]"、"1[star]"，以及 codex 成品描述里的 "[energy:2]"、"[star:1]"。
    "0[energy:1]" 这种是“数字 + 一个图标”，表示 0 点能量。
    """
    text = _TAG.sub("", text)
    text = re.sub(r"(\d+|X)\s*\[energy:1\]", r"\1[E]", text)
    text = re.sub(r"\[energy:(\d+)\]", r"\1[E]", text)
    text = re.sub(r"\[star:(\d+)\]", r"\1[star]", text)
    unit, word = ("点能量", "能量") if lang == "zhs" else (" Energy", "Energy")
    text = re.sub(r"(\d+|X)\s*\[E\]", lambda m: m.group(1) + unit, text)
    return text.replace("[E]", word).replace("[star]", "★")


def normalize(text: str) -> str:
    """比对用：去标记、合并空白、统一引号，忽略大小写。"""
    text = strip_markup(text, "eng")
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower()
