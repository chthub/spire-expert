"""merged_v6 的文字层修正：名称按 id 取官方名、通用用语、伤害算式分步写法、答案“规则→应用→结论”结构。

上游冻结数据（merged_v5 及其来源）由旧生成器写成；生成器已改为按 id 取名，本模块把冻结文本里旧生成器的写法
按同一套取名函数（``terminology``）改成官方名。改不成官方名的（给无标题招式起的名字、无法确定来源的
临时能力英文类名）整条去掉，由新生成的条目补上相应知识。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from functools import cache
from typing import Any

from datagen.knowledge import terminology as T

Record = dict[str, Any]

# ---------------------------------------------------------------- 名称


def _official_for(wrong: str, entity: str) -> str | None:
    """KNOWN_ALIASES 的实体字段 → 现在的官方写法（按 id 取）；返回 None 表示游戏里没有名字（整条去掉）。"""
    cat, _, eid = entity.partition(":")
    if cat == "monster" and eid == "DECIMILLIPEDE_SEGMENT":
        if any(k in wrong for k in ("前", "Front")):
            return T.segment_label("FRONT")
        if any(k in wrong for k in ("中", "Middle")):
            return T.segment_label("MIDDLE")
        if any(k in wrong for k in ("后", "Back")):
            return T.segment_label("BACK")
        return T.monster_name("DECIMILLIPEDE_SEGMENT")
    if cat == "monster":
        return T.monster_name(eid)
    if cat == "monster_move" and "." in eid:
        mon, mv = eid.split(".", 1)
        info = T.move_info(mon, mv)
        return info["title"]
    if cat == "card":
        return T.card_name(eid)
    if cat == "character":
        return T.character_name(eid)
    if cat == "power" and eid.isupper():
        return T.power_name(eid)
    if cat in ("relic", "keyword", "event"):
        return T.official_name(eid, cat)
    if wrong == "doom_stacks":
        return "disintegration_stacks"
    return None


@cache
def rename_table() -> tuple[list[tuple[str, str]], list[str]]:
    """(可替换的旧写法 → 官方写法，按长度降序；无法替换、整条去掉的旧写法)。"""
    pairs: dict[str, str] = {}
    drops: list[str] = []
    for wrong, (right, entity, _note) in T.KNOWN_ALIASES.items():
        if wrong in ("摄政王",):  # 只在文档里出现
            pairs[wrong] = T.character_name("REGENT")
            continue
        new = _official_for(wrong, entity)
        if new:
            # 旧写法是短语（如“通过准备丢弃”）时，用登记的整句官方写法（其中的名称与按 id 取的一致）。
            pairs[wrong] = right if right and new in right and len(right) > len(new) else new
        else:
            drops.append(wrong)
    # 修正前数据库的英文占位名（中文题面里）
    for pos, part in (("FRONT", "Front"), ("MIDDLE", "Middle"), ("BACK", "Back")):
        pairs[f"Decimillipede Segment ({part})"] = T.segment_label(pos)
    pairs["Test Subject #C14"] = "Test Subject"
    return sorted(pairs.items(), key=lambda kv: -len(kv[0])), drops


# 临时能力的旧组合名“临时力量降低（下砸）”→ 游戏显示的来源名（修正后数据库的能力名）。
TEMP_COMBINED = re.compile(r"临时(?:力量|敏捷|集中)(?:降低|下降)?（([^（）]{1,10})）")


def _temp_sub(m: re.Match[str]) -> str:
    name = m[1]
    temps = {r["name"]["zhs"] for r in T._db_powers().values() if r.get("origin")}  # pyright: ignore[reportPrivateUsage]
    return f"能力「{name}」" if name in temps else m[0]


# 无标题招式在旧中文题面里的英文占位名：按怪物改成“攻击”这一意图描述。
PLACEHOLDER_BY_ENTITY: dict[str, tuple[tuple[str, str], ...]] = {
    # batch2 给残杀千足虫各段写的自拟招式名（生成器已改为按 id 取名）
    **{
        f"DECIMILLIPEDE_SEGMENT{s}": (
            ("增厚", T.move_label("DECIMILLIPEDE_SEGMENT", "BULK")),
            ("绞缠", T.move_label("DECIMILLIPEDE_SEGMENT", "CONSTRICT")),
        )
        for s in ("", "_FRONT", "_MIDDLE", "_BACK")
    },
    "AXE_RUBY_RAIDER": (("Swing 1", "攻击"), ("Swing 2", "攻击")),
    "FUZZY_WURM_CRAWLER": (("First Acid Goop", "攻击"),),
}


def replace_outside(text: str, word: str, new: str) -> str:
    """替换不属于某个更长官方名的出现（如“君王之剑”里的“君王”不动）。"""
    names = T._containers(word)  # pyright: ignore[reportPrivateUsage]
    if not names:
        return text.replace(word, new)
    out, i = [], 0
    for j in T._find_all(text, word):  # pyright: ignore[reportPrivateUsage]
        inside = any(
            text[k : k + len(n)] == n
            for n in names
            for k in range(max(0, j - len(n) + len(word)), j + 1)
        )
        if not inside:
            out.append(text[i:j] + new)
            i = j + len(word)
    out.append(text[i:])
    return "".join(out)


def rename_text(text: str, entity: str | None = None) -> str:
    pairs, _ = rename_table()
    for wrong, new in pairs:
        if wrong in text:
            text = replace_outside(text, wrong, new)
    text = TEMP_COMBINED.sub(_temp_sub, text)
    for w, n in PLACEHOLDER_BY_ENTITY.get(entity or "", ()):
        text = text.replace(w, n)
    return text


def coined_to_description(text: str, entity: str | None) -> str:
    """把给无标题招式起的名字换成不带数值的“无名称的行动（意图与效果）”（用于整篇实体文档）。"""
    for wrong, (_right, ent, _note) in T.KNOWN_ALIASES.items():
        cat, _, eid = ent.partition(":")
        if cat != "monster_move" or "." not in eid or wrong not in text:
            continue
        mon, mv = eid.split(".", 1)
        if T.move_info(mon, mv)["title"]:
            continue
        text = text.replace(wrong, T.move_label(mon, mv, numbers=False))
    return text


def drop_terms_in(text: str) -> list[str]:
    _, drops = rename_table()
    return [w for w in drops if w in text and T._outside_official(text, w)]  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------- 通用用语（规则 6）

STYLE_KEEP_SHARE = 0.1  # 问法里保留同义说法的比例


def style_text(text: str) -> str:
    text = T.normalize_style(text)
    # “眩晕”：游戏里意图叫“击晕”，状态牌叫“晕眩”。
    text = re.sub(r"眩晕(?=牌|状态牌)", "晕眩", text)
    text = re.sub(r"(\d+张)眩晕", r"\1晕眩", text)
    return text.replace("眩晕", "击晕")


# ---------------------------------------------------------------- 伤害算式：分步写法


def _dec(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    d = Decimal(x.numerator) / Decimal(x.denominator)
    return format(d.normalize(), "f")


NUM = r"-?\d+(?:\.\d+)?"
LAB = r"[一-鿿]{0,6}"
FORMULA = re.compile(
    rf"(?P<head>[（(](?P<base>{NUM})(?:＋(?P<alab>{LAB})(?P<add>{NUM}))?[）)]|(?<![\d.＋×）)])(?P<base2>{NUM}))"
    rf"(?P<mults>(?:×{LAB}{NUM})+)＝(?P<exact>{NUM})"
    rf"(?P<floor>，(?:最后统一)?向下取整为(?P<s>{NUM}))?"
)


def _parse_mults(s: str) -> list[tuple[str, Fraction]]:
    return [(m[1], Fraction(m[2])) for m in re.finditer(rf"×({LAB})({NUM})", s)]


def stepwise(text: str, stats: Counter[str] | None = None) -> str:
    """把“（a＋b）×m1×m2＝e，向下取整为s”改成分步：先加减，每个乘数单独一步，最后向下取整（引擎只在最后取整）。
    只改两步及以上的算式；算术不对的不改并计数。"""
    stats = stats if stats is not None else Counter()

    def sub(m: re.Match[str]) -> str:
        base = Fraction(m["base"] or m["base2"])
        mults = _parse_mults(m["mults"])
        add = Fraction(m["add"]) if m["add"] else None
        frac = any(f.denominator != 1 for _, f in mults)
        ops = len(mults) + (1 if add is not None else 0)
        if ops < 2 or not frac:
            return m[0]
        cur = base + (add or 0)
        exact = cur
        for _, f in mults:
            exact *= f
        if exact != Fraction(m["exact"]) or (
            m["s"] is not None and int(m["s"]) != (exact.numerator // exact.denominator)
        ):
            stats["formula_mismatch"] += 1
            return m[0]
        steps = []
        if add is not None:
            steps.append(f"{_dec(base)}＋{m['alab']}{_dec(add)}＝{_dec(cur)}")
        val = cur
        for lab, f in mults:
            nxt = val * f
            steps.append(f"{_dec(val)}×{lab}{_dec(f)}＝{_dec(nxt)}")
            val = nxt
        out = "；".join(steps)
        if val.denominator != 1:
            out += f"，最后向下取整为{val.numerator // val.denominator}"
        stats["formula_stepwise"] += 1
        return out

    return FORMULA.sub(sub, text)


SIMPLE_EQ = re.compile(rf"(?<![\d.＋×－])({NUM})([＋－×])({NUM})＝({NUM})(?![\d.])")


def arithmetic_errors(text: str) -> list[str]:
    """单步“a 运算 b＝c”的算术核对（不含取整说明）。"""
    bad = []
    for m in SIMPLE_EQ.finditer(text):
        a, op, b, c = Fraction(m[1]), m[2], Fraction(m[3]), Fraction(m[4])
        v = a + b if op == "＋" else a - b if op == "－" else a * b
        if v != c:
            bad.append(m[0])
    return bad


# ---------------------------------------------------------------- 记录遍历


def map_record_text(rec: Record, fn: Callable[[str, str], str]) -> Record:
    """对面向模型的文本逐字段调用 fn(field, text)；field ∈ question／answer／choice／prompt／completion。"""
    if "prompt" in rec:
        for msg in rec["prompt"]:
            if msg.get("role") == "user":
                msg["content"] = _map_user(msg["content"], fn)
        for msg in rec["completion"]:
            msg["content"] = _map_json_or_text(msg["content"], fn, "completion")
        m = rec.get("metadata", {})
        if isinstance(m.get("answer_value"), str):
            m["answer_value"] = fn("answer", m["answer_value"])
        if isinstance(m.get("choices"), dict):
            m["choices"] = {k: fn("choice", v) if isinstance(v, str) else v for k, v in m["choices"].items()}
        return rec
    if "question" in rec:
        rec["question"] = fn("question", rec["question"])
        rec["answer"] = _map_value(rec["answer"], fn)
        if isinstance(rec.get("choices"), dict):
            rec["choices"] = {k: fn("choice", v) if isinstance(v, str) else v for k, v in rec["choices"].items()}
        return rec
    for key in ("text", "content", "document"):
        if isinstance(rec.get(key), str):
            rec[key] = fn("document", rec[key])
    if isinstance(rec.get("messages"), list):
        for msg in rec["messages"]:
            if isinstance(msg.get("content"), str):
                msg["content"] = fn("document", msg["content"])
    return rec


def _map_value(v: Any, fn: Callable[[str, str], str]) -> Any:
    if isinstance(v, str):
        return fn("answer", v)
    if isinstance(v, list):
        return [_map_value(x, fn) for x in v]
    if isinstance(v, dict):
        return {fn("answer", k) if isinstance(k, str) else k: _map_value(x, fn) for k, x in v.items()}
    return v


def _map_user(content: str, fn: Callable[[str, str], str]) -> str:
    if content.startswith("{"):
        try:
            obj = json.loads(content)
        except ValueError:
            return fn("question", content)
        if isinstance(obj, dict) and "question" in obj:
            obj["question"] = fn("question", obj["question"])
            if isinstance(obj.get("choices"), dict):
                obj["choices"] = {k: fn("choice", v) if isinstance(v, str) else v for k, v in obj["choices"].items()}
            return json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return fn("question", content)


def _map_json_or_text(content: str, fn: Callable[[str, str], str], field: str) -> str:
    if content.startswith("{"):
        try:
            obj = json.loads(content)
        except ValueError:
            return fn(field, content)
        if isinstance(obj, dict):
            return json.dumps(_map_value(obj, fn), ensure_ascii=False)
    return fn(field, content)


def all_text(rec: Record) -> str:
    return T.record_text(rec)


# ---------------------------------------------------------------- 答案结构：规则→应用→结论

BECAUSE = re.compile(r"因为(?P<rule>[^。]*“[^”]*”[^。]*?)，(?P<tail>[^。]*的结果因此[^。]*)。")


def restructure_combo(answer: str) -> str | None:
    """组合题的“结果；对照。因为X“牌面”，Y的结果因此…”改成“规则→应用→结论”。识别不了返回 None。"""
    m = BECAUSE.search(answer)
    if not m:
        return None
    body = (answer[: m.start()] + answer[m.end() :]).strip().rstrip("。")
    rule = m["rule"].strip()
    head, _, rest = body.partition("；")
    if not head or not rest:
        return None
    return f"规则：{rule}。\n应用：{rest}；{m['tail']}。\n结论：{head}。"


def restructure_solver(answer: str) -> str | None:
    """组合2／3 的“最大总伤害为X点……逐张计算”改成“规则→应用→结论”。"""
    head, _, rest = answer.partition("。")
    if not rest.strip() or not re.search(r"\d", head) or len(head) > 60:
        return None
    return (
        "规则：按牌面逐张结算；力量、敏捷先加到每次伤害或格挡上，虚弱、易伤等倍率依次相乘，最后才向下取整。\n"
        f"应用：{rest.strip()}\n结论：{head}。"
    )


# ---------------------------------------------------------------- 事件选项名

QUOTE = re.compile(r"[“「]([^“”「」\n]{2,16})[”」]")
NOT_OPTION = frozenset({"是否", "结果", "名称", "回答", "数量", "打出后", "打出时", "玩家死亡", "玩家获胜", "总伤害", "采用X费用", "不能打出"})


@cache
def _event_options() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for r in T.terms()["terms"]:
        if r["category"] == "event_option":
            out.setdefault(r["id"].split(".")[0], set()).add(r["zhs"])
    return {k: frozenset(v) for k, v in out.items()}


def event_option_fix(text: str, event: str | None) -> tuple[str, list[str]]:
    """事件题里引号中的选项名：能唯一对上游戏选项的改成游戏原名；对不上的返回，整条去掉。"""
    opts = _event_options().get(event or "")
    if not opts:
        return text, []
    zhs = T.official_zhs()
    bad: list[str] = []

    def sub(m: re.Match[str]) -> str:
        label = m[1]
        if label in zhs or label in NOT_OPTION or re.search(r"[\d，。、]", label):
            return m[0]
        cands = [o for o in opts if label in o or o in label]
        if not cands:
            cands = [o for o in opts if len(set(label) & set(o)) / len(set(label) | set(o)) >= 0.4]
        if len(cands) == 1:
            return m[0][0] + cands[0] + m[0][-1]
        bad.append(label)
        return m[0]

    return QUOTE.sub(sub, text), bad
