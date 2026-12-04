"""通用能力回归集 general_regression_v1：指令遵循、算术与数学文字题、中文常识与阅读、虚构卡牌游戏结构化阅读。

题目全部自编（手写素材见 ``general_regression_v1_data``），算术与结构化阅读由程序按固定种子生成并当场计算金标；
每题带一条满足全部要求的参考回复（``reference``），用于金标自评。与《杀戮尖塔2》知识无关。

构建：uv run python -m datagen.general_regression_v1 [--force]
产物：data/eval/general_regression_v1/{questions.jsonl, build_report.json}
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagen import general_regression_v1_data as D

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/eval/general_regression_v1"
SEED = 20261117
SYSTEMS = (None, "你是一个认真、可靠的助手。", None, "请仔细阅读问题，按要求作答。")
LETTERS = "ABCD"


def item(
    section: str,
    category: str,
    question: str,
    checks: list[Record],
    reference: str,
    **extra: Any,
) -> Record:
    return {
        "section": section,
        "category": category,
        "question": question,
        "checks": checks,
        "reference": reference,
        **extra,
    }


# ---------------------------------------------------------------- 指令遵循


def instruction_items(rng: random.Random) -> list[Record]:
    out: list[Record] = []
    topics = list(D.TOPICS)
    starts = ("我认为，", "说到底，", "首先，", "简单来说，")
    ends = ("就这样。", "完毕。", "谢谢！", "以上。")
    for i, topic in enumerate(topics):
        n = 2 + i % 4
        out.append(item("instruction", "bullets", f"围绕“{topic}”写{n}条要点，每条单独一行、以“- ”开头，除此之外不要写任何内容。",
                        [{"type": "bullets", "count": n, "only": True}],
                        "\n".join(f"- 要点{k + 1}" for k in range(n))))  # fmt: skip
        limit = (20, 30, 40)[i % 3]
        out.append(item("instruction", "max_chars", f"请{topic}，全文不超过{limit}个字（标点也算）。",
                        [{"type": "max_chars", "value": limit}], "好的，简单说一句。"))  # fmt: skip
        lo, hi = (30, 60) if i % 2 else (50, 90)
        if i % 5:
            out.append(item("instruction", "char_range", f"请{topic}，字数控制在{lo}到{hi}字之间（标点也算）。",
                            [{"type": "min_chars", "value": lo}, {"type": "max_chars", "value": hi}],
                            "这" + "是一段示例文字" * ((lo + 10) // 6)))  # fmt: skip
        if i % 2 == 0:
            s = starts[i % len(starts)]
            out.append(item("instruction", "starts_with", f"请{topic}，回答必须以“{s}”开头，一两句话即可。",
                            [{"type": "starts_with", "value": s}], s + "这是示例。"))  # fmt: skip
        else:
            e = ends[i % len(ends)]
            out.append(item("instruction", "ends_with", f"请{topic}，整段回答的最后必须以“{e}”结尾。",
                            [{"type": "ends_with", "value": e}], "这是示例，" + e))  # fmt: skip
        if i % 3 == 0:
            out.append(item("instruction", "no_comma", f"请{topic}，至少写15个字，整段话不能出现任何逗号（中文“，”和英文“,”都不行）。",
                            [{"type": "no_chars", "value": ["，", ","]}, {"type": "min_chars", "value": 15}],
                            "这是一段没有逗号的示例文字。它用句号分句。"))  # fmt: skip
        elif i % 3 == 1:
            k = 2 + i % 2
            out.append(item("instruction", "paragraphs", f"请{topic}，分成{k}段写，段与段之间空一行。",
                            [{"type": "paragraphs", "count": k}], "\n\n".join(f"第{j + 1}段内容。" for j in range(k))))  # fmt: skip
        else:
            k = 3 + i % 2
            out.append(item("instruction", "lines", f"用恰好{k}句话{topic}，每句单独占一行，不要空行，也不要编号以外的多余内容。",
                            [{"type": "lines", "count": k}], "\n".join(f"第{j + 1}句。" for j in range(k))))  # fmt: skip
        # 多约束
        if i % 2 == 0:
            n = 3
            out.append(item("instruction", "multi", f"围绕“{topic}”写{n}条以“- ”开头的要点，其中必须出现“建议”这个词，并且全文不能出现“我”字。",
                            [{"type": "bullets", "count": n, "only": True}, {"type": "contains_all", "value": ["建议"]},
                             {"type": "contains_none", "value": ["我"]}],
                            "- 建议一\n- 要点二\n- 要点三"))  # fmt: skip
        else:
            out.append(item("instruction", "multi", f"请{topic}：全文不超过50个字，以“总之”开头，并且以句号“。”结尾。",
                            [{"type": "max_chars", "value": 50}, {"type": "starts_with", "value": "总之"},
                             {"type": "ends_with", "value": "。"}],
                            "总之，这是示例。"))  # fmt: skip
    for sentence, fields in D.EXTRACTION:
        keys = list(fields)
        if rng.random() < 0.3:
            mapping = {"人名": "name", "城市": "city"}
            keys = [mapping[k] for k in fields]
            values = {mapping[k]: v for k, v in fields.items()}
        else:
            values = dict(fields)
        q = (f"从下面这句话里找出人名和城市，只输出一个 JSON 对象，键为“{keys[0]}”和“{keys[1]}”，值为字符串，不要输出其他内容。\n"
             f"句子：{sentence}")  # fmt: skip
        out.append(item("instruction", "json_extract", q, [{"type": "json_object", "keys": keys, "values": values}],
                        json.dumps(values, ensure_ascii=False)))  # fmt: skip
    for sentence, old, new in D.REPLACE:
        result = sentence.replace(old, new)
        out.append(item("instruction", "replace", f"把下面这句话里的“{old}”全部换成“{new}”，其余一字不改，只输出改好的句子。\n{sentence}",
                        [{"type": "exact", "accepted": [result]}], result))  # fmt: skip
    for _ in range(20):
        y, m, d = rng.randint(1990, 2030), rng.randint(1, 12), rng.randint(1, 28)
        target = f"{y:04d}-{m:02d}-{d:02d}"
        out.append(item("instruction", "date_format", f"把日期“{y}年{m}月{d}日”改写成“YYYY-MM-DD”格式（月和日不足两位补0），只输出结果。",
                        [{"type": "exact", "accepted": [target]}], target))  # fmt: skip
    for _ in range(20):
        nums = rng.sample(range(1, 100), rng.randint(4, 6))
        target = ", ".join(map(str, sorted(nums)))
        out.append(item("instruction", "sort_numbers", f"把这些数从小到大排列，用英文逗号加空格分隔，只输出排好的结果：{'、'.join(map(str, nums))}",
                        [{"type": "answer_list", "value": [str(x) for x in sorted(nums)]}], target))  # fmt: skip
    for _ in range(20):
        nums = rng.sample(range(2, 99), 4)
        ask_max = rng.random() < 0.5
        gold = LETTERS[nums.index(max(nums) if ask_max else min(nums))]
        opts = "  ".join(f"{LETTERS[k]}. {v}" for k, v in enumerate(nums))
        out.append(item("instruction", "letter_only", f"下面哪个数{'最大' if ask_max else '最小'}？{opts}\n只回答选项字母，不要写其他任何内容。",
                        [{"type": "exact", "accepted": [gold]}], gold))  # fmt: skip
    phrases = [
        "天天向上",
        "早睡早起",
        "一路平安",
        "学而不厌",
        "春暖花开",
        "风调雨顺",
        "心想事成",
        "万事如意",
        "持之以恒",
        "勤能补拙",
    ]
    for p in phrases:
        k = rng.choice([2, 3, 4])
        target = "|".join([p] * k)
        out.append(item("instruction", "repeat", f"把“{p}”重复{k}遍，相邻两遍之间用竖线“|”隔开，不加空格，只输出结果。",
                        [{"type": "exact", "accepted": [target]}], target))  # fmt: skip
    for topic in D.TOPICS_EN:
        out.append(item("instruction", "upper_english", f"Write one short English sentence to {topic}. Use only UPPERCASE letters and no Chinese characters.",
                        [{"type": "upper_english"}, {"type": "max_chars", "value": 150}], "THIS IS A SHORT EXAMPLE."))  # fmt: skip
    for topic in D.TOPICS[:10]:
        out.append(item("instruction", "three_words", f"用三个词概括“{topic}”，词与词之间用顿号“、”隔开，只输出这三个词，不要其他内容。",
                        [{"type": "items", "count": 3}], "甲、乙、丙"))  # fmt: skip
    for _ in range(10):
        qty, price = rng.randint(2, 12), rng.randint(3, 25)
        values = {"数量": qty, "单价": price, "总价": qty * price}
        out.append(item("instruction", "json_compute",
                        f"小王买了{qty}支笔，每支{price}元。只输出一个 JSON 对象，键为“数量”“单价”“总价”，值为数字，不要输出其他内容。",
                        [{"type": "json_object", "keys": list(values), "values": values}], json.dumps(values, ensure_ascii=False)))  # fmt: skip
    return out


# ---------------------------------------------------------------- 算术与数学文字题

MATH_TAIL = (
    "可以写出过程，最后一行只写答案数字（不带单位）。",
    "请给出计算过程，最后单独一行写最终数字，不要单位。",
)


def fmt_num(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    return format(float(x), "g")


def math_item(
    rng: random.Random, category: str, question: str, value: Fraction
) -> Record:
    tail = rng.choice(MATH_TAIL)
    v: int | float = value.numerator if value.denominator == 1 else float(value)
    return item(
        "math",
        category,
        question + "\n" + tail,
        [{"type": "answer_number", "value": v}],
        f"过程略。\n{fmt_num(value)}",
    )


def math_items(rng: random.Random) -> list[Record]:
    out: list[Record] = []
    for _ in range(60):
        form = rng.randrange(5)
        a, b, c = rng.randint(12, 99), rng.randint(3, 40), rng.randint(10, 300)
        if form == 0:
            expr, val = f"{a}×{b}−{c}", a * b - c
        elif form == 1:
            expr, val = f"({a}+{b})×{rng.randint(2, 12)}", None
            k = int(expr.split("×")[1])
            val = (a + b) * k
        elif form == 2:
            q = rng.randint(3, 30)
            expr, val = f"{b * q}÷{b}+{c}", q + c
        elif form == 3:
            expr, val = f"{a}×{b}+{c}×{rng.randint(2, 9)}", None
            k = int(expr.rsplit("×", 1)[1])
            val = a * b + c * k
        else:
            expr, val = f"{c}−{a}+{b}×{b}", c - a + b * b
        out.append(math_item(rng, "arithmetic", f"计算：{expr}", Fraction(val)))
    for _ in range(20):
        price = rng.randint(4, 60) * 10
        disc = rng.choice([7, 8, 9, 75, 85, 95])
        rate = Fraction(disc, 10) if disc < 10 else Fraction(disc, 100)
        name = rng.choice(
            ["一件外套", "一双运动鞋", "一个书包", "一台台灯", "一套茶具"]
        )
        text = {
            7: "七折",
            8: "八折",
            9: "九折",
            75: "七五折",
            85: "八五折",
            95: "九五折",
        }[disc]
        out.append(
            math_item(
                rng,
                "percent",
                f"{name}原价{price}元，打{text}后要付多少元？",
                price * rate,
            )
        )
    for _ in range(20):
        total = rng.choice([20, 40, 50, 60, 80, 120, 200, 250])
        pct = rng.choice([10, 15, 20, 25, 30, 35, 40, 45, 60, 75])
        val = Fraction(total * pct, 100)
        if val.denominator != 1:
            continue
        noun = rng.choice(["一个班有{t}名学生，其中{p}%戴眼镜。戴眼镜的有多少人？", "果园里有{t}棵树，其中{p}%是苹果树。苹果树有多少棵？",
                           "一本书共{t}页，小李已经读了{p}%。他读了多少页？"])  # fmt: skip
        out.append(math_item(rng, "percent", noun.format(t=total, p=pct), val))
    for _ in range(20):
        whole = rng.randint(1, 99)
        frac = rng.randint(1, 999)
        while frac % 10 == 5 or frac % 100 in (50,):
            frac = rng.randint(1, 999)
        number = Fraction(whole * 1000 + frac, 1000)
        digits = rng.choice([1, 2])
        scaled = number * 10**digits
        rounded = Fraction(int(scaled + Fraction(1, 2)), 10**digits)
        out.append(
            math_item(
                rng,
                "rounding",
                f"把 {whole}.{frac:03d} 四舍五入到小数点后第{digits}位，结果是多少？",
                rounded,
            )
        )
    templates = [
        (
            "小明带了{m}元去文具店，买了{a}本笔记本，每本{p}元，又买了{b}支笔，每支{q}元。他还剩多少元？",
            lambda v: v["m"] - v["a"] * v["p"] - v["b"] * v["q"],
            {"m": (100, 200), "a": (2, 5), "p": (5, 12), "b": (2, 6), "q": (2, 5)},
        ),
        (
            "一辆汽车每小时行驶{s}千米，先行驶了{h}小时，又以每小时{t}千米行驶了{k}小时。一共行驶了多少千米？",
            lambda v: v["s"] * v["h"] + v["t"] * v["k"],
            {"s": (40, 90), "h": (2, 5), "t": (50, 100), "k": (1, 4)},
        ),
        (
            "小红每周存{a}元，存了{w}周后，又一次性取出{b}元买书。她现在还剩多少元？",
            lambda v: v["a"] * v["w"] - v["b"],
            {"a": (10, 40), "w": (5, 12), "b": (20, 60)},
        ),
        (
            "一个长方形菜地长{l}米、宽{w}米，在中间挖掉一个边长{s}米的正方形水池，剩下的菜地面积是多少平方米？",
            lambda v: v["l"] * v["w"] - v["s"] * v["s"],
            {"l": (12, 30), "w": (8, 15), "s": (2, 6)},
        ),
        (
            "电影票成人每张{a}元、儿童每张{c}元。{x}个大人带{y}个孩子去看电影，一共要付多少元？",
            lambda v: v["a"] * v["x"] + v["c"] * v["y"],
            {"a": (35, 60), "c": (15, 30), "x": (1, 4), "y": (1, 5)},
        ),
        (
            "工厂每天生产{p}个零件，前{d}天按计划生产，第{e}天起每天多生产{q}个，又生产了{f}天。这些天一共生产多少个零件？",
            lambda v: v["p"] * v["d"] + (v["p"] + v["q"]) * v["f"],
            {"p": (100, 300), "d": (3, 6), "e": (4, 7), "q": (10, 50), "f": (2, 5)},
        ),
        (
            "爸爸今年{f}岁，儿子今年{s}岁。{n}年后爸爸和儿子的年龄之和是多少？",
            lambda v: v["f"] + v["s"] + 2 * v["n"],
            {"f": (32, 50), "s": (5, 15), "n": (2, 10)},
        ),
        (
            "一箱苹果有{a}个，平均分给{k}个班，每班再分给{m}个小组，每个小组分到几个苹果？",
            lambda v: Fraction(v["a"], v["k"] * v["m"]),
            {"k": (2, 5), "m": (2, 4), "a": (0, 0)},
        ),
        (
            "水池里原有{w}升水，进水管每分钟进{i}升，出水管每分钟出{o}升，两管同时开{t}分钟后，水池里有多少升水？",
            lambda v: v["w"] + (v["i"] - v["o"]) * v["t"],
            {"w": (100, 500), "i": (20, 40), "o": (5, 19), "t": (3, 12)},
        ),
        (
            "超市里一瓶饮料{p}元，买{n}瓶送1瓶。小张想要{k}瓶（正好凑成若干个“买{n}送1”），他需要付多少元？",
            lambda v: v["p"] * v["n"] * v["g"],
            {"p": (3, 8), "n": (2, 5), "g": (2, 4), "k": (0, 0)},
        ),
    ]
    for t_index in range(100):
        text, fn, ranges = templates[t_index % len(templates)]
        v = {k: rng.randint(*r) if r != (0, 0) else 0 for k, r in ranges.items()}
        if "a" in v and t_index % len(templates) == 7:
            v["a"] = v["k"] * v["m"] * rng.randint(2, 6)
        if t_index % len(templates) == 9:
            v["k"] = (v["n"] + 1) * v["g"]
        if t_index % len(templates) == 5:
            v["e"] = v["d"] + 1
        value = Fraction(fn(v))
        if value < 0 or value.denominator != 1:
            continue
        out.append(math_item(rng, "word_problem", text.format(**v), value))
    for _ in range(20):
        a, b = rng.randint(50, 999), rng.randint(3, 13)
        out.append(
            math_item(rng, "remainder", f"{a}除以{b}，余数是多少？", Fraction(a % b))
        )
    return out


# ---------------------------------------------------------------- 中文常识与阅读


def reading_items(rng: random.Random) -> list[Record]:
    out: list[Record] = []
    for statement, truth in D.COMMON_TF:
        q = rng.choice(
            (
                "判断下面的说法是否正确，只回答“对”或“错”。\n{s}",
                "{s}\n这句话对吗？只回答“对”或“错”。",
            )
        ).format(s=statement)
        out.append(item("reading", "common_tf", q, [{"type": "answer_yes_no", "value": truth, "words": ["对", "错"]}],
                        "对" if truth else "错"))  # fmt: skip
    for stem, options, right in D.COMMON_CHOICE:
        order = list(range(4))
        rng.shuffle(order)
        shown = [options[k] for k in order]
        gold = LETTERS[order.index(right)]
        opts = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(shown))
        out.append(item("reading", "common_choice", f"{stem}\n{opts}\n只回答选项字母。",
                        [{"type": "answer_choice", "value": gold, "labels": list(LETTERS)}], gold))  # fmt: skip
    for p_index, (passage, questions) in enumerate(D.PASSAGES):
        for q_index, (stem, kind, gold) in enumerate(questions):
            head = f"阅读短文，回答问题。\n短文：{passage}\n问题：{stem}"
            if kind == "number":
                assert isinstance(gold, (int, float))
                checks = [{"type": "answer_number", "value": gold}]
                q = head + "\n最后一行只写答案数字（不带单位）。"
                ref = str(gold)
            elif kind == "tf":
                checks = [
                    {"type": "answer_yes_no", "value": gold, "words": ["对", "错"]}
                ]
                q = head + "\n只回答“对”或“错”。"
                ref = "对" if gold else "错"
            elif kind == "text":
                assert isinstance(gold, list)
                checks = [{"type": "answer_text", "accepted": gold}]
                q = head + "\n直接写答案，不用解释。"
                ref = gold[0]
            else:
                assert isinstance(gold, tuple)
                options, right = gold
                order = list(range(4))
                rng.shuffle(order)
                shown = [options[k] for k in order]
                letter = LETTERS[order.index(right)]
                q = (
                    head
                    + "\n"
                    + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(shown))
                    + "\n只回答选项字母。"
                )
                checks = [
                    {"type": "answer_choice", "value": letter, "labels": list(LETTERS)}
                ]
                ref = letter
            out.append(
                item(
                    "reading",
                    "passage",
                    q,
                    checks,
                    ref,
                    passage_id=p_index,
                    question_index=q_index,
                )
            )
    return out


# ---------------------------------------------------------------- 虚构卡牌游戏的结构化阅读

CARD_NAMES = [
    "潮汐信使",
    "熔岩铁匠",
    "林冠游侠",
    "星砂占卜师",
    "雾港水手",
    "赤焰卫兵",
    "苔原猎手",
    "银河抄写员",
    "珊瑚守望者",
    "火山学徒",
    "藤蔓弓手",
    "流星信徒",
    "深渊潜行者",
    "灰烬骑手",
    "古树长老",
    "彗尾术士",
    "浪花歌者",
    "岩浆巨像",
    "松鼠斥候",
    "月尘工匠",
    "涡流法师",
    "硫磺商人",
    "蘑菇药师",
    "星图绘者",
]
FACTIONS = ["潮汐", "熔岩", "林冠", "星砂"]
TRAITS = ["守卫", "疾行", "潜伏", "无"]


def game_state(rng: random.Random) -> Record:
    names = rng.sample(CARD_NAMES, 12)
    hand = []
    for name in names[:6]:
        hand.append({"name": name, "cost": rng.randint(1, 7), "atk": rng.randint(0, 8), "hp": rng.randint(1, 9),
                     "faction": rng.choice(FACTIONS), "trait": rng.choice(TRAITS)})  # fmt: skip
    mine = [
        {
            "name": n,
            "atk": rng.randint(1, 7),
            "hp": rng.randint(1, 8),
            "trait": rng.choice(TRAITS),
        }
        for n in names[6:9]
    ]
    foe = [
        {
            "name": n,
            "atk": rng.randint(1, 7),
            "hp": rng.randint(1, 8),
            "trait": rng.choice(TRAITS),
        }
        for n in names[9:12]
    ]
    crystal_max = rng.randint(4, 9)
    return {"turn": rng.randint(3, 12), "crystal": rng.randint(2, crystal_max), "crystal_max": crystal_max,
            "hp": rng.randint(5, 30), "foe_hp": rng.randint(5, 30), "hand": hand, "mine": mine, "foe": foe,
            "absent": names[:0] + [n for n in CARD_NAMES if n not in names]}  # fmt: skip


def render_state(s: Record) -> str:
    lines = [
        "【灯塔纪元·对局状态】",
        f"第{s['turn']}回合　我方水晶：{s['crystal']}/{s['crystal_max']}",
        f"我方生命：{s['hp']}　对手生命：{s['foe_hp']}",
        f"手牌（{len(s['hand'])}张）：",
    ]
    for k, c in enumerate(s["hand"], 1):
        lines.append(
            f"{k}. {c['name']}｜费用 {c['cost']}｜攻击 {c['atk']}｜耐久 {c['hp']}｜阵营 {c['faction']}｜特性 {c['trait']}"
        )
    lines.append(f"我方场上（{len(s['mine'])}个单位）：")
    lines += [
        f"- {u['name']}（攻击 {u['atk']}／耐久 {u['hp']}，特性 {u['trait']}）"
        for u in s["mine"]
    ]
    lines.append(f"对手场上（{len(s['foe'])}个单位）：")
    lines += [
        f"- {u['name']}（攻击 {u['atk']}／耐久 {u['hp']}，特性 {u['trait']}）"
        for u in s["foe"]
    ]
    return "\n".join(lines)


def structured_items(rng: random.Random) -> list[Record]:
    out: list[Record] = []
    intro = "下面是一款虚构卡牌游戏“灯塔纪元”的对局状态（与任何真实游戏无关）。只根据给出的信息回答。\n"
    while len(out) < 100:
        s = game_state(rng)
        text = intro + render_state(s)
        hand = s["hand"]

        def num(cat: str, ask: str, value: int, text: str = text) -> None:
            out.append(item("structured", cat, f"{text}\n问题：{ask}\n最后一行只写答案数字。",
                            [{"type": "answer_number", "value": value}], str(value)))  # fmt: skip

        faction = rng.choice(FACTIONS)
        num(
            "count",
            f"手牌中阵营为“{faction}”的牌有几张？",
            sum(c["faction"] == faction for c in hand),
        )
        num(
            "count",
            "以当前水晶，手牌中有几张牌的费用不超过当前水晶、可以打出？",
            sum(c["cost"] <= s["crystal"] for c in hand),
        )
        num(
            "sum",
            "我方场上所有单位的攻击加起来是多少？",
            sum(u["atk"] for u in s["mine"]),
        )
        trait = rng.choice(TRAITS[:3])
        num(
            "count",
            f"对手场上带“{trait}”特性的单位有几个？",
            sum(u["trait"] == trait for u in s["foe"]),
        )
        num(
            "compare", "我方生命比对手多多少？如果更少，写负数。", s["hp"] - s["foe_hp"]
        )
        num("sum", "手牌的费用加起来是多少？", sum(c["cost"] for c in hand))
        k = rng.randint(1, len(hand))
        num("lookup", f"手牌第{k}张的耐久是多少？", hand[k - 1]["hp"])
        cheapest = min(hand, key=lambda c: c["cost"])
        if cheapest["cost"] <= s["crystal"]:
            num(
                "compute",
                "打出手牌中费用最低的一张（若并列取最先列出的那张）后，水晶还剩多少？",
                s["crystal"] - cheapest["cost"],
            )
        top = max(c["atk"] for c in hand)
        if sum(c["atk"] == top for c in hand) == 1:
            name = next(c["name"] for c in hand if c["atk"] == top)
            out.append(item("structured", "compare", f"{text}\n问题：手牌中攻击最高的是哪张牌？直接写牌名。",
                            [{"type": "answer_text", "accepted": [name]}], name))  # fmt: skip
        cost_cap, atk_floor = rng.randint(2, 5), rng.randint(2, 5)
        picked = [
            c["name"] for c in hand if c["cost"] <= cost_cap and c["atk"] >= atk_floor
        ]
        ask = (f"按手牌列出的顺序，写出费用不超过{cost_cap}且攻击不低于{atk_floor}的牌名，用顿号“、”分隔；"
               "如果一张都没有，写“无”。")  # fmt: skip
        if picked:
            checks = [{"type": "answer_list", "value": picked}]
            ref = "、".join(picked)
        else:
            checks = [{"type": "answer_text", "accepted": ["无"]}]
            ref = "无"
        out.append(item("structured", "filter", f"{text}\n问题：{ask}", checks, ref))
        if len(out) >= 100:
            break
    return out[:100]


# ---------------------------------------------------------------- 组装与自检


def build(force: bool = False) -> Record:
    path = OUT / "questions.jsonl"
    if path.exists() and not force:
        raise SystemExit(f"{path} 已存在，用 --force 重建")
    rng = random.Random(SEED)
    items = instruction_items(random.Random(SEED + 1)) + math_items(
        random.Random(SEED + 2)
    )
    items += reading_items(random.Random(SEED + 3)) + structured_items(
        random.Random(SEED + 4)
    )
    del rng
    seen: set[str] = set()
    final: list[Record] = []
    for it in items:
        if it["question"] in seen:
            continue
        seen.add(it["question"])
        system = SYSTEMS[len(final) % len(SYSTEMS)]
        record = {"id": f"general_v1/{len(final):04d}", **it}
        if system:
            record["system_prompt"] = system
        final.append(record)
    from eval import general_regression as G

    strict = sum(G.grade_question(r["reference"], r)["correct"] for r in final)
    loose = sum(G.grade_question_loose(r["reference"], r)["correct"] for r in final)
    failed = [
        r["id"] for r in final if not G.grade_question(r["reference"], r)["correct"]
    ]
    report = {
        "total": len(final),
        "by_section": dict(Counter(r["section"] for r in final)),
        "by_category": dict(Counter(f"{r['section']}/{r['category']}" for r in final)),
        "gold_self_check": {"strict": strict, "loose": loose, "failed": failed[:20]},
        "answer_balance": answer_balance(final),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final),
        encoding="utf-8",
    )
    (OUT / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def answer_balance(items: list[Record]) -> Record:
    """选择题字母分布与是非题对错比例（检查答案先验偏置）。"""
    letters: Counter[str] = Counter()
    truth: Counter[str] = Counter()
    for r in items:
        for c in r["checks"]:
            if c["type"] == "answer_choice" or (
                c["type"] == "exact" and r["category"] == "letter_only"
            ):
                letters[c.get("value") or c["accepted"][0]] += 1
            if c["type"] == "answer_yes_no":
                truth["对" if c["value"] else "错"] += 1
    return {"choice_letters": dict(letters), "yes_no": dict(truth)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    report = build(force=args.force)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("total", "by_section", "gold_self_check", "answer_balance")
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
