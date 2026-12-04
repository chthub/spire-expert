"""仅从已验证敌人记录改写问法，不调用引擎、数据库或模型。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from functools import cache
from typing import Any

Record = dict[str, Any]
# 这些词只用来消解原文的“层数/拥有者”，不提供机制或数值。
_TOPICS = (
    "领地意识",
    "人工制品",
    "逃脱大师",
    "硬化外壳",
    "纸伤难愈",
    "活力火花",
    "难以杀灭",
    "适者生存",
    "高电压",
    "蟹之怒",
    "吮吸",
    "蜷身",
    "失衡",
    "接续",
    "爪牙",
    "库存",
    "激怒",
    "幻象",
    "沉睡",
    "熟睡",
    "寄生",
    "胆小",
    "缓慢",
    "盾墙",
    "流电",
    "尖叫",
    "饥饿",
    "覆甲",
    "时间限制",
    "临时力量",
    "力量",
)
_STYLES = {"direct", "reverse", "comparison", "yes_no", "scenario"}
_DROP = {
    "question",
    "answer",
    "question_variant",
    "question_style",
    "short_answer",
    "answer_kind",
    "answer_value",
}


def _clean(text: str) -> str:
    """只去掉无用占位；实际零损血、状态耗尽到零等事实保留。"""
    text = re.sub(
        r"(?:每段基础伤害0点，共[01]段|本次行动前力量为0点|力量为0点|无数值变化|无变化)[；。]?",
        "",
        text,
    )
    return re.sub(r"[；，](?=[。；])", "", text).strip("；\n ")


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _declared_ids(row: Record) -> list[str]:
    result = []
    for key in ("fact_id", "fact_group", "fact_ids"):
        value = row.get(key)
        if isinstance(value, str):
            result.append(value)
        elif isinstance(value, list):
            result.extend(v for v in value if isinstance(v, str))
    return list(dict.fromkeys(result))


def _groups(rows: list[Record]) -> list[tuple[str, list[int]]]:
    """优先使用 fact_id；group_id 不得合并不同数值条件实例。"""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, row in enumerate(rows):
        ids = row.get("fact_ids", [])
        base = str(
            row.get("fact_id")
            or ("+".join(ids) if ids else row.get("fact_group") or f"fact_{i}")
        )
        parameters = {
            k: row[k]
            for k in (
                "parameters",
                "scalar_evidence",
                "ascension",
                "enemy_turn",
                "seed",
            )
            if k in row
        }
        key = base, json.dumps(parameters, sort_keys=True, ensure_ascii=False)
        groups.setdefault(key, []).append(i)
    counts: dict[str, int] = defaultdict(int)
    for base, _ in groups:
        counts[base] += 1
    return [
        (
            base
            if counts[base] == 1
            else base + "_" + hashlib.sha256(params.encode()).hexdigest()[:10],
            indices,
        )
        for (base, params), indices in groups.items()
    ]


def _table(document: str) -> list[tuple[str, str, str, int, int]]:
    """读取已经展示过的表格；绝不反解旧的无分隔数字拼接文本。"""
    headers: list[str] = []
    result = []
    for line_no, line in enumerate(document.splitlines()):
        if not line.startswith("|"):
            continue
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if cells[0] == "生命／招式":
            headers = cells[1:]
        elif headers and cells[0] and not cells[0].startswith("---"):
            for col, (a, value) in enumerate(zip(headers, cells[1:], strict=True)):
                if value and value not in {"0", "无", "—", "无变化"}:
                    result.append((cells[0], a, value, line_no, col + 1))
    return result


def _cell_answer(move: str, value: str) -> str:
    if move == "生命":
        return f"开场生命为{value}点。"
    value = re.sub(r"(?<!\d)(\d+)×(\d+)", r"每段基础伤害\1点，攻击\2段", value)
    return _clean(value).rstrip("。") + "。"


def _emit(
    entity: Record,
    rows: list[Record],
    indices: list[int],
    fact: str,
    variants: list[tuple[str, str, str, Any, str | None]],
    *,
    claim: str | None = None,
    table: Record | None = None,
) -> list[Record]:
    assert len(variants) == 6 and len({v[0] for v in variants}) == 6, fact
    source_only = "source_only" in str(
        entity.get("audit", {}).get("support_level", "")
    ) or bool(entity.get("source_only"))
    source_indices = [
        i
        for i, r in enumerate(entity.get("evidence", []))
        if "path" in r and "code" in r
    ]
    result = []
    for question, answer, style, short, kind in variants:
        assert style in _STYLES
        row = {
            k: copy.deepcopy(v) for k, v in rows[indices[0]].items() if k not in _DROP
        }
        row.update(
            question=question, answer=_clean(answer), fact_id=fact, question_style=style
        )
        basis: Record = {
            "original_qa_indices": indices[:],
            "original_fact_ids": list(
                dict.fromkeys(
                    value for i in indices for value in _declared_ids(rows[i])
                )
            ),
            "original_qa_metadata": [
                {
                    k: copy.deepcopy(v)
                    for k, v in rows[i].items()
                    if k not in {"question", "answer"}
                }
                for i in indices
            ],
            "support": "source"
            if source_only or (claim or "").startswith("另有沉睡后接斩击")
            else "original_verified_record",
            "source_evidence_indices": source_indices,
        }
        if claim is not None:
            basis["claim"] = claim
        if table is not None:
            basis["document_table"] = copy.deepcopy(table)
        if style == "reverse":
            basis["reverse_basis"] = (
                "仅反向读取原事实的属性或充分条件，不宣称该条件唯一必要"
            )
            row["reverse_basis"] = {
                "original_qa_indices": indices[:],
                "source_evidence_indices": source_indices,
                "text": claim or str(rows[indices[0]]["answer"]),
                "document_table": copy.deepcopy(table),
            }
        row["natural_basis"] = basis
        if kind in {"name", "names"}:
            values = [short] if kind == "name" else short
            if (
                not isinstance(values, list)
                or not 0 < len(values) <= 8
                or any(
                    not isinstance(v, str)
                    or not 0 < len(v) <= 30
                    or re.search(r"[。！？；：，,\n]", v)
                    for v in values
                )
                or sum(map(len, values)) > 80
            ):
                kind = None  # 官方招式名的叹号保留在正文，不伪造一个可格式化的别名。
        if kind is not None:
            if kind == "number":
                assert _number(short)
                row["answer_value"] = short
            elif kind == "name":
                assert (
                    isinstance(short, str)
                    and short
                    and not re.search(r"[。，；]", short)
                )
            elif kind == "names":
                assert (
                    isinstance(short, list)
                    and len(short) <= 8
                    and sum(map(len, short)) <= 80
                )
            elif kind == "boolean":
                assert short in {"是", "否"}
            elif kind == "choice":
                assert short in "ABCD" and len(row.get("options", [])) == 4
            row.update(short_answer=short, answer_kind=kind)
        result.append(row)
    return result


def _v(
    q: str, a: str, style: str = "direct", short: Any = None, kind: str | None = None
) -> tuple[str, str, str, Any, str | None]:
    return q, a, style, short, kind


def _attack_move(name: str, move: str, row: Record, has_attack: bool) -> str:
    """同名增压须由原动作ID或已记录的攻击型证据区分，不以中文名猜阶段。"""
    if name != "瀑布巨兽" or "增压" not in move:
        return move
    state = row.get("scalar_evidence", {}).get("move", row.get("move"))
    if state == "PRESSURIZE":
        raise ValueError("开场增压只施加蒸汽喷发，不能生成攻击数值题")
    if state not in {None, "PRESSURE_UP"} or (state is None and not has_attack):
        raise ValueError("增压攻击题缺少原动作ID或攻击型证据")
    return "压力炮之后的增压"


def _scalar(
    name: str, fact: str, row: Record
) -> list[tuple[str, str, str, Any, str | None]]:
    n = row["answer_value"]
    meta = row.get("scalar_evidence", {})
    a = meta.get("ascension", row.get("parameters", {}).get("ascension"))
    if fact.startswith("initial_hp_"):
        a = meta.get("ascension", int(fact.rsplit("_", 1)[-1]))
        bounds = meta.get("bounds")
        shape = (
            f"固定为{n}点。"
            if bounds and bounds[0] == bounds[1]
            else f"范围是{bounds[0]}—{bounds[1]}点，下限为{n}点。"
            if bounds
            else f"开场至少有{n}点生命。"
        )
        return [
            _v(
                f"进阶{a}的{name}刚登场，最低会有多少生命？",
                str(n),
                short=n,
                kind="number",
            ),
            _v(
                f"进阶{a}遇到一只开场生命恰好最低的{name}，血条应是多少？",
                str(n),
                "scenario",
                n,
                "number",
            ),
            _v(
                f"进阶{a}的{name}会正常抽到低于{n}点的开场生命吗？",
                f"不会。开场生命下限为{n}点。",
                "yes_no",
            ),
            _v(
                f"我在进阶{a}看见{name}以{n}点生命登场，这是不是最低开场生命？",
                "是",
                "yes_no",
                "是",
                "boolean",
            ),
            _v(
                f"进阶{a}的{name}开场生命下限是{n}点；这是固定生命还是一个区间的下端？",
                shape,
                "comparison",
            ),
            _v(
                f"进阶{a}的{name}刚开场，可能只有{n - 1}点生命吗？",
                f"不可能。开场生命至少为{n}点。",
                "yes_no",
            ),
        ]
    if fact.startswith("attack_base_"):
        match = re.search(r"(?:使用|首用)(.+?)(?:，|的每段)", row["question"])
        if not match:
            raise ValueError(f"无法定位原招式：{row['question']}")
        move = match[1]
        # 新旧记录都保留已有的敏捷前提；不从外部数据补猜。
        dex = re.search(r"自身敏捷为\d+", row["question"])
        condition = (dex[0] + "，") if dex else ""
        hits = meta.get("hits", 1)
        move = _attack_move(
            name, move, row, _number(meta.get("base_damage")) and hits > 0
        )
        context = f"进阶{a}的{name}{condition}本场初次使用{move}，不计外部属性修改"
        return [
            _v(f"{context}，每段基础伤害是多少？", str(n), short=n, kind="number"),
            _v(
                f"{name}在进阶{a}首次准备{move}，{condition}我要核对未计力量的单段伤害，会是几点？",
                str(n),
                "scenario",
                n,
                "number",
            ),
            _v(
                f"{context}，单段基础值和攻击段数分别是多少？",
                f"每段基础伤害{n}点，共{hits}段。",
                "comparison",
            ),
            _v(f"{context}，每段基础值是{n}点吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"{context}，每段基础伤害会是{n - 1}点吗？",
                f"不是。每段基础伤害为{n}点。",
                "yes_no",
            ),
            _v(
                f"{context}，这招一共有{hits}段攻击吗？",
                "是",
                "yes_no",
                "是",
                "boolean",
            ),
        ]
    if fact.startswith("calculation_"):
        match = re.search(
            r"进阶(\d+)的(.+?)将使用(.+)，当前力量恰为(\d+)。玩家有(\d+)点格挡",
            row["question"],
        )
        if not match:
            raise ValueError(row["question"])
        a, _, move, strength, block = match.groups()
        attack = re.search(r"每段基础伤害(\d+).*共(\d+)段", str(row["answer"]))
        move = _attack_move(name, move, row, attack is not None and int(attack[2]) > 0)
        setup = f"进阶{a}的{name}使用{move}，当前力量{strength}；我方{block}点格挡，没有状态且所有牌堆为空"
        explanation = _clean(row["answer"])
        attack = re.search(r"每段基础伤害(\d+).*共(\d+)段", explanation)
        unique = (
            n > 0
            and attack is not None
            and (int(attack[1]) + int(strength)) * int(attack[2]) - int(block) == n
        )
        reverse = (
            _v(
                f"进阶{a}的{name}使用{move}，当前力量{strength}，每段基础伤害{attack[1]}、共{attack[2]}段；我方没有状态且所有牌堆为空，除力量和格挡外没有其他伤害修正。这次实际掉{n}血，原本有几点格挡？",
                str(block),
                "reverse",
                int(block),
                "number",
            )
            if unique and attack
            else _v(
                f"{setup}，这次会损失{n + 1}点生命吗？",
                f"不会。实际损失{n}点。",
                "yes_no",
            )
        )
        return [
            _v(f"{setup}，只算这次攻击会掉多少血？", str(n), short=n, kind="number"),
            _v(
                f"我方只有{block}点格挡，没状态、牌堆全空；进阶{a}的{name}带着{strength}点力量打出{move}，这一下实际扣血多少？",
                str(n),
                "scenario",
                n,
                "number",
            ),
            _v(f"{setup}，生命损失是{n}点吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"{setup}，怎样把基础伤害、力量和格挡换成这次的生命损失？",
                explanation,
                "comparison",
            ),
            reverse,
            _v(
                f"进阶{a}的{name}以{strength}点力量使用{move}，玩家只有{block}格挡、无状态且牌堆全空；只结算这次攻击，为什么最后扣{n}点生命？",
                explanation,
                "scenario",
            ),
        ]
    if fact == "second_revival_hp":
        context = f"进阶0的{name}第二次死亡并完成复活"
        return [
            _v(f"{context}后，恢复到几点生命？", str(n), short=n, kind="number"),
            _v(
                f"我刚打空进阶0的{name}第二条命，它完成复活后血条会是多少？",
                str(n),
                "scenario",
                n,
                "number",
            ),
            _v(f"{context}，生命会恢复到{n}点吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"{context}时，恢复的生命值与进入的阶段分别是什么？",
                row["answer"],
                "comparison",
            ),
            _v(
                f"进阶0的{name}第二次完成复活，生命会是{n + 1}点吗？",
                f"不是。恢复到{n}点生命。",
                "yes_no",
            ),
            _v(
                f"第二次打倒进阶0的{name}后，如果复活已结算，我该按多少生命继续处理它？",
                str(n),
                "scenario",
                n,
                "number",
            ),
        ]
    raise ValueError(f"未识别的既有标量事实：{fact}")


def _table_questions(
    name: str, move: str, a: str, cell: str
) -> list[tuple[str, str, str, Any, str | None]]:
    answer = _cell_answer(move, cell)
    if move == "生命":
        bounds = re.fullmatch(r"(\d+)(?:—(\d+))?", cell)
        assert bounds is not None, cell
        low, high = int(bounds[1]), int(bounds[2] or bounds[1])
        return [
            _v(f"{a}的{name}，开场生命是多少或在什么范围？", answer),
            _v(
                f"刚遇到{a}的{name}，还没对它造成伤害，正常开场血条应在什么范围？",
                answer,
                "scenario",
            ),
            _v(f"{name}在{a}登场时，生命的上下界分别怎么定？", answer, "comparison"),
            _v(
                f"{a}的{name}开场生命为{cell}点，这个数值对吗？",
                "是",
                "yes_no",
                "是",
                "boolean",
            ),
            _v(
                f"{a}的{name}正常开场时，生命可能只有{low - 1}点吗？",
                f"不可能。开场最低为{low}点。",
                "yes_no",
            ),
            _v(
                f"{a}的{name}如果显示{high + 1}点开场生命，仍在正常范围内吗？",
                f"不在。开场最高为{high}点。",
                "comparison",
            ),
        ]
    return [
        _v(f"{a}的{name}使用{move}，这招会产生哪些效果？", answer),
        _v(
            f"{name}在{a}准备{move}了；只看这招本身，我需要留意什么？",
            answer,
            "scenario",
        ),
        _v(
            f"{a}的{name}这次选{move}，能只看招式名称就忽略它的具体数值和附加效果吗？",
            "不能。" + answer,
            "yes_no",
        ),
        _v(
            f"{a}的{name}发动{move}，按攻击、格挡或附加状态分别会发生什么？",
            answer,
            "comparison",
        ),
        _v(f"{a}的{name}的{move}是怎样起作用的？把这次行动的实质效果说清楚。", answer),
        _v(
            f"我要处理{a}的{name}这次{move}，应该按什么伤害或其他效果做准备？",
            answer,
            "scenario",
        ),
    ]


def _topic(text: str, previous: str) -> str:
    matches = [p for p in _TOPICS if p in text]
    return matches[0] if matches else previous


def _contextual(text: str, name: str, topic: str) -> str:
    text = text.rstrip("。")
    text = re.sub(r"力量＋(\d+)", r"力量增加\1点", text)
    if name in text:
        return text
    for role in ("拥有者", "自身", "自己"):
        if role in text:
            return text.replace(role, name, 1)
    if text.startswith("玩家"):
        return text.replace("玩家", f"面对{name}的玩家", 1)
    if text.startswith(("层数", "触发")):
        return f"{name}的{topic}" + text
    if text.startswith(("再次", "每层", "获得格挡后", "一次拦截", "出牌计数")):
        return (
            f"{name}的{topic}在" + text
            if text.startswith("再次")
            else f"{name}的{topic}，" + text
        )
    if text.startswith(
        (
            "每次",
            "在",
            "因",
            "死亡时",
            "当",
            "受到",
            "收到",
            "未",
            "若",
            "从",
            "首",
            "开场",
        )
    ):
        return name + text
    return f"{name}的" + text


def _opposite(effect: str) -> str:
    for old, new in (
        ("不会", "会"),
        ("不能", "能"),
        ("不再", "仍会"),
        ("不触发", "触发"),
        ("不消耗", "消耗"),
        ("不受", "受"),
        ("不改变", "改变"),
        ("不等于", "等于"),
        ("不是", "是"),
    ):
        if old in effect:
            return effect.replace(old, new, 1)
    match = re.search(
        r"会|使|将|获得|增加|减少|移除|保留|生成|召唤|限制|触发|返回|清除|恢复|相加|生效|执行|设为|加到|为|是|从|按|攻击",
        effect,
    )
    if match:
        return effect[: match.start()] + "不" + effect[match.start() :]
    return "不发生这项变化"


@cache
def _power_questions() -> dict[str, list[tuple[str, str, str, Any, str | None]]]:
    # 仅作严格文本匹配：不把另一能力的效果或新事实带入敌人记录。
    from datagen.knowledge.batch2 import power_natural, power_sources, powers

    result = {}
    catalog = power_natural._catalog()
    for ident in sorted(set(catalog) | set(power_natural._NATIVE_RULE_QUESTIONS)):
        for index, text in enumerate(powers.verified_rules(ident)):
            if ident in power_natural._NATIVE_RULE_QUESTIONS:
                power_name = power_sources.database()[ident]["name"]["zhs"]
                specs = power_natural._rule_specs(
                    {"entity_id": ident, "name": power_name},
                    {"rule_index": index, "text": text},
                )
            else:
                specs = catalog[ident].get("facts", catalog[ident])[str(index)]
            result[text.strip()] = [
                _v(
                    s["question"],
                    s.get("answer", text),
                    s.get("question_style", s.get("style", "direct")),
                    s.get("short_answer"),
                    s.get("answer_kind", s.get("kind")),
                )
                for s in specs
            ]
    return result


def _rule_questions(
    name: str, claim: str, topic: str, moves: list[str]
) -> list[tuple[str, str, str, Any, str | None]]:
    if claim.strip() in _power_questions():
        return copy.deepcopy(_power_questions()[claim.strip()])
    plain = claim.rstrip("。")
    # 最常见的确定衔接单独处理，不把充分关系误写成唯一的前置条件。
    match = re.fullmatch(r"([^，；\n]+)之后([^，；\n]+)", plain)
    if match:
        before, after = match.groups()
        if name == "瀑布巨兽":
            if before == "增压":
                before = "增压（开场或循环）"
            if after == "增压":
                after = "增压（循环）"
        if after == "继续使用同一招":
            return [
                _v(f"{name}完成{before}以后，下一次做什么？", claim),
                _v(
                    f"刚看完{name}的{before}，下轮还要防同一招吗？",
                    "是",
                    "yes_no",
                    "是",
                    "boolean",
                ),
                _v(
                    f"{name}用完{before}，会自动换成另一招吗？",
                    "不会。" + claim,
                    "yes_no",
                ),
                _v(
                    f"{name}的{before}结束后，是重复当前招式还是换招？",
                    claim,
                    "comparison",
                ),
                _v(
                    f"我让{name}结算完一次{before}，接下来该预判哪招？",
                    before,
                    "scenario",
                    before,
                    "name",
                ),
                _v(
                    f"连续观察{name}的{before}，这条衔接会让它保持当前招式吗？",
                    "是",
                    "yes_no",
                    "是",
                    "boolean",
                ),
            ]
        short = after if not any(x in after for x in ("条件", "随机")) else None
        return [
            _v(f"{name}刚用完{before}，后续行动是什么？", claim),
            _v(
                f"{before}已经结算，{name}下一次行动应该按什么来预判？",
                claim,
                "scenario",
            ),
            _v(
                f"{name}用完{before}后会{after}，对吗？",
                "是",
                "yes_no",
                "是",
                "boolean",
            ),
            _v(
                f"{name}执行{before}之后，能跳过{after}这一步来判断后续吗？",
                "不能。" + claim,
                "yes_no",
            ),
            _v(
                f"比较{name}的{before}结算前后，之后轮到什么行动或选招过程？",
                claim,
                "comparison",
            ),
            _v(
                f"这次{name}已经完成{before}，接着要做的是哪一步？",
                short or claim,
                "scenario",
                short,
                "name" if short else None,
            ),
        ]
    match = re.fullmatch(r"单独登场时先使用(.+)", plain) or re.fullmatch(
        r"首回合(.+)", plain
    )
    if match:
        move = match[1]
        if name == "瀑布巨兽" and move == "增压":
            move = "增压（开场）"
        return [
            _v(f"{name}单独出现时，开场第一招是什么？", move, short=move, kind="name"),
            _v(
                f"这场只有一只{name}，刚开战我先要应对哪招？",
                move,
                "scenario",
                move,
                "name",
            ),
            _v(
                f"单独登场的{name}第一招就是{move}吗？", "是", "yes_no", "是", "boolean"
            ),
            _v(
                f"{move}对单独出现的{name}而言，是开场动作还是必须先做别的招才会用？",
                "开场动作。",
                "reverse",
            ),
            _v(
                f"没有同伴时，{name}会先做什么，而不是等第一次变招才行动？",
                move,
                "comparison",
                move,
                "name",
            ),
            _v(
                f"我刚进房遇到独自登场的{name}，它的第一次行动该预判为哪招？",
                move,
                "scenario",
                move,
                "name",
            ),
        ]
    match = re.fullmatch(r"(进阶[\d—]+)入场时有(\d+)层(.+)", plain)
    if match:
        a, n, power = match.groups()
        return [
            _v(f"{a}的{name}刚入场时带几层{power}？", n, short=int(n), kind="number"),
            _v(
                f"{a}遇到{name}，还没轮到它行动，{power}应有多少层？",
                n,
                "scenario",
                int(n),
                "number",
            ),
            _v(f"{a}的{name}开场带{n}层{power}吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"{a}的{name}在没有外部施加时，正常初次入场就带{int(n) + 1}层{power}吗？",
                f"不是。原始入场为{n}层{power}。",
                "yes_no",
            ),
            _v(
                f"{a}的{name}刚出现时，是已有{n}层{power}，还是尚未带上这项能力？",
                f"已有{n}层{power}。",
                "comparison",
            ),
            _v(
                f"我想在{a}核对{name}开场的{power}，层数应该填多少？",
                n,
                "scenario",
                int(n),
                "number",
            ),
        ]
    if re.search(r"为\d+/\d+", plain):
        context = plain.split("，", 1)[0]
        options = re.findall(r"(?:，|；)([^，；]+?)为\d+/\d+", plain)
        if context == "各招均满足选择条件时":
            context = "、".join(options) + "均满足选择条件时"
        return [
            _v(f"{name}{context}，各个候选行动的概率和连续使用限制是什么？", claim),
            _v(
                f"我在判断{name}的下一招，已知{context}，该怎样列出备选招式及其权重？",
                claim,
                "scenario",
            ),
            _v(
                f"{name}{context}；原始分支权重和过滤不可选招式后的概率有什么区别？",
                claim,
                "comparison",
            ),
            _v(
                f"{name}{context}，有些招式暂时不可选时还能直接照搬原概率吗？",
                "不能。排除暂不可选的行动后，按剩余权重重新计算概率。",
                "yes_no",
            ),
            _v(
                f"要预判{name}在{context}时的行动，除了分支比例，还需要看哪些选招限制？",
                claim,
            ),
            _v(
                f"{name}{context}。如果上一招影响了可选范围，后续该如何重新判断？",
                claim,
                "scenario",
            ),
        ]
    contextual = _contextual(plain, name, topic)
    if re.search(r"(?:三|四|两|二|\d+)步循环|交替", plain):
        mentioned = sorted(
            (m for m in moves if m != "生命" and m in plain),
            key=lambda m: (plain.index(m), -len(m)),
        )
        anchor = mentioned[0] if mentioned else topic
        scope = "未受干扰时，" if any(s in plain for s in ("未", "不受干扰")) else ""
        return [
            _v(f"{scope}{name}的{anchor}等招式，按什么顺序轮换？", claim),
            _v(
                f"{scope}面对{name}，我要怎样沿着{anchor}所在的循环预判后续行动？",
                claim,
                "scenario",
            ),
            _v(
                f"{scope}{name}的{anchor}等招式是按固定顺序衔接，还是每一步都重新随机选？",
                claim,
                "comparison",
            ),
            _v(contextual + "，这样理解对吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"{scope}{name}的{anchor}等招式，先后次序和重复关系分别是什么？",
                claim,
                "comparison",
            ),
            _v(
                f"{scope}{name}已经进入包含{anchor}的这套行动流程，我接下来该怎样延续这个顺序？",
                claim,
                "scenario",
            ),
        ]
    counts = re.findall(r"([^，；。]+?)攻击(\d+)次", plain)
    if counts and all(len(m) < 15 for m, _ in counts):
        if name == "蜂群术士":
            name = "进阶0的蜂群术士"  # 原7段概述对应基础进阶；高进阶8段保留在各自表格条件实例。
        names = "、".join(m for m, _ in counts)
        first, n = counts[0]
        last, last_n = counts[-1]
        matching = [m for m, v in counts if v == n]
        return [
            _v(f"{name}的{names}，每次行动各攻击几段？", claim),
            _v(f"比较{name}的{names}，各招是单段还是多段攻击？", claim, "comparison"),
            _v(f"{name}使用{first}时会攻击{n}次吗？", "是", "yes_no", "是", "boolean"),
            _v(
                f"我看到{name}准备{last}，这招要按几段攻击处理？",
                last_n,
                "scenario",
                int(last_n),
                "number",
            ),
            _v(
                f"在{name}的{names}里，哪招每次行动攻击{n}段？",
                "、".join(matching),
                "reverse",
                matching,
                "names",
            ),
            _v(
                f"我预判{name}本次{first}要攻击{int(n) + 1}段，这个段数对吗？",
                f"不对。{first}攻击{n}段。",
                "scenario",
            ),
        ]
    return _specific_rule(name, claim, topic, moves)


# 冻结数据里旧生成器给无标题招式起的名字（只用于识别旧事实文本，不出现在新题面里）。
_LEGACY_PREFIXES = (("首次" + "酸液黏球也会", "这次开场攻击也会"),)


def _specific_rule(
    name: str, claim: str, topic: str, moves: list[str]
) -> list[tuple[str, str, str, Any, str | None]]:
    if claim.startswith("如果"):
        labels = list(dict.fromkeys(re.findall(r"则([^。\n]+)", claim)))
        choices = "、".join(labels)
        focus = next(
            (
                label
                for needle, label in (
                    ("失去平衡", "失衡情况"),
                    ("召唤等待", "召唤资格"),
                    ("知识诅咒", "知识诅咒的已用次数"),
                    ("此前复活", "此前复活次数"),
                    ("火炬头", "火炬头聚合体的生死"),
                    ("存活同伴", "同伴是否存活"),
                    ("存活总数", "场上存活敌人数量"),
                )
                if needle in claim
            ),
            "当前条件",
        )
        questions = [
            f"{name}要根据{focus}怎样决定后续？",
            f"{name}检查{focus}后，各种结果分别会进入哪些行动？",
            f"判断{name}会不会走到{choices}时，需要核对哪些前提？",
            f"我在等{name}换招，怎样利用{focus}判断该防什么？",
            f"{name}进入{choices}这些后续流程，分别有哪些已知的充分条件？",
            f"{name}这次的{focus}变了，我该怎样重新判断后续行动？",
        ]
    elif any(s in claim for s in ("站位", "开场编号", "编号0", "第一只从", "最前方")):
        if "决定初始动作" in claim:
            questions = [
                f"{name}的初始招式还受哪项出场信息影响？",
                f"只认{name}的名称与同时查看开场站位，判断首招时有什么区别？",
                f"为什么不能忽略{name}刚出现时的位置？",
                f"同样是{name}却显示不同首招，开场信息中应检查什么？",
                f"要解释{name}的初始意图，该回查什么位置条件？",
                f"我把不同站位的{name}当成同一种开场，漏看了哪个因素？",
            ]
        else:
            unit = "开场编号" if "编号" in claim else "出场位置"
            questions = [
                f"{name}的{unit}与首招怎样对应？",
                f"不同{unit}的{name}，开场行动有什么差别？",
                f"刚开战时，要怎样按{unit}判断{name}的第一招？",
                f"这场有多只{name}，我该如何区分各自的初始意图？请按{unit}说明。",
                f"如果想从首招回查{name}的出场配置，已给出的{unit}与行动映射是什么？",
                f"我准备逐只观察{name}，{unit}会让各自从哪一步开始？",
            ]
    elif claim.startswith("根据出场配置"):
        questions = [
            f"{name}有哪些开场动作？",
            f"{name}开局的准备就绪与快速拳，是怎样由出场配置区分的？",
            f"刚遇到{name}时，首招有哪些可能？",
            f"我进房看见{name}，开局应该考虑哪两种意图？",
            f"准备就绪或快速拳作为{name}第一招时，背后关联的是哪项出场信息？",
            f"预判{name}开场时，为什么需要考虑它的出场配置？",
        ]
    elif re.search(r"开场.*(?:1/2|等权)", claim):
        names = [m for m in dict.fromkeys(moves) if m != "生命" and m in claim]
        pair = "、".join(names)
        questions = [
            f"{name}开场的{pair}各有多少概率？",
            f"{name}刚登场时，{pair}谁更容易被选中？",
            f"{name}第一轮有哪些等可能的行动？",
            f"这场{name}还没出过手，我应该为哪几种开场做好准备？",
            f"{name}的{pair}各有1/2概率，这个比例对应开场还是后续每一轮？",
            f"我想列出{name}首轮的可能意图，该怎样分配它们的概率？",
        ]
    else:
        questions = None
        key = next((new for old, new in _LEGACY_PREFIXES if claim.startswith(old)), claim)
        for prefix, candidates in _SPECIFIC_QUESTIONS:
            if key.startswith(prefix):
                questions = [q.format(n=name) for q in candidates]
                break
        if questions is None:
            raise ValueError("未分类事实：" + claim)
    styles = ("direct", "comparison", "direct", "scenario", "reverse", "scenario")
    return [_v(q, claim, style) for q, style in zip(questions, styles, strict=True)]


# 只匹配已核对原句；问句逐项写明真实动作/对象，绝不截取句首充当主题。
_SPECIFIC_QUESTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "每次敌方回合结束，自身力量",
        (
            "{n}每次敌方回合结束时，力量怎样增长？",
            "{n}的这份成长需要等待哪个回合时点，每次增加多少？",
            "{n}在每次敌方回合末增加的是哪项数值？",
            "我让{n}完成了一轮敌方行动，回合结束时应更新多少力量？",
            "每次增加1点力量，在{n}这里对应哪个触发时点？",
            "我忘记在{n}敌方回合末更新力量，会漏掉什么成长？",
        ),
    ),
    (
        "领地意识在每次敌方回合结束",
        (
            "{n}的领地意识为什么会影响第二次行动的啄击？",
            "{n}第一轮结束与第二次啄击开始之间，力量发生了什么变化？",
            "{n}第二次行动为何不能仅按啄击基础伤害理解？",
            "我看见{n}准备第二次行动的啄击，此前哪个回合末成长已经生效？",
            "{n}啄击在第二次行动已有力量加成，关联的是哪项机制？",
            "我把{n}第二次啄击当成尚未获得力量的攻击，漏算了什么？",
        ),
    ),
    (
        "死亡时生成四只扭动虫",
        (
            "{n}死亡会生成什么敌人，数量是多少？",
            "{n}本体死亡与场上所有敌人消失，为什么不能混为一谈？",
            "击杀{n}后会出现几只扭动虫？",
            "我刚打死{n}，接下来应该为哪种、多少只敌人做准备？",
            "四只扭动虫作为后续敌人出现，可以对应哪个已知死亡事件？",
            "我只顾着击杀{n}本体，会漏掉多少只后续敌人？",
        ),
    ),
    (
        "若在玩家回合被击杀",
        (
            "在玩家回合击杀{n}后，四只新敌人怎样开始行动？",
            "{n}的新敌人刚出生时的眩晕，与之后的咬击扭动是什么先后关系？",
            "{n}在玩家回合死亡时，后续四只扭动虫会先经历什么状态？",
            "我在自己的回合杀死{n}，该怎样预判新敌人的第一次行动和后续循环？",
            "四只新敌人先眩晕一次再开始咬击与扭动，对应哪种已知击杀时机？",
            "我把玩家回合击杀{n}后的新敌人直接当成开始咬击，漏掉了哪一步？",
        ),
    ),
    (
        "入场寄生在死亡时",
        (
            "保有初始寄生的{n}死亡后会怎样？",
            "击杀{n}本体与真正清理战斗，为什么不能一概而论？",
            "{n}入场携带的寄生在什么事件下召唤后续敌人？",
            "我刚击杀仍有初始寄生的{n}，接下来还要留意什么？",
            "{n}死亡后出现后续敌人，可以关联到哪项初始机制？",
            "我以为杀死{n}就不用再处理敌人，遗漏了什么寄生联动？",
        ),
    ),
    (
        "感染卡的回合末损血",
        (
            "{n}引入的感染卡回合末损血，应怎样与攻击伤害区分？",
            "{n}的攻击当场伤害与感染卡回合末损血，是同一笔结算吗？请说明。",
            "估计{n}一次攻击本身的伤害时，感染卡的损血怎样单列？",
            "我统计{n}这一招的攻击损血，为什么不能把感染卡之后的扣血直接合进来？",
            "{n}招式攻击以外的回合末扣血，可能来自哪类已加入的状态牌？",
            "我把{n}的攻击与感染卡损血混成一个数，该如何拆开？",
        ),
    ),
    (
        "迟缓会使",
        (
            "{n}的迟缓会怎样影响同一玩家回合内的后续攻击？",
            "同一玩家回合里，较早与较晚攻击{n}，迟缓带来的伤害趋势有什么区别？",
            "{n}带有迟缓时，后续攻击的伤害会朝什么方向变化？",
            "我在同一回合继续攻击{n}，为什么还要留意迟缓的增伤？",
            "同一玩家回合后续攻击造成更高伤害，可以与{n}哪项已知状态联系起来？",
            "我把同一回合打向{n}的每次攻击都按相同迟缓影响处理，会漏看什么变化？",
        ),
    ),
    (
        "另有沉睡后接斩击",
        (
            "{n}的开场沉睡与另一个沉睡状态，后续行动有什么区别？",
            "看到{n}名为沉睡的状态，为什么不能一律按出生沉睡理解？",
            "{n}另一个沉睡状态结束后会接哪种攻击？",
            "我按{n}的出生睡眠流程理解另一沉睡状态，哪里需要区分？",
            "沉睡后直接接斩击，可以对应{n}哪一类已声明状态？",
            "我想核对{n}所有沉睡状态的后继，为什么不能只参考开场那一种？",
        ),
    ),
    (
        "第几次加大力度",
        (
            "预判{n}的加大力度，为什么还要知道它已经用过几次？",
            "同样叫加大力度，{n}早先使用与之后再用，数值为什么不能一概而论？",
            "判断{n}加大力度的收益时，除了动作名称还缺哪项历史信息？",
            "我只记得{n}当前意图是加大力度，为什么还不能确定这次增益？",
            "想解释{n}这次的增益与凋萎数值，应回查什么使用历史？",
            "我要估计{n}下一次加大力度，应该怎样结合之前的使用次数？",
        ),
    ),
    (
        "消退单段攻击",
        (
            "{n}的消退与眼部激光各有什么效果？",
            "比较{n}的消退和眼部激光，攻击段数与格挡有什么区别？",
            "{n}使用消退会拿到多少格挡，眼部激光又打几次？",
            "我看见{n}准备消退，需要同时注意哪两类效果？",
            "33点格挡与两段攻击在{n}的这两招中各对应哪招？",
            "对付{n}时，为什么不能把消退与眼部激光当成相同的攻击处理？",
        ),
    ),
    (
        "加大力度把已有",
        (
            "{n}的加大力度怎样处理已有和新生成的凋萎？",
            "{n}在进阶0—8和9—10使用加大力度，生成张数有什么区别？",
            "{n}强化已有凋萎与生成新凋萎，谁先结算？",
            "我手里的凋萎已经存在，{n}再次加大力度时会怎样变化？",
            "{n}生成1张或2张新凋萎的分界对应哪些进阶？",
            "我要处理{n}一次加大力度，已有凋萎和新增凋萎应分成哪两步看？",
        ),
    ),
    (
        "首次加力量分别",
        (
            "{n}第一次加大力度给予多少力量，后续每次怎样增长？",
            "{n}的首次力量收益与后来重复使用的收益有什么区别？",
            "{n}两种进阶区间的首次力量收益分别是什么？",
            "{n}已经用过加大力度，再次使用时力量收益遵循什么规律？",
            "3点和4点在{n}这条成长规则里指的是哪一次收益？",
            "我想跟踪{n}重复加大力度的成长，应该怎样从首次收益往后理解？",
        ),
    ),
    (
        "每打出6张牌",
        (
            "面对{n}，凋萎存在会怎样响应玩家累计出牌？",
            "{n}这里的6张牌是触发间隔，还是一次生成的张数？",
            "玩家打牌达到凋萎的计数要求时，新牌会到哪里？",
            "我在{n}战斗中连续出牌，凋萎的额外生成需要注意什么计数？",
            "每打出6张牌向手牌生成凋萎，对应{n}哪项关联效果？",
            "我只盯着{n}的招式却连续打牌，会漏看凋萎的什么机制？",
        ),
    ),
    (
        "复活后可从启动",
        (
            "{n}正常开场与复活后的起手有什么区别？",
            "{n}的启动和上勾锤击，分别出现在怎样的开场配置？",
            "{n}复活后可能先做什么？",
            "我刚击杀过{n}又看到新个体，首招为什么不能沿用通常开场？",
            "看到{n}从启动开始，可能对应哪种已给出的情形？",
            "第一次遇到{n}与处理其复活体，起手预判怎样区分？",
        ),
    ),
    (
        "不受干扰时第一回合",
        (
            "不受干扰的{n}前三轮会怎样从沉睡进入攻击？",
            "{n}第一回合、第二回合与之后的动作有什么区别？",
            "不受干扰时，{n}在苏醒后会怎样行动？",
            "我从开战起不干扰{n}，该怎样预判它的沉睡、苏醒与斩击？",
            "沉睡、苏醒、持续斩击在{n}正常开场中怎样对应回合？",
            "{n}还没有受到干扰，我什么时候应开始准备应对斩击？",
        ),
    ),
    (
        "苏醒增加10点",
        (
            "{n}的苏醒会怎样影响之后的斩击？",
            "{n}苏醒带来的力量与斩击的基础伤害，计算时怎样区分？",
            "{n}苏醒获得多少力量，斩击又是几段攻击？",
            "我看见{n}完成苏醒，之后估计斩击为什么不能只看基础值？",
            "10点力量在{n}的这组动作中来自哪一步？",
            "我要预估{n}醒来后的斩击，需要把哪份增益加进单段攻击？",
        ),
    ),
    (
        "领地意识使自身",
        (
            "{n}的领地意识在哪个回合末增加力量？",
            "{n}第一招飞扑与第二招啄击，已有力量为什么不同？",
            "{n}结束每次敌方回合时，领地意识增加多少力量？",
            "我让{n}完成开场飞扑，下一次啄击为什么已经有力量加成？",
            "{n}第二次行动已有1点力量，这份成长来自什么触发？",
            "与{n}交手时，怎样把领地意识的回合末成长算进下一次行动的状态？",
        ),
    ),
    (
        "玩家回合结束不触发",
        (
            "结束玩家回合会触发{n}的领地意识吗？",
            "玩家回合结束与敌方回合结束，对{n}领地意识的触发有何区别？",
            "{n}的领地意识应跳过哪一方的回合结束？",
            "我刚按结束回合，为什么不能把玩家回合末本身算作{n}领地意识的一次触发？",
            "核对{n}领地意识的触发次数时，哪一方的回合末不计入？",
            "我把每个玩家回合末也算进{n}的领地意识成长，会错在哪里？",
        ),
    ),
    (
        "拥有该能力时，受到穿透",
        (
            "{n}处于横冲直撞阶段时，怎样的受伤事件会打断意图？",
            "{n}在进阶0—8与9—10切阶段的生命阈值各是多少？",
            "{n}触发横冲直撞的低血量转阶段后，会移除哪些状态、接什么行动？",
            "我让{n}实际损失生命并降到能力阈值内，接下来应怎样预判眩晕与循环？",
            "{n}先眩晕再进入野兽咆哮等招式，可能由什么已知受伤条件触发？",
            "我准备打断{n}的横冲直撞，需要同时确认能力、穿透伤害与剩余生命满足什么？",
        ),
    ),
    (
        "仅设置生命到阈值",
        (
            "{n}只到达横冲直撞的生命阈值，就会自动切阶段吗？",
            "仅有低血量与实际发生伤害事件，对{n}转阶段有什么区别？",
            "{n}的生命读数到达阈值时，还缺哪种事件才能触发这条规则？",
            "我只把{n}生命改到阈值，却没造成实际伤害，为什么它不换阶段？",
            "{n}没有因阈值内的生命读数转阶段，应检查是否缺了什么触发事件？",
            "我想通过低血量打断{n}，为什么不能把生命条件本身当成完整触发？",
        ),
    ),
    (
        "横冲直撞和碾碎先",
        (
            "{n}的横冲直撞、碾碎与野兽咆哮各有什么作用？",
            "{n}先攻击再增加力量，意味着力量增长与当前这次攻击是什么先后关系？",
            "{n}的野兽咆哮给玩家什么状态，踩踏与碾碎又各是几段？",
            "我在处理{n}的横冲直撞时，应该先看攻击还是先把新力量加进去？",
            "{n}哪两招是在攻击之后增加力量，哪一招负责给玩家耳鸣？",
            "我把{n}碾碎新加的力量提前算进同次攻击，错在什么结算顺序？",
        ),
    ),
    (
        "蓄能和两次重复",
        (
            "{n}的蓄能、重复轰击与排出各有什么效果？",
            "{n}的重复轰击与排出，攻击段数有什么区别？",
            "{n}哪些行动会增加力量，力量怎样用于各段攻击？",
            "我看见{n}准备排出，为什么应按两段分别应用已有力量？",
            "在{n}这套动作中，单段与两段攻击分别对应哪些招式？",
            "我在追踪{n}力量成长，哪些行动结束时都需要更新力量？",
        ),
    ),
    (
        "排除暂不可选",
        (
            "{n}有些行动暂时不能选时，随机概率应怎样重算？",
            "{n}的原始权重与过滤不可选行动后的实际概率，怎样区分？",
            "判断{n}下一招时，为什么不能把不能用的分支也留在概率分母里？",
            "{n}上一次行动让某些分支受限，我该怎样调整后续概率？",
            "{n}的分支概率发生重分配时，应先确认哪组行动仍然合法？",
            "我想估计{n}后续随机行动，暂不可选的分支应怎样处理？",
        ),
    ),
    (
        "若所有行动都暂",
        (
            "{n}随机表里全部行动暂不可选时，会怎样兜底？",
            "{n}通常的连续或冷却限制，与全部分支受限时的兜底有什么区别？",
            "为什么{n}随机表的第一项偶尔仍会连续出现或提前重现？",
            "我看到{n}似乎突破连续限制，什么已知边界可以解释这种现象？",
            "{n}重现随机表第一项的一种已知原因是什么？",
            "我把{n}的通常限制当成绝对禁止，会漏看哪条兜底规则？",
        ),
    ),
    (
        "蜂房低于3层",
        (
            "{n}的喷射信息素怎样根据蜂房层数改变收益？",
            "{n}蜂房低于3层、达到3层和蜂房缺失时，喷射信息素有什么区别？",
            "{n}什么时候会同时增加蜂房和力量，什么时候只增加力量？",
            "我看到{n}蜂房已到3层，再次喷射信息素应怎样结算？",
            "喷射信息素带来1层蜂房和1点力量，需要{n}原有蜂房满足什么条件？",
            "我看到{n}没有蜂房，为什么不能按低于3层的情况继续补蜂房？",
        ),
    ),
    (
        "人体蜂房在玩家",
        (
            "攻击{n}时，人体蜂房怎样生成晕眩？",
            "攻击被完全格挡与直接击杀{n}，人体蜂房触发有什么区别？",
            "{n}蜂房生成的晕眩去哪个牌堆，张数由什么决定？",
            "我让奥斯提攻击{n}，蜂房会怎样响应每次命中？",
            "晕眩被随机插入抽牌堆，可以由攻击{n}时的哪项机制导致？",
            "我攻击{n}却没打穿格挡，为什么仍要留意蜂房？",
        ),
    ),
    (
        "制造一次召唤",
        (
            "{n}的制造与制造打击分别召唤什么？",
            "{n}的制造和制造打击，攻击与防御机器人数量有什么区别？",
            "{n}哪招同时生成防御机器人和攻击机器人？",
            "我看见{n}准备制造打击，该预期哪类援军？",
            "一次各来一只攻击与防御机器人，对应{n}哪项召唤行动？",
            "我在区分{n}两种制造动作，应该按哪些召唤种类来判断？",
        ),
    ),
    (
        "攻击机器人从",
        (
            "{n}的攻击与防御机器人分别从哪些种类中选择？",
            "电击、戳刺与守护、噪音机器人，在{n}召唤池里怎样分组？",
            "{n}连续召唤同类机器人时，怎样限制与上次的重复？",
            "{n}刚召过一种攻击机器人，下一次同类召唤该注意什么排除？",
            "想解释{n}召出的机器人种类，应回查哪类召唤池和上一选择？",
            "我想预判{n}援军，为什么不能每次都把上次选中的同种机器人照搬回来？",
        ),
    ),
    (
        "之后在易伤孢子",
        (
            "{n}开场后怎样在三种行动中选合法分支？",
            "{n}易伤孢子、脆弱孢子与猛砸，各自冷却几次选招？",
            "{n}后续选招通常怎样限制连续重复？",
            "我想预测{n}下一招，该怎样同时检查冷却和可选集合？",
            "3次、2次和0次的冷却，在{n}这里分别对应哪招？",
            "我不能只按三招等权就固定写成各三分之一，还需要考虑{n}哪些限制？",
        ),
    ),
    (
        "冷却和上次行动",
        (
            "{n}的选招集合会受哪些历史条件影响？",
            "{n}正常过滤分支与三个有效权重全为零时，处理有什么区别？",
            "{n}所有有效权重都为零，会回退到哪一招？",
            "我看到{n}在冷却限制下仍用了易伤孢子，哪条兜底能解释？",
            "{n}回退易伤孢子的已知边界条件是什么？",
            "我在检查{n}疑似违反冷却的动作，为什么要先确认三个有效权重？",
        ),
    ),
    (
        "易伤孢子也存在",
        (
            "{n}的易伤孢子有怎样的连续重复例外？",
            "{n}通常不连续用易伤孢子，与少见兜底情况该怎样区分？",
            "为什么不能把{n}的易伤孢子连续重复视为绝不可能？",
            "我刚看见{n}连续用易伤孢子，这是否一定说明记录错误？请说明已知边界。",
            "观察到{n}罕见连续重复时，哪条关于易伤孢子的例外应被回查？",
            "我把{n}通常不重复的选招约束写成绝对规则，会漏掉什么？",
        ),
    ),
    (
        "因此同样的当前",
        (
            "预测{n}后继行动时，为什么只知道当前意图还不够？",
            "{n}当前意图相同但前几轮历史不同，后继可能有什么区别？",
            "要判断{n}下一招，还应保存哪些行动历史？",
            "两次都看到{n}相同意图，我为什么不能直接断言后面也一样？",
            "{n}出现不同后继的一种已知来源是什么历史差异？",
            "我只截取{n}当前意图做预测，遗漏了哪类信息？",
        ),
    ),
    (
        "易伤孢子施加",
        (
            "{n}的两种孢子与猛砸分别产生什么效果？",
            "{n}的易伤孢子与脆弱孢子，在攻击和状态方面有什么区别？",
            "{n}使用脆弱孢子时，攻击与施加脆弱怎样排序？",
            "我看见{n}准备易伤孢子，应留意哪种减益？",
            "{n}三招中，先攻击再施加脆弱的是哪一招？",
            "我把{n}的两种孢子混在一起，应该怎样按状态与攻击区分？",
        ),
    ),
    (
        "为了女王后检查",
        (
            "{n}完成为了女王后，怎样决定是否接甲虫冲锋？",
            "{n}甲虫冲锋的生命条件是严格小于还是可以等于整数半血线？",
            "{n}触发甲虫冲锋需要怎样的本场使用历史，之后回哪招？",
            "{n}正在为了女王，我想预判下一步，需要同时检查生命和什么记录？",
            "为了女王后接甲虫冲锋，已知需要{n}满足哪些前提？",
            "我只看{n}血量够低就预判冲锋，为什么还必须核对本场是否用过？",
        ),
    ),
    (
        "甲虫冲锋整场",
        (
            "{n}的甲虫冲锋一场最多用几次？",
            "{n}甲虫冲锋属于可反复切入，还是一场仅一次的特殊行动？",
            "{n}冲锋用过以后，后续再低血量应怎样理解这次使用限制？",
            "我已经见过{n}的甲虫冲锋，再次压低血量为什么不能照旧预判？",
            "要知道{n}还可不可以冲锋，应该回查本场哪项使用记录？",
            "我把{n}的甲虫冲锋当成每逢低血量都能触发，错在什么次数限制？",
        ),
    ),
    (
        "奇数最大生命",
        (
            "{n}最大生命是奇数时，半血判定怎样取值？",
            "{n}奇数生命上限的条件线，是先做整数除法还是保留小数？",
            "确定{n}的冲锋生命条件时，奇数上限应如何处理？",
            "我面对奇数生命上限的{n}，该按什么除法规则判断条件？",
            "{n}的条件线取整数部分，这来自哪一步生命上限处理？",
            "我用带小数的半血线判断{n}，遗漏了哪条整数判定规则？",
        ),
    ),
    (
        "吐舌攻击并",
        (
            "{n}的吐舌、为了女王及两种攻击各有什么效果？",
            "{n}吐舌的附加减益与为了女王的增益有什么区别？",
            "{n}惩恶一击与甲虫冲锋各是几段攻击？",
            "我看到{n}准备吐舌，除了攻击还应注意什么状态？",
            "{n}哪招负责增加力量，哪招附带脆弱？",
            "我在对照{n}各招作用，应该怎样区分加力量、加脆弱和单段攻击？",
        ),
    ),
    (
        "这次开场攻击也会",
        (
            "{n}开场那次没有名称的单段攻击，只在开场出现吗？",
            "{n}开场那次单段攻击在后续循环里还会出现吗？",
            "{n}循环继续时，已经获得的力量怎样处理？",
            "我又看到{n}用了开场那种单段攻击，为什么不应以为整场重新开局？",
            "想解释{n}后续重现开场那次攻击，应依据什么循环规则？",
            "我以为{n}循环一次就会收回力量，应该怎样修正？",
        ),
    ),
    (
        "吸入每次增加",
        (
            "{n}每次吸入增加多少力量？",
            "{n}的吸入给的是力量，还是直接描述这次攻击伤害？",
            "{n}吸入后哪项属性会增长？",
            "我让{n}完成一次吸入，下一次攻击前应更新什么增益？",
            "7点在{n}吸入的规则里，代表哪一项增量？",
            "我只记了{n}的攻击却忽略吸入，会漏掉哪份力量成长？",
        ),
    ),
    (
        "两种酸液黏球都是",
        (
            "{n}两种酸液黏球的段数和基础伤害有什么关系？",
            "{n}开场那次攻击与酸液黏球，基础伤害相同还是不同？",
            "已有力量怎样作用于{n}这两种酸液黏球？",
            "我看到{n}准备另一种酸液黏球，能否仍按单段、相同基础值来理解？请说明。",
            "{n}的两种酸液黏球都受哪项已有增益影响？",
            "我把{n}的两种酸液黏球当成不同段数的攻击，应怎样纠正？",
        ),
    ),
    (
        "守护把15点",
        (
            "{n}的守护把格挡给哪些目标？",
            "场上有组装师与没有组装师时，{n}守护的效果有什么区别？",
            "{n}每次守护给存活组装师多少格挡？",
            "我看见{n}守护，但场上没有组装师，为什么不能把这份格挡算给它自己？",
            "所有存活组装师得到15点格挡，可以对应{n}哪项行动？",
            "我想判断{n}守护的收益，应先核对哪些存活目标？",
        ),
    ),
    (
        "未被打醒时连续",
        (
            "{n}不被打醒时，会沉睡几次才开始斩击？",
            "{n}前三次敌方行动与第四次行动有什么区别？",
            "一直没有被打醒的{n}，首次斩击在第几次行动？",
            "我从开战起没打醒{n}，什么时候必须开始准备它的第一轮斩击？",
            "{n}第四次敌方行动才斩击，对应什么受干扰前提？",
            "我在{n}的沉睡阶段空过，应该怎样数到它的首次攻击？",
        ),
    ),
    (
        "沉睡中实际生命",
        (
            "{n}沉睡时受到穿透格挡的伤害，会怎样苏醒？",
            "实际扣血与完全格挡的攻击，对{n}睡眠的影响有什么区别？",
            "{n}提前被打醒会移除哪些状态，随后按什么顺序行动？",
            "我已经打掉{n}生命，为什么下一次先是苏醒空过而非直接斩击？",
            "{n}失去沉睡和覆甲、改为苏醒，一种已知触发是什么？",
            "我没打穿{n}格挡，为什么不能据此认为已经把它打醒？",
        ),
    ),
    (
        "开膛破肚攻击两次",
        (
            "{n}的开膛破肚、第二种斩击与灵魂汲取各有什么效果？",
            "{n}开膛破肚的两段攻击与第二种斩击的格挡，怎样区分？",
            "{n}的灵魂汲取会怎样分别改变玩家和自己的力量？",
            "我看见{n}准备带格挡的第二种斩击，该注意哪项防御收益？",
            "玩家失去力量而{n}增加力量，可能由哪项行动造成？",
            "我只按斩击攻击理解{n}后续，为什么还要分清开膛破肚与灵魂汲取？",
        ),
    ),
    (
        "黏糊射击将2张",
        (
            "{n}的黏糊射击与团块射击分别有什么作用？",
            "{n}的加黏液动作与单次攻击分别是哪招？",
            "{n}黏糊射击会把几张黏液放到哪里？",
            "我看到{n}准备团块射击，这招应按几次攻击处理？",
            "两张黏液进入弃牌堆，对应{n}哪项行动？",
            "我在区分{n}的两招，应该怎样分别处理牌堆变化与攻击？",
        ),
    ),
    (
        "冲撞为单次攻击",
        (
            "{n}的冲撞每次有几段攻击？",
            "{n}冲撞的单次攻击，指段数还是伤害点数？",
            "{n}使用一次冲撞会连续打几次？",
            "我看到{n}准备冲撞，应该按几段来处理格挡？",
            "单次攻击这个描述，在{n}冲撞这里对应哪项攻击属性？",
            "我把{n}冲撞的一次攻击当成一点伤害，应怎样改正？",
        ),
    ),
    (
        "黏液将1张",
        (
            "{n}的黏液行动把牌放到哪里？",
            "{n}的黏液给的是手牌，还是向弃牌堆加入状态牌？",
            "{n}每次黏液行动加入多少张黏液？",
            "我看见{n}完成黏液，应该到哪个牌堆核对新增牌？",
            "一张黏液进入弃牌堆，对应{n}哪项行为？",
            "我误以为{n}的黏液直接进入手牌，应该怎样纠正？",
        ),
    ),
    (
        "喷火器先造成",
        (
            "{n}的喷火器怎样安排攻击和灼伤？",
            "{n}喷火器的单段攻击与生成灼伤，谁先结算？",
            "{n}喷火器把几张灼伤放到哪个牌堆？",
            "我刚结算{n}喷火器的攻击，接下来手牌会发生什么变化？",
            "四张灼伤进入手牌，可以对应{n}哪项招式？",
            "我把{n}喷火器只当成一次攻击，会漏掉哪项手牌变化？",
        ),
    ),
    (
        "举起蓄力获得",
        (
            "{n}的举起蓄力提供哪两类收益？",
            "{n}举起蓄力的格挡和力量，分别作用于哪类数值？",
            "{n}举起蓄力会怎样改变防御和之后的攻击状态？",
            "我让{n}完成举起蓄力，应该同时更新哪些属性？",
            "同时获得格挡并增加力量，对应{n}哪项动作？",
            "我只注意到{n}举起蓄力的格挡，遗漏了什么进攻增益？",
        ),
    ),
    (
        "灼伤的回合末",
        (
            "{n}带来的灼伤损血与招式攻击伤害是什么关系？",
            "{n}的攻击当场损血与灼伤回合末损血，为什么应分开结算？",
            "计算{n}招式攻击本身时，灼伤的回合末损血应怎样处理？",
            "我统计{n}一次攻击的伤害，为什么不能把后来灼伤扣的生命一起算进去？",
            "本次攻击之外的回合末损血，可能来自{n}加入的哪种牌？",
            "我把{n}攻击与灼伤混成一笔生命损失，应该怎样分开？",
        ),
    ),
    (
        "切割同时攻击",
        (
            "{n}的切割与哈气分别提供什么效果？",
            "{n}切割的格挡和哈气的力量，在不同进阶怎样变化？",
            "{n}进阶0—7与8—10的切割格挡各是多少？哈气力量的分界又是什么？",
            "我看见{n}准备切割，为什么不能只处理它的攻击？",
            "5或6点格挡与2或3点力量，在{n}这里分别来自哪招？",
            "我在对照{n}进阶数值时，为什么要把切割和哈气的分界分别核对？",
        ),
    ),
    (
        "寄生物在死亡时",
        (
            "击杀{n}后，寄生物会怎样继续战斗？",
            "{n}寄生物生成的数量会随层数变化吗？玩家回合击杀又影响什么？",
            "{n}死亡固定生成几只扭动虫，新敌人怎样开始行动？",
            "我在玩家回合杀死{n}，接下来为什么还要处理先眩晕的新敌人？",
            "四只先眩晕的扭动虫，可能来自{n}哪种死亡联动？",
            "我把杀死{n}当成战斗立即结束，漏掉了什么召唤和行动流程？",
        ),
    ),
    (
        "缩小给玩家无限",
        (
            "{n}施加的缩小能持续多久？",
            "{n}反复施加缩小与施加者死亡时，状态分别怎样处理？",
            "{n}的缩小重复获得会怎样叠加？",
            "我已中了{n}的缩小，再次被施加时该怎样理解层数？",
            "要移除{n}施加的无限持续缩小，已知哪个死亡事件有效？",
            "我击杀{n}后，之前的缩小应该怎样处理？",
        ),
    ),
    (
        "缩小使有加成",
        (
            "{n}施加的缩小怎样修正有加成的攻击伤害？",
            "{n}缩小的伤害倍率与大啃、践踏的攻击段数，分别是什么？",
            "受{n}缩小影响时，适用的攻击伤害乘以多少？",
            "我带着{n}施加的缩小准备攻击，该怎样理解0.7这个倍率？",
            "0.7在{n}的缩小规则里，代表哪项伤害修正？",
            "我在处理{n}的大啃与践踏，应该怎样区分单段攻击和缩小倍率？",
        ),
    ),
    (
        "熟睡层数从3",
        (
            "{n}的熟睡从几层开始，哪些事件会减少层数？",
            "{n}敌方回合末自然减层与实际受伤减层，有什么共同作用？",
            "{n}没受伤时，前三次与第四次行动分别是什么？",
            "我一直没打伤{n}，应该怎样跟踪熟睡到开始出击的进程？",
            "{n}从打鼾转为出击，已知与熟睡的哪些递减事件有关？",
            "我只数{n}经过的回合，却忽略它实际受伤，会漏掉什么减层来源？",
        ),
    ),
    (
        "受伤把最后一层",
        (
            "{n}被受伤事件打掉最后一层熟睡后，下一步是什么？",
            "{n}提前醒来的眩晕回合与之后出击，谁先发生？",
            "{n}最后一层熟睡因受伤耗尽，会立即攻击还是先苏醒？",
            "我用攻击打掉{n}最后一层熟睡，为什么这次先看到苏醒眩晕？",
            "{n}先进入苏醒眩晕再出击，一种已知原因是什么？",
            "我把{n}受伤醒来理解成当场直接出击，应该怎样修正顺序？",
        ),
    ),
    (
        "完全格挡的攻击不减少熟睡",
        (
            "攻击完全被格挡时，{n}的熟睡会怎样变化？",
            "实际生命受损与完全格挡，对{n}熟睡减层有什么区别？",
            "想通过攻击减少{n}熟睡，需要注意伤害的哪项实际结果？",
            "我打了{n}却没穿透格挡，为什么熟睡没有少一层？",
            "{n}受击但熟睡未减，一种已知格挡情形是什么？",
            "我把每次命中{n}都算作熟睡减层，错在什么条件？",
        ),
    ),
    (
        "醒来移除覆甲",
        (
            "{n}醒来时覆甲怎样处理？",
            "{n}睡着与醒来时，覆甲的保留有什么区别？",
            "{n}从睡眠中醒来，会失去哪项防御状态？",
            "我看到{n}已经醒来，之前的覆甲还能照旧保留吗？请说明。",
            "覆甲被移除，可以与{n}哪个已知状态转换相联系？",
            "我把{n}睡眠时的覆甲一直保留到醒来后，应怎样纠正？",
        ),
    ),
    (
        "此后每回合出击",
        (
            "{n}醒来后怎样出击并增长力量？",
            "{n}出击的攻击与增加力量，哪个先结算？",
            "{n}醒来后每个回合会怎样行动？",
            "我看到{n}这次出击，还应在攻击后更新什么成长？",
            "{n}每次出击后增加力量，对应怎样的行动顺序？",
            "我把{n}出击新增加的力量提前用于同一次攻击，应该怎样改正？",
        ),
    ),
    (
        "后续戳刺扑击和",
        (
            "{n}开场后的戳刺扑击与黏糊射击怎样随机选择？",
            "{n}两招的基础权重相同，但连续使用限制有什么区别？",
            "{n}通常怎样限制戳刺扑击连续次数，又有什么少见例外？",
            "我看到{n}连续戳刺扑击，为什么不能简单断言下一步必换黏糊射击？",
            "预测{n}连续行动时，哪些已知限制只描述通常情况？",
            "我按两个权重都为1来预测{n}，还需要检查哪些重复限制？",
        ),
    ),
    (
        "两分支均合法时",
        (
            "{n}两个分支都合法时，各有多少概率？",
            "{n}刚用黏糊射击与连续两次戳刺扑击后，后继规则有什么区别？",
            "{n}黏糊射击之后接什么，连续两次戳刺扑击后通常又怎样？",
            "我正在预测{n}下一招，应该怎样把合法性和最近两次行动结合起来？",
            "{n}的各二分之一概率，需要先满足哪项候选条件？",
            "我把{n}所有回合都固定当作各一半，遗漏了哪些历史约束？",
        ),
    ),
    (
        "黏糊射击将1张",
        (
            "{n}的黏糊射击与戳刺扑击分别有什么效果？",
            "{n}的加黏液行动与单次攻击各是哪招？",
            "{n}黏糊射击把几张黏液加入哪里？",
            "我看到{n}准备戳刺扑击，应按几次攻击来处理？",
            "一张黏液进入弃牌堆，可以对应{n}哪项行动？",
            "我在分辨{n}两种意图时，该怎样区分牌堆变化与攻击？",
        ),
    ),
    (
        "初始三只的开场",
        (
            "三只{n}初始登场时，首招怎样错开？",
            "初始三只{n}与后来增援的起手规则有什么区别？",
            "{n}初始组的抓挠、疾病啃咬和尖声嘶吼怎样分配？",
            "我看到一组三只{n}开场意图不同，应该怎样理解这组轮换？",
            "从条件随机选招开始的{n}，对应哪种入场来源？",
            "我把后来加入的{n}按初始三只的起手照搬，错在哪里？",
        ),
    ),
    (
        "每只入场后需等待",
        (
            "{n}入场后要等几个敌方回合，才允许召唤？",
            "{n}刚入场与等待结束后，在召唤资格上有什么区别？",
            "{n}召唤前的等待按哪个阵营回合计数？",
            "一只{n}刚加入战场，为什么不能立即把召唤当作合法候选？",
            "两次敌方回合的等待，在{n}这里限制的是哪项行为？",
            "我想判断新来的{n}能否召唤，应该从哪个入场时点开始数等待？",
        ),
    ),
)


def _legacy_questions(
    name: str, fact: str, rows: list[Record], moves: list[str]
) -> list[tuple[str, str, str, Any, str | None]]:
    """有完整前情的旧题保留前情；增加判断、比较和反向识读。"""
    row = rows[0]
    answer = _clean(row["answer"])
    first = [str(r["question"]) for r in rows[:3]]
    if len(first) != 3:
        raise ValueError(f"未知单条旧题需要专用模板：{fact}")
    result = [
        _v(first[0], answer),
        _v(first[1], answer, "scenario"),
        _v(first[2], answer),
    ]
    stem = first[0].rstrip("？")
    if fact.startswith("turn_") or fact == "next_intent":
        match = re.match(r"(?:第\d+次是|下一次是)?([^。]+)。", answer)
        if not match:
            raise ValueError(answer)
        move = match[1]
        if "单独" not in first[0] and "独自" not in first[0]:
            first = [
                re.sub(rf"(进阶\d+)的{re.escape(name)}", rf"\1、独自登场的{name}", q)
                if re.search(rf"进阶\d+的{re.escape(name)}", q)
                else q.replace(name, f"独自登场的{name}", 1)
                for q in first
            ]
            result[:3] = [
                _v(first[0], answer),
                _v(first[1], answer, "scenario"),
                _v(first[2], answer),
            ]
        a, turn = (
            row.get("ascension", 0),
            row.get(
                "enemy_turn",
                int(fact.rsplit("_", 1)[-1]) if fact.startswith("turn_") else 5,
            ),
        )
        context = (
            f"进阶{a}，{name}单独登场，玩家从开战起一直不出牌、只结束回合，也从未攻击它"
        )
        if fact == "next_intent":
            previous = re.search(
                r"当前是第(\d+)次敌方行动，意图为(.+)；", row["question"]
            )
            if previous:
                context += f"；当前第{previous[1]}次行动正准备{previous[2]}"
        other = next((m for m in moves if m not in {"生命", move}), None)
        comparison = (
            _v(
                f"{context}；第{turn}次敌方行动该按{move}还是{other}准备？",
                move,
                "comparison",
                move,
                "name",
            )
            if other
            else _v(f"{context}；第{turn}次敌方行动会出现攻击吗？", answer, "scenario")
        )
        result.extend(
            [
                _v(
                    f"{context}；第{turn}次敌方行动是{move}吗？",
                    "是",
                    "yes_no",
                    "是",
                    "boolean",
                ),
                _v(
                    f"{context}；第{turn}次敌方行动会产生哪些攻击或状态变化？",
                    answer,
                    "comparison",
                ),
                comparison,
            ]
        )
    elif fact == "hp_ascension":
        edge = re.search(r"进阶(\d+)升到进阶(\d+)", first[0])
        ranges = re.findall(r"为(\d+)—(\d+)", answer)
        assert edge and len(ranges) == 2, answer
        old, new = edge.groups()
        low0, high0 = ranges[0]
        low1, high1 = ranges[1]
        result.extend(
            [
                _v(
                    f"{name}的开场生命区间分别为{low0}—{high0}与{low1}—{high1}，各对应哪些进阶组？",
                    answer,
                    "reverse",
                ),
                _v(
                    f"进阶{new}的{name}正常开场时，可以只有{int(low1) - 1}点生命吗？",
                    f"不可以。进阶{new}开场最低为{low1}点。",
                    "yes_no",
                ),
                _v(
                    f"我从进阶{old}提高到{new}，再遇到{name}时，该怎样重新核对开场生命上下限？",
                    answer,
                    "scenario",
                ),
            ]
        )
    elif fact.startswith("special_"):
        if name == "仪式兽":
            first = [q.replace(name, f"进阶0的{name}", 1) for q in first]
            result[:3] = [
                _v(first[0], answer),
                _v(first[1], answer, "scenario"),
                _v(first[2], answer),
            ]
            stem = first[0].rstrip("？")
        # 原题的完整前提不删改，后续问题只询问同一已测情境。
        setup = re.sub(
            r"(?:会如何变招|接下来是哪招|睡眠状态如何变化|战斗会立即结束吗|接下来立刻出击吗|首回合各做什么)$",
            "",
            stem,
        ).rstrip("，。；")
        result.extend(
            [
                _v(
                    f"{setup}；这个情况下，原有意图或战斗状态怎样变化？",
                    answer,
                    "scenario",
                ),
                _v(
                    f"{setup}；应把触发前的情况与接下来的结果怎样区分？",
                    answer,
                    "comparison",
                ),
                _v(f"{setup}；接下来必须处理的行动或状态是什么？", answer, "scenario"),
            ]
        )
    elif fact in {"opener", "random_branches", "random_next_given_history"}:
        result.extend(
            [
                _v(
                    f"{stem}？判断时，哪些已有信息足够，哪些条件还不能省略？",
                    answer,
                    "comparison",
                ),
                _v(f"{stem}？我应该怎样预判这个开局或后续行动？", answer, "scenario"),
                _v(
                    f"{stem}？这里的行动是固定衔接，还是还需要随机选招？",
                    answer,
                    "comparison",
                ),
            ]
        )
    else:
        raise ValueError(f"未识别的原事实，不用通用前缀凑数：{fact}")
    return result


def fix_waterfall_display(entity: Record) -> Record:
    """精准修正两个源动作共用“增压”的文档显示；仅该实体的非Rust正文可变。"""
    result = copy.deepcopy(entity)
    if entity["entity_id"] != "WATERFALL_GIANT":
        return result
    head, fence, rust = entity["document"].partition("```rust")
    head = head.replace("单独登场时先使用增压。", "单独登场时先使用增压（开场）。")
    head = head.replace("增压之后践踏。", "增压（开场）和增压（循环）之后都使用践踏。")
    head = head.replace("压力炮之后增压。", "压力炮之后使用增压（循环）。")
    lines = []
    for line in head.splitlines(keepends=True):
        if line.startswith("| 增压 |"):
            # 源记录中 PRESSURE_UP 有攻击；PRESSURIZE 只增加蒸汽喷发。
            label = "增压（循环）" if re.search(r"\d+×\d+", line) else "增压（开场）"
            line = line.replace("| 增压 |", "| " + label + " |", 1)
        lines.append(line)
    result["document"] = "".join(lines) + fence + rust
    return result


def _legacy_claims(entity: Record, claim: str) -> list[str]:
    """兼容旧样例措辞；已知旧矛盾只依据同记录的生产源码纠正。"""
    ident = entity["entity_id"]
    if ident == "BYRDONIS" and claim.startswith("飞扑是一段攻击"):
        return [
            claim.replace("飞扑是一段攻击", "飞扑攻击1次").replace(
                "啄击是三段攻击", "啄击攻击3次"
            )
        ]
    if ident == "FROG_KNIGHT" and claim.startswith("甲虫冲锋本场最多"):
        return ["甲虫冲锋整场最多一次。", "奇数最大生命也按整数除法判定。"]
    if ident == "PHROG_PARASITE" and claim.startswith("入场寄生在死亡时"):
        return [part.rstrip("。") + "。" for part in claim.split("；")]
    if ident == "ENTOMANCER":
        if claim.startswith("私人蜂巢使来自卡牌") and "弃牌堆" in claim:
            witnesses = [
                r
                for r in entity["evidence"]
                if "entomancer_personal_hive_after_damage" in r.get("code", "")
                and "PileKind::Draw" in r.get("code", "")
            ]
            if not witnesses:
                raise ValueError("旧蜂房去向矛盾需要同记录的抽牌堆源码依据")
            return [
                "人体蜂房在玩家或奥斯提的可加成攻击每次命中后，把等于蜂房层数的晕眩随机插入玩家抽牌堆；完全格挡也触发，击杀时不再触发。"
            ]
        if claim.startswith(("蜂巢低于3层", "私人蜂巢少于3层", "蜂群术士的信息素吐息")):
            return [
                "蜂房低于3层时喷射信息素增加1层蜂房和1点力量；蜂房已到3层或缺失时增加2点力量，不增加蜂房。"
            ]
    return [claim]


def rewrite_entity(entity: Record) -> Record:
    """返回深拷贝；仅替换 qa，每个条件实例恰好六问。"""
    result = copy.deepcopy(entity)
    rows = entity.get("qa_basis", entity.get("qa", []))
    if rows and all("natural_basis" in row for row in rows):
        return result
    rewritten = []
    table_rows = _table(entity.get("document", ""))
    for fact, indices in _groups(rows):
        row = rows[indices[0]]
        recognized = {
            "transitions",
            "effects",
            "next_intent",
            "hp_ascension",
            "opener",
            "random_branches",
            "random_next_given_history",
            "second_revival_hp",
        }
        original_fact = next(
            (
                f
                for f in _declared_ids(row)
                if f in recognized
                or f.startswith(
                    ("initial_hp_", "attack_base_", "calculation_", "turn_", "special_")
                )
            ),
            fact,
        )
        if original_fact in {"transitions", "effects"}:
            topic = "行动"
            lines = str(row["answer"]).splitlines()
            part = 0
            position = 0
            while position < len(lines):
                line = lines[position]
                position += 1
                # 效果的旧数字串缺少分隔，改读同一记录的已验证数值表。
                if original_fact == "effects" and re.match(r"[^：]+：进阶", line):
                    continue
                # 条件回退不能脱离它的前置条件；不拆开条件树。
                if line.startswith("以上条件均不满足") and part == 0:
                    raise ValueError("条件回退缺少前文")
                if line.startswith("如果"):
                    while position < len(lines) and lines[position].startswith(
                        ("如果", "以上条件")
                    ):
                        line += "\n" + lines[position]
                        position += 1
                for claim in (
                    [line]
                    if "\n" in line or line.strip() in _power_questions()
                    else [s + "。" for s in line.split("。") if s]
                ):
                    if not claim.strip():
                        continue
                    for canonical in _legacy_claims(entity, claim):
                        topic = _topic(canonical, topic)
                        block = _emit(
                            entity,
                            rows,
                            indices,
                            f"{fact}.rule_{part}",
                            _rule_questions(
                                entity["name"],
                                canonical,
                                topic,
                                [r[0] for r in table_rows],
                            ),
                            claim=canonical,
                        )
                        if canonical != claim:
                            for item in block:
                                item["natural_basis"]["legacy_claims"] = [claim]
                                item["natural_basis"]["normalization"] = (
                                    "旧名/等值措辞归一；蜂房去向以同记录生产源码的Draw为准，不改数字或证据"
                                )
                                if "弃牌堆" in claim and "抽牌堆" in canonical:
                                    item["natural_basis"]["support"] = "source"
                                    item["natural_basis"][
                                        "correction_source_indices"
                                    ] = [
                                        j
                                        for j, r in enumerate(entity["evidence"])
                                        if "entomancer_personal_hive_after_damage"
                                        in r.get("code", "")
                                        and "PileKind::Draw" in r.get("code", "")
                                    ]
                        if (
                            entity["entity_id"] == "ENTOMANCER"
                            and "攻击7次" in canonical
                        ):
                            for item in block:
                                item["ascension"] = 0
                        rewritten.extend(block)
                        part += 1
            if original_fact == "effects":
                if not table_rows and any("：进阶" in line for line in lines):
                    raise ValueError("旧数值文本需要同记录的数值表才能无歧义自然化")
                for move, a, cell, line_no, col in table_rows:
                    display = move
                    context: Record = {}
                    if entity["entity_id"] == "WATERFALL_GIANT" and move == "增压":
                        attacking = bool(re.search(r"\d+×\d+", cell))
                        state = "PRESSURE_UP" if attacking else "PRESSURIZE"
                        display = "压力炮之后的增压" if attacking else "开场的增压"
                        witnesses = [
                            j
                            for j, evidence in enumerate(entity.get("evidence", []))
                            if any(
                                action.get("before", {}).get("subject", {}).get("move")
                                == state
                                for action in evidence.get("clean_actions", [])
                            )
                        ]
                        if not witnesses:
                            raise ValueError("两个增压需要原有阶段证据来消歧")
                        context = {
                            "state": state,
                            "phase_evidence_indices": witnesses,
                            "display": display,
                        }
                    rewritten.extend(
                        _emit(
                            entity,
                            rows,
                            indices,
                            f"{fact}.table_{line_no}_{col}",
                            _table_questions(entity["name"], display, a, cell),
                            table={
                                "line": line_no,
                                "column": col,
                                "move": move,
                                "ascension_group": a,
                                "cell": cell,
                                **context,
                            },
                        )
                    )
        elif _number(row.get("answer_value")):
            rewritten.extend(
                _emit(
                    entity,
                    rows,
                    indices,
                    fact,
                    _scalar(entity["name"], original_fact, row),
                )
            )
        else:
            rewritten.extend(
                _emit(
                    entity,
                    rows,
                    indices,
                    fact,
                    _legacy_questions(
                        entity["name"],
                        original_fact,
                        [rows[i] for i in indices],
                        [r[0] for r in table_rows],
                    ),
                )
            )
    # 同一句机制可能同时来自 transitions 和 effects；同条件才归并，引用取并集。
    claims: dict[tuple[str, str], list[Record]] = {}
    merged: list[Record] = []
    for start in range(0, len(rewritten), 6):
        block = rewritten[start : start + 6]
        basis = block[0]["natural_basis"]
        params = {
            k: block[0][k]
            for k in (
                "parameters",
                "scalar_evidence",
                "ascension",
                "enemy_turn",
                "seed",
            )
            if k in block[0]
        }
        key = (
            basis.get("claim", ""),
            json.dumps(params, sort_keys=True, ensure_ascii=False),
        )
        if key[0] and key in claims:
            for target in claims[key]:
                old = target["natural_basis"]
                old["original_qa_indices"] = sorted(
                    set(old["original_qa_indices"] + basis["original_qa_indices"])
                )
                old["original_fact_ids"] = sorted(
                    set(old["original_fact_ids"] + basis["original_fact_ids"])
                )
                old["original_qa_metadata"].extend(
                    copy.deepcopy(basis["original_qa_metadata"])
                )
        else:
            merged.extend(block)
            if key[0]:
                claims[key] = block
    result["qa"] = merged
    return result
