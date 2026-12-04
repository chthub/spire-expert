"""只改写已验证事件记录的问答；不读数据库、不启动引擎、不重新生成事实。

选项、出现条件、规则片段及每个带参数的执行实例分别分组。概览题只是这些
事实的汇总，选择题也归回其正确选项，不另冒充新的机制事实。每组固定六问。
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

Record = dict[str, Any]
STYLES = {"direct", "reverse", "comparison", "yes_no", "scenario"}
OUTPUT_KEYS = {
    "question",
    "answer",
    "answer_value",
    "options",
    "short_answer",
    "answer_kind",
    "fact_id",
    "question_style",
}
METRICS = {"当前生命": "hp", "生命上限": "max_hp", "金币": "gold", "牌组张数": "deck"}


@dataclass
class Fact:
    fact_id: str
    kind: str
    answer: str
    label: str = ""
    rows: list[int] = field(default_factory=list)
    choice_row: int | None = None
    metric: str = ""
    parent_label: str = ""


def _plain(text: str) -> str:
    text = text.strip().replace("选中后获得", "获得")
    return re.sub(r"\s+", "", text).strip("。；， ")


def _label(row: Record) -> str:
    match = re.search(r"[“「]([^”」]+)[”」]", row["question"])
    return match[1] if match else ""


def _numeric(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _scalar(row: Record) -> Any:
    return row.get("answer_value", row.get("short_answer"))


def _is_calc(row: Record) -> bool:
    return _numeric(_scalar(row)) and (
        "evidence_index" in row or "variation_group" in row
    )


def _calc_metric(row: Record) -> str:
    matches = re.findall(r"当前生命|生命上限|金币|牌组张数", row["question"])
    if not matches:
        raise ValueError(f"计算题缺少明确的量：{row['question']}")
    return matches[-1]


def _rule_fragments(answer: str) -> list[str]:
    # 这些原句依赖前文对象，保留在同一片段；其余以句子或独立分号拆开。
    result = []
    answer = answer.replace("拿走地图寻找出口", "寻找出口")
    for sentence in re.split(r"[。\n]+", answer):
        sentence = sentence.strip(" ；，")
        if not sentence or sentence in {"休息", "两个选项均可用"}:
            continue
        parts = [p.strip() for p in sentence.split("；") if p.strip()]
        if any(
            re.match(r"这些|其余|否则|两项|最后|再深入|最后再|每位|不随机|均", p)
            for p in parts[1:]
        ):
            parts = [sentence]
        for part in parts:
            if len(part) < 5:
                continue
            result.append(part + "。")
    return list(dict.fromkeys(result))


def _entry_parts(ident: str, answer: str) -> list[tuple[str, str]]:
    first, _, tail = answer.partition("。")
    result = [("eligibility", first + "。")]
    markers = {
        "COLOSSAL_FLOWER": "各页面",  # 术语扫描：非名称
        "ENDLESS_CONVEYOR": "拿取时",  # 术语扫描：非名称
        "LUMINOUS_CHOIR": "进贡须",  # 术语扫描：非名称
        "SAPPHIRE_SEED": "吃掉只能",  # 术语扫描：非名称
        "SELF_HELP_BOOK": "各阅读选项",  # 术语扫描：非名称
        "SPIRIT_GRAFTER": "拒绝的升级",  # 术语扫描：非名称
        "STONE_OF_ALL_TIME": "推动需要",  # 术语扫描：非名称
        "SYMBIOTE": "靠近需要",  # 术语扫描：非名称
        "TEA_MASTER": "骨茶需",  # 术语扫描：非名称
        "WELLSPRING": "沐浴删除目标",  # 术语扫描：非名称
        "ZEN_WEAVER": "情绪觉察需",  # 术语扫描：非名称
    }
    marker = markers.get(ident)
    if marker and marker in tail:
        gate, availability = tail.split(marker, 1)
        result.append(("availability", marker + availability.strip()))
    else:
        gate = tail
    gate = re.sub(
        r"^(?:只在[^，；。]*出现|第[一二三]幕[^，；。]*随机事件|第二幕或第三幕)[，；。]*",
        "",
        gate.strip(),
    )
    gate = gate.strip(" ；，。")
    if re.search(
        r"至少|大于|不超过|事件宠物|牌组|当前生命|已通过楼层|持有灯火钥匙", gate
    ):
        result.append(("gate", gate + "。"))
    return result


def _option_parts(ident: str, label: str, answer: str) -> list[tuple[str, str]]:
    if ident != "ENDLESS_CONVEYOR" or label != "拿取当前菜品":
        return [(label, answer)]
    price, body = answer.split("：", 1)
    parts = []
    for clause in re.split(r"[；。]", body):
        if not clause:
            continue
        match = re.match(
            r"(.+?)(增加\d|回复\d|随机升级|变化\d|添加\d|给\d|改为获得\d)", clause
        )
        if not match:
            raise ValueError(f"无法按已写明的菜品拆分：{clause}")
        dish = match[1]
        effect = clause[len(dish) :].removeprefix("改为")
        parts.append(
            (
                dish,
                f"拿取{dish}：{effect}。"
                + (price + "。" if "改为获得" not in clause else ""),
            )
        )
    return parts


def _classification(row: Record, name: str) -> str:
    group = row.get("fact_group")
    question = row["question"]
    if _is_calc(row):
        return "calculation"
    if "options" in row:
        return "choice"
    if (
        group == "overview"
        or question.startswith(("请介绍", "介绍一下"))
        or question
        in {
            f"{name}有哪些选择？",
            f"{name}会提供哪些选择，分别会发生什么？",
            f"遇到{name}时，哪些规则和数值需要记住？",
        }
    ):
        return "overview"
    if group == "eligibility" or any(
        word in question
        for word in ("在哪里会遇到", "的出现条件", "可能在哪些地图", "幕数、地图与资源")
    ):
        return "eligibility"
    if group == "randomness" or any(
        word in question
        for word in (
            "随机结果或多步规则",
            "的选择按什么顺序",
            "随机结果范围",
            "固定数值",
        )
    ):
        return "rule"
    return "option"


def _facts(entity: Record) -> list[Fact]:
    rows = entity["qa"]
    name, ident = entity["name"], entity["entity_id"]
    facts: list[Fact] = []
    index: dict[tuple[Any, ...], Fact] = {}
    summaries = []
    for number, row in enumerate(rows):
        if "answer_value" in row and not (
            _numeric(row["answer_value"])
            or (row["answer_value"] in ("A", "B", "C", "D") and "options" in row)
        ):
            raise ValueError(f"原标量答案不合法：{ident}/{number}")
        kind = _classification(row, name)
        if kind in {"overview", "choice", "rule"}:
            if kind == "overview":
                summaries.append(number)
            continue
        if kind == "eligibility":
            for part_kind, answer in _entry_parts(ident, row["answer"]):
                key = (part_kind, _plain(answer))
                if key not in index:
                    fact = Fact(
                        f"{ident}/{part_kind}/{len([f for f in facts if f.kind == part_kind])}",
                        part_kind,
                        answer,
                    )
                    facts.append(fact)
                    index[key] = fact
                index[key].rows.append(number)
            continue
        if kind == "calculation":
            metric = _calc_metric(row)
            parameters = row.get("parameters", row.get("parameter_values", {}))
            key = (
                kind,
                row.get("fact_group"),
                _label(row),
                row.get("seed"),
                row.get("evidence_index"),
                metric,
                json.dumps(parameters, ensure_ascii=False, sort_keys=True),
            )
            if row.get("evidence_index") is None:
                key += (re.sub(r"^帮我核算这个事件结果：", "", row["question"]),)
            label = _label(row)
            fact_id = f"{ident}/calculation/{len([f for f in facts if f.kind == kind])}"
        else:
            metric, label = "", _label(row)
            if not label:
                raise ValueError(f"选项事实缺少公开选项名：{ident}: {row['question']}")
            for child_label, answer in _option_parts(ident, label, row["answer"]):
                key = (kind, child_label, _plain(answer))
                if key not in index:
                    fact = Fact(
                        f"{ident}/option/{len([f for f in facts if f.kind == kind])}",
                        kind,
                        answer,
                        child_label,
                        parent_label=label if child_label != label else "",
                    )
                    facts.append(fact)
                    index[key] = fact
                index[key].rows.append(number)
            continue
        if key not in index:
            fact = Fact(fact_id, kind, row["answer"].strip(), label, metric=metric)
            facts.append(fact)
            index[key] = fact
        index[key].rows.append(number)
    for number, row in enumerate(rows):
        kind = _classification(row, name)
        if kind == "choice":
            letter = row.get("answer_value", row.get("short_answer"))
            if letter not in ("A", "B", "C", "D"):
                raise ValueError(f"选项题缺少已有正确答案：{ident}")
            correct = row["options"]["ABCD".index(letter)]
            matches = [
                f
                for f in facts
                if f.kind == "option"
                and f.label == _label(row)
                and _plain(f.answer) == _plain(correct)
            ]
            if not matches:
                children = [f for f in facts if f.parent_label == _label(row)]
                if children:
                    for child in children:
                        child.rows.append(number)
                    continue
            if len(matches) != 1:
                raise ValueError(
                    f"无法将已有选择题归回选项事实：{ident}: {row['question']}"
                )
            matches[0].rows.append(number)
            matches[0].choice_row = number
        elif kind == "rule":
            for fragment in _rule_fragments(row["answer"]):
                # 完全相同的选项结果归并，其余数值、顺序、候选和资格保留。
                same = [
                    f
                    for f in facts
                    if f.kind == "option" and _plain(f.answer) == _plain(fragment)
                ]
                if same:
                    same[0].rows.append(number)
                    continue
                key = (kind, _plain(fragment))
                if key not in index:
                    fact = Fact(
                        f"{ident}/rule/{len([f for f in facts if f.kind == kind])}",
                        kind,
                        fragment,
                    )
                    index[key] = fact
                    facts.append(fact)
                index[key].rows.append(number)
    if not facts:
        raise ValueError(f"事件没有可保留的已有事实：{ident}")
    # 概览未新增任何知识，只对各独立事实保留原概览记录的引用。
    for fact in facts:
        fact.rows = sorted(set(fact.rows + summaries))
    return facts


def _metadata(entity: Record, fact: Fact, *, basis: list[Fact] | None = None) -> Record:
    facts = basis or [fact]
    indices = sorted({i for f in facts for i in f.rows})
    originals = entity["qa"]
    primary = next(
        (
            originals[i]
            for i in fact.rows
            if _classification(originals[i], entity["name"])
            not in {"overview", "choice"}
        ),
        originals[fact.rows[0]],
    )
    metadata = {
        key: deepcopy(value) for key, value in primary.items() if key not in OUTPUT_KEYS
    }
    metadata.update(
        {
            "source_option_label": fact.parent_label or fact.label,
            "primary_source_qa_indices": list(fact.rows),
            "source_qa_indices": indices,
            "source_qa_metadata": [
                {
                    "qa_index": i,
                    **{
                        key: deepcopy(value)
                        for key, value in originals[i].items()
                        if key not in OUTPUT_KEYS
                    },
                }
                for i in indices
            ],
            "basis_fact_ids": [f.fact_id for f in facts],
            "fact_kind": fact.kind,
        }
    )
    if fact.kind == "calculation":
        metadata["support_level"] = "engine"
    else:
        default_support = (
            "source"
            if fact.kind in {"eligibility", "gate", "availability", "rule"}
            else "engine_and_source"
        )
        metadata["support_level"] = primary.get("support_level", default_support)
    return metadata


def _emit(
    entity: Record,
    fact: Fact,
    question: str,
    answer: str,
    style: str,
    *,
    short: Any = None,
    answer_kind: str = "",
    basis: list[Fact] | None = None,
    options: list[str] | None = None,
    derivation: str = "",
) -> Record:
    row = {
        **_metadata(entity, fact, basis=basis),
        "question": question,
        "answer": answer,
        "fact_id": fact.fact_id,
        "question_style": style,
    }
    if options is not None:
        row["options"] = deepcopy(options)
    if answer_kind:
        row["short_answer"] = deepcopy(short)
        row["answer_kind"] = answer_kind
    if derivation:
        row["derivation"] = derivation
    return row


def _short_name(value: str) -> bool:
    return len(value) <= 8 and not re.search(
        r"[，。；：、]|之后|以后|深入|取走|取得|继续", value
    )


def _boolean(
    entity: Record,
    fact: Fact,
    question: str,
    yes: bool,
    detail: str,
    style: str = "yes_no",
    *,
    basis: list[Fact] | None = None,
) -> Record:
    reply = "是" if yes else "否"
    return _emit(
        entity,
        fact,
        question,
        reply + "。" + detail,
        style,
        short=reply,
        answer_kind="boolean",
        basis=basis,
    )


def _comparison_fact(fact: Fact, facts: list[Fact]) -> Fact | None:
    alternatives = [
        f for f in facts if f.kind == "option" and f.fact_id != fact.fact_id
    ]
    if not alternatives:
        return None

    # 先比较有共同对象的两个真实选项，避免拿完全不同的资源凑干扰。
    def score(other: Fact) -> int:
        weights = {
            "金币": 1,
            "生命": 2,
            "升级": 3,
            "变化": 3,
            "附魔": 3,
            "药水": 2,
            "牌组": 2,
            "遗物": 2,
            "诅咒": 2,
        }
        return sum(
            weight
            for word, weight in weights.items()
            if word in fact.answer and word in other.answer
        )

    return max(alternatives, key=score)


def _requires_card_reward_choice(effect: str) -> bool:
    """新牌奖励明确要求选N张；候选池的“选”不表示玩家操作。"""
    match = re.search(r"从([^。；]*?)(?:选择|选)\d+张", effect)
    if not match or any(
        pile in match[1] for pile in ("牌组", "手牌", "弃牌堆", "消耗堆")
    ):
        return False
    if re.match(r"(?:牌)?(?:升级|变化|删除|移除|附魔)", effect[match.end() :]):
        return False
    return any(pool in match[1] for pool in ("角色牌", "随机角色", "无色牌", "牌奖励"))


def _direct_random_card_reward(effect: str) -> bool:
    """随机必须修饰新牌获取；随机遗物附带固定诅咒不属于此类。"""
    return bool(
        re.search(
            r"(?:(?:获得|添加|加入)\d+张随机[^。；，]*牌|随机(?:获得|添加|加入)\d+张[^。；，]*牌)",
            effect,
        )
    )


def _adds_card_enchantment(effect: str) -> bool:
    return bool(
        re.search(
            r"(?:给|选择)\d+张[^。；]*牌[^。；]*?(?:添加|施加)\d+层[^。；]*(?:附魔|锋利|灵巧|迅速)",
            effect,
        )
    )


def _removes_cards(effect: str) -> bool:
    match = re.search(r"(?:移除|删除)([^，。；]+)", effect)
    return bool(
        match
        and re.match(r"(?:\d+张|当前展示的牌)", match[1])
        and not re.search(r"牌(?:上|的)", match[1])
    )


def _upgrades_existing_cards(effect: str) -> bool:
    return bool(
        re.search(
            r"牌升级|(?:选择|选)\d+张升级|升级(?:最多)?\d+张[^。；，]*牌|升级全部可升级牌|并升级牌",
            effect,
        )
    )


def _transforms_cards(effect: str) -> bool:
    return bool(
        re.search(r"\d+张[^。；，]*牌变化|变化\d+张[^。；，]*牌|将它变化", effect)
    )


def _option_questions(entity: Record, fact: Fact, facts: list[Fact]) -> list[Record]:
    name, label, effect = entity["name"], fact.label, fact.answer
    if fact.parent_label:
        return _meal_questions(entity, fact, facts)
    effect = effect.replace("选中后获得", "获得")
    ancient = any("先古" in f.answer for f in facts if f.kind == "eligibility")
    relic = re.fullmatch(r"(?:选中后)?获得([^，。；]+)。?", effect)
    if ancient and relic and relic[1] == label:
        return _candidate_questions(entity, fact)
    other = _comparison_fact(fact, facts)
    prefix = f"{name}的“{label}”"
    if _adds_card_enchantment(effect):
        direct = f"{prefix}会给牌加上什么？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我准备在{name}选“{label}”，需要选牌时会对选中的牌做什么？"
    elif _removes_cards(effect):
        direct = f"{prefix}会删几张牌，还会带来什么？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}想用“{label}”精简牌组，最后要承担哪些代价或新增牌？"
    elif _transforms_cards(effect):
        direct = f"{prefix}怎样变化我的牌，代价是什么？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我准备在{name}用“{label}”调整构筑，原有的牌会怎样处理？"
    elif _requires_card_reward_choice(effect):
        direct = f"{prefix}给多少候选牌，又要拿几张？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}选了“{label}”，到选牌这一步该怎样拿牌？"
    elif _direct_random_card_reward(effect):
        direct = f"{prefix}怎样得到随机新牌，还有哪些资源变化？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}选“{label}”以后，新牌和其他资源会怎样结算？"
    elif _upgrades_existing_cards(effect):
        direct = f"{prefix}带来的升级和资源变化怎样结算？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}决定选“{label}”，这次能得到什么升级或回复？"
    elif "金币" in effect:
        direct = f"在{name}选“{label}”，金币收支和其他代价是多少？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我打算在{name}选“{label}”，结算时应预期什么收入或花费？"
    elif "生命" in effect:
        direct = f"{prefix}会怎样改变生命，还能得到什么？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我担心{name}里“{label}”的生存代价，这个选择怎么结算？"
    elif "药水" in effect:
        direct = f"{prefix}需要付出什么，又会带来哪些奖励？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}选了“{label}”，这一步的成本和奖励分别是什么？"
    elif "战斗" in effect:
        direct = f"{prefix}会进入什么战斗，奖励怎样领取？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我打算在{name}选“{label}”，接下来是战斗还是直接领取奖励？"
    elif "牌组" in effect:
        direct = f"{prefix}怎样处理我的牌组，还会带来什么？"
        intent = re.split("[，。；]", effect)[0]
        scenario = f"我在{name}选择“{label}”后，整个牌组会怎样变化？"
    else:
        direct = f"{prefix}会发生什么？"
        intent = effect.rstrip("。")
        scenario = f"我在{name}决定选“{label}”，接下来会得到什么或进入哪一步？"
    result = [_emit(entity, fact, direct, effect, "direct")]
    goal = intent.rstrip("。")
    reverse = f"在{name}，哪个选项可以{goal}？"
    # “失去...”是代价，反向题明确问整项处理，避免把代价说成玩家目标。
    if goal.startswith(("失去", "支付", "先", "从", "给", "选择", "将")):
        reverse = f"{name}里，{goal}这一步属于哪个选择？"
    ordinal = re.search(r"第([123一二三])", label)
    if (
        ordinal
        and sum(
            f.kind == "option" and _plain(f.answer) == _plain(fact.answer)
            for f in facts
        )
        > 1
    ):
        target = (
            f"第{ordinal[1]}瓶药水"
            if "药水" in label
            else f"第{ordinal[1]}组展示的自有遗物"
        )
        reverse = f"想在{name}处理{target}，该点哪一项？"
    result.append(
        _emit(
            entity,
            fact,
            reverse,
            f"选择“{label}”。{effect}",
            "reverse",
            short=label if _short_name(label) else None,
            answer_kind="name" if _short_name(label) else "",
            derivation="选项名与结果的对应关系来自本事实所列原问答。",
        )
    )
    if entity["entity_id"] == "TINKER_TIME" and label in {
        "攻击牌型",
        "技能牌型",
        "能力牌型",
    }:
        pool = re.search(r"从(.+?)中随机提供", effect)
        if pool:
            result[-1] = _emit(
                entity,
                fact,
                f"在{name}，想从{pool[1]}这组效果里挑选，应先选哪种牌型？",
                label + "。",
                "reverse",
                short=label,
                answer_kind="name",
                derivation="原选项结果明确将该牌型与这组附加效果对应。",
            )
    elif entity["entity_id"] == "TINKER_TIME" and (
        mode := re.search(r"(攻击|技能|能力)型疯狂科学", effect)
    ):
        reply = mode[1] + "牌型"
        result[-1] = _emit(
            entity,
            fact,
            f"{name}的“{label}”附加效果对应哪一种疯狂科学牌型？",
            reply + "。",
            "reverse",
            short=reply,
            answer_kind="name",
            derivation="直接读取原卡牌制作结果中已经写明的牌型。",
        )
    elif re.search(rf"将\d+张{re.escape(label)}加入牌组", effect):
        result[-1] = _emit(
            entity,
            fact,
            f"{name}给的{label}最终加入哪里？",
            "加入牌组。",
            "reverse",
            derivation="原选项结果明确写明了该卡牌加入牌组的位置。",
        )
    if other:
        comparison = f"{name}里，“{label}”和“{other.label}”的结果有何不同？"
        compared_answer = f"“{label}”：{effect}“{other.label}”：{other.answer.replace('选中后获得', '获得')}"
        if _plain(effect) == _plain(other.answer):
            compared_answer = f"处理方式相同，各自作用于对应的展示对象。{effect}"
        result.append(
            _emit(
                entity,
                fact,
                comparison,
                compared_answer,
                "comparison",
                basis=[fact, other],
            )
        )
    else:
        result.append(
            _emit(
                entity,
                fact,
                f"{name}选“{label}”后，与此前相比会有哪些变化？",
                effect,
                "comparison",
            )
        )
    # 只问原文明确的一项处理，不把整段答案加“对吗”当新问法。
    if "随机" in effect:
        yes_q = f"{name}选“{label}”后，结果的每一部分都能由我指定吗？"
        yes = False
    elif "免费" in effect:
        yes_q = f"{name}选“{label}”需要付金币吗？"
        yes = False
    elif "已升级" in effect and _requires_card_reward_choice(effect):
        yes_q = f"{name}选“{label}”后，得到的候选牌会是已升级状态吗？"
        yes = True
    elif _upgrades_existing_cards(effect):
        yes_q = f"{name}选“{label}”会升级牌吗？"
        yes = True
    elif _transforms_cards(effect):
        yes_q = f"{name}选“{label}”会变化牌吗？"
        yes = True
    elif _adds_card_enchantment(effect):
        yes_q = f"{name}选“{label}”会给牌附魔吗？"
        yes = True
    elif _removes_cards(effect):
        yes_q = f"{name}选“{label}”会从牌组中移除牌吗？"
        yes = True
    elif "金币" in effect:
        yes_q = f"{name}选“{label}”会改变金币吗？"
        yes = True
    elif "生命" in effect:
        yes_q = f"{name}选“{label}”会改变生命或生命上限吗？"
        yes = True
    elif "结束" in effect:
        yes_q = f"{name}选“{label}”会结束这次会面吗？"
        yes = True
    elif "战斗" in effect:
        yes_q = f"{name}选“{label}”会进入战斗吗？"
        yes = True
    elif "自有遗物" in effect:
        yes_q = f"{name}选“{label}”时，要交出那组展示的自有遗物吗？"
        yes = True
    elif "牌组" in effect:
        yes_q = f"{name}选“{label}”会把牌加入牌组吗？"
        yes = True
    elif "下一页" in effect:
        yes_q = f"{name}选“{label}”会直接进入下一页吗？"
        yes = True
    elif "牌型选择" in effect:
        yes_q = f"{name}选“{label}”后，会让我决定牌型和附加效果吗？"
        yes = True
    elif _requires_card_reward_choice(effect):
        yes_q = f"{name}选“{label}”后，还需要从候选牌中作选择吗？"
        yes = True
    elif reward := re.search(r"获得([^，。；]+)", effect):
        yes_q = f"在{name}选“{label}”，会拿到{reward[1]}吗？"
        yes = True
    else:
        yes_q = ""
        yes = False
    if yes_q:
        result.append(_boolean(entity, fact, yes_q, yes, effect))
    else:
        result.append(
            _emit(
                entity,
                fact,
                f"{name}选“{label}”后，哪些结果需要留意？",
                effect,
                "direct",
            )
        )
    result.append(_emit(entity, fact, scenario, effect, "scenario"))
    if fact.choice_row is not None:
        row = entity["qa"][fact.choice_row]
        letter = _scalar(row)
        result.append(
            _emit(
                entity,
                fact,
                f"在{name}选定“{label}”后，下面哪种结果与这次选择相符？",
                letter + "。" + effect,
                "scenario",
                short=letter,
                answer_kind="choice",
                options=row["options"],
            )
        )
    else:
        result.append(
            _emit(
                entity,
                fact,
                f"{name}中“{label}”这一项的收益和代价分别是什么？",
                effect,
                "direct",
            )
        )
    return result


def _meal_questions(entity: Record, fact: Fact, facts: list[Fact]) -> list[Record]:
    name, dish = entity["name"], fact.label
    benefit = fact.answer.split("：", 1)[1].split("。", 1)[0]
    other = _comparison_fact(fact, facts)
    price_match = re.search(r"通常支付(\d+)金币", fact.answer)
    if price_match:
        fee_question = f"在{name}拿取{dish}，通常需要支付{price_match[1]}金币吗？"
    else:
        fee_question = f"在{name}拿走{dish}，会直接获得金币吗？"
    result = [
        _emit(
            entity,
            fact,
            f"{name}的{dish}有什么效果，通常怎样收费？",
            fact.answer,
            "direct",
        ),
        _emit(
            entity,
            fact,
            f"想在{name}{benefit}，应该拿哪道菜？",
            dish + "。",
            "reverse",
            short=dish,
            answer_kind="name",
            derivation="菜品名称与这项效果直接对应于原拿菜说明中的同一子句。",
        ),
    ]
    if other:
        result.append(
            _emit(
                entity,
                fact,
                f"{name}的{dish}与{other.label}各会带来什么？",
                fact.answer + other.answer,
                "comparison",
                basis=[fact, other],
            )
        )
    else:
        raise ValueError("菜品比较缺少同实体的已有事实")
    result.extend(
        [
            _boolean(entity, fact, fee_question, True, fact.answer),
            _emit(
                entity,
                fact,
                f"我在{name}眼前看到的是{dish}，拿走后该怎样预期资源或牌组的变化？",
                fact.answer,
                "scenario",
            ),
            _emit(
                entity,
                fact,
                f"准备拿取{name}的{dish}时，付出和得到的东西分别是什么？",
                fact.answer,
                "direct",
            ),
        ]
    )
    return result


def _candidate_questions(entity: Record, fact: Fact) -> list[Record]:
    name, relic = entity["name"], fact.label
    effect = f"获得{relic}。"
    return [
        _emit(
            entity,
            fact,
            f"{relic}可能由哪位先古提供？",
            name + "。",
            "reverse",
            short=name,
            answer_kind="name",
            derivation="原选项事实将该遗物列为这位先古可以授予的奖励。",
        ),
        _boolean(
            entity, fact, f"{relic}有可能出现在{name}的候选遗物中吗？", True, effect
        ),
        _boolean(
            entity,
            fact,
            f"我想通过先古会面拿{relic}，找{name}有机会吗？",
            True,
            effect,
            "scenario",
        ),
        _emit(
            entity,
            fact,
            f"{relic}应记入{name}的可选奖励，还是记为这位先古绝不会给的东西？",
            f"应记入可选奖励；选中后会获得{relic}。",
            "comparison",
        ),
        _emit(
            entity,
            fact,
            f"如果{name}这次摆出了{relic}，我选中后拿到哪件遗物？",
            relic + "。",
            "direct",
            short=relic,
            answer_kind="name",
        ),
        _boolean(
            entity,
            fact,
            f"在{name}面前看见{relic}，就等于已经拿到它了吗？",
            False,
            f"还需要选择这项奖励，选中后才会获得{relic}。",
        ),
    ]


def _calc_questions(entity: Record, fact: Fact) -> list[Record]:
    originals = entity["qa"]
    row = next(originals[i] for i in fact.rows if _is_calc(originals[i]))
    evidence_index = row["evidence_index"]
    record = entity["evidence"][evidence_index]
    if record.get("kind") != "engine_execution":
        raise ValueError(f"计算实例缺少原执行记录：{fact.fact_id}")
    before, after = record["before"], record["after"]
    field = METRICS[fact.metric]
    initial = len(before["deck"]) if field == "deck" else before[field]
    value = len(after["deck"]) if field == "deck" else after[field]
    if value != _scalar(row):
        raise ValueError(f"原计算标签与原证据不一致：{fact.fact_id}")
    unit = (
        "张牌"
        if field == "deck"
        else "金币"
        if field == "gold"
        else "点生命上限"
        if field == "max_hp"
        else "点生命"
    )
    name, label = entity["name"], fact.label
    if field == "hp":
        premise = f"当前生命{initial}/{before['max_hp']}"
    else:
        premise = {
            "deck": f"牌组有{initial}张牌",
            "gold": f"身上有{initial}金币",
            "max_hp": f"生命上限为{initial}",
        }[field]
    extra = ""
    if (
        "显示可获得" in row["question"]
        or "可获得" in row["question"]
        and field == "gold"
    ):
        match = re.search(r"(?:显示可获得|可获得)(\d+)金币", row["question"])
        if match:
            extra = f"，选项显示可获得{match[1]}金币"
    if "不会额外改变生命上限" in row["question"]:
        extra += "，本次遗物不会额外改变生命上限"
    condition = premise + extra
    answer = f"结算后是{value}{unit}。"
    forward = {
        "hp": "血条上会剩多少生命",
        "max_hp": "生命上限会变成多少",
        "gold": "手里的金币一共会有多少",
        "deck": "牌组一共会有几张牌",
    }[field]
    ledger = {
        "hp": "重新看血条时，我应看到多少生命",
        "max_hp": "再看角色面板时，最大生命应该是多少",
        "gold": "对照这次收支后，我的钱袋里应剩多少金币",
        "deck": "处理完这次加牌再数一遍，牌组应有几张",
    }[field]
    result = [
        _emit(
            entity,
            fact,
            f"{condition}时，在{name}选择“{label}”，{forward}？",
            answer,
            "direct",
            short=value,
            answer_kind="number",
        ),
        _emit(
            entity,
            fact,
            f"{condition}，在{name}选“{label}”后记录为{value}；这里的{value}是结算后的{fact.metric}，还是本次变化量？",
            f"{value}指结算后的{fact.metric}。",
            "reverse",
            derivation=f"读取原执行记录 after.{field}及原题所问的量；不从截断或回复上限的结果反推不唯一的前态。",
        ),
        _emit(
            entity,
            fact,
            f"{condition}，在{name}用“{label}”后，{fact.metric}仍是{initial}，还是变成{value}？",
            answer,
            "comparison",
            short=value,
            answer_kind="number",
        ),
        _boolean(
            entity,
            fact,
            f"{condition}，选完{name}的“{label}”之后，{fact.metric}还会停在{initial}吗？",
            value == initial,
            answer,
        ),
        _emit(
            entity,
            fact,
            f"我在{name}打算选“{label}”，目前{condition}；这次选完，{forward}？",
            answer,
            "scenario",
            short=value,
            answer_kind="number",
        ),
        _emit(
            entity,
            fact,
            f"{condition}，在{name}选“{label}”以后，{ledger}？",
            answer,
            "scenario",
            short=value,
            answer_kind="number",
        ),
    ]
    for item in result:
        item["calculation_instance"] = {
            "evidence_index": evidence_index,
            "seed": row.get("seed"),
            "metric": field,
            "before": initial,
            "after": value,
        }
        item["source_fixture"] = deepcopy(record.get("fixture", {}))
    return result


def _entry_questions(entity: Record, fact: Fact) -> list[Record]:
    name = entity["name"]
    answer = fact.answer.removeprefix("出现于").removeprefix("出现：")
    answer = answer.strip()
    if "不从随机事件池" in answer:
        return [
            _emit(
                entity,
                fact,
                f"{name}会被普通随机事件池抽出来吗？",
                "不会。" + answer,
                "direct",
                short="否",
                answer_kind="boolean",
            ),
            _emit(
                entity,
                fact,
                f"{name}的出现方式里，普通随机事件池起什么作用？",
                f"{name}不参与普通随机事件池的抽取。",
                "direct",
            ),
            _boolean(
                entity,
                fact,
                f"我在等随机事件刷出{name}，这种等待符合它的出现方式吗？",
                False,
                answer,
                "scenario",
            ),
            _emit(
                entity,
                fact,
                f"{name}属于随机事件池的候选，还是不参与这种抽取？",
                answer,
                "comparison",
            ),
            _boolean(
                entity, fact, f"把{name}列进普通随机事件候选名单，对吗？", False, answer
            ),
            _emit(
                entity,
                fact,
                f"寻找{name}时，能不能靠随机事件池的抽取机制？",
                "不能。" + answer,
                "scenario",
                short="否",
                answer_kind="boolean",
            ),
        ]
    first = re.split(r"[、。；]", answer)[0]
    if first.endswith("开局的先古"):
        first = first.removesuffix("的先古")
    elif first.endswith("幕的先古"):
        first += "会面中"
    if len(first) > 32:
        first = "它允许出现的地图上"
    stages = list(dict.fromkeys(re.findall(r"第[一二三]幕", answer)))
    locations = list(dict.fromkeys(re.findall(r"密林|暗港|巢穴|荣耀", answer)))
    condition_words = bool(
        re.search(
            r"至少|大于|不超过|持有|才能|需要|没有|牌组|金币|生命|药水|附魔", answer
        )
    )
    where_q = (
        f"{name}可能出现在哪些地图？"
        if locations
        else f"{name}会在哪一幕遇到？"
        if stages
        else f"{name}是什么时候能遇到的会面？"
    )
    result = [
        _emit(
            entity,
            fact,
            where_q,
            answer,
            "direct",
            short=locations
            if locations and len(locations) <= 8
            else stages
            if stages
            else None,
            answer_kind="names" if locations or stages else "",
        ),
        _emit(
            entity,
            fact,
            f"想在对局中碰到{name}，地图和前提要怎么安排？",
            answer,
            "scenario",
        ),
        _emit(
            entity,
            fact,
            f"{name}的出现要求只看所在幕吗，还要满足什么？"
            if condition_words
            else f"找{name}时，应该留意哪一幕的会面？",
            answer,
            "comparison" if condition_words else "direct",
        ),
        _boolean(
            entity, fact, f"在{first}遇见{name}，符合它的出现范围吗？", True, answer
        ),
        _emit(
            entity,
            fact,
            f"我想提前为{name}作准备，哪些地点和资源条件不能漏看？"
            if condition_words
            else f"我打算寻找{name}，该在哪一幕的哪些地方留意？",
            answer,
            "scenario",
        ),
        _emit(
            entity,
            fact,
            f"{name}的地点限制和进入条件分别是什么？"
            if condition_words
            else f"哪些幕的哪些地方可能有{name}？",
            answer,
            "direct",
        ),
    ]
    return result


def _pack(words: str, yes: bool = False) -> tuple[list[str], bool]:
    questions = words.split("|")
    if len(questions) != 6:
        raise ValueError(words)
    return questions, yes


# 这些句子只决定问法；答案仍由传入的已核对事实提供，不在这里写机制答案。
_RULE_Q: dict[tuple[str, int], tuple[list[str], bool]] = {}


def _register(ident: str, *items: tuple[str, bool]) -> None:
    for number, (questions, yes) in enumerate(items):
        _RULE_Q[(ident, number)] = _pack(questions, yes)


_register(
    "BRAIN_LEECH",
    (
        "{n}的分享知识给几张角色牌，又要拿几张？|在{n}，分享知识是从牌组挑旧牌，还是从角色卡池给新候选？|{n}的分享知识可以一张都不拿吗？|我在{n}选了分享知识，面对候选牌时该拿几张？|{n}分享知识的候选牌来自哪里？|想靠分享知识补牌，{n}会让我怎样挑选？",
        False,
    ),
    (
        "{n}撕下后会给哪类牌、几张候选？|在{n}，撕下的选牌能跳过，还是必须拿一张？|{n}撕下后可以跳过无色牌奖励吗？|我已经在{n}付出了撕下的代价，但不想拿牌，行不行？|{n}撕下提供的是角色牌还是无色牌？|撕下后想拿一张无色牌，{n}提供几张让我比较？",
        True,
    ),
    (
        "{n}生成的这些牌会随机升级吗？|在{n}，这些候选牌生成时是掷升级概率，还是按未随机升级的方式产生？|{n}生成候选牌时，会额外随机决定升级吗？|我在{n}等着随机生成升级牌，这个期待有依据吗？|{n}的候选牌生成包含哪种升级处理？|面对{n}刚生成的牌，能把升级当成本次的随机收益吗？",
        False,
    ),
)
_register(
    "COLORFUL_PHILOSOPHERS",
    (
        "{n}会留下哪几类角色的哲学家，之后怎样给牌？|在{n}，哲学家会包含当前角色，还是从其他角色中选？|{n}会保留当前角色自己的哲学家吗？|我在{n}选定一位哲学家之后，要依次处理哪几组奖励？|{n}每种稀有度的奖励各有几张候选？|想从另一角色拿牌，{n}的哲学家和三组奖励怎样安排？",
        False,
    ),
)
_register(
    "COLOSSAL_FLOWER",
    (
        "{n}从浅层财宝一路深入到核心，各步代价和奖励是什么？|在{n}，现在取走财宝和继续深入，金币与生命代价怎样变化？|在{n}越挖越深时，每一步的生命代价都一样吗？|我在{n}想一直深入到花粉核心，沿途每次要付多少生命？|{n}三个深度的金币财宝各是多少？|不拿金币而改取核心时，{n}最后还要付出什么？",
        False,
    ),
)
_register(
    "CRYSTAL_SPHERE",
    (
        "{n}揭晓未来的付费价格在什么范围？|在{n}，付费占卜的价格是固定数，还是会浮动？|{n}每次揭晓未来都收同一个价格吗？|我准备在{n}付钱占卜，应为怎样的价格区间留预算？|{n}付费选项最低和最高可能收多少金币？|看到{n}这次的报价时，我该把它理解成固定收费还是本次随机价格？",
        False,
    ),
    (
        "{n}两种支付方式各给几次占卜？|在{n}，付金币与接受债务，得到的占卜次数有何差别？|{n}接受债务得到的占卜次数比付金币多吗？|我在{n}想要更多占卜机会，两种方案的次数分别是多少？|揭晓未来和分期付款在{n}分别能占卜几次？|只比较次数，{n}的两种支付方式怎样选？",
        True,
    ),
)
_register(
    "DARV",
    (
        "{n}基础可用的遗物组有哪些，展示前还会怎样抽取？|在{n}，先在各组取一件和直接把所有遗物摆出来，有什么区别？|{n}的基础候选包含潘多拉魔盒吗？|我想知道{n}最初从哪些遗物组准备候选，能列出它们吗？|{n}的候选在展示前会经过什么抽取和洗牌？|准备等某件基础遗物时，{n}会从怎样的基础名单里抽？",
        True,
    ),
    (
        "{n}的灵体外质、添水、贤者之石和天鹅绒颈圈各在哪一幕入池？|第二幕和第三幕，{n}能加入的这几件遗物有什么差别？|{n}到了第三幕还会把灵体外质和添水加入候选吗？|我在第三幕见{n}，这些按幕加入的遗物该怎样看？|{n}哪几件候选只在第二幕加入？|想等贤者之石或天鹅绒颈圈，{n}允许在哪些幕加入它们？",
        False,
    ),
    (
        "{n}最终三件展示项怎样决定？|在{n}，最后一件是抽取的第三件，还是可能改成尘封魔典？|{n}有一半概率把最后一项换成尘封魔典吗？|我在{n}看到尘封魔典，这种展示组合是怎样产生的？|{n}保留前三件与保留前两件加魔典，各是什么概率？|{n}抽好候选后，最后还会进行怎样的二选一随机处理？",
        True,
    ),
)
_register(
    "DOLL_ROOM",
    (
        "{n}的玩偶池里具体有哪几件遗物？|在{n}，随机拿、花些时间和仔细查看，面对的是同一个玩偶池吗？|{n}的玩偶池里包含宾邦吗？|我进了{n}，想先认清可能拿到的玩偶，都有哪些？|风的女儿、抱抱先生和宾邦在{n}里是什么关系？|准备从{n}带走玩偶时，可能遇到的名单是什么？",
        True,
    ),
    (
        "{n}仔细查看时能看见几件玩偶？|在{n}，仔细查看会展示全部玩偶，还是只抽出其中一部分？|{n}仔细查看会把全部3件玩偶都展示出来吗？|我愿意仔细查看{n}，到挑选时会有几件？|想看全玩偶池，{n}的仔细查看能做到吗？|{n}仔细查看的候选数量应怎样理解？",
        True,
    ),
    (
        "{n}花些时间会展示几件玩偶？|在{n}，花些时间是自己指定候选，还是随机取其中2件？|{n}花些时间会保证展示全部3件吗？|我选了{n}的花些时间，接下来会从怎样的两件候选里挑？|{n}花些时间的玩偶候选怎样产生？|只愿意花些时间而不仔细查看时，{n}会让我看到多少件？",
        False,
    ),
)
_register(
    "ENDLESS_CONVEYOR",
    (
        "{n}的第五道菜和其他菜怎样出现？|在{n}，每逢第五道与普通的一道菜，抽取方式有何不同？|{n}每第5道固定是海洋混混沙拉吗？|我在{n}继续吃到下一轮，第五道菜要怎样预期？|{n}能连续抽到和上一道相同的普通菜吗？|想等海洋混混沙拉，{n}按什么节奏端菜？",
        True,
    ),
    (
        "{n}各类菜品的抽取权重分别是多少？|在{n}，鱼子酱、蚌肉卷和金色异鱼的权重有什么差别？|{n}的金色异鱼与鱼子酱拥有相同权重吗？|我在{n}估计下一道菜时，应该怎样比较各菜的权重？|{n}哪些菜权重为6，哪些为3，哪种为1？|只比较抽取权重，{n}的菜品应分成哪几档？",
        False,
    ),
    (
        "{n}的药水空位、受伤和轮数分别会改变哪些菜的候选资格？|在{n}，可疑调味料、蚌肉卷和金色异鱼的入池条件有何不同？|{n}从第一道起就能抽到金色异鱼吗？|我在{n}留着药水空位又受了伤，会有哪些候选条件满足？|{n}什么时候才把金色异鱼加入候选？|想等可疑调味料或蚌肉卷，{n}会检查我身上的什么状态？",
        False,
    ),
)
_register(
    "NONUPEIPE",
    (
        "{n}通常从多少基础候选里展示几件遗物？|在{n}，候选池中的9件和最后摆出的3件，是同一个数量吗？|{n}会把基础9件候选一次全部摆出来吗？|我刚见到{n}，遗物展示项是怎样从基础池选出的？|{n}对基础候选先做什么，再取几件？|想等某件基础候选，{n}需要先经过怎样的随机挑选？",
        False,
    ),
    (
        "{n}什么时候会把华美手镯加入候选？|在{n}，未附魔的攻击、技能和能力牌，在华美手镯的条件里怎样计数？|{n}加入华美手镯，要求至少4张这类未附魔牌吗？|我想在{n}那里见到华美手镯，牌组要满足什么？|{n}检查华美手镯资格时，考虑哪些牌型与附魔状态？|要扩大{n}的候选池，华美手镯这一项怎样解锁？",
        True,
    ),
)
_register(
    "OROBAS",
    (
        "{n}第一组怎样在棱彩宝石和海玻璃之间准备候选？|在{n}，第一组里的固定成员与额外随机成员分别是什么？|{n}第一组额外加入棱彩宝石的概率约为三分之一吗？|我在{n}等第一组遗物时，海玻璃与棱彩宝石怎样出现？|{n}第一组除放电异虾和玻璃眼珠外，还有什么随机变化？|{n}没有抽中棱彩宝石时，会用什么作为那一项候选？",
        True,
    ),
    (
        "{n}第二组遗物从哪些候选里抽取？|沙堡属于{n}的第二组，还是这里的名单没有它？|{n}第二组会考虑沙堡吗？|我想在{n}的第二组找遗物，应留意哪些名字？|炼金箱、浮木、发光珍珠和沙堡在{n}里属于哪一组候选？|轮到{n}第二组时，可能抽到的遗物有哪些？",
        True,
    ),
    (
        "{n}第三组的两件候选各需要什么资格？|在{n}，初始遗物与那几张角色牌，分别解锁第三组的什么候选？|{n}第三组在两类资格都不满足时会锁定吗？|我想让{n}第三组出现欧洛巴斯之触或古老牙齿，身上该保留什么？|升级过的初始遗物还能满足{n}第三组的遗物资格吗？|在{n}查看第三组之前，需要分别检查哪些遗物和卡牌条件？",
        True,
    ),
)
_register(
    "PAEL",
    (
        "{n}第一组可能给哪几件遗物？|在{n}，第一组会从三件里挑一件，还是把三件都给我？|{n}第一组会从佩尔之肉、佩尔之角、佩尔之泪中选1件吗？|我在{n}看第一组时，可以期待哪些遗物？|{n}的佩尔之肉、佩尔之角和佩尔之泪属于哪一组？|决定{n}第一组候选时，使用的是哪份名单？",
        True,
    ),
    (
        "{n}第二组怎样加入佩尔之爪、佩尔之牙和增生组织？|佩尔之爪和佩尔之牙，分别看防御牌条件还是可移除牌数量？|{n}第二组会把原有候选各复制一份，再加增生组织吗？|我想让{n}第二组多些选择，牌组要达到哪些门槛？|{n}第二组各候选的重复份数怎样安排？|准备在{n}等佩尔之爪或佩尔之牙时，应先检查什么？",
        True,
    ),
    (
        "{n}第三组什么时候能出现佩尔的士兵？|在{n}，已有事件宠物和没有事件宠物，第三组候选有何差别？|{n}只在没有事件宠物时才追加佩尔的士兵吗？|我带着事件宠物见{n}，第三组还按什么名单抽？|{n}第三组的常驻候选与额外候选分别是什么？|想从{n}那里等佩尔的士兵，宠物状态有什么要求？",
        True,
    ),
)
_register(
    "REFLECTIONS",
    (
        "{n}触碰镜面时，降级和升级按什么顺序进行？|在{n}，先降级的牌还可能进入随后的升级候选吗？|{n}刚降级的牌有可能紧接着再被升级吗？|我在{n}看到一张牌先降级又升级，这符合处理顺序吗？|{n}降级最多几张，随后升级最多几张？|判断{n}最终哪些牌升级时，应该以哪一步之后的可升级牌为准？",
        True,
    ),
)
_register(
    "SLIPPERY_BRIDGE",
    (
        "{n}最初怎样决定待丢失的牌？|在{n}，非基础牌与基础牌在最初抽取中有怎样的优先关系？|{n}最初会优先从可移除的非基础牌里抽吗？|我刚走上{n}，这次待丢失的牌从哪里选？|{n}第一次挑牌时会先筛什么资格？|想判断{n}最初更可能点中哪类牌，该留意什么？",
        True,
    ),
    (
        "{n}抓紧后怎样换一张待丢失的牌？|在{n}，同名牌与不同名牌、已经跳过与没跳过的牌，优先关系怎样？|{n}抓紧后会优先选不同名称且未跳过的牌吗？|我在{n}已经跳过几张牌，再抓紧会优先考虑哪些目标？|{n}重新挑选时，会记住此前跳过的牌吗？|决定是否在{n}继续抓紧时，后续换牌会按什么偏好进行？",
        True,
    ),
)
_register(
    "SAPPHIRE_SEED",
    (
        "{n}的播种附魔排除哪些牌？|在{n}，未附魔的可打出牌，与任务、状态或诅咒牌相比，有什么资格差别？|{n}播种时能把任务牌当作目标吗？|我在{n}想给牌播种，先要检查哪些不能选的情况？|已有附魔或无法打出的牌，能接受{n}这次播种吗？|在{n}挑选播种目标之前，应该怎样筛牌？",
        False,
    ),
    (
        "{n}播种时允许选择变动费用牌吗？|在{n}，固定费用牌和变动费用牌，在播种这件事上都允许吗？|变动费用牌也能接受{n}的播种吗？|我手头可用的目标是变动费用牌，去{n}播种行不行？|{n}对变动费用牌是否另作排除？|给变动费用牌播种的打算，会被{n}单凭费用类型拦住吗？",
        True,
    ),
    (
        "{n}有多张或只有一张合格牌时，分别怎样确定目标？|在{n}，多张合格牌要我选，只有一张时又怎样？|{n}只有1张合格牌时会自动处理吗？|我到{n}时只有一张能播种的牌，还会怎么确定目标？|{n}什么时候让玩家选，什么时候直接处理？|想知道{n}会不会弹出选牌，应该先数哪些牌？",
        True,
    ),
)
_register(
    "TABLET_OF_TRUTH",
    (
        "{n}各次解读要损失多少生命上限？|在{n}，前4次的固定代价和第5次的代价，计算方式有何区别？|{n}第5次解读要付当时生命上限减1吗？|我打算在{n}一路解读下去，每轮要留意什么生命上限代价？|{n}最多能解读几次，前4次各收多少？|到{n}最后一次解读时，代价还沿用前面的固定数字吗？",
        True,
    ),
    (
        "{n}前4次和第5次解读分别升级哪些牌？|在{n}，随机升级1张与升级全部可升级牌，分别发生在哪一轮？|{n}第5次解读会升级全部可升级牌吗？|我在{n}准备完成最后一次解读，升级范围会怎样变化？|{n}前几次解读的升级目标如何确定？|想一次升级更多牌，{n}解读到最后时会怎样处理？",
        True,
    ),
)
_register(
    "TANX",
    (
        "{n}怎样从基础武器池里选出展示项？|在{n}，基础9件武器和最终展示的3件，是什么关系？|{n}会把基础9件武器一次全部给我选吗？|我刚见到{n}，摆出来的武器是怎样产生的？|{n}的基础武器池会先洗牌再取几件？|想等某件基础武器，{n}先经过怎样的抽取？",
        False,
    ),
    (
        "{n}什么时候会把三刃回旋镖加入候选？|在{n}，已经附魔的攻击牌与未附魔攻击牌，在这个门槛中怎样算？|{n}加入三刃回旋镖要求至少3张未附魔攻击牌吗？|我想在{n}那里等三刃回旋镖，牌组该满足什么？|{n}判断三刃回旋镖资格时会检查什么牌型？|想扩大{n}的武器候选，哪类牌的数量最关键？",
        True,
    ),
)
_register(
    "TEZCATARA",
    (
        "{n}第一组有哪些候选，营养汤怎样加入？|在{n}，有基础打击与没有基础打击，第一组候选有什么差别？|{n}会因牌组有基础打击而追加营养汤吗？|我想在{n}第一组等营养汤，牌组里该保留什么？|{n}第一组的常驻候选是哪两件？|准备看{n}第一组时，基础打击会带来什么变化？",
        True,
    ),
    (
        "{n}第二组有哪些遗物？|在{n}，大～抱抱、故事书和烘焙手套属于同一组候选吗？|{n}第二组会考虑故事书吗？|我在{n}看第二组，可能见到哪些名字？|{n}的大～抱抱与烘焙手套放在哪组里？|想等第二组遗物，{n}用的是哪份候选名单？",
        True,
    ),
    (
        "{n}第三组有哪些候选？|在{n}，黄金罗盘、南瓜蜡烛、玩具盒和黄金印是同一组吗？|{n}第三组包含黄金印吗？|我在{n}看第三组，可能出现哪些遗物？|{n}的玩具盒与黄金罗盘属于哪组候选？|想从{n}第三组挑遗物，应该认识哪些名字？",
        True,
    ),
)
_register(
    "THE_FUTURE_OF_POTIONS",
    (
        "{n}怎样把药水稀有度对应到卡牌稀有度？|在{n}，普通、罕见、稀有或事件药水，换出的牌稀有度有何不同？|{n}会把罕见药水换成罕见牌奖励吗？|我准备投一瓶药水进{n}，该怎样预期卡牌稀有度？|{n}里普通或衍生药水对应哪种牌？|挑药水交换前，{n}会怎样读取它的稀有度？",
        True,
    ),
    (
        "{n}怎样决定奖励卡牌的类型？|在{n}，普通牌奖励与其他稀有度奖励，可能的牌型有何差别？|{n}的普通牌奖励也可能随机成能力牌吗？|我用普通药水在{n}换牌，应该在攻击、技能和能力中期待哪些？|{n}什么时候才把能力牌也放入随机牌型？|选择药水前，{n}对普通与其他牌奖励的类型范围怎样区分？",
        False,
    ),
)
_register(
    "TINKER_TIME",
    (
        "{n}最初会给哪几种牌型中的多少种？|在{n}，攻击、技能和能力会全给我选，还是只抽其中两种？|{n}最初会把三种牌型全部展示吗？|我刚开始在{n}制作卡牌，先会看到几种牌型？|{n}选择牌型时的候选来源是什么？|想在{n}做某类牌，第一步的随机候选怎样产生？",
        False,
    ),
    (
        "{n}选好牌型后怎样挑附加效果？|在{n}，对应的3种附加效果会全部展示，还是只随机提供2种？|{n}选牌型后只从对应附加效果中抽2种给我选吗？|我在{n}已经定好牌型，接下来要从怎样的效果候选里选？|{n}从附加效果候选中最终选几种制作疯狂科学？|继续完成{n}的制作时，附加效果这一步如何安排？",
        True,
    ),
)
_register(
    "VAKUU",
    (
        "{n}第一组包含哪些遗物，怎样取出本次展示项？|在{n}，三组是各自洗牌取首件，还是混在一起取？|{n}第一组会从血染玫瑰、低语耳环和小提琴中取吗？|我在{n}等第一组遗物时，可以期待哪几件？|血染玫瑰与小提琴在{n}的哪组候选里？|{n}决定第一组展示项之前，会先对候选做什么？",
        True,
    ),
    (
        "{n}第二组有哪些候选？|在{n}，腌制活雾、原初之爪和卓越斗篷属于同一组吗？|{n}第二组会考虑卓越斗篷吗？|我在{n}查看第二组，可能见到哪些遗物？|{n}的腌制活雾和原初之爪放在哪组候选里？|准备从{n}第二组挑选时，我应该认识哪几个名字？",
        True,
    ),
    (
        "{n}第三组有哪些候选？|在{n}，选择悖论、音乐盒、领主阳伞和宝石面具在同一组吗？|{n}第三组包含宝石面具吗？|我在{n}看第三组时，可能等到什么？|{n}的音乐盒和选择悖论属于哪组候选？|想从{n}第三组拿遗物，应留意哪份名单？",
        True,
    ),
)


def _selector_plan(
    name: str, operation: str, target: str, random: bool
) -> tuple[list[str], bool]:
    return _pack(
        f"{name}{operation}时，{target}由谁来挑？|在{name}，{target}是我来选，还是随机决定？|{name}{operation}会随机挑{target}吗？|我在{name}{operation}，能指定{target}，还是要接受随机结果？|{name}{operation}时，玩家需要作什么目标选择？|到了{name}{operation}这一步，{target}按哪种方式确定？",
        random,
    )


def _fixed_plan(name: str, scope: str) -> tuple[list[str], bool]:
    return _pack(
        f"{name}的{scope}有随机波动吗？|{name}这项{scope}是选项固定的，还是结算时随机抽？|{name}的{scope}每次还会随机变化吗？|我想在{name}靠同一选择随机拿到不同的{scope}，这样想合适吗？|{name}的{scope}该按固定内容还是随机区间理解？|预期{name}这项{scope}时，需要为随机波动留余地吗？",
        False,
    )


def _order_plan(name: str, before: str, after: str) -> tuple[list[str], bool]:
    return _pack(
        f"{name}中，{before}和{after}按什么顺序发生？|在{name}是先{before}，还是先{after}？|{name}能先{after}，再{before}吗？|我在{name}完成{before}后，下一步会处理什么？|{name}的{after}是在{before}之前还是之后？|到{name}{after}这一步时，{before}应当已经发生了吗？",
        False,
    )


def _gold_plan(name: str, option: str, spend: bool) -> tuple[list[str], bool]:
    verb = "支付" if spend else "获得"
    purpose = "准备费用" if spend else "估计金币收入"
    bounds = (
        "金额围绕哪些基础数上下浮动"
        if "独行或结伴" in option
        else "最少和最多会是多少金币"
    )
    return _pack(
        f"{name}的{option}会{verb}多少金币？|{name}{option}的金额是固定数，还是会在区间内浮动？|{name}{option}每次都按同一笔金币结算吗？|我准备在{name}{option}，应该怎样预期这次金币的范围？|{name}{option}时，{bounds}？|为{name}{option}{purpose}时，该记一笔固定金额还是考虑金额变化？",
        False,
    )


def _rule_plan(entity: Record, fact: Fact) -> tuple[list[str], bool]:
    ident, name = entity["entity_id"], entity["name"]
    number = int(fact.fact_id.rsplit("/", 1)[1])
    if (ident, number) in _RULE_Q:
        questions, yes = _RULE_Q[(ident, number)]
        return [q.format(n=name) for q in questions], yes
    selectors = {
        ("AROMA_OF_CHAOS", 1): ("升级", "升级目标", False),
        ("DOORS_OF_LIGHT_AND_DARK", 0): ("走光门", "升级的牌", True),
        ("DOORS_OF_LIGHT_AND_DARK", 1): ("走暗门", "删除的牌", False),
        ("FIELD_OF_MAN_SIZED_HOLES", 1): ("进入洞穴", "附魔目标", False),
        ("SELF_HELP_BOOK", 0): ("阅读", "附魔目标", False),
        ("STONE_OF_ALL_TIME", 1): ("推动石头", "附魔目标", False),
        ("SYMBIOTE", 1): ("变化卡牌", "变化目标", False),
    }
    if (ident, number) in selectors:
        return _selector_plan(name, *selectors[(ident, number)])
    fixed = {
        ("BUGSLAYER", 0): "加入牌组的卡牌",
        ("BYRDONIS_NEST", 0): "生命加成和拿到的蛋",
        ("HUNGRY_FOR_MUSHROOMS", 1): "生命变化",
        ("LOST_WISP", 1): "索取的遗物和诅咒",
        ("ROOM_FULL_OF_CHEESE", 1): "搜索的生命代价",
        ("SUNKEN_STATUE", 1): "潜水损失的生命",
        ("SUNKEN_STATUE", 2): "拔剑获得的遗物",
        ("TEA_MASTER", 0): "价格和茶的种类",
    }
    if (ident, number) in fixed:
        return _fixed_plan(name, fixed[(ident, number)])
    ordering = {
        ("AMALGAMATOR", 1): ("移除基础牌", "添加究极牌"),
        ("FIELD_OF_MAN_SIZED_HOLES", 0): ("移除卡牌", "加入诅咒"),
        ("GRAVE_OF_THE_FORGOTTEN", 0): ("加入腐朽", "选择附魔目标"),
        ("WHISPERING_HOLLOW", 1): ("完成变化", "扣除生命"),
        ("ZEN_WEAVER", 0): ("完成移除", "扣除金币"),
    }
    if (ident, number) in ordering:
        return _order_plan(name, *ordering[(ident, number)])
    gold = {
        ("DENSE_VEGETATION", 0): ("赶路", False),
        ("JUNGLE_MAZE_ADVENTURE", 0): ("独行或结伴", False),
        ("LOST_WISP", 0): ("搜索", False),
        ("LUMINOUS_CHOIR", 0): ("进贡", True),
        ("SUNKEN_STATUE", 0): ("潜水", False),
        ("THIS_OR_THAT", 0): ("选择朴素", False),
        ("WHISPERING_HOLLOW", 0): ("付钱", True),
    }
    if (ident, number) in gold:
        return _gold_plan(name, *gold[(ident, number)])
    plans = {
        ("AMALGAMATOR", 0): (
            "{n}合成一张究极牌，需要选几张基础牌？|在{n}，合并打击和合并防御，要求选取的数量一样吗？|{n}合成时只选1张基础牌就够吗？|我在{n}准备合成，应该交出几张对应基础牌？|{n}合成时要选的是哪一类牌、多少张？|面对{n}的合成选项，选牌数量和类型怎样对应？",
            False,
        ),
        ("AROMA_OF_CHAOS", 0): (
            "{n}变化后的替代牌从哪里来？|在{n}，变化结果是预先固定的牌，还是从角色卡池随机来？|{n}变化后的牌会从角色卡池随机产生吗？|我在{n}准备变化一张牌，能预先指定变成哪张吗？|{n}的变化结果使用哪类卡池？|判断{n}可能把牌变成什么时，应参考哪个角色的卡池？",
            True,
        ),
        ("BATTLEWORN_DUMMY", 0): (
            "{n}要满足什么战斗结果才发放事件奖励？|在{n}，进入战斗和完整胜利，哪一步才触发难度奖励？|{n}只要开始战斗就会立刻发事件奖励吗？|我在{n}挑好难度后，还要做到什么才能拿奖励？|{n}的奖励是在战斗前、战斗中还是胜利后发？|我关心{n}的难度奖励，应该等哪一步完成？",
            False,
        ),
        ("DENSE_VEGETATION", 1): (
            "{n}休息时怎样算回复量？|在{n}，先取生命上限的30%与再应用休息修正，顺序是什么？|{n}的休息基础回复量会先向下取整吗？|我在{n}选择休息，生命上限和休息加成怎样参与回复？|{n}休息先按哪个数值取比例？|预估{n}回血时，基础取整和后续修正要怎样安排？",
            True,
        ),
        ("DROWNING_BEACON", 0): (
            "{n}装水与攀爬各固定给什么，保留药水还要什么条件？|在{n}，装水和攀爬的奖励种类有什么区别？|{n}装水的药水需要空栏位才能保留吗？|我到{n}想把发光水带走，药水栏要怎样准备？|{n}的发光水和菲涅耳透镜分别对应哪个选择？|选择{n}的奖励前，固定物品和药水空位要怎样看？",
            True,
        ),
        ("HUNGRY_FOR_MUSHROOMS", 0): (
            "{n}芳香蘑菇会随机升级多少张牌？|在{n}，最多2张与一定2张，有什么差别？|{n}可升级牌不足时，芳香蘑菇还会强行升级2张吗？|我在{n}拿芳香蘑菇时牌组里可升级牌很少，会怎样处理？|{n}芳香蘑菇的升级目标从哪些牌里选？|想估计{n}芳香蘑菇的升级收益，应先数哪些牌？",
            False,
        ),
        ("INFESTED_AUTOMATON", 0): (
            "{n}研究时从哪里生成什么类型的牌？|在{n}，研究给的是角色能力牌，还是不限制类型的牌？|{n}研究会随机生成一张角色能力牌吗？|我在{n}想补能力牌，研究的候选来源是什么？|{n}研究的卡池与牌型各有什么限定？|选{n}的研究前，应怎样理解这张新牌的产生方式？",
            True,
        ),
        ("INFESTED_AUTOMATON", 1): (
            "{n}触碰核心生成的牌有什么费用限制？|在{n}，零费牌与变动费用牌，在触碰核心的候选里怎样区分？|{n}触碰核心会把变动费用牌当作零费候选吗？|我在{n}想拿零费牌，触碰核心会从哪种角色牌里抽？|{n}触碰核心看的是基础费用还是任意临时费用？|考虑{n}的零费奖励时，哪些费用类型能进候选？",
            False,
        ),
        ("INFESTED_AUTOMATON", 2): (
            "{n}生成的牌怎样加入牌组，是否还随机升级？|直接加牌和提供三选一奖励，{n}采用哪一种？|{n}生成这些牌后会给一个三选一界面吗？|我在{n}决定拿新牌后，还需要从三张中挑一张吗？|{n}这次生成新牌会不会随机升级？|从{n}拿到牌时，入牌组方式与升级处理分别是什么？",
            False,
        ),
        ("LUMINOUS_CHOIR", 1): (
            "{n}进贡得到的遗物是固定的吗？|在{n}，进贡奖励是一件指定遗物，还是随机遗物？|{n}每次进贡保证给同一件遗物吗？|我在{n}付了进贡费用，可以预先认定拿到哪件遗物吗？|{n}怎样决定进贡的遗物奖励？|预期{n}进贡收益时，遗物种类需要按随机结果看吗？",
            False,
        ),
        ("MORPHIC_GROVE", 0): (
            "{n}变化的目标和替代牌分别由谁决定？|在{n}，玩家选原牌与随机产生替代牌，是不是两个不同步骤？|{n}让我自行指定变化后的两张替代牌吗？|我在{n}要变化两张牌，哪些能自己选、哪些得接受随机？|{n}变化时先选几张原牌？|想在{n}调整构筑，应怎样预期两张变化牌的结果？",
            False,
        ),
        ("NEOW", 0): (
            "{n}的三项遗物选择怎样构成？|在{n}，两件正面遗物与一件带代价遗物，是全拿还是选一件？|{n}提供三项以后，可以把三件遗物都拿走吗？|我刚开局见到{n}，要从怎样的三项里作选择？|{n}的正面与带代价遗物各提供几件候选？|决定{n}的开局奖励时，应该怎样理解这三个选项？",
            False,
        ),
        ("POTION_COURIER", 0): (
            "{n}搜刮的药水从什么池、什么稀有度里抽？|在{n}，只看当前角色药水池够不够，还要算共享池吗？|{n}搜刮也会从共享池的罕见药水里抽吗？|我在{n}选搜刮，该预期哪类药水？|{n}搜刮的候选稀有度有没有限定？|判断{n}搜刮可能拿到什么时，要合看哪两个来源？",
            True,
        ),
        ("POTION_COURIER", 1): (
            "{n}给出药水后，保留下来需要什么？|在{n}，有空药水栏和满栏，保留奖励的条件有什么差别？|{n}的药水要有空栏位才能保留吗？|我准备从{n}带走药水，进入前应该注意什么？|{n}保留药水检查的是哪种空位？|想把{n}给的药水带回地图，药水栏该怎样安排？",
            True,
        ),
        ("RANWID_THE_ELDER", 0): (
            "{n}要走的药水和遗物怎样指定，新遗物又怎样决定？|在{n}，送出的目标和得到的遗物，哪些由随机决定？|{n}的指定赠送目标是随机选定的吗？|我在{n}准备交换，能预先指定交哪瓶药水或哪件遗物吗？|{n}交换后得到的遗物是固定的吗？|估计{n}的交换结果时，应把哪些部分视作随机？",
            True,
        ),
        ("RELIC_TRADER", 0): (
            "{n}怎样选出展示的交易组，最多有几组？|在{n}，展示的自有遗物与对应新遗物，是单选一组还是全部交换？|{n}会随机展示最多3件可交易自有遗物吗？|我到{n}面前时，该怎样理解几组一一对应的交易？|{n}会从哪些自有遗物中挑出展示项？|决定在{n}交换之前，要看每组哪两件东西？",
            True,
        ),
        ("ROOM_FULL_OF_CHEESE", 0): (
            "{n}狼吞虎咽会从怎样的8张候选中拿几张？|在{n}，8张候选与必须拿的2张，数量分别指什么？|{n}狼吞虎咽生成牌时会随机升级吗？|我在{n}选了狼吞虎咽，要怎样完成选牌？|{n}狼吞虎咽的候选属于哪类角色牌？|打算从{n}补普通牌时，候选数、必选数和升级处理是什么？",
            False,
        ),
        ("ROUND_TEA_PARTY", 0): (
            "{n}挑起争斗后，页面和生命代价怎样先后处理？|在{n}，先进入继续争斗页面，还是先付生命领取遗物？|{n}挑起争斗后会先进入下一页吗？|我在{n}已经挑起争斗，接下来怎样领到随机遗物？|{n}的生命代价在哪一步支付？|继续处理{n}的争斗时，下一页会怎样完成奖励领取？",
            True,
        ),
        ("SELF_HELP_BOOK", 1): (
            "{n}只有一张合格牌时怎样确定附魔目标？|在{n}，只有一张与有多张可选牌，选牌方式有什么差别？|{n}只有1张合格牌时还需要手动挑吗？|我读{n}时只有一张符合条件的牌，会怎样处理？|{n}什么时候会直接确定唯一目标？|想知道{n}这次是否还要选牌，应先看合格牌的什么数量？",
            False,
        ),
        ("SPIRIT_GRAFTER", 0): (
            "{n}接纳与拒绝，分别怎样决定新牌或升级目标？|在{n}，接纳的羽化是固定获得，拒绝的升级又由谁选目标？|{n}拒绝时会随机替我指定升级目标吗？|我在{n}犹豫接纳和拒绝，哪部分奖励固定、哪部分要自己选？|{n}接纳会固定加入什么牌？|选择{n}的拒绝以后，升级目标需要怎样确定？",
            False,
        ),
        ("STONE_OF_ALL_TIME", 0): (
            "{n}抬起时会消耗哪瓶药水？|在{n}，消耗的是已有药水中的随机一瓶，还是由我指定？|{n}抬起会随机消耗一瓶已有药水吗？|我带着几瓶药水到{n}抬起石头，哪瓶会被拿走？|{n}抬起选择消耗药水的方式是什么？|决定{n}抬起之前，药水损失能不能由我挑目标？",
            True,
        ),
        ("SYMBIOTE", 0): (
            "{n}变化后的替代牌怎样决定？|我在{n}选变化目标与决定变成哪张牌，是同一回事吗？|{n}变化后的牌是随机产生的吗？|我想借{n}变化成指定的一张牌，能预先保证吗？|{n}会把变化结果固定成某张牌吗？|预期{n}的变化收益时，替代牌应按怎样的结果来看？",
            True,
        ),
        ("THE_LANTERN_KEY", 0): (
            "{n}保留钥匙后先进入什么页面？|在{n}，保留钥匙是直接领完奖励，还是先进入战斗页面？|{n}保留钥匙会先带我进入战斗页面吗？|我在{n}决定不归还钥匙，接下来会看到哪一步？|{n}保留钥匙之后怎样开始后续流程？|继续处理{n}的保留钥匙分支时，先要面对什么？",
            True,
        ),
        ("THE_LANTERN_KEY", 1): (
            "{n}战斗胜利的奖励里有什么关键卡牌？|灯火钥匙是战斗胜利奖励，还是保留时立刻就领完？|{n}战斗胜利奖励包含灯火钥匙卡牌吗？|我想从{n}拿到灯火钥匙卡牌，要等到什么奖励阶段？|{n}胜利后会把哪张钥匙牌放入奖励？|打完{n}的后续战斗，领取奖励时应留意哪张牌？",
            True,
        ),
        ("THE_LEGENDS_WERE_TRUE", 0): (
            "{n}寻找出口的药水从哪里来，保留时需要什么？|在{n}，药水只从角色池抽，还是也包括共享池？|{n}寻找出口获得的药水需要空栏位才能保留吗？|我在{n}寻找出口前，药水栏要怎样准备？|{n}寻找出口会随机产生几瓶药水？|预期{n}这瓶药水时，要考虑哪些候选来源和栏位条件？",
            True,
        ),
        ("THIS_OR_THAT", 1): (
            "{n}华丽选项给的遗物怎样决定？|在{n}，华丽会给固定的那件遗物，还是随机产生？|{n}华丽保证每次给同一件遗物吗？|我在{n}选华丽，可以先认定要拿到哪件遗物吗？|{n}华丽的遗物种类会不会随机变化？|估计{n}华丽的收益时，应该怎样看待遗物这一部分？",
            False,
        ),
        ("TRASH_HEAP", 0): (
            "{n}钻入能从哪些遗物中抽到一件？|在{n}，钻入的遗物是在固定池里抽，还是候选名单本身毫无限定？|{n}钻入的候选里有黑石护符吗？|我在{n}准备钻入，这次可能拿到的遗物名单是什么？|{n}钻入得到的遗物怎样从那五件里决定？|想预期{n}钻入的奖励，应该先看哪份候选池？",
            True,
        ),
        ("TRASH_HEAP", 1): (
            "{n}抓取会从哪10张牌里添加一张？|在{n}，固定的是候选名单，还是最终拿到的那张牌？|{n}抓取会从固定10张牌中随机添加1张吗？|我在{n}选了抓取，牌组可能多出哪些牌之一？|{n}抓取的卡牌候选具体有哪些？|估计{n}抓取对牌组的影响时，应认识哪十张可能的新牌？",
            True,
        ),
        ("UNREST_SITE", 0): (
            "{n}杀死后获得遗物的三种稀有度概率分别是多少？|在{n}，普通、罕见和稀有遗物的概率有什么区别？|{n}杀死后普通遗物的概率为50%吗？|我在{n}准备承担杀死的代价，遗物稀有度怎样随机决定？|{n}先决定稀有度后，会从哪里取遗物？|预期{n}杀死的随机奖励时，概率和遗物袋怎样衔接？",
            True,
        ),
        ("UNREST_SITE", 1): (
            "{n}新拿到的随机遗物还会结算获取效果吗？|在{n}，领取遗物本身与它的获取效果，会怎样分别生效？|{n}获得遗物后还会触发该遗物的获取效果吗？|我在{n}领到一件有获取效果的遗物，接下来还应留意什么？|{n}随机遗物带来的额外获取效果怎样处理？|估计{n}最终资源时，除了事件代价还要考虑遗物的什么？",
            True,
        ),
        ("WAR_HISTORIAN_REPY", 0): (
            "{n}第一把灯火钥匙能开哪里？|在{n}，打开笼子与打开箱子，第一把钥匙允许怎样选择？|{n}的第一把钥匙可以拿去开笼子吗？|我带着第一把灯火钥匙见{n}，眼前有哪些用途？|{n}最初允许把钥匙用于哪两处？|开始处理{n}的钥匙时，可以先决定打开什么？",
            True,
        ),
        ("WAR_HISTORIAN_REPY", 1): (
            "{n}第一步之后还有钥匙时，会出现什么后续？|在{n}，只剩一次选择与还能去另一处，区别取决于什么？|{n}若仍有钥匙，下一页可以打开另一处吗？|我在{n}已经开了一处，但还有钥匙，接下来能怎样继续？|{n}后续再打开另一处会消耗哪些钥匙？|判断{n}是否还能继续开门时，应检查什么？",
            True,
        ),
        ("WELLSPRING", 0): (
            "{n}装瓶的药水从哪两个来源抽取，还受什么限制？|在{n}，角色药水池和共享池，在装瓶奖励中怎样合并考虑？|{n}装瓶会受到禁止获取药水的遗物限制吗？|我带着禁止获取药水的遗物到{n}装瓶，应该注意什么？|{n}装瓶会随机给几瓶药水？|预期{n}装瓶奖励时，卡池来源和遗物限制分别是什么？",
            True,
        ),
        ("WELLSPRING", 1): (
            "{n}沐浴的删除目标怎样选，之后加入什么牌？|在{n}，删掉的牌由我选，还是连同愧疚一起随机决定？|{n}沐浴会固定添加1张愧疚吗？|我在{n}选沐浴，删除哪张牌由谁决定？|{n}沐浴中固定的是哪张新增诅咒？|整理{n}沐浴后的牌组时，选目标和加愧疚怎样分别看？",
            True,
        ),
    }
    if (ident, number) not in plans:
        raise ValueError(f"尚未为已有规则写自然问法：{ident}/{number}：{fact.answer}")
    text, yes = plans[(ident, number)]
    questions, yes = _pack(text, yes)
    return [q.format(n=name) for q in questions], yes


def _names_reply(text: str) -> tuple[str, Any, str]:
    names = [name.strip() for name in text.strip("。 ").split("、")]
    if (
        names
        and len(names) <= 8
        and sum(map(len, names)) <= 80
        and all(not re.search(r"[。；：，\n]", name) for name in names)
    ):
        return "、".join(names) + "。", names, "names"
    return text.rstrip("。") + "。", None, ""


def _rule_reply(
    entity: Record, fact: Fact, question: str, variant: int
) -> tuple[str, Any, str]:
    """只从同一原事实提取所问的子结论；不计算新数值，不换条件。"""
    ident, text = entity["entity_id"], fact.answer
    number = int(fact.fact_id.rsplit("/", 1)[1])
    if ident == "BRAIN_LEECH" and number == 0 and variant == 5:
        return "角色卡池。", None, ""
    if ident == "BRAIN_LEECH" and number == 1:
        if variant in {1, 3}:
            return "可以跳过选牌。" + (text if variant == 1 else ""), None, ""
        if variant == 4:
            return "无色牌。", None, ""
    if ident == "RANWID_THE_ELDER" and number == 0 and variant == 4:
        reward = re.search(r"(?:获得的遗物|奖励)[^。；，]+", text)
        if reward:
            return reward[0] + "。", None, ""
    if ident == "DARV" and number == 1:
        parts = text.rstrip("。").split("，")
        if variant == 4:
            return _names_reply(parts[0].split("只在", 1)[0])
        if variant in {3, 5}:
            return parts[1] + "。", None, ""
    if ident == "COLORFUL_PHILOSOPHERS" and number == 0:
        if variant == 1:
            return text.split("；", 1)[0] + "。", None, ""
        if variant == 3:
            return text.split("；", 1)[1].replace("每位", "选定的哲学家", 1), None, ""
        if variant == 4:
            match = re.search(r"每组(\d+)选(\d+)", text)
            if match:
                return f"每组有{match[1]}张候选，从中选{match[2]}张。", None, ""
    if ident == "COLOSSAL_FLOWER" and number == 0:
        steps = text.rstrip("。").split("；")
        if variant == 3:
            return "；".join(steps[1:]) + "。", None, ""
        if variant == 4:
            values = re.findall(r"(?:为|变)(\d+)金币", text)
            return "三个深度依次是" + "、".join(values) + "金币。", None, ""
        if variant == 5:
            return steps[-1] + "。", None, ""
    if ident == "TEZCATARA" and number == 0:
        first_pool = text.split("：", 1)[1]
        if variant == 4:
            return _names_reply(first_pool.split("第一组为", 1)[1].split("，", 1)[0])
        if variant in {0, 1, 3, 5}:
            return first_pool, None, ""
    if ident == "PAEL" and number == 2 and variant in {0, 5}:
        conditional = text.split("，", 1)[1]
        return conditional, None, ""
    if re.search(r"哪(?:一)?组|属于哪组", question):
        group = re.search(r"第[一二三]组", text)
        if group:
            return group[0] + "。", None, ""
    if ident == "UNREST_SITE" and number == 0 and variant == 4:
        return text.split("随后", 1)[1], None, ""
    if ident == "HUNGRY_FOR_MUSHROOMS" and number == 0 and variant in {3, 5}:
        return (
            ("先看可升级牌的数量。" if variant == 5 else "") + text.split("，", 1)[1],
            None,
            "",
        )
    if ident == "DROWNING_BEACON" and number == 0 and variant == 3:
        return text.split("，")[-1], None, ""
    if ident == "SPIRIT_GRAFTER" and number == 0 and variant in {4, 5}:
        return (
            text.split("，")[0 if variant == 4 else 1] + ("。" if variant == 4 else ""),
            None,
            "",
        )
    gold_context = {
        ("DENSE_VEGETATION", 0),
        ("LOST_WISP", 0),
        ("LUMINOUS_CHOIR", 0),
        ("SUNKEN_STATUE", 0),
        ("THIS_OR_THAT", 0),
        ("WHISPERING_HOLLOW", 0),
        ("CRYSTAL_SPHERE", 0),
    }
    if (ident, number) in gold_context and variant in {0, 3, 4}:
        match = re.search(r"(\d+)至(\d+)金币", text)
        if match:
            return f"金额在{match[1]}至{match[2]}金币之间。", None, ""
    # 回答下一步时直接给后一步，不先重述已经做完的操作。
    if "完成" in question and "后" in question:
        match = re.match(r"先(.+?)[，；]再(.+)", text)
        if match:
            return "接着" + match[2], None, ""
    return text, None, ""


def _rule_questions(entity: Record, fact: Fact, facts: list[Fact]) -> list[Record]:
    questions, yes = _rule_plan(entity, fact)
    styles = ("direct", "comparison", "yes_no", "scenario", "direct", "scenario")
    basis = [fact] + [
        f for f in facts if f.kind == "option" and f.label in " ".join(questions)
    ]
    result = []
    for index, (question, style) in enumerate(zip(questions, styles, strict=True)):
        if index == 2:
            result.append(
                _boolean(entity, fact, question, yes, fact.answer, basis=basis)
            )
        else:
            answer, short, kind = _rule_reply(entity, fact, question, index)
            result.append(
                _emit(
                    entity,
                    fact,
                    question,
                    answer,
                    style,
                    basis=basis,
                    short=short,
                    answer_kind=kind,
                )
            )
    return result


_GATE_Q: dict[str, tuple[str, bool]] = {
    "AMALGAMATOR": (
        "{n}出现时，牌组里要准备哪些基础牌？|在{n}，两张可移除打击与两张可移除防御，是二选一还是都要有？|{n}要求这两类可移除基础牌都至少有2张吗？|我想在事件池里遇见{n}，先该检查牌组的哪些数量？|{n}的牌组门槛统计的是哪种打击和防御？|为了满足{n}的出现条件，可移除状态和基础牌数量怎样一起看？",
        True,
    ),
    "BYRDONIS_NEST": (
        "{n}对已有事件宠物有什么限制？|已有多尼斯异鸟蛋和没有事件宠物，对遇见{n}的资格有什么影响？|已经带着事件宠物时，仍能满足{n}的出现条件吗？|我想在路上见到{n}，牌组和遗物里要检查什么宠物来源？|{n}为什么要看已有的蛋与提供宠物的遗物？|准备找{n}时，应怎样确认自己没有事件宠物？",
        False,
    ),
    "COLOSSAL_FLOWER": (
        "{n}出现需要多少当前生命？|当前生命与生命上限，{n}的19点门槛看哪一个？|当前生命正好19点，达到{n}的生命门槛了吗？|我想遇到{n}，该把当前生命至少留到多少？|{n}的出现条件对血量怎样要求？|在路上等{n}时，19点指当前血量还是最大血量？",
        True,
    ),
    "CRYSTAL_SPHERE": (
        "遇到{n}前至少要有多少金币？|100金币是{n}的出现门槛，还是随意一笔可忽略的预算？|正好100金币时，满足{n}的金币门槛吗？|我想在事件里碰到{n}，身上的金币要怎样准备？|{n}出现前会检查什么金币数量？|为遇见{n}攒钱时，应该记住哪个最低数？",
        True,
    ),
    "ENDLESS_CONVEYOR": (
        "遇到{n}至少需要多少金币？|{n}的入场金币门槛和单次拿菜的价格，是同一个概念吗？|{n}出现时要求至少120金币吗？|我想在暗港遇见{n}，金币至少要攒到多少？|{n}的出现资格怎样看身上的金币？|路上准备找{n}时，进入条件里有哪些金币要求？",
        True,
    ),
    "FIELD_OF_MAN_SIZED_HOLES": (
        "{n}出现前，牌组至少要有怎样的一张牌？|在{n}，能打出且未附魔的普通牌，与状态、诅咒或任务牌，在资格上怎样区分？|只有已经附魔的牌，能满足{n}的这项牌组要求吗？|我想遇见{n}，该先筛出什么费用和类型的牌？|{n}需要的可附魔牌有什么具体条件？|查看牌组能否触发{n}时，要同时检查哪些属性？",
        False,
    ),
    "GRAVE_OF_THE_FORGOTTEN": (
        "{n}需要牌组里有怎样的消耗牌？|在{n}，带消耗与未附魔、可打出等条件，是只看一项还是都要看？|{n}要求至少一张可接受灵魂之力的合格牌吗？|我想在第三幕遇见{n}，牌组应留下什么样的目标？|{n}的牌组资格包含哪些消耗与附魔状态要求？|准备等待{n}时，哪类牌才能满足出现门槛？",
        True,
    ),
    "LUMINOUS_CHOIR": (
        "{n}出现前至少要有多少金币？|在{n}，149金币的出现要求与选项报价，应怎样区别？|正好149金币，满足{n}的出现门槛吗？|我想在密林遇到{n}，先要准备多少金币？|{n}自然出现检查哪一个金币下限？|路上等{n}时，最低金币储备该记成多少？",
        True,
    ),
    "MORPHIC_GROVE": (
        "{n}出现需要多少金币和几张牌？|金币够了但牌组数量不足，能满足{n}的全部前提吗？|{n}要求至少100金币且牌组至少2张吗？|我想遇到{n}，该同时检查哪两项资源？|{n}的金币门槛与牌组张数门槛分别是什么？|准备触发{n}时，钱和牌组需要怎样一起达标？",
        True,
    ),
    "RANWID_THE_ELDER": (
        "{n}要求带多少金币、药水和可交易遗物？|只准备金币与三种资源都备齐，哪种才符合{n}的条件？|{n}的前提包括至少1瓶药水和1件可交易遗物吗？|我打算遇到{n}就交换，路上该留哪些资源？|{n}的金币数量和交换物品门槛分别是什么？|为见到{n}整理背包时，哪三项条件不能漏？",
        True,
    ),
    "RELIC_TRADER": (
        "{n}出现时要有几件可交易遗物？|在{n}，遗物总件数与可交易遗物数，在这项门槛里一样吗？|初始、先古和事件等不可交易遗物会计入{n}的五件门槛吗？|我想遇见{n}，数遗物时哪些能算、哪些不能算？|{n}的最低数量要求针对哪类遗物？|为{n}准备五件遗物时，应该按什么资格来数？",
        False,
    ),
    "ROUND_TEA_PARTY": (
        "{n}的当前生命门槛是多少？|{n}看的12点是当前生命，还是生命上限？|当前生命正好12点，达到{n}的要求了吗？|我想见到{n}，路上至少要留多少当前生命？|{n}的出现资格怎样检查血量？|准备等待{n}时，应该盯住血条上的哪一个数？",
        True,
    ),
    "SLIPPERY_BRIDGE": (
        "{n}对已过楼层与牌组有什么要求？|已经通过6层和超过6层，在{n}的门槛中一样吗？|只通过6层就已经满足{n}的楼层条件了吗？|我想在路上遇到{n}，楼层与牌组要先达到什么？|{n}的楼层判断用大于还是至少？|检查自己是否符合{n}条件时，要同时看哪些数？",
        False,
    ),
    "STONE_OF_ALL_TIME": (
        "{n}出现前要持有几瓶药水？|背包里有药水与一瓶都没有，对{n}的资格有什么影响？|{n}的出现条件要求至少1瓶药水吗？|我想在第二幕见到{n}，药水栏要保留什么？|{n}对已有药水的数量要求是什么？|等待{n}时，可以忽略自己是否持有药水吗？",
        True,
    ),
    "TEA_MASTER": (
        "{n}自然出现前至少要有多少金币？|进入{n}事件与购买其中一杯茶，金币要求是同一件事吗？|{n}的出现前提要求至少150金币吗？|我想在路上见到{n}，金币至少要存到多少？|{n}的入场金币下限是什么？|为了不被{n}的金币前提挡住，路上该留多少？",
        True,
    ),
    "THE_FUTURE_OF_POTIONS": (
        "{n}出现需要持有几瓶药水？|只有1瓶与至少2瓶药水，在{n}的门槛上有什么差别？|只有1瓶药水就能满足{n}的出现要求吗？|我想遇到{n}，该为背包留几瓶药水？|{n}检查的是已有药水的什么数量？|准备等{n}时，至少要保留几瓶药水？",
        False,
    ),
    "THE_LEGENDS_WERE_TRUE": (
        "{n}要求当前生命至少多少？|在{n}，当前生命与生命上限，哪一个要达到10点？|当前生命正好10点，达到{n}的血量门槛了吗？|我想在第一幕遇到{n}，当前生命应该留到多少？|{n}自然出现会检查哪种生命数值？|为{n}保留血量时，需要记住什么最低条件？",
        True,
    ),
    "TRASH_HEAP": (
        "{n}对当前生命有什么要求？|在{n}，当前生命大于5点与至少5点，是同一个门槛吗？|当前生命正好5点，能满足{n}的出现条件吗？|我想遇到{n}，血量不能低到什么边界？|{n}在5点生命这里怎样划分资格？|准备等{n}时，应该把当前生命保持在5点的哪一侧？",
        False,
    ),
    "UNREST_SITE": (
        "{n}怎样按生命上限判断当前生命门槛？|当前生命的70%与生命上限的70%，{n}使用哪一个？|{n}会把生命上限的70%向下取整作门槛吗？|我想遇见{n}，应该把当前生命与哪个阈值比较？|{n}对生命比例和取整方向各有什么要求？|观察血条能否触发{n}时，应该怎样看最大生命和当前生命？",
        True,
    ),
    "WAR_HISTORIAN_REPY": (
        "{n}在第三幕怎样与灯火钥匙发生联系？|在{n}，带着灯火钥匙和没带钥匙，对后续未知房有什么不同？|第三幕持有灯火钥匙时，后续未知房会转成事件并遇到{n}吗？|我在第三幕想遇到{n}，灯火钥匙会让后面的未知房怎样变化？|要遇到{n}，幕数和钥匙分别有什么要求？|想在第三幕后续房间遇到{n}，灯火钥匙会怎样改变未知房？",
        True,
    ),
    "WHISPERING_HOLLOW": (
        "{n}出现前至少要带多少金币？|44金币是{n}的资格门槛，还是无关的零钱数？|身上正好44金币，达到{n}的金币要求了吗？|我想在密林遇见{n}，金币该至少留多少？|{n}检查的金币下限是什么？|为等到{n}做准备时，要记住哪个最低金币数？",
        True,
    ),
    "ZEN_WEAVER": (
        "{n}出现需要至少多少金币？|遇见{n}的金币下限与具体服务价格，应怎样区分？|{n}出现的金币条件是至少125吗？|我想在第二幕遇到{n}，应先攒够多少金币？|{n}自然出现前看哪一个金币门槛？|准备等待{n}时，身上的金币不能低于多少？",
        True,
    ),
}

_AVAIL_Q: dict[str, tuple[str, bool]] = {
    "COLOSSAL_FLOWER": (
        "{n}各页还能怎样处理当前财宝？|在{n}，取走当前财宝和继续深入，在各页怎样并列可选？|{n}各页面都允许取走当前财宝或继续深入吗？|我在{n}已经深入到下一页，还能怎样决定停不停？|{n}的取走财宝选择只在最初页面有吗？|继续处理{n}时，每一页有哪些去留选择？",
        True,
    ),
    "ENDLESS_CONVEYOR": (
        "{n}单次拿菜时至少需要多少金币？|在{n}，有资格进入事件与够钱再拿一道菜，要求有什么区别？|{n}拿取时至少需要40金币吗？|我已经在{n}吃东西，还要检查什么才能继续拿菜？|{n}拿菜选项会看身上的哪笔最低余额？|决定在{n}继续吃时，单次拿取前要留多少钱？",
        True,
    ),
    "LUMINOUS_CHOIR": (
        "{n}进贡选项什么时候才付得起？|在{n}，满足事件出现条件与支付本次报价，是同一个检查吗？|{n}进贡必须能付清本次显示价格吗？|我已来到{n}面前，要选进贡还得看哪一个价格？|{n}进贡的可用条件怎样与报价对应？|准备点{n}的进贡前，该把身上金币和什么比较？",
        True,
    ),
    "SAPPHIRE_SEED": (
        "{n}的吃掉和种下各要选怎样的牌？|在{n}，吃掉要求可升级，种下要求可接受播种，这两类资格有何区别？|{n}吃掉时可以升级一张不能升级的牌吗？|我在{n}选吃掉或种下之前，要怎样检查各自目标？|{n}的升级目标与播种目标分别受什么限制？|为{n}挑牌时，应该按哪个分支检查目标资格？",
        False,
    ),
    "SELF_HELP_BOOK": (
        "{n}各阅读选项要怎样的附魔目标？|在{n}，一般的可打出未附魔牌，与能接受灵巧的牌，条件有何不同？|{n}的灵巧目标还必须能获得格挡吗？|我在{n}阅读前，要怎样筛选对应类型的合格牌？|{n}的附魔会检查哪些牌型、任务与已有附魔状态？|想给牌加灵巧时，{n}还会额外检查什么？",
        True,
    ),
    "SPIRIT_GRAFTER": (
        "{n}拒绝时能升级什么牌？|在{n}，可升级与已经不能升级的牌，在拒绝选项里怎样区分？|{n}拒绝的升级只作用于可升级牌吗？|我在{n}准备拒绝，挑升级目标时要看什么？|{n}拒绝分支的升级目标有什么资格要求？|完成{n}的拒绝选牌时，应从哪类牌里挑？",
        True,
    ),
    "STONE_OF_ALL_TIME": (
        "{n}推动需要怎样的攻击牌？|在{n}，有攻击牌和有可接受附魔的攻击牌，是同一个要求吗？|{n}推动需要可接受附魔的攻击牌吗？|我在{n}想推动石头，先该检查牌组里的什么目标？|{n}推动分支对牌型与附魔资格各有什么要求？|准备选{n}的推动时，哪类牌才能让这个选择成立？",
        True,
    ),
    "SYMBIOTE": (
        "{n}靠近时能给什么攻击牌附魔？|在{n}，固定费用和变动费用攻击牌，在这次资格中怎样看？|变动费用攻击牌也能成为{n}靠近的目标吗？|我在{n}想给攻击牌附魔，要先筛哪些资格？|{n}靠近时，哪些牌会因任务、已附魔或不能打出而被排除？|挑选{n}的靠近目标时，费用类型和附魔状态应怎样检查？",
        True,
    ),
    "TEA_MASTER": (
        "{n}三种茶分别需要什么支付条件？|在{n}，骨茶、余烬茶与无礼之茶，在能否选择上有什么差别？|{n}的无礼之茶始终可选吗？|我已经到了{n}面前，要按哪几个金币门槛挑茶？|{n}骨茶和余烬茶分别需多少金币？|选择{n}的茶之前，付费与始终可选的项目该怎样区分？",
        True,
    ),
    "WELLSPRING": (
        "{n}沐浴的删除目标与药水保留各有什么条件？|在{n}，新得到的愧疚和原有可删除牌，在沐浴选牌中地位一样吗？|{n}本次新得到的愧疚能当作本次删除目标吗？|我在{n}考虑沐浴或装瓶，应分别检查哪些牌和空栏位？|{n}沐浴可以删哪类牌，新愧疚何时进入考虑？|准备处理{n}的选牌和药水时，哪些目标与容量限制不能混淆？",
        False,
    ),
    "ZEN_WEAVER": (
        "{n}情绪觉察和蜘蛛针灸各要多少金币？|在{n}，情绪觉察与蜘蛛针灸的支付门槛有什么差别？|{n}蜘蛛针灸的金币要求是250吗？|我已经见到{n}，选择这两项服务前还要按什么价格准备？|{n}的两项移除服务分别有哪些金币条件？|想在{n}选择情绪觉察或针灸，身上金币应怎样对照？",
        True,
    ),
}


def _condition_questions(entity: Record, fact: Fact) -> list[Record]:
    table = _GATE_Q if fact.kind == "gate" else _AVAIL_Q
    words, yes = table[entity["entity_id"]]
    questions, _ = _pack(words, yes)
    styles = ("direct", "comparison", "yes_no", "scenario", "direct", "scenario")
    result = []
    for index, (template, style) in enumerate(zip(questions, styles, strict=True)):
        question = template.format(n=entity["name"])
        if index == 2:
            result.append(_boolean(entity, fact, question, yes, fact.answer))
        else:
            result.append(_emit(entity, fact, question, fact.answer, style))
    return result


def rewrite_entity(entity: Record) -> Record:
    """deepcopy后仅替换qa；不改文档、闭卷、执行证据或原事实核对统计。"""
    result = deepcopy(entity)
    if (
        "qa_basis" not in entity
        and entity.get("qa")
        and all("fact_id" in row and "question_style" in row for row in entity["qa"])
    ):
        counts = {
            fact_id: sum(row["fact_id"] == fact_id for row in entity["qa"])
            for fact_id in {row["fact_id"] for row in entity["qa"]}
        }
        if set(counts.values()) != {6}:
            raise ValueError("已改写的事件每事实不满六问")
        return result
    if "qa_basis" in entity:
        entity = deepcopy(entity)
        entity["qa"] = deepcopy(entity["qa_basis"])
    facts = _facts(entity)
    rows = []
    for fact in facts:
        if fact.kind == "calculation":
            candidates = _calc_questions(entity, fact)
        elif fact.kind == "option":
            candidates = _option_questions(entity, fact, facts)
        elif fact.kind == "eligibility":
            candidates = _entry_questions(entity, fact)
        elif fact.kind in {"gate", "availability"}:
            candidates = _condition_questions(entity, fact)
        else:
            candidates = _rule_questions(entity, fact, facts)
        if len(candidates) != 6:
            raise AssertionError(fact.fact_id)
        rows.extend(candidates)
    seen: dict[str, str] = {}
    for row in rows:
        if row["question"] in seen:
            raise ValueError(
                f"自然问句重复：{entity['entity_id']}：{seen[row['question']]} / {row['fact_id']}：{row['question']}"
            )
        seen[row["question"]] = row["fact_id"]
    result["qa"] = rows
    return result
