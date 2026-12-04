"""能力状态问答自然化：只消费已核对实体，不建局、不查询数据库、不重写产物。

rewrite_entity返回deepcopy，仅替换qa。source事实以audit.source_facts逐项拆分；
原18状态沿用.rule事实，计算按参数与原执行记录分别归组。每项恰好六问。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

Record = dict[str, Any]
VERSION = "power-natural-v1"
STYLES = frozenset({"direct", "reverse", "comparison", "yes_no", "scenario"})
SHORT_KINDS = frozenset({"number", "name", "names", "boolean", "choice"})
CATALOG_FILES = tuple(
    Path(__file__).with_name(f"power_natural_{g}.json") for g in "abc"
)
_PUBLIC_FIELDS = {
    "question",
    "answer",
    "answer_value",
    "short_answer",
    "answer_kind",
    "options",
    "question_style",
    "naturalization_version",
}
_INTERNAL_TEXT = re.compile(
    r"\b[A-Z]+_[A-Z_]+\b|PowerKind::|(?:state|power)\.|evidence_indices|fact_ids?|observed_answer"
)


def _origin_metadata(rows: list[tuple[int, Record]]) -> Record:
    metadata: Record = {"origin_qa_indices": [i for i, _ in rows]}
    originals = [
        {k: deepcopy(v) for k, v in row.items() if k not in _PUBLIC_FIELDS}
        for _, row in rows
    ]
    metadata["origin_qa_metadata"] = originals
    keys = set().union(*(set(row) for row in originals)) if originals else set()
    for key in keys - {
        "fact_id",
        "fact_ids",
        "fact_group",
        "kind",
        "question_type",
        "evidence_indices",
    }:
        values = [row[key] for row in originals if key in row]
        if values and all(value == values[0] for value in values):
            metadata[key] = deepcopy(values[0])
    return metadata


def _declared_ids(row: Record) -> set[str]:
    result: set[str] = set()
    for key in ("fact_id", "fact_group", "fact_ids"):
        value = row.get(key)
        if isinstance(value, str):
            result.add(value)
        elif isinstance(value, (list, tuple)):
            result.update(v for v in value if isinstance(v, str))
    return result


def fact_records(entity: Record) -> list[Record]:
    """只读事实清单，供覆盖测试使用；计算不会借用闭卷题新增条件。"""
    ident = entity["entity_id"]
    qa = entity.get("qa_basis", entity["qa"])
    result: list[Record] = []
    source_facts = entity.get("audit", {}).get("source_facts")
    if source_facts is not None:
        for index, fact in enumerate(source_facts):
            fact_id = f"{ident}.source.{index}"
            rows = [
                (i, row) for i, row in enumerate(qa) if fact_id in _declared_ids(row)
            ]
            if not rows:
                raise ValueError(f"原问答没有覆盖已核对的源码事实：{fact_id}")
            result.append(
                {
                    "fact_id": fact_id,
                    "text": fact["text"],
                    "kind": "source",
                    "source_fact_index": index,
                    "evidence_indices": list(fact["evidence_indices"]),
                    "metadata": _origin_metadata(rows),
                }
            )
    else:
        ids = sorted(
            {
                f
                for row in qa
                for f in _declared_ids(row)
                if re.fullmatch(re.escape(ident) + r"\.rule\.\d+", f)
            },
            key=lambda f: int(f.rsplit(".", 1)[1]),
        )
        for fact_id in ids:
            rows = [
                (i, row) for i, row in enumerate(qa) if fact_id in _declared_ids(row)
            ]
            texts = {row.get("basis_fact_text", row["answer"]) for _, row in rows}
            if len(texts) != 1:
                raise ValueError(f"原规则事实的答案不一致：{fact_id}")
            result.append(
                {
                    "fact_id": fact_id,
                    "text": texts.pop(),
                    "kind": "rule",
                    "rule_index": int(fact_id.rsplit(".", 1)[1]),
                    "evidence_indices": sorted(
                        {e for _, row in rows for e in row["evidence_indices"]}
                    ),
                    "metadata": _origin_metadata(rows),
                }
            )
    calculations: dict[str, list[tuple[int, Record]]] = {}
    for i, row in enumerate(qa):
        if (
            row.get("question_type") != "calculation"
            and row.get("kind") != "计算"
            and row.get("basis_kind") != "calculation"
        ):
            continue
        references = [
            j
            for j in row["evidence_indices"]
            if entity["evidence"][j].get("kind") == "engine_execution"
        ]
        if len(references) != 1:
            raise ValueError(f"计算必须对应唯一原执行记录：{ident}/{i}")
        engine_index = references[0]
        engine = entity["evidence"][engine_index]
        parameters = row.get("parameters")
        if parameters != engine.get("parameters") or engine.get("seed", -1) < 20:
            raise ValueError(f"计算条件与原执行记录不符：{ident}/{i}")
        value = row.get("observed_answer", row.get("answer_value"))
        if value != engine["observed_answer"] or not engine.get("assertions_passed"):
            raise ValueError(f"计算答案未经原执行记录支持：{ident}/{i}")
        key = json.dumps(
            {"parameters": parameters, "seed": engine["seed"]},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        calculations.setdefault(key, []).append((i, row))
    for key, rows in calculations.items():
        row = rows[0][1]
        engine_index = next(
            j
            for j in row["evidence_indices"]
            if entity["evidence"][j].get("kind") == "engine_execution"
        )
        engine = entity["evidence"][engine_index]
        result.append(
            {
                "fact_id": f"{ident}.calculation.{key}",
                "text": row.get("basis_fact_text", row["answer"]),
                "kind": "calculation",
                "evidence_indices": sorted(
                    {j for _, r in rows for j in r["evidence_indices"]}
                ),
                "parameters": deepcopy(row["parameters"]),
                "seed": engine["seed"],
                "value": row["answer_value"],
                "engine_index": engine_index,
                "metadata": _origin_metadata(rows),
            }
        )
    if not result:
        raise ValueError(f"缺少可独立拆分的已核对事实：{ident}")
    return result


@cache
def _catalog() -> dict[str, Record]:
    missing = [str(p) for p in CATALOG_FILES if not p.is_file()]
    if missing:
        raise FileNotFoundError("能力自然问法尚未到齐：" + "、".join(missing))
    result: dict[str, Record] = {}
    for path in CATALOG_FILES:
        rows = json.loads(path.read_text())
        if set(result) & set(rows):
            raise ValueError(f"自然问法清单身份重复：{path}")
        result.update(rows)
    return result


def _short_fields(spec: Record) -> Record:
    if "short_answer" not in spec:
        return {}
    value = deepcopy(spec["short_answer"])
    kind = spec.get("answer_kind", spec.get("kind"))
    if kind not in SHORT_KINDS:
        raise ValueError(f"未知短答类型：{kind}")
    if kind == "number":
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("数值短答必须为有限数值")
    elif kind == "boolean":
        if value not in ("是", "否"):
            raise ValueError("是非短答只接受是/否")
    elif kind == "choice":
        options = spec.get("options")
        if (
            value not in ("A", "B", "C", "D")
            or not isinstance(options, list)
            or len(options) != len(set(options))
            or len(options) != 4
        ):
            raise ValueError("选择短答必须配四个不同选项及单个字母")
    else:
        names = value if kind == "names" else [value]
        if (
            not isinstance(names, list)
            or not 1 <= len(names) <= 8
            or any(
                not isinstance(s, str)
                or not s.strip()
                or re.search(r"[，,。！？；：\n]", s)
                for s in names
            )
        ):
            raise ValueError("名称短答不可使用解释句或空值")
        if sum(map(len, names)) > 80:
            raise ValueError("名称列表总长超过80字符")
    # 生命周期判断里的“保留”等是动词结论，不冒充游戏名称来凑格式题。
    if kind == "name" and value in {
        "保留",
        "移除",
        "不变",
        "相加",
        "增加",
        "减少",
        "清除",
    }:
        return {}
    result = {"short_answer": value, "answer_kind": kind}
    if kind == "choice":
        result["options"] = deepcopy(spec["options"])
    return result


def player_text(text: str) -> str:
    """清理固定版本赘词和属性分类口吻；不把分类说成实际力量变化。"""
    return (
        text.replace("临时力量状态族", "临时改变力量的状态")
        .replace("临时集中状态族", "临时改变集中的状态")
        .replace("按临时力量状态处理", "按临时改变力量的状态归类")
        .replace("在本版本中", "")
        .replace("在本版本里", "")
        .replace("本版本", "")
    )


def _make_row(fact: Record, spec: Record) -> Record:
    style = spec.get("question_style", spec.get("style"))
    question = player_text(spec["question"].strip())
    answer = player_text(spec.get("answer", fact["text"]).strip())
    if (
        style not in STYLES
        or not question
        or not answer
        or _INTERNAL_TEXT.search(question + answer)
    ):
        raise ValueError(f"问法/答案不合法：{fact['fact_id']}: {question}")
    row = deepcopy(fact["metadata"])
    row.update(
        {
            "question": question,
            "answer": answer,
            "fact_id": fact["fact_id"],
            "fact_ids": [fact["fact_id"]],
            "question_style": style,
            "evidence_indices": list(fact["evidence_indices"]),
            "basis_fact_text": fact["text"],
            "basis_fact_ids": [fact["fact_id"]],
            "basis_kind": fact["kind"],
            "naturalization_version": VERSION,
        }
    )
    if fact["kind"] == "source":
        row["source_fact_index"] = fact["source_fact_index"]
    if fact["kind"] == "calculation":
        row.update(
            parameters=deepcopy(fact["parameters"]),
            seed=fact["seed"],
            observed_answer=fact["value"],
            engine_evidence_index=fact["engine_index"],
            question_type="calculation",
            kind="计算",
        )
    if style == "reverse":
        row["reverse_basis"] = {
            "fact_ids": [fact["fact_id"]],
            "text": fact["text"],
            "evidence_indices": list(fact["evidence_indices"]),
        }
    row.update(_short_fields(spec))
    return row


def rewrite_entity(entity: Record) -> Record:
    if entity.get("category") != "powers" or entity.get("entity_id") == "GRAVITY":
        raise ValueError("能力自然化只接收保留清单内的powers实体")
    result = deepcopy(entity)
    if (
        "qa_basis" not in entity
        and entity["qa"]
        and all(q.get("naturalization_version") == VERSION for q in entity["qa"])
    ):
        if any(n != 6 for n in Counter(q["fact_id"] for q in entity["qa"]).values()):
            raise ValueError("已自然化实体的事实问法数量不是六条")
        return result
    qa: list[Record] = []
    for fact in fact_records(entity):
        if fact["kind"] == "rule":
            specs = _rule_specs(entity, fact)
        elif fact["kind"] == "calculation":
            specs = _calculation_specs(entity, fact)
        else:
            record = _catalog().get(entity["entity_id"])
            if record is None:
                raise KeyError(f"缺少状态自然问法：{entity['entity_id']}")
            groups = record.get("facts", record)
            specs = groups.get(str(fact["source_fact_index"]))
        if not isinstance(specs, list) or len(specs) != 6:
            raise ValueError(f"每条已核对事实须有六种自然问法：{fact['fact_id']}")
        rewritten = [_make_row(fact, spec) for spec in specs]
        if len({q["question"] for q in rewritten}) != 6:
            raise ValueError(f"同一事实问句重复：{fact['fact_id']}")
        qa.extend(rewritten)
    if len({q["question"] for q in qa}) != len(qa):
        raise ValueError(f"实体内存在重复或含混问句：{entity['entity_id']}")
    result["qa"] = qa
    return result


# 以下题面逐条针对原18状态的已核对规则撰写，不从小标题或固定前后缀拼题。
_NATIVE_RULE_QUESTIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    "AFTERIMAGE": (
        (
            "余像是在牌打出前还是结算后给格挡？",
            "余像看的是打牌次数，还是只看攻击牌造成了多少伤害？",
            "余像只在打出攻击牌时才给格挡吗？",
            "我有余像，这次打的是一张技能牌，牌结算后会发生什么？",
            "打完每张牌都在牌后拿格挡，有哪个状态能做到？",
            "一张能力牌刚结算完，角色先前已有余像，接下来会得到什么？",
        ),
        (
            "余像多叠几层，会增加哪部分收益？",
            "余像的层数决定每次获得的格挡，还是可触发的剩余次数？",
            "余像层数提高后，每次出牌得到的格挡也会变多吗？",
            "我已经有余像，又获得同一种效果，原有层数怎么处理？",
            "余像面板上的层数应该怎样读？",
            "想让每张牌带来的格挡更多，继续叠余像有用吗，具体改变什么？",
        ),
        (
            "余像能持续到什么时候？",
            "余像更像回合倒计时，还是能持续整场战斗的效果？",
            "余像是否每过一个回合就少一层？",
            "结束当前回合后，原有余像还能在之后的回合继续使用吗？",
            "除了主动移除，什么时点会结束余像的持续效果？",
            "我这回合没打牌，下一回合余像的层数会自然变化吗？",
        ),
        (
            "余像按打牌前还是打牌后的层数给这张牌结算格挡？",
            "余像给的格挡会同时吃敏捷加成和脆弱减成吗？",
            "新加上的余像层数能立刻为这张余像牌自己提供格挡吗？",
            "已经有余像时再打出一张余像，这张牌该按哪一刻的层数拿格挡？",
            "身上有脆弱时，余像产生的格挡怎样处理？",
            "我带着敏捷打牌，想估计余像这部分格挡，该把敏捷加进去吗？",
        ),
    ),
    "DEMON_FORM": (
        (
            "恶魔形态在什么时点增加力量？",
            "恶魔形态是在自己的回合开始加力量，还是在结束时加？",
            "拥有者每次开始自己的回合，恶魔形态都会提供力量吗？",
            "角色已有恶魔形态，现在轮到自己的新回合，力量会怎样变化？",
            "每到自己的回合开始，力量就能再长一截，能举一个这样触发的状态吗？",
            "我准备靠恶魔形态逐回合成长，每次力量增长要等到哪个时点？",
        ),
        (
            "恶魔形态的层数代表什么？",
            "叠恶魔形态提高的是每次获得的力量，还是只延长持续时间？",
            "再次施加恶魔形态能提高每回合的力量收益吗？",
            "原本已有恶魔形态，这时又获得它，之后每回合的收益怎么变？",
            "为什么同样过一个回合，不同层数的恶魔形态会带来不同力量？",
            "想让以后的回合涨更多力量，增加恶魔形态层数会影响哪项数值？",
        ),
        (
            "恶魔形态会逐回合衰减吗？",
            "恶魔形态之前给的力量是临时借用，还是会继续保留？",
            "恶魔形态触发一次后会自行减少层数吗？",
            "我已经靠恶魔形态积累了力量，继续换回合会把这部分力量收回吗？",
            "恶魔形态自身和它已经产生的力量，各怎样持续？",
            "战斗拖了几个回合，恶魔形态会因为触发得多而越来越弱吗？",
        ),
        (
            "刚获得恶魔形态时，第一份力量何时到账？",
            "对方回合开始和自己回合开始，哪个会触发恶魔形态？",
            "打出恶魔形态会在施加当下立即发放力量吗？",
            "我刚在自己的回合获得恶魔形态，还没换回合，现在能立刻享受它新给的力量吗？",
            "为什么刚加上恶魔形态后，力量没有马上变多？",
            "敌人的新回合开始了，我的恶魔形态此时会给力量吗？",
        ),
    ),
    "NOXIOUS_FUMES": (
        (
            "毒雾什么时候向敌人施加中毒？",
            "毒雾覆盖的是所有存活敌人，还是只选一个目标？",
            "毒雾会在自己的回合开始向所有存活敌人施加中毒吗？",
            "场上还活着好几个敌人，新回合开始时毒雾会怎样选目标？",
            "我想在新回合一开始给所有存活敌人上毒，可以想到什么状态？",
            "我想靠毒雾持续给整场敌人上毒，它每次在哪个时点生效？",
        ),
        (
            "毒雾的层数控制哪项数值？",
            "叠毒雾增加的是每个目标得到的中毒，还是只增加目标数量？",
            "多份毒雾会把每次施加的中毒层数加在一起吗？",
            "已有毒雾后又获得同一种效果，下次每个敌人会怎样受影响？",
            "毒雾多一层，收益应从哪方面理解？",
            "想让每次回合开始施加更多中毒，继续叠毒雾该怎样结算？",
        ),
        (
            "毒雾本身会随回合减少吗？",
            "毒雾层数和中毒层数，是同一套递减过程吗？",
            "每次中毒结算伤害时，毒雾也会跟着少一层吗？",
            "敌人的中毒刚递减过，我身上的毒雾层数会因此变化吗？",
            "毒雾持续施加中毒时，两种状态各自怎样维持？",
            "战斗进入下一轮，毒雾能否继续按原有层数工作？",
        ),
        (
            "毒雾触发时是直接攻击，还是先给敌人加中毒？",
            "毒雾的层数决定施加中毒的数值，还是决定当场的攻击伤害？",
            "毒雾这次施加本身算一次攻击伤害吗？",
            "新回合毒雾结算后，敌人刚新增的是什么？",
            "为什么不能把毒雾本次施加直接当作一段攻击来算？",
            "毒雾面对几个仍存活的敌人，会怎样按自身层数逐一处理？",
        ),
    ),
    "INFINITE_BLADES": (
        (
            "无尽刀刃在抽牌前还是抽牌后生成小刀？",
            "无尽刀刃的触发时点是每次打牌后，还是自己回合的抽牌前？",
            "无尽刀刃会在自己的回合抽牌前把小刀放进手牌吗？",
            "我的新回合刚要抽牌，已有无尽刀刃会先做什么？",
            "还没开始正常抽牌，手里就会先生成小刀，这能是哪种状态的效果？",
            "想预判下一回合手牌里有没有小刀，应该在哪个阶段查看无尽刀刃的生成？",
        ),
        (
            "无尽刀刃的层数表示什么数量？",
            "多叠无尽刀刃增加的是小刀张数，还是小刀伤害？",
            "重复获得无尽刀刃会累计每次生成的小刀数量吗？",
            "我已经有无尽刀刃，又得到一份同类效果，下次生成数量怎么处理？",
            "看到无尽刀刃层数变高，应怎样理解它每次的收益？",
            "我想每回合多拿几张小刀，增加无尽刀刃层数会改变什么？",
        ),
        (
            "无尽刀刃生成过一次之后还会继续生效吗？",
            "无尽刀刃的层数是每回合消耗，还是持续用于之后的生成？",
            "无尽刀刃每次生成小刀后会自然少一层吗？",
            "这回合已经拿到无尽刀刃的小刀，下个自己的回合还能期待什么？",
            "无尽刀刃跨回合时怎样维持层数？",
            "我连续几个回合都等它生成小刀，效果会因为触发次数变多而减弱吗？",
        ),
        (
            "无尽刀刃生成的小刀算额外抽牌吗？",
            "生成小刀与常规抽牌，谁先占据手牌位置？",
            "无尽刀刃生成的牌也受手牌容量限制吗？",
            "我的手牌快满了，新回合无尽刀刃先生成小刀，常规抽牌还没开始，该注意什么？",
            "为什么不能把无尽刀刃的层数直接当作额外抽牌张数？",
            "新回合手牌里先出现了小刀，这些牌是从抽牌堆抽来的吗？",
        ),
    ),
    "FEEL_NO_PAIN": (
        (
            "无惧疼痛靠什么动作触发格挡？",
            "无惧疼痛响应的是消耗牌，还是普通弃牌？",
            "每消耗一张牌都能触发无惧疼痛吗？",
            "我刚让一张牌被消耗，已有无惧疼痛会带来什么？",
            "消耗牌能转成格挡的状态，你能举出一个吗？",
            "我准备围绕消耗牌来防守，无惧疼痛怎样配合这个过程？",
        ),
        (
            "无惧疼痛的层数怎样转成收益？",
            "叠无惧疼痛提高的是每次格挡，还是可以消耗的牌数？",
            "多次获得无惧疼痛会让每次消耗拿到的格挡相加吗？",
            "身上已有无惧疼痛，再得到一份后，下次消耗牌会怎样变化？",
            "无惧疼痛面板上的层数应怎样理解？",
            "想让消耗同样一张牌提供更多防护，增加无惧疼痛层数有何作用？",
        ),
        (
            "无惧疼痛在触发后会被消耗掉吗？",
            "无惧疼痛是一次性的护盾，还是之后每张消耗牌还能继续触发？",
            "无惧疼痛每触发一次都会少一层吗？",
            "这一回合无惧疼痛已经给过格挡，我再消耗另一张牌还会怎样？",
            "无惧疼痛持续生效时，层数会因触发而变化吗？",
            "同一场战斗里多次消耗牌，无惧疼痛能否始终按已有层数响应？",
        ),
        (
            "虚无造成的消耗能不能触发无惧疼痛？",
            "无惧疼痛的格挡会按敏捷和脆弱修正，还是独立结算？",
            "只有主动消耗才会触发无惧疼痛吗？",
            "我身上有脆弱，回合结束又有虚无牌被消耗，无惧疼痛这部分格挡怎样处理？",
            "用无惧疼痛防守时，敏捷会不会放大它的收益？",
            "同样消耗一张牌，主动消耗与虚无消耗对无惧疼痛的触发资格有区别吗？",
        ),
    ),
    "DARK_EMBRACE": (
        (
            "黑暗之拥因什么事情让玩家抽牌？",
            "黑暗之拥看的是牌被消耗，还是仅仅被丢进弃牌堆？",
            "黑暗之拥会响应牌被消耗这件事吗？",
            "我刚消耗了一张牌，身上已有黑暗之拥，接下来会获得什么收益？",
            "如果想从消耗牌里得到抽牌收益，可以想到什么状态？",
            "想用消耗来接续手牌，黑暗之拥发挥的是哪种作用？",
        ),
        (
            "黑暗之拥的层数控制每次抽牌的哪个数值？",
            "叠黑暗之拥增加的是抽牌张数，还是消耗次数的上限？",
            "多份黑暗之拥会累计每张消耗牌带来的抽牌量吗？",
            "我已有黑暗之拥，又得到同种效果，之后每次消耗的收益怎样变化？",
            "为什么同样消耗一张牌，黑暗之拥层数高时收益更大？",
            "我想靠每次消耗补回更多手牌，应该怎样理解黑暗之拥的叠层？",
        ),
        (
            "黑暗之拥会因为触发而越来越少吗？",
            "黑暗之拥是消耗后用掉的次数，还是能够一直响应后续消耗的效果？",
            "黑暗之拥触发一次后就会少一层吗？",
            "之前已经通过黑暗之拥抽过牌，现在再消耗一张牌还会触发吗？",
            "黑暗之拥自身的持续性怎样？",
            "战斗还没结束，接下来继续消耗牌时，黑暗之拥原有层数怎样保留？",
        ),
        (
            "黑暗之拥对普通消耗和虚无消耗，抽牌时点一样吗？",
            "虚无消耗带来的黑暗之拥抽牌，是逐张立即处理还是在回合结束时汇总？",
            "不可抽牌能阻止黑暗之拥的抽牌吗？",
            "手里有牌因虚无而消耗，我带着黑暗之拥，为什么不一定在每张消耗当下就抽牌？",
            "黑暗之拥怎样记录并清理虚无消耗带来的延迟抽牌？",
            "同一回合几张牌都因虚无被消耗，黑暗之拥到回合结束时怎样处理这批抽牌？",
        ),
    ),
    "JUGGERNAUT": (
        (
            "势不可当在什么情况下造成伤害？",
            "势不可当的触发依据是实际获得格挡，还是只要打出防御类牌就行？",
            "实际获得正数格挡能触发势不可当吗？",
            "我刚获得格挡，场上还有几个存活敌人，势不可当会怎样选伤害目标？",
            "势不可当把防守动作转成哪种进攻收益？",
            "角色获得一份格挡后，势不可当会向哪个敌人发动效果？",
        ),
        (
            "势不可当的层数控制哪一部分伤害？",
            "势不可当的层数是单次伤害数值，还是获得格挡点数的倍率？",
            "多次获得势不可当会增加每次触发的伤害吗？",
            "我已经有势不可当，再叠一份后，同样获得一份格挡会有什么变化？",
            "应该怎样读势不可当状态上的数值？",
            "想提高每次拿格挡时打出去的伤害，叠势不可当改变的是哪项量？",
        ),
        (
            "势不可当触发后会减少层数吗？",
            "势不可当会随每次攻击用掉，还是可持续响应之后获得的格挡？",
            "势不可当每过一个回合就会自然少一层吗？",
            "我这回合已经触发过势不可当，下次拿到格挡时它还能工作吗？",
            "势不可当自身怎样持续？",
            "连续几个回合都在获得格挡，势不可当会因为用了很多次而衰减吗？",
        ),
        (
            "一次获得很多格挡，会让势不可当按每点格挡各触发一次吗？",
            "势不可当的伤害会受到力量、虚弱和易伤的常规攻击修正吗？",
            "拿到的格挡为零时也会触发势不可当吗？",
            "一次防御提供了很大一份格挡，势不可当应算一次触发还是很多次？",
            "估算势不可当伤害时，要不要把普通攻击的加成一起乘进去？",
            "一张牌最终没让格挡增加，身上的势不可当会因此造成伤害吗？",
        ),
    ),
    "FLAME_BARRIER": (
        (
            "火焰屏障在一段攻击结算的什么时点反击？",
            "火焰屏障是在先承受这一段伤害后反击，还是先反击再结算这一段？",
            "受到攻击后，火焰屏障会在该段伤害结算后反击攻击者吗？",
            "敌人一段攻击刚打完，角色身上有火焰屏障，随后会发生什么？",
            "有种反击是在敌人那一段攻击伤害算完以后才发生的，能举个状态例子吗？",
            "我靠火焰屏障反伤，伤害会返还给谁？",
        ),
        (
            "火焰屏障的层数代表什么？",
            "叠火焰屏障提高的是每次反击伤害，还是可承受的攻击次数？",
            "重复获得火焰屏障会把反击伤害相加吗？",
            "已有火焰屏障时又加上一份，之后每次反击会怎样变？",
            "火焰屏障面板数值应怎样用于估算反伤？",
            "想让下一次触发火焰屏障打得更痛，叠层会改变哪一项收益？",
        ),
        (
            "玩家回合得到的火焰屏障会在哪个回合结束时移除？",
            "火焰屏障是在自己的回合结束就消失，还是能覆盖紧接着的敌方回合？",
            "玩家获得火焰屏障后，它会在这个玩家回合结束立即移除吗？",
            "我刚在自己的回合获得火焰屏障，准备结束回合，敌人接下来攻击时还能触发吗？",
            "火焰屏障为什么通常能保护随后那一轮敌人的攻击？",
            "敌方回合已经结束，玩家此前的火焰屏障还会继续留着吗？",
        ),
        (
            "把攻击完全格挡住，也能触发火焰屏障反击吗？",
            "多段攻击碰到火焰屏障，是逐段反击还是整次只反击一次？",
            "火焰屏障一定要实际扣血才会反击吗？",
            "敌人的攻击全被格挡吸收，身上的火焰屏障这时会怎样响应？",
            "火焰屏障的反击会不会继续引发同类攻击反伤？",
            "面对一串连续命中的攻击段数，应该怎样数火焰屏障的触发？",
        ),
    ),
    "VIGOR": (
        (
            "活力会增强拥有者接下来的什么动作？",
            "活力是强化下一条真正执行的攻击，还是只要打出任意牌就发动？",
            "活力瞄准的是拥有者下一条实际执行的攻击指令吗？",
            "我身上有活力，准备发动一次自己的攻击，这份状态会起什么作用？",
            "活力的基本用途是什么？",
            "想把活力留给接下来的出手，它针对的是哪类实际行动？",
        ),
        (
            "活力层数怎样加进伤害？",
            "多段攻击的活力是每段加伤，还是只多出一段攻击？",
            "多次获得活力会把额外伤害层数相加吗？",
            "角色已经有活力，再获得同一种效果，接下来的基础伤害会怎样受影响？",
            "活力面板上的数值，应加在每段伤害的哪个位置？",
            "我想提高同一条攻击的每段伤害，继续叠活力会怎样作用？",
        ),
        (
            "活力在攻击开始和结束时分别怎样处理？",
            "活力的消耗时点是发动攻击之前，还是这条攻击指令结束后？",
            "活力不用掉就会在换回合时自然衰减吗？",
            "我决定这回合先不攻击，把活力留到之后，它会怎样保留？",
            "为什么一条攻击已经开始后，要按开始时锁定的活力数值结算？",
            "攻击刚执行完，刚才为它锁定的那份活力会怎样变化？",
        ),
        (
            "活力能给同一张多段攻击的每一段加伤吗？",
            "玩家自己的攻击与奥斯提的攻击，哪一种会消费玩家活力？",
            "只要牌的类型写着攻击，即使没执行攻击指令也会消费活力吗？",
            "我带着活力却先打出一张技能牌，活力会被这张技能用掉吗？",
            "活力遇到完全没有实际攻击指令的攻击牌时怎样处理？",
            "我让奥斯提出手、玩家本人并未发起攻击，玩家的活力会怎样？",
        ),
    ),
    "BUFFER": (
        (
            "缓冲阻止的是什么损失？",
            "缓冲是直接增加格挡，还是阻止本来会发生的生命损失？",
            "缓冲能够阻止拥有者一次本来为正数的生命损失吗？",
            "一次伤害本来会让角色扣血，身上有缓冲会起什么作用？",
            "本来会扣血的一次生命损失被整个阻止，有哪个状态能起这个作用？",
            "我想保护即将被扣掉的生命，缓冲提供的防护是哪一种？",
        ),
        (
            "缓冲层数表示伤害点数还是阻止次数？",
            "叠缓冲增加的是可保护的次数，还是单次格挡数值？",
            "再次施加缓冲会增加可阻止生命损失的次数吗？",
            "角色已有缓冲，又得到一份同类效果，保护资源怎样累积？",
            "怎样从缓冲的层数看出它还能发挥几次作用？",
            "我想让缓冲多挡几次，增加层数具体增加什么？",
        ),
        (
            "缓冲什么时候会少一层？",
            "缓冲是每回合自然递减，还是实际阻止损失才减少次数？",
            "缓冲每过一个自己的回合都会自然减少吗？",
            "缓冲刚实际阻止过一次生命损失，这份状态会怎样变化？",
            "最后一层缓冲被用掉后，会怎样处理这项状态？",
            "这轮没有任何需要缓冲阻止的生命损失，下轮还能保留原来的次数吗？",
        ),
        (
            "攻击被格挡完全吸收后，还会消费缓冲吗？",
            "多段攻击能逐段用掉缓冲，还是一层保护整张攻击牌？",
            "格挡后生命损失已经为零，缓冲也一定要少一层吗？",
            "我用格挡挡住了这次攻击，本来就不会扣血，缓冲应怎样处理？",
            "在判断是否消耗缓冲前，先要看哪些结算结果？",
            "一张牌有多个会造成生命损失的攻击段，缓冲的保护次数应怎样逐段计算？",
        ),
    ),
    "BARRICADE": (
        (
            "壁垒会阻止哪一种格挡移除？",
            "壁垒保留的是回合开始时的格挡，还是把攻击伤害直接取消？",
            "身上有壁垒时，自己的回合开始还会照常清空格挡吗？",
            "我带着剩余格挡进入下个自己的回合，壁垒会怎样处理它？",
            "壁垒的基本防守作用是什么？",
            "角色已经攒了格挡，准备结束这一轮等待下次行动，壁垒能保住哪个时点的格挡？",
        ),
        (
            "壁垒需要靠高层数才能保留格挡吗？",
            "壁垒的效果看它是否存在，还是每层都把保留格挡放大一次？",
            "壁垒叠得更多会把保留的格挡翻倍吗？",
            "角色已经有壁垒，状态上的数值又增加了，保留格挡的功能会更强吗？",
            "应该把壁垒理解为开关，还是一种格挡倍率？",
            "我只想让回合开始时的格挡留下来，壁垒是否存在与它的层数分别有什么意义？",
        ),
        (
            "壁垒能维持到什么时候？",
            "壁垒是逐回合倒计时，还是持续到战斗结束或被移除？",
            "壁垒每过一个回合就会自然少一层吗？",
            "带着壁垒连续换了几个回合，状态会因为时间经过而自然减弱吗？",
            "壁垒会因自然经过回合而结束吗？",
            "我打算打一场较长的战斗，壁垒的持续效果怎样保持？",
        ),
        (
            "有壁垒时，被攻击消耗的格挡会自动补回来吗？",
            "壁垒阻止的是开回合清空，还是连攻击正常消耗格挡也一起阻止？",
            "敌人的攻击还能正常消耗壁垒拥有者的格挡吗？",
            "我的格挡被敌人打掉一部分，下一回合壁垒会把损失的部分恢复吗？",
            "为什么不能把壁垒当作格挡永远不会减少？",
            "角色有壁垒却仍被攻击磨掉格挡，这符合它的效果吗？",
        ),
    ),
    "BLUR": (
        (
            "残影怎样影响下个回合的格挡清空？",
            "残影保留的是之后回合开始的格挡，还是立即额外获得一份格挡？",
            "残影能阻止拥有者接下来的回合开始时清空格挡吗？",
            "我有格挡和残影，接下来进入自己的新回合，这些格挡会怎样处理？",
            "残影的基本防守用途是什么？",
            "我想把目前的格挡带到后面的回合，残影能阻止哪个结算动作？",
        ),
        (
            "残影的层数表示什么？",
            "叠残影增加的是持续的回合开始次数，还是把格挡数值放大？",
            "再次获得残影会延长保留格挡的持续时间吗？",
            "已有残影时又得到同种效果，后面能保留格挡的时长怎样改变？",
            "残影面板上的层数该怎样读？",
            "我想让格挡跨过更多次自己的回合开始，继续叠残影改变的是哪一项？",
        ),
        (
            "残影在自己的回合开始先保格挡，还是先扣层数？",
            "最后一层残影是先保护这次格挡再消失，还是先消失导致格挡清空？",
            "一层残影能先保住格挡，再因递减而移除吗？",
            "我的残影刚好剩最后一层，进入新回合时，格挡和残影分别怎样结算？",
            "残影每次减少层数的顺序是什么？",
            "自己的新回合已经开始，残影保留过格挡后，还要怎样更新层数？",
        ),
        (
            "敌人的回合开始会扣掉玩家残影层数吗？",
            "残影能阻止格挡被攻击消耗，还是只帮助它跨过回合开始？",
            "残影拥有者仍会因敌人的攻击而消耗格挡吗？",
            "我带着残影进入敌人的行动阶段，单是敌人回合开始会让残影少一层吗？",
            "为什么有残影时，敌人依然能打掉已经保留的格挡？",
            "角色用残影留下了格挡，之后又挨了一次攻击，这份格挡会怎样消耗？",
        ),
    ),
    "RITUAL": (
        (
            "仪式在什么时点给予力量？",
            "仪式是在拥有者回合开始加力量，还是回合结束时加？",
            "仪式会在拥有者的回合结束时给予力量吗？",
            "敌人身上已有仪式，它自己的回合走到结束时会获得什么？",
            "能在拥有者的回合结束时让力量增长的状态，你能举个例子吗？",
            "我想靠仪式持续成长，应关注每轮的哪个结束时点？",
        ),
        (
            "仪式的层数决定什么数值？",
            "叠仪式增加的是每次获得的力量，还是只增加可触发次数？",
            "重复获得仪式能叠加每次增加的力量吗？",
            "拥有者原本已有仪式，现在再得到同种效果，之后每次收益怎么变？",
            "怎样从仪式的层数理解每次力量增长？",
            "如果想让仪式每次发放更多力量，增加层数会影响什么？",
        ),
        (
            "仪式触发之后会自然减少层数吗？",
            "仪式是发完一次力量就减弱，还是会继续积累力量？",
            "每次得到仪式的力量，仪式本身也会少一层吗？",
            "敌人已经连续几轮用仪式获得力量，之后还能按原层数继续增长吗？",
            "仪式自身的持续性怎样？",
            "一场战斗拖得更久，仪式已经产生的力量和之后的收益怎样累积？",
        ),
        (
            "敌人刚获得仪式，为什么第一次回合结束可能不加力量？",
            "玩家和敌人新获得仪式后，第一次回合结束的收益一样吗？",
            "敌人新获得仪式后，第一次自己的回合结束就一定会得到力量吗？",
            "敌人刚把仪式加到自己身上，这个回合马上结束，首次收益怎样处理？",
            "玩家新获得仪式也要跳过第一次回合结束吗？",
            "敌人的仪式已经跨过首次延迟，下一次它的回合结束该怎样触发？",
        ),
    ),
    "PLATING": (
        (
            "覆甲在哪个阶段提供格挡？",
            "覆甲给格挡是在拥有者回合结束前，还是通常抽牌之后立即给？",
            "覆甲会在拥有者回合结束前按当前层数提供格挡吗？",
            "我的回合即将结束，身上已有覆甲，此时会补上什么防护？",
            "覆甲的基本作用怎样结算？",
            "敌人自己的回合快结束了，它带着覆甲，接下来会得到什么？",
        ),
        (
            "覆甲层数怎样对应格挡收益？",
            "叠覆甲增加的是格挡点数，还是让同一回合结束多发生一次？",
            "同种覆甲多次施加后，数值会相加吗？",
            "角色原来有覆甲，又获得一份，之后结算格挡时怎样合并？",
            "看到覆甲数值变高，应该怎样理解它提供的防护？",
            "我想让每次回合结束获得更多覆甲格挡，继续叠层会改变什么？",
        ),
        (
            "单人战斗中，玩家和敌人的覆甲何时减少层数？",
            "敌人的覆甲首轮与第二轮以后的递减方式一样吗？",
            "玩家的额外回合也会让覆甲减少一层吗？",
            "敌人刚经历战斗第一轮，它的覆甲是否已经按常规轮次扣层？",
            "敌人回合结束拿格挡时，应按本轮递减前还是递减后的覆甲层数？",
            "我因为额外回合又开始一次自己的回合，覆甲的层数会怎样更新？",
        ),
        (
            "敌人首轮会在玩家回合开始时获得覆甲格挡吗？",
            "覆甲格挡会受到敏捷和脆弱修正，还是按自身数值独立处理？",
            "沉睡即将结束并移除覆甲时，还会再发这次覆甲格挡吗？",
            "玩家回合刚开始，敌人仍处于首轮且有覆甲，此时它的格挡怎样变化？",
            "我带着脆弱，覆甲提供的格挡要不要被削减？",
            "敌人的沉睡这次就要结束，连同覆甲一起移除时，该次覆甲收益怎样处理？",
        ),
    ),
    "CURL_UP": (
        (
            "蜷身被卡牌攻击命中后，什么时候才获得格挡？",
            "蜷身是挨到第一段就立刻加格挡，还是等整张牌完成结算？",
            "蜷身会在命中它的整张攻击牌结算完后获得格挡吗？",
            "一张多段攻击正在打带蜷身的敌人，它的新格挡会在哪个时点出现？",
            "蜷身的受击反应怎样安排结算时机？",
            "我刚用一张卡牌命中蜷身敌人，为什么要等这张牌全部结算后再看新增格挡？",
        ),
        (
            "蜷身的层数控制什么？",
            "蜷身数值表示本次获得的格挡，还是可重复触发的次数？",
            "蜷身层数越高就意味着能多触发几次吗？",
            "敌人面板上蜷身的数值增加了，应该怎样理解这项变化？",
            "估计蜷身触发后的防护，要怎样使用它的层数？",
            "我准备攻击一个蜷身数值很高的敌人，增加的是哪部分防御收益？",
        ),
        (
            "蜷身获得格挡后会怎样处理自己？",
            "蜷身能在每次受击后反复触发，还是提供一次格挡后就移除？",
            "蜷身触发后会立即被移除吗？",
            "这只敌人的蜷身已经给过格挡，我再打它时还能触发原来那份蜷身吗？",
            "为什么同一份蜷身通常只能发挥一次作用？",
            "敌人刚因蜷身拿到格挡，接下来这项状态还会留在身上吗？",
        ),
        (
            "攻击完全被原有格挡挡住，还会触发蜷身吗？",
            "同一张多段攻击的后续段，会不会撞上刚触发的蜷身格挡？",
            "蜷身一定要实际扣血才会触发吗？",
            "我的攻击全被敌人的旧格挡吸收了，它有蜷身，牌结束后还会发生什么？",
            "蜷身提供的格挡会受敏捷或脆弱修正吗？",
            "我要用多段攻击打蜷身敌人，应该把新格挡算在整张牌之中还是之后？",
        ),
    ),
    "REGEN": (
        (
            "再生会在拥有者回合的什么阶段回复生命？",
            "再生的回复是在回合结束前，还是等对方的回合才发生？",
            "再生会在拥有者回合结束前回复生命吗？",
            "我带着再生准备结束自己的回合，生命值会在何时受到这项状态影响？",
            "再生的主要作用是什么？",
            "敌人拥有再生，它自己的回合快结束时会发生什么？",
        ),
        (
            "再生的层数怎样决定当前回复量？",
            "叠再生提高的是本次回复数值，还是只让回复次数变多？",
            "再次施加再生会把它的数值相加吗？",
            "拥有者身上已有再生，又获得一份，接下来的回复量怎样合并？",
            "再生状态上的数值应怎样解释？",
            "我想让下一次再生回复更多生命，增加层数会改变什么？",
        ),
        (
            "再生是先回复生命还是先减少层数？",
            "再生的回复依据当前层数，还是递减后的层数？",
            "再生每次会先回复，再少一层吗？",
            "再生刚好只剩最后一层，拥有者结束回合时会怎样回复和移除？",
            "再生的数值为什么会在连续回合中变化？",
            "这次再生已经回复完生命，它本身的层数接下来怎样处理？",
        ),
        (
            "本版本再生与回合结束时的手牌效果、弃牌是什么先后顺序？",
            "再生的回复能超过生命上限，还是会受上限约束？",
            "已经死亡的拥有者还能靠再生这个触发复活吗？",
            "我带着再生结束回合，手里还有结束时触发的牌，回复会排在这些牌之前还是之后？",
            "生命只缺一小部分时，再生会怎样处理超出上限的回复？",
            "如果拥有者已经死亡，轮到再生原本的回复时点会怎样？",
        ),
    ),
    "ENRAGE": (
        (
            "玩家做什么会让激怒的敌人获得力量？",
            "激怒是在技能牌结束后增加敌人力量，还是在技能打出前增加？",
            "玩家打出技能牌后，携带激怒的存活敌人会获得力量吗？",
            "我刚打完一张技能牌，敌人身上有激怒，接下来它会得到什么？",
            "玩家打技能，敌人反而跟着长力量，这可以由什么状态触发？",
            "面对激怒敌人，连续使用技能为什么会让它成长？",
        ),
        (
            "激怒的层数控制哪项收益？",
            "叠激怒提高的是每张技能牌给予的力量，还是敌人可攻击的次数？",
            "多份激怒会把每次给予的力量相加吗？",
            "敌人已有激怒，又加上一份，玩家下次打技能时它的收益怎样改变？",
            "应该怎样理解敌人激怒面板上的数值？",
            "同样打出一张技能牌，激怒层数更高的敌人会在哪项数值上获益更多？",
        ),
        (
            "激怒会因一次触发而减少层数吗？",
            "激怒带来的力量会被收回，还是继续保留？",
            "换一个回合会让激怒自然减少吗？",
            "敌人已经因几张技能牌获得力量，接下来激怒和这些力量各怎样持续？",
            "激怒的持续性怎样影响长战斗？",
            "这一轮已经触发过激怒，下一轮玩家继续打技能，原效果还能响应吗？",
        ),
        (
            "攻击牌和能力牌会触发激怒吗？",
            "激怒给的是携带者敌人的力量，还是打牌玩家的力量？",
            "玩家打出能力牌也会触发激怒吗？",
            "我面对激怒敌人，这次改打攻击牌，是否仍会因为激怒让它加力量？",
            "激怒触发时，力量应该记到谁身上？",
            "玩家打完一张技能后看见敌人力量增加，为什么不能把这份力量算给玩家？",
        ),
    ),
    "THORNS": (
        (
            "荆棘是在受到这一段伤害前还是之后反击？",
            "荆棘的反击时机是该段伤害结算之前，还是等整张攻击结束？",
            "荆棘会在该段伤害结算前反击攻击者吗？",
            "攻击正要命中携带荆棘的拥有者，在这段伤害结算之前会发生什么？",
            "反伤在敌人那段攻击伤害之前先算，能想到哪种状态？",
            "我用荆棘反伤，反击伤害会发向谁？",
        ),
        (
            "荆棘的层数表示什么？",
            "叠荆棘增加的是每次反击伤害，还是只提高触发次数？",
            "多次施加荆棘会把反击伤害数值相加吗？",
            "原本有荆棘，又获得同种效果，下一次反击会怎样受影响？",
            "应该怎样用荆棘面板上的数值判断反伤？",
            "我想提高每次被攻击时打回去的伤害，增加荆棘层数会改变什么？",
        ),
        (
            "荆棘反击之后会减少层数吗？",
            "荆棘会在回合结束消失，还是能继续保留？",
            "荆棘每反击一次就会少一层吗？",
            "这个回合荆棘已经反击了几次，后面的回合还能按原层数生效吗？",
            "荆棘会因自然结束回合而移除吗？",
            "敌方回合结束了，角色此前的荆棘会怎样持续？",
        ),
        (
            "攻击被完全格挡时，荆棘还会反击吗？",
            "多段攻击碰到荆棘，是按每段反击还是只算一次？",
            "完全挡住攻击也能触发荆棘反击吗？",
            "我有足够格挡挡住攻击并带着荆棘，还能让攻击者受到反伤吗？",
            "本版本万向斩的溅射与普通无加成效果伤害，对荆棘的触发有何区别？",
            "我想用非攻击的效果伤害绕开荆棘，为什么还需要留意万向斩的溅射例外？",
        ),
    ),
}

_NATIVE_VERDICTS = {
    "AFTERIMAGE": (False, True, False, False),
    "DEMON_FORM": (True, True, False, False),
    "NOXIOUS_FUMES": (True, True, False, False),
    "INFINITE_BLADES": (True, True, False, True),
    "FEEL_NO_PAIN": (True, True, False, False),
    "DARK_EMBRACE": (True, True, False, True),
    "JUGGERNAUT": (True, True, False, False),
    "FLAME_BARRIER": (True, True, False, False),
    "VIGOR": (True, True, False, False),
    "BUFFER": (True, True, False, False),
    "BARRICADE": (False, False, False, True),
    "BLUR": (True, True, True, True),
    "RITUAL": (True, True, False, False),
    "PLATING": (True, True, True, False),
    "CURL_UP": (True, False, True, False),
    "REGEN": (True, True, True, False),
    "ENRAGE": (True, True, False, False),
    "THORNS": (True, True, False, True),
}
_REVERSE_RULES = {
    "AFTERIMAGE",
    "DEMON_FORM",
    "NOXIOUS_FUMES",
    "INFINITE_BLADES",
    "FEEL_NO_PAIN",
    "DARK_EMBRACE",
    "FLAME_BARRIER",
    "BUFFER",
    "RITUAL",
    "ENRAGE",
    "THORNS",
}
_COMPARISON_LEADS = {
    "AFTERIMAGE": "这部分格挡不受敏捷和脆弱影响。",
    "FEEL_NO_PAIN": "这部分格挡不受敏捷或脆弱影响。",
    "DARK_EMBRACE": "虚无消耗先计数，在己方回合结束时批量抽牌。",
    "JUGGERNAUT": "不受这些常规攻击修正。",
    "FLAME_BARRIER": "按攻击的每一段分别触发。",
    "VIGOR": "奥斯提发动的攻击不会消费玩家的活力。",
    "BUFFER": "多段攻击可能按每段生命损失分别消费次数。",
    "BARRICADE": "只阻止回合开始清空，不阻止攻击消耗。",
    "BLUR": "攻击依然能正常消耗格挡。",
    "RITUAL": "不同，敌人有首次延迟，玩家没有这次延迟。",
    "PLATING": "覆甲格挡不受敏捷或脆弱修正。",
    "CURL_UP": "后续段不会被新蜷身格挡吸收。",
    "REGEN": "回复受生命上限约束。",
    "ENRAGE": "力量给携带激怒的敌人。",
    "THORNS": "多段攻击逐段反击。",
}


def _rule_specs(entity: Record, fact: Record) -> list[Record]:
    ident, index = entity["entity_id"], fact["rule_index"]
    try:
        questions = _NATIVE_RULE_QUESTIONS[ident][index]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"缺少已验证规则的独立问法：{fact['fact_id']}") from exc
    styles = ["direct", "comparison", "yes_no", "scenario", "direct", "scenario"]
    result = [
        {"question": question, "answer": fact["text"], "question_style": style}
        for question, style in zip(questions, styles, strict=True)
    ]
    verdict = "是" if _NATIVE_VERDICTS[ident][index] else "否"
    result[2].update(
        answer=f"{verdict}。{fact['text']}", short_answer=verdict, answer_kind="boolean"
    )
    if index == 0 and ident in _REVERSE_RULES:
        result[4].update(
            question_style="reverse",
            answer=entity["name"],
            short_answer=entity["name"],
            answer_kind="name",
        )
    if index == 3 and ident in _COMPARISON_LEADS:
        result[1]["answer"] = _COMPARISON_LEADS[ident] + fact["text"]
    return result


def _calculation_specs(entity: Record, fact: Record) -> list[Record]:
    ident = entity["entity_id"]
    a, n = fact["parameters"]["amount"], fact["parameters"]["count"]
    value = fact["value"]
    engine = entity["evidence"][fact["engine_index"]]
    block = engine["before"]["player"]["block"]
    estimate = value + 1
    proposed = value if a % 2 == 0 else estimate
    questions = {
        "AFTERIMAGE": (
            f"我有{a}层余像、7点敏捷和2层脆弱，连续打出{n}张打击，光靠余像能拿到几点格挡？",
            f"{n}张打击依次结算，角色的余像是{a}层，另有7点敏捷和2层脆弱。余像新增格挡合计多少？",
            f"角色带着7点敏捷和2层脆弱，准备把{n}张打击都打出去；已有{a}层余像，这串出牌会带来几点余像格挡？",
            f"这回合我打了{n}次打击，身上一直是{a}层余像、7点敏捷和2层脆弱。把每次的余像格挡合起来是多少？",
            f"在{a}层余像、7点敏捷和2层脆弱下打出{n}张打击，有人估计余像共给{estimate}点格挡。这个估计偏高还是偏低？",
            f"我有7点敏捷、2层脆弱和{a}层余像，只打出{n}张打击。余像累计新增格挡是{proposed}点，这个结果对吗？",
        ),
        "FEEL_NO_PAIN": (
            f"{a}层无惧疼痛下，{n}张小刀先后打出并消耗；角色还有7点敏捷和2层脆弱。这些消耗给几点格挡？",
            f"我有7点敏捷、2层脆弱和{a}层无惧疼痛，依次用掉{n}张小刀。无惧疼痛总共提供几点格挡？",
            f"这回合准备用完{n}张小刀再结束，身上的无惧疼痛为{a}层，敏捷7点、脆弱2层。所有小刀消耗后能赚到几点格挡？",
            f"一张接一张打出{n}张小刀，它们随后都消耗。角色已有{a}层无惧疼痛、7点敏捷和2层脆弱，新增格挡是多少？",
            f"角色有{a}层无惧疼痛、7点敏捷和2层脆弱；打出并消耗{n}张小刀后，把这部分格挡算成{estimate}点会高估还是低估？",
            f"在7点敏捷、2层脆弱及{a}层无惧疼痛下，打完并消耗{n}张小刀会新增{proposed}点格挡吗？",
        ),
        "DEMON_FORM": (
            f"恶魔形态已有{a}层，之后经历{n}次自己的回合开始，它一共增加几点力量？",
            f"连续{n}次己方回合开始都触发{a}层恶魔形态，累计力量收益是多少？",
            f"我打算再等{n}个自己的回合开始时点，已有的{a}层恶魔形态能让我多拿几点力量？",
            f"角色一直保留{a}层恶魔形态，已经跨过{n}次己方回合开始。只计算它带来的新增力量，应记多少？",
            f"{a}层恶魔形态连续经过{n}次己方回合开始，把累计力量算成{estimate}点比实际多还是少？",
            f"恶魔形态为{a}层，触发了{n}次自己的回合开始。说它总计增加{proposed}点力量，正确吗？",
        ),
        "NOXIOUS_FUMES": (
            f"我有{a}层毒雾，敌人原先没有中毒；下个自己的回合开始后，它会有几层中毒？",
            f"新回合触发{a}层毒雾，一个原本未中毒的敌人会新增几层中毒？",
            f"我准备结束回合等下一轮毒雾生效，毒雾当前{a}层，目标原本没有中毒。下次己方回合开始时能给它几层？",
            f"一个没有中毒的敌人活到了我的下个回合开始，我仍有{a}层毒雾。这次施加后中毒数值是多少？",
            f"原本没有中毒的敌人受到我{a}层毒雾的一次回合开始效果，把它的中毒记成{estimate}层，是多记还是少记？",
            f"我的{a}层毒雾在下个己方回合开始结算，原本未中毒的敌人会变成{proposed}层中毒吗？",
        ),
        "INFINITE_BLADES": (
            f"无尽刀刃是{a}层，下一次抽牌前手牌空着，本次会生成几张小刀？",
            f"空手进入新回合的生成阶段，{a}层无尽刀刃会先往手里加多少张小刀？",
            f"我想预留下一回合的小刀位置，已有{a}层无尽刀刃，抽牌前手牌为空。要给本次新生成的小刀留几个位置？",
            f"常规抽牌还没开始，空手的角色先触发了{a}层无尽刀刃，这时新出现的小刀有几张？",
            f"手牌空着时触发一次{a}层无尽刀刃，如果把生成小刀数记成{estimate}张，会多算还是少算？",
            f"{a}层无尽刀刃在空手时进入下一次抽牌前的生成阶段，它会生成{proposed}张小刀吗？",
        ),
        "DARK_EMBRACE": (
            f"黑暗之拥有{a}层，依次打出并消耗{n}张小刀，抽牌堆足够且手牌不满。这些消耗一共抽几张牌？",
            f"{n}张小刀都打出并消耗，角色已有{a}层黑暗之拥；牌堆和手牌空间足够，抽牌收益合计多少张？",
            f"我准备靠黑暗之拥接续手牌，它当前有{a}层。把手里的{n}张小刀依次用完并消耗后，牌堆足够、手牌不满时共能抽几张？",
            f"角色带着{a}层黑暗之拥，连续消耗了刚打出的{n}张小刀。只统计这些消耗引起的抽牌，且不会缺牌或满手，张数是多少？",
            f"{a}层黑暗之拥配合打出并消耗{n}张小刀，牌堆和手牌空间都足够。把抽牌总数算成{estimate}张偏多还是偏少？",
            f"有{a}层黑暗之拥，打出并消耗{n}张小刀，牌堆足够且手牌未满，累计会抽{proposed}张牌吗？",
        ),
        "JUGGERNAUT": (
            f"只有一个无格挡敌人，我有{a}层势不可当，连续用{n}张防御各获得5点格挡，它累计受到几点势不可当伤害？",
            f"{n}次各5点的防御格挡触发了{a}层势不可当，场上只有一个无格挡敌人，累计伤害是多少？",
            f"我打算用{n}张防御抵挡敌人，每张获得5点格挡；身上有{a}层势不可当，唯一敌人没格挡。这套防守能附带几点伤害？",
            f"场上只剩一个没有格挡的敌人，角色的{a}层势不可当随着{n}张防御各提供5点格挡而连续触发。敌人因此失去几点生命？",
            f"只有一个无格挡敌人时，{a}层势不可当因{n}张防御各给5点格挡而触发。估计共造成{estimate}点伤害，是高估还是低估？",
            f"角色有{a}层势不可当，{n}张防御每张给5点格挡，唯一敌人没有格挡。势不可当造成的总伤害为{proposed}点，对吗？",
        ),
        "FLAME_BARRIER": (
            f"玩家有{a}层火焰屏障及100点格挡，完全挡住一次12点单段攻击，反击造成几点伤害？",
            f"一段12点攻击被100点格挡全部挡住，角色已有{a}层火焰屏障。这一段引发的反伤是多少？",
            f"我准备顶着100点格挡接敌人一下12点攻击，身上有{a}层火焰屏障。虽然不会扣血，攻击者会受到几点反击？",
            f"敌人刚用12点单段攻击打中带100点格挡的玩家，伤害全被挡下，玩家的火焰屏障为{a}层。这次反击该记几点？",
            f"100点格挡完全挡住一次12点攻击，玩家有{a}层火焰屏障；若把反伤算成{estimate}点，是多算还是少算？",
            f"带着{a}层火焰屏障和100点格挡，完全挡住一次12点单段攻击，也会反击{proposed}点伤害吗？",
        ),
        "VIGOR": (
            f"我有{a}层活力，用{n}点能量打出未升级旋风斩，每段基础伤害5点，敌人没格挡，整张牌打多少伤害？",
            f"旋风斩消耗{n}点能量，每段基础5点；角色已有{a}层活力，目标没有格挡。所有攻击段合计扣掉几点生命？",
            f"我准备把{a}层活力用于一次旋风斩，投入{n}点能量，未升级每段基础伤害为5。打向无格挡敌人能造成几点伤害？",
            f"一个没格挡的敌人吃完了这张旋风斩：角色原有{a}层活力，花了{n}点能量，每段基础5点。整张牌的伤害总和是多少？",
            f"角色有{a}层活力，以{n}点能量打出每段基础5点的旋风斩，目标没有格挡。把总伤害算成{estimate}点会高估还是低估？",
            f"{a}层活力配上{n}能量的未升级旋风斩，每段基础5点，面对无格挡敌人合计能造成{proposed}点伤害吗？",
        ),
        "CURL_UP": (
            f"敌人有{a}层蜷身且原本没格挡，{n}能量的未升级旋风斩每段基础伤害5点，打完后敌人失去几点生命？",
            f"我用{n}点能量打出旋风斩，每段基础5点，敌人原有{a}层蜷身但没有格挡。整张牌累计扣血多少？",
            f"准备对一个没格挡、带{a}层蜷身的敌人用旋风斩，投入{n}点能量，每段基础5点。预期这张牌能打掉它几点生命？",
            f"这只敌人在旋风斩前只有{a}层蜷身、没有格挡；旋风斩用了{n}点能量，各段基础5点。全部攻击结束后，该累计损失多少生命？",
            f"对无格挡且有{a}层蜷身的敌人，打出{n}能量、每段基础5点的旋风斩。若说它掉了{estimate}点生命，是多算还是少算？",
            f"敌人原本无格挡并带{a}层蜷身，承受{n}能量、每段基础5点的旋风斩后，会失去{proposed}点生命吗？",
        ),
        "BUFFER": (
            f"敌人只靠{a}层缓冲防护，连续受到{a + n}张小刀各4点伤害，最后损失几点生命？",
            f"{a + n}张小刀依次命中，每张伤害4点，目标没有格挡、只有{a}层缓冲。累计实际扣血多少？",
            f"我想用小刀把敌人的缓冲打穿，它有{a}层、没有格挡。我能连续打出{a + n}张各4点伤害的小刀，这次会削掉它几点生命？",
            f"敌人在这串小刀开始前有{a}层缓冲，除此之外没格挡；{a + n}次小刀伤害各为4点。打完这串后生命总共少了多少？",
            f"有{a}层缓冲而没格挡的目标，连吃{a + n}张各4点伤害的小刀，若预计扣血{estimate}点，是高估还是低估？",
            f"{a}层缓冲、没有格挡的敌人，连续承受{a + n}张各4点的小刀后，实际会损失{proposed}点生命吗？",
        ),
        "BARRICADE": (
            f"我有壁垒和{block}点格挡，敌人先攻击12点，再轮到我的新回合。那时还剩几点格挡？",
            f"角色攒下{block}点格挡并已有壁垒，承受12点攻击后进入己方回合，保留下来的格挡数值是多少？",
            f"我准备用壁垒把格挡带到下一轮，眼下有{block}点，敌人会先打12点。下次行动开始时能留下多少？",
            f"敌人的12点攻击打在{block}点格挡上，角色带着壁垒；等自己的回合开始后，格挡面板应显示几点？",
            f"壁垒玩家原有{block}点格挡，先挨12点攻击再开自己的新回合，把剩余格挡记成{estimate}点是多记还是少记？",
            f"角色已有壁垒与{block}点格挡，承受一次12点攻击后进入新回合，格挡会保留为{proposed}点吗？",
        ),
        "BLUR": (
            f"我有{a}层残影和{block}点格挡，敌人先打12点，下一次自己的回合开始还剩几点格挡？",
            f"{block}点格挡先吸收12点攻击，角色身上还有{a}层残影。进入下个己方回合时保留多少格挡？",
            f"我想靠{a}层残影留下这轮的防护，目前有{block}点格挡，敌人接着打12点。下轮开始还能用几点格挡？",
            f"敌人已经对带{a}层残影的角色打了12点，打之前格挡是{block}点。轮到角色的新回合，剩余格挡是多少？",
            f"{a}层残影、{block}点格挡的角色挨12点攻击后开新回合，把留下的格挡算成{estimate}点，比实际多还是少？",
            f"角色有{a}层残影及{block}点格挡，承受一次12点攻击再进入己方回合，会留下{proposed}点格挡吗？",
        ),
        "RITUAL": (
            f"敌人已有{a}层仪式，首次延迟已过，之后{n}次它自己的回合结束一共增加几点力量？",
            f"连续经过{n}次敌人回合结束，它一直有{a}层仪式且不处于首次延迟。仪式的力量收益合计多少？",
            f"我准备让这个有{a}层仪式的敌人再行动{n}轮，仪式首次延迟早已过去。到这些己方回合结束后，它会因仪式多出几点力量？",
            f"这份{a}层仪式已经进入正常触发阶段，接着在敌人自己的{n}次回合结束时触发。累计新增力量该记多少？",
            f"{a}层仪式已过首次延迟，经过{n}次敌人自己的回合结束，把仪式带来的力量记成{estimate}点是高估还是低估？",
            f"不考虑首次延迟，敌人的{a}层仪式在接下来的{n}次己方回合结束时，总共会增加{proposed}点力量吗？",
        ),
        "PLATING": (
            f"我带{a}层覆甲结束回合，接下来敌人发动12点单段攻击。覆甲新给的格挡吸收了几点伤害？",
            f"敌人即将打12点，在此之前玩家刚以{a}层覆甲结束自己的回合。单看这份覆甲格挡，替玩家挡掉多少？",
            f"我准备结束回合，让{a}层覆甲先补格挡再接敌人一下12点攻击。这次覆甲能替我少挨几点伤害？",
            f"玩家回合结束时只有{a}层覆甲提供新格挡，紧接着受到12点单段攻击。这份新增防护的吸收量是多少？",
            f"{a}层覆甲在回合结束先给格挡，随后承受12点单段攻击；把它吸收的伤害估成{estimate}点会多算还是少算？",
            f"玩家以{a}层覆甲结束回合后接12点单段攻击，覆甲新给的那份格挡会吸收{proposed}点伤害吗？",
        ),
        "REGEN": (
            f"角色缺少300点生命，有{a}层再生、壁垒及100点格挡，经过{n}次自己的回合结束且没有受伤，再生共回复多少生命？",
            f"再生从{a}层开始，角色距离生命上限差300点，并用壁垒和100点格挡避免受伤。接下来{n}次己方回合结束累计回复几点？",
            f"我想靠再生慢慢回生命，目前缺300点，再生{a}层，另有壁垒和100点格挡。如果接下来{n}次己方回合结束期间都没受伤，能回多少？",
            f"这些回合里生命没有被伤害扣掉，角色原本缺300点生命、持有{a}层再生，并有壁垒和100点格挡。经历{n}次己方回合结束后，再生回复总量是多少？",
            f"缺300点生命的角色有{a}层再生，以壁垒及100点格挡避免受伤，经过{n}次己方回合结束；估计共回复{estimate}点，偏高还是偏低？",
            f"原本缺300点生命，身上有{a}层再生、壁垒和100点格挡，之后{n}次己方回合结束期间未受伤，累计会回复{proposed}点生命吗？",
        ),
        "ENRAGE": (
            f"敌人有{a}层激怒，我依次打出{n}张防御，它因此新增几点力量？",
            f"{n}张防御技能牌相继结算，敌人的激怒一直是{a}层。这些牌一共让它涨几点力量？",
            f"我想连续用{n}张防御撑住这一轮，敌人却有{a}层激怒。这些技能会给它带来多少额外力量？",
            f"面对携带{a}层激怒的敌人，角色刚打完{n}张防御。只统计这些技能触发的激怒，新增力量是多少？",
            f"敌人有{a}层激怒，玩家打出{n}张防御后，把激怒新增力量算成{estimate}点，会高估还是低估？",
            f"我对着{a}层激怒的敌人打出{n}张防御，技能牌结算后，它会因为激怒总共增加{proposed}点力量吗？",
        ),
        "THORNS": (
            f"敌人有{a}层荆棘，我没有格挡并连续用{n}张小刀打它，所有反击合计扣我几点生命？",
            f"无格挡的玩家先后用{n}张小刀命中{a}层荆棘敌人，荆棘带来的生命损失总和是多少？",
            f"我准备在没有格挡的情况下打出{n}张小刀，目标带{a}层荆棘。这串攻击会让我因反伤损失多少生命？",
            f"这些小刀已经都命中了：玩家原本没格挡，目标有{a}层荆棘，小刀共有{n}张。玩家累计受到几点荆棘反伤？",
            f"没格挡的玩家对{a}层荆棘敌人用{n}张小刀，若预计会被反伤{estimate}点，是多估还是少估？",
            f"我没有格挡，连续用{n}张小刀攻击{a}层荆棘的敌人，总计会损失{proposed}点生命吗？",
        ),
    }[ident]
    unit = (
        "层中毒"
        if ident == "NOXIOUS_FUMES"
        else "张牌"
        if ident == "DARK_EMBRACE"
        else "张小刀"
        if ident == "INFINITE_BLADES"
        else "点"
    )
    explanation = f"{value}{unit}。{fact['text']}"
    styles = ("direct", "direct", "scenario", "scenario", "comparison", "yes_no")
    result = [
        {
            "question": question,
            "answer": explanation,
            "question_style": style,
            "short_answer": value,
            "answer_kind": "number",
        }
        for question, style in zip(questions, styles, strict=True)
    ]
    result[4] = {
        "question": questions[4],
        "answer": f"估计偏高；实际为{value}{unit}。{fact['text']}",
        "question_style": "comparison",
    }
    verdict = "是" if proposed == value else "否"
    result[5] = {
        "question": questions[5],
        "answer": f"{verdict}。实际为{value}{unit}。{fact['text']}",
        "question_style": "yes_no",
        "short_answer": verdict,
        "answer_kind": "boolean",
    }
    return result
