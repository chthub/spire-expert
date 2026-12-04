"""42道历史讲解题的旁路质量检查与修订；不覆写历史草稿、审批或题库。

启发式只检查可观察的题干/选项线索，不证明答案正确，也不替代独立源码审核。
构建结果处于 pending_independent_review；来源于旧审批的指纹只作历史引用。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datagen.knowledge import MECHANISM_EXAM_SYSTEM, MECHANISM_QA_SYSTEM

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "data/knowledge/v0/preview"
OUTPUT = ROOT / "data/knowledge/v0/diverse/preview"
QUALITY = ROOT / "outputs/sft/knowledge-retention/audit/explanation_quality.json"
MEMENTO_EVIDENCE = OUTPUT / "memento_exhaust_exam.json"
ROUND1_EXAMS = OUTPUT / "explanation_exam_round1.jsonl"
Record = dict[str, Any]
NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百负]+)"
EXPRESSION = re.compile(
    rf"{NUMBER}(?:点|张|层)?\s*(?:[+＋×*÷/−-]|加|减|乘|除)\s*{NUMBER}"
    rf"|新增{NUMBER}点.*相加|[=＝]"
)
CAUSAL = re.compile(r"因为|所以|因此|因而|由于")
ZERO_DISCARD = re.compile(
    r"(?:没有|未曾|尚未|从未|未|不曾)弃牌|弃牌(?:次数|数)?(?:为|是|[:：])?[0零]"
)
COUNT_TARGET = re.compile(
    r"几次弃牌加成|弃牌(?:加成)?.*(?:几次|几张|多少张|多少次|次数是多少)"
)
FINAL_DAMAGE = re.compile(
    rf"(?:最终伤害(?:为|是)?|(?:伤害)?修正(?:并取整)?后(?:为|是)?|取整后(?:为|是)?)"
    rf"\s*{NUMBER}点"
    rf"|(?:普通攻击|普通伤害)(?:造成|为){NUMBER}点(?:伤害)?"
)

# 7个实质性问题来自逐题设计审查；这张表仅负责改写，audit_exam从不读取ID。
REVISIONS: dict[str, Record] = {
    "memento_discard_events": {
        "kind": "substantive",
        "question": "本回合开始后，先打出升级后的坚毅并选择消耗一张防御，再打出未升级的铭记死亡。目标无格挡，且没有其他伤害修正。这次铭记死亡实际造成多少伤害？",
        "choices": {"A": "11点。", "B": "9点。", "C": "13点。", "D": "0点。"},
        "reason": "独审指出首版只出牌/消耗仍隐式给出零计数，改考真实伤害；必须知道未升级基础9及消耗不计弃牌。四项纯数值，0与9均为一位数，正确项不独占长度。",
        "rule_target": "未升级铭记死亡基础伤害9；坚毅造成的消耗不计入其本回合弃牌加成。",
        "statement": "未升级铭记死亡基础伤害为9，每张本回合弃牌增加4；正常出牌及坚毅消耗手牌均不增加弃牌计数。",
    },
    "anger_copy_upgrade": {
        "kind": "substantive",
        "question": "战斗仍在继续，打出升级后的愤怒后，它新增的那张牌位于哪里、是什么升级状态？",
        "choices": {
            "A": "位于弃牌堆，未升级。",
            "B": "位于弃牌堆，已升级。",
            "C": "位于抽牌堆，未升级。",
            "D": "位于抽牌堆，已升级。",
        },
        "reason": "同时检验生成位置与升级状态；普通复制语义不足以确定弃牌堆，四项为两个属性的笛卡尔积。",
        "rule_target": "愤怒将保留升级状态的新实例生成到弃牌堆。",
        "statement": "愤怒新增的牌进入弃牌堆，并继承正在结算的原牌的升级状态。",
    },
    "dexterity_adds_to_existing": {
        "kind": "substantive",
        "choices": {"A": "两点。", "B": "四点。", "C": "六点。", "D": "八点。"},
        "reason": "保留原条件与答案，只移除正确项透露的药水增量和所有操作解释。",
        "rule_target": "敏捷药水提供2点敏捷并与已有4点相加。",
        "statement": "敏捷药水提供2点敏捷；已有敏捷时仍叠加。",
    },
    "strength_adds_to_existing": {
        "kind": "substantive",
        "choices": {"A": "四点。", "B": "八点。", "C": "两点。", "D": "六点。"},
        "reason": "保留原条件与答案，只移除正确项透露的药水增量和所有操作解释。",
        "rule_target": "力量药水提供2点力量并与已有4点相加。",
        "statement": "力量药水提供2点力量；已有力量时仍叠加。",
    },
    "mummified_hand_turn_expiry": {
        "kind": "substantive",
        "question": "干瘪之手对一张牌施加的费用修改，在该牌一直没有被打出的情况下，会持续到何时？",
        "choices": {
            "A": "在本场战斗结束时失效。",
            "B": "在当前回合结束时失效。",
            "C": "在下一回合结束时失效。",
            "D": "在下次打出此牌时失效。",
        },
        "reason": "题干不再预告本回合免费期限；四项均为费用修改的失效时点。",
        "rule_target": "干瘪之手的TurnOrPlayed局部费用修改在回合末清除，未打出也清除。",
        "statement": "干瘪之手的局部免费修正在该回合结束时清除，即使该牌未被打出。",
    },
    "burning_blood_victory_heal": {
        "kind": "substantive",
        "question": "生命为70、上限80，携带燃烧之血赢得战斗后，生命是多少？",
        "choices": {"A": "76点。", "B": "74点。", "C": "75点。", "D": "80点。"},
        "reason": "所有选项回答同一次胜利后的生命值，不再用错置触发时点和重复76泄露回复量。",
        "rule_target": "燃烧之血在战斗胜利时回复6点生命。",
        "statement": "燃烧之血在战斗胜利后回复6点生命，受生命上限限制。",
    },
    "engine.damage.block_after_modifiers": {
        "kind": "substantive",
        "question": "普通攻击基础伤害为6，攻击者有3点力量并处于虚弱，目标有易伤和12点格挡，没有其他效果。结算后目标失去多少生命、剩多少格挡？",
        "choices": {
            "A": "失去0点生命，剩3点格挡。",
            "B": "失去0点生命，剩6点格挡。",
            "C": "失去0点生命，剩2点格挡。",
            "D": "失去1点生命，剩0点格挡。",
        },
        "reason": "展开原full夹具的基础6、力量3、虚弱和易伤条件，隐藏修正后的10；必须知道倍率、一次取整及格挡顺序。生命损失0与剩余格挡2不变。",
        "rule_target": "先加力量，合并虚弱与易伤倍率后向下取整，再抵消格挡。",
        "statement": "仅有力量、虚弱、易伤和普通格挡时，伤害先加力量、合并倍率并取整，最后抵消格挡。",
    },
    # 完整42题复核还发现这3题只有正确项带数字算式；只做选项形状修订。
    "precise_signed_before_strength": {
        "kind": "choice_shape_only",
        "choices": {"A": "五点。", "B": "零点。", "C": "十八点。", "D": "两点。"},
        "reason": "去掉正确项独有的负三加五推导；条件和各项最终数字不变。",
        "rule_target": "精确切击的负中间伤害先参与力量加算，最后钳零。",
    },
    "fuzzy_acid_base_damage": {
        "kind": "choice_shape_only",
        "choices": {"A": "6点。", "B": "13点。", "C": "18点。", "D": "20点。"},
        "reason": "去掉正确项独有的6加14推导；条件和各项最终数字不变。",
        "rule_target": "A9毛绒伏地虫酸液黏球基础6点，并叠加当前力量。",
    },
    "aeonglass_laser_strength_per_hit": {
        "kind": "choice_shape_only",
        "choices": {"A": "24点。", "B": "19点。", "C": "38点。", "D": "31点。"},
        "reason": "去掉正确项独有的12＋7算式；条件和各项最终数字不变。",
        "rule_target": "A9永世沙漏眼部激光两段各12点基础伤害，每段分别叠加力量。",
    },
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _read_jsonl(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _view(item: Record) -> Record:
    return {key: copy.deepcopy(item[key]) for key in ("question", "choices", "answer")}


def _numeric_value(text: str) -> tuple[int, str] | None:
    match = re.fullmatch(rf"({NUMBER})(点|层|张|次)?[。.]?", text)
    if not match:
        return None
    number, unit = match.group(1), match.group(2) or ""
    if re.fullmatch(r"[0-9]+", number):
        return int(number), unit
    if "." in number:
        return None
    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    total, current = 0, 0
    for char in number.removeprefix("负"):
        if char in digits:
            current = digits[char]
        elif char in {"十", "百"}:
            total += (current or 1) * {"十": 10, "百": 100}[char]
            current = 0
        else:
            return None
    value = total + current
    return (-value if number.startswith("负") else value), unit


def audit_exam(item: Record) -> Record:
    """无ID依赖的文本启发式；accepted只代表未触发这些检查。

    条件/目标从题干自动拆分，不能靠调用者提供的metadata绕过。
    对跨回合计数及仍需卡牌基础值的零弃牌伤害题保留放行边界。
    """
    question = str(item.get("question", ""))
    segments = [s for s in re.split(r"[。；，,？?]", question) if s]
    targets = [
        s
        for s in segments
        if re.search(r"几|多少|何时|如何|怎样|哪里|什么|是否|吗|能否", s)
    ]
    target = "，".join(targets) if targets else (segments[-1] if segments else question)
    given = [s for s in segments if s not in targets] if targets else segments[:-1]
    choices = item.get("choices", {})
    answer = item.get("answer")
    issues: list[Record] = []

    def reject(code: str, evidence: Any) -> None:
        issues.append(
            {
                "code": code,
                "rule_target": target,
                "given_conditions": given,
                "evidence": evidence,
            }
        )

    if (
        not isinstance(choices, dict)
        or set(choices) != set("ABCD")
        or answer not in choices
        or any(not isinstance(v, str) or not v.strip() for v in choices.values())
    ):
        reject("invalid_choice_schema", "须有四个非空字符串选项及有效答案字母")
    else:
        texts = list(choices.values())
        if len({re.sub(r"[\s。.]", "", v) for v in texts}) != 4:
            reject("duplicate_choices", texts)
        for name, pattern in (("expression", EXPRESSION), ("causal", CAUSAL)):
            hits = [key for key, value in choices.items() if pattern.search(value)]
            if answer in hits and len(hits) < 4:
                reject(
                    "correct_only_derivation",
                    {"kind": name, "options_with_derivation": hits},
                )
        values = [_numeric_value(v) for v in texts]
        numeric_values = [value for value in values if value is not None]
        if len(numeric_values) != len(set(numeric_values)):
            reject("duplicate_numeric_meaning", numeric_values)
        numeric = [
            bool(re.fullmatch(rf"{NUMBER}(?:点|层|张|次)?[。.]?", v)) for v in texts
        ]
        if any(numeric) and not all(numeric):
            reject("mixed_choice_shape", "纯数值与解释性选项混用")
        # 重复相同结果，却把干扰项改成其他触发时点，容易只靠题意排除。
        results = [re.search(rf"(?:到|变成)({NUMBER})", value) for value in texts]
        repeated = Counter(m.group(1) for m in results if m)
        if (
            ("胜利" in question or "赢得战斗" in question)
            and any(n >= 3 for n in repeated.values())
            and any(re.search(r"每回合|任意一名|无需胜利", value) for value in texts)
        ):
            reject("repeated_outcome_trigger_drift", dict(repeated))

    zero_discard = ZERO_DISCARD.search(question)
    # 对比两回合时仍须知道计数窗口，不能把它当题干直给。
    if (
        zero_discard
        and COUNT_TARGET.search(target)
        and not re.search(r"上(?:一)?回合|前一回合|整场战斗", question)
    ):
        reject("zero_discard_count_given", zero_discard.group())
    count_target = COUNT_TARGET.search(target)
    count_in_question = COUNT_TARGET.search(question)
    operation_conditions = "。".join(given)
    if count_in_question:
        operation_conditions += "。" + question[: count_in_question.start()]
    if (
        count_target
        and re.search(r"本回合|这回合", operation_conditions)
        and re.search(r"只|仅", operation_conditions)
        and re.search(r"打出|出牌|消耗", operation_conditions)
        and not re.search(r"弃牌|弃掉|弃了", operation_conditions)
        and not re.search(r"上(?:一)?回合|前一回合|整场战斗", question)
    ):
        reject("implicit_zero_discard_count", operation_conditions)
    final_damage = FINAL_DAMAGE.search(question)
    if (
        final_damage
        and "格挡" in question
        and re.search(r"结算|失去|剩|结果|生命", target)
    ):
        reject("final_damage_plain_block_subtraction", final_damage.group())
    if (
        re.search(r"(?:仅限|仅在|只在)?本回合(?:免费|有效)", question)
        and re.search(r"回合结束|下一回合|下回合", question)
        and re.search(r"变化|失效|保留|持续|何时|费用|能量", target)
    ):
        reject("expiry_already_given", "题干已给本回合的效果期限，又询问期限或到期费用")
    if (
        "复制牌" in question
        and re.search(r"升级状态|也升级|是否升级", target)
        and not re.search(r"哪里|位置|牌堆|费用|伤害", target)
    ):
        reject("copy_identity_only", "仅检验升级对象的普通复制语义")
    return {
        "accepted": not issues,
        "rule_target": target,
        "given_conditions": given,
        "issues": issues,
        "scope": "文本线索检查；答案真伪、未覆盖的同义改写与机制必要性仍需独立审核",
    }


def _named_source(path: str, symbol: str) -> Record:
    from datagen.knowledge.source import _catalog, production_rust

    spans = _catalog(path).get(symbol, [])
    if len(spans) != 1:
        raise ValueError(f"源码定义不唯一：{path}:{symbol}")
    a, b = spans[0]
    raw = (ROOT / path).read_text()
    return {
        "path": path,
        "start_line": a,
        "end_line": b,
        "quote": production_rust(raw).splitlines()[a - 1].strip(),
        "source_sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }


def _sources(item: Record, originals: list[Record]) -> list[Record]:
    refs = copy.deepcopy(item["metadata"]["answer_sources"])
    core = "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/"
    extras = {
        "memento_discard_events": [
            ("card_effects.rs", "fn:exhaust_card_uid"),
            ("hooks.rs", "fn:dispatch_after_card_exhausted"),
        ],
        "anger_copy_upgrade": [("card_effects.rs", "fn:spawn_card_into_pile")],
        "mummified_hand_turn_expiry": [
            ("combat_loop.rs", "fn:clear_per_turn_card_vars")
        ],
    }
    for path, symbol in extras.get(item["metadata"]["claim_id"], []):
        refs.append(_named_source(core + path, symbol))
    if item["metadata"]["claim_id"] == "memento_discard_events":
        content = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/"
        refs.extend(
            [
                _named_source(content + "silent/memento_mori.rs", "fn:spec"),
                _named_source(
                    content + "silent/memento_mori.rs", "fn:play_memento_mori"
                ),
                _named_source(content + "ironclad/true_grit.rs", "fn:play_true_grit"),
            ]
        )
    if item["metadata"]["claim_id"] == "engine.damage.block_after_modifiers":
        # 展开原夹具的修正条件后，补齐其所需的力量、倍率、统一取整证据。
        for row in originals:
            if row["metadata"]["claim_id"] in {
                "engine.damage.strength_before_multipliers",
                "engine.damage.single_floor",
            }:
                refs.extend(copy.deepcopy(row["metadata"]["answer_sources"]))
    return list({_json(ref): ref for ref in refs}.values())


def _fingerprint(item: Record) -> str:
    return _hash(
        {
            "statement": _view(item),
            "evidence": item["metadata"]["answer_sources"],
            "system_prompt": MECHANISM_EXAM_SYSTEM,
        }
    )


def _memento_evidence() -> tuple[Record, Record]:
    evidence = json.loads(MEMENTO_EVIDENCE.read_text())
    source = evidence["source"]
    fixture = source["fixture"]
    expected_steps = [
        {"op": "play", "card": "TRUE_GRIT"},
        {"op": "choose", "card": "DEFEND_IRONCLAD"},
        {"op": "play", "card": "MEMENTO_MORI"},
    ]
    if (
        source["kind"] != "engine_execution"
        or fixture["game_version"] != "v0.111.0"
        or fixture["scenario"]["game_version"] != "v0.111.0"
        or fixture["scenario"]["deck"]
        != ["TRUE_GRIT+1", "DEFEND_IRONCLAD", "MEMENTO_MORI"]
        or any(event["operation"] != "action" for event in fixture["events"])
        or [event["step"] for event in fixture["events"]] != expected_steps
        or fixture["verification"]["construction"] != "actual_v111_native_build"
        or fixture["verification"]["exhausted_card"] != "DEFEND_IRONCLAD"
        or fixture["observed_before"] - fixture["observed_after"] != evidence["answer"]
        or evidence["answer"] != 9
    ):
        raise ValueError(
            "铭记死亡须有v0.111.0原生构造、纯合法动作及真实9点伤害的单场证据"
        )
    reference = {
        "path": str(MEMENTO_EVIDENCE.relative_to(ROOT)),
        "sha256": hashlib.sha256(MEMENTO_EVIDENCE.read_bytes()).hexdigest(),
        "id": evidence["id"],
        "kind": "engine_execution",
    }
    return evidence, reference


def revised_explanation_exams() -> list[Record]:
    """返回原范围42题；10题候选修订(7实质＋3仅选项形状)，32题逐字段不变。"""
    originals = _read_jsonl(ORIGINAL / "explanation_exam.jsonl")
    if len(originals) != 42:
        raise ValueError("历史题库范围变化，须重新逐条审查")
    rows = copy.deepcopy(originals)
    for old, row in zip(originals, rows, strict=True):
        claim = row["metadata"]["claim_id"]
        revision = REVISIONS.get(claim)
        if revision is None:
            continue
        for key in ("question", "choices"):
            if key in revision:
                row[key] = copy.deepcopy(revision[key])
        row["metadata"]["answer_sources"] = _sources(old, originals)
        fingerprint = _fingerprint(row)
        row["metadata"]["quality_revision"] = {
            "kind": revision["kind"],
            "reason": revision["reason"],
            "rule_target": revision["rule_target"],
            "original": _view(old),
            "original_item_sha256": _hash(old),
            "original_review": copy.deepcopy(old["metadata"]["review"]),
            "original_fingerprint": old["metadata"]["review"]["fingerprint"],
            "new_fingerprint": fingerprint,
            "numeric_validation": "复用旧v0.111.0合法动作证据；给定游戏数值及正确数值结果未改变；新干扰数值不作为引擎结果",
        }
        if claim == "memento_discard_events":
            evidence, reference = _memento_evidence()
            prior = next(r for r in _read_jsonl(ROUND1_EXAMS) if r["id"] == row["id"])
            row["metadata"]["engine_result"] = evidence
            row["metadata"]["quality_revision"].update(
                {
                    "engine_evidence_ref": reference,
                    "previous_revision": {
                        "exam": _view(prior),
                        "fingerprint": prior["metadata"]["quality_revision"][
                            "new_fingerprint"
                        ],
                        "path": str(ROUND1_EXAMS.relative_to(ROOT)),
                        "diff": {
                            key: {"old": prior[key], "new": row[key]}
                            for key in ("question", "choices", "answer")
                            if prior[key] != row[key]
                        },
                        "reason": "首轮独审指出只出牌/消耗仍隐式给出零弃牌计数，本轮改为求真实伤害",
                    },
                    "numeric_validation": "接入Tess新生成的v0.111.0原生构造单场证据：TrueGrit+消耗Defend后，未升级铭记死亡实际扣血9；无状态恢复或卡值修改",
                }
            )
        row["metadata"]["review"] = {
            "status": "pending_independent_review",
            "fingerprint": fingerprint,
            "kind": "exam",
            "reason": "历史审批仅见quality_revision.original_review，不适用于修订题",
        }
    return rows


def _history_paths() -> list[Path]:
    return sorted(
        {
            ORIGINAL / "explanation_exam.jsonl",
            ORIGINAL / "explanation_qa.jsonl",
            ORIGINAL / "explanations.jsonl",
            QUALITY,
            *ORIGINAL.glob("explanation_drafts/*.json"),
            *ORIGINAL.glob("explanation_reviews/*.json"),
            ROUND1_EXAMS,
            MEMENTO_EVIDENCE,
            *ROUND1_EXAMS.parent.glob("*_round1.json"),
        }
    )


def _complete_sources(refs: list[Record]) -> dict[str, Record]:
    """按现有Rust词法定义目录扩大到完整生产定义；不发送或截断材料。"""
    from datagen.knowledge.source import _catalog, production_rust

    result: dict[str, Record] = {}
    for ref in refs:
        path = ref["path"]
        text = (ROOT / path).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != ref["source_sha256"]:
            raise ValueError(f"历史源码哈希变化：{path}")
        candidates = [
            (a, b, symbol)
            for symbol, ranges in _catalog(path).items()
            for a, b in ranges
            if a <= ref["start_line"] <= ref["end_line"] <= b
        ]
        if not candidates:
            raise ValueError(f"源码引文没有完整生产定义：{path}:{ref['start_line']}")
        a, b, symbol = min(candidates, key=lambda span: span[1] - span[0])
        source_id = _hash([path, a, b])[:16]
        if source_id not in result:
            result[source_id] = {
                "path": path,
                "start_line": a,
                "end_line": b,
                "symbol": symbol,
                "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "code": "\n".join(production_rust(text).splitlines()[a - 1 : b]),
                "complete_definition": True,
            }
    return result


def build() -> Record:
    """仅在diverse/preview写题库、逐题质量报告、待独立审核的完整材料。"""
    from datagen.knowledge.explanations import checked_evidence

    before = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in _history_paths()
    }
    originals = _read_jsonl(ORIGINAL / "explanation_exam.jsonl")
    rows = revised_explanation_exams()
    old_quality = {
        q["question_id"]: q for q in json.loads(QUALITY.read_text())["questions"]
    }
    qa = _read_jsonl(ORIGINAL / "explanation_qa.jsonl")
    statements = _read_jsonl(ORIGINAL / "explanations.jsonl")
    reports, review_items, all_refs = [], [], []
    for old, row in zip(originals, rows, strict=True):
        claim = row["metadata"]["claim_id"]
        revision = REVISIONS.get(claim)
        refs = row["metadata"]["answer_sources"]
        new_audit = audit_exam(row)
        if not new_audit["accepted"]:
            raise ValueError(f"修订题仍有线索问题：{row['id']} {new_audit['issues']}")
        original_quality = old_quality[row["id"]]
        reports.append(
            {
                "id": row["id"],
                "entity_id": row["entity_id"],
                "original_design_label": original_quality["primary_label"],
                "original_design_rationale": original_quality["rationale"],
                "original_audit": audit_exam(old),
                "revised_audit": new_audit,
                "changed": revision is not None,
                "revision_kind": revision["kind"] if revision else None,
                "reason": revision["reason"]
                if revision
                else "逐项复核：仍需专有游戏规则，保留历史题",
                "rule_target": revision["rule_target"]
                if revision
                else original_quality["rationale"],
                "given_conditions": new_audit["given_conditions"],
                "original": _view(old),
                "revised": _view(row),
                "diff": {
                    key: {"old": old[key], "new": row[key]}
                    for key in ("question", "choices", "answer")
                    if old[key] != row[key]
                },
                "original_fingerprint": old["metadata"]["review"]["fingerprint"],
                "original_item_sha256": _hash(old),
                "new_fingerprint": _fingerprint(row),
                "source_refs": refs,
                "previous_revision": row["metadata"]
                .get("quality_revision", {})
                .get("previous_revision"),
                "engine_evidence_ref": row["metadata"]
                .get("quality_revision", {})
                .get("engine_evidence_ref"),
                "independent_review": "pending"
                if revision
                else "historical_approval_only",
            }
        )
        if revision:
            # 每条证据先验证原文件哈希/生产代码引文，再扩大至完整定义。
            proofs = checked_evidence(refs)
            all_refs.extend(proofs)
            original_qa = [
                {
                    "id": q["id"],
                    "prompt": q["prompt"],
                    "completion": q["completion"],
                    "original_fingerprint": q["metadata"]["review"]["fingerprint"],
                    "source_refs": q["metadata"]["answer_sources"],
                }
                for q in qa
                if q["metadata"]["claim_id"] == claim
            ]
            original_statements = [
                {
                    "id": s["id"],
                    "text": s["text"],
                    "claim_statement": c["text"],
                    "original_fingerprint": c["review"]["fingerprint"],
                }
                for s in statements
                if s["metadata"]["entity_id"] == row["entity_id"]
                for c in s["metadata"]["claims"]
                if c["id"] == claim
            ]
            review_items.append(
                {
                    "id": row["id"],
                    "entity_id": row["entity_id"],
                    "statement": revision.get(
                        "statement", original_statements[0]["text"]
                    ),
                    "original_statements": original_statements,
                    "original_qa": original_qa,
                    "proposed_qa": {
                        "question": row["question"],
                        "answer": row["choices"][row["answer"]],
                    },
                    "original_exam": _view(old),
                    "revised_exam": _view(row),
                    "original_fingerprint": old["metadata"]["review"]["fingerprint"],
                    "new_fingerprint": _fingerprint(row),
                    "source_refs": refs,
                    "engine_result": row["metadata"]["engine_result"],
                    "engine_evidence_ref": row["metadata"]["quality_revision"].get(
                        "engine_evidence_ref"
                    ),
                    "previous_revision": row["metadata"]["quality_revision"].get(
                        "previous_revision"
                    ),
                    "review_status": "pending_independent_review",
                }
            )
    report = {
        "scope": "原42题，含同20实体及8道公共引擎题；7题实质修订，额外3题仅统一数值选项，32题不变。未覆写历史审批，未宣称独立审核通过。",
        "counts": {
            "all": 42,
            "substantive": 7,
            "choice_shape_only": 3,
            "unchanged": 32,
        },
        "substantive_problem_ids": [
            r["id"] for r in reports if r["revision_kind"] == "substantive"
        ],
        "additional_shape_ids": [
            r["id"] for r in reports if r["revision_kind"] == "choice_shape_only"
        ],
        "history_sha256": before,
        "fingerprint_scheme": "new: SHA256(sorted JSON {statement:{question,choices,answer},evidence:answer_sources,system_prompt}); original_fingerprint为旧审批指纹，original_item_sha256为当前原题全字段哈希",
        "numeric_validation": "铭记死亡改考TrueGrit+消耗Defend后实际扣血，接入memento_exhaust_exam.json新v0.111.0原生动作证据(9点)；其余9题的条件、答案和指纹均不变。engine.damage继续复用旧full夹具证据。未恢复状态或改卡值。",
        "guard_boundary": "不依赖ID；拒绝正确项独有算式/因果词、显式或只出牌/消耗隐式零弃牌问计数、预告时限、普通复制升级、最终伤害减格挡和重复结果错置触发时点；接受零弃牌作伤害条件、跨回合计数和同等解释选项。启发式不证明答案正确或语义唯一。",
        "current_review_scope": "仅重审explanation/memento_discard_events/exam；首轮10题原始结论独立保存在independent_review_round1.json，本构建不覆盖或改写审批结果。",
        "items": reports,
    }
    packet = {
        "game_version": "v0.111.0",
        "review_status": "pending_independent_review",
        "question_systems": {"exam": MECHANISM_EXAM_SYSTEM, "qa": MECHANISM_QA_SYSTEM},
        "instructions": "逐题验证statement、proposed_qa及新题唯一正确性与机制必要性。旧审批只作历史；完整读取所有sources，不得将启发式accept冒充审核通过。",
        "sources": _complete_sources(all_refs),
        "items": review_items,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "explanation_exam.jsonl").write_text(
        "".join(_json(row) + "\n" for row in rows)
    )
    (OUTPUT / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    (OUTPUT / "review_input.json").write_text(
        json.dumps(packet, ensure_ascii=False, indent=2) + "\n"
    )
    memento_items = [
        item
        for item in review_items
        if item["id"] == "explanation/memento_discard_events/exam"
    ]
    memento_packet = {
        **packet,
        "instructions": "本轮只重审铭记死亡新exam的answer_valid、not_leading、unique_choice。statement、QA及完整源码和原生动作证据仅用于验证本题；不重审其它9题或整个实体声明。首轮原始审稿另存，不以启发式accept代替独审。",
        "sources": _complete_sources(memento_items[0]["source_refs"]),
        "items": memento_items,
    }
    (OUTPUT / "review_input_memento.json").write_text(
        json.dumps(memento_packet, ensure_ascii=False, indent=2) + "\n"
    )
    after = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in _history_paths()
    }
    if before != after:
        raise RuntimeError("构建期间历史输入发生变化")
    return report


if __name__ == "__main__":
    print(_json(build()["counts"]))
