"""520QA静态事实覆盖、参数留出及全体结构审计；不调用模型/模拟器。

uv run python -m train.sft.knowledge.diverse_coverage
只读取实际520QA、20份entity_document.text及冻结题目；辅助facts/engine文档、
applications侧车与transfer题均不当训练证据。旧coverage只用作待复核事实清单。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

DATA = release_path('DIVERSE_COVERAGE_DATA_KNOWLEDGE_V0_DIVERSE_PREVIEW', 'data/knowledge/v0/diverse/preview')
OLD = release_path('DIVERSE_COVERAGE_OUTPUTS_SFT_KNOWLEDGE_RETENTION_INPUT', 'outputs/sft/knowledge-retention/input')
PREVIOUS = release_path('DIVERSE_COVERAGE_OUTPUTS_SFT_KNOWLEDGE_RETENTION_AUDIT_COVERAGE_JSON', 'outputs/sft/knowledge-retention/audit/coverage.json')
OUTPUT = release_path('DIVERSE_COVERAGE_OUTPUTS_SFT_KNOWLEDGE_DIVERSE_VALIDATION_AUDIT', 'outputs/sft/knowledge-diverse-validation/audit')
FROZEN = {
    "qa.jsonl": "f47ee91d8faaab58751d08cc77ed13637c8b48704b2cbce6a8ba96f821c3112b",
    "entity_documents.jsonl": "5633bc933edeb838c5f4d09b5a92f5f657c7636a512bfcad554d354bd2012100",
    "paired_exam.jsonl": "5af9458b90086e3e044475be847b466f8e24bc07ee2cd9d2ce34067c9cc10bc8",
    "transfer_exam.jsonl": "3bb09c00a7073b95785bc04d49a2cc7debd6ec4b1fbbfbfbb0b7d93c18598947",
}
CARDS = {"MEMENTO_MORI", "PRECISE_CUT", "REAVE", "ANGER", "ECHO_FORM"}
BASE = {
    "MEMENTO_MORI": (9, 11),
    "PRECISE_CUT": (13, 16),
    "REAVE": (10, 13),
    "ANGER": (6, 8),
}
POINT_KEYS = {
    "MEMENTO_MORI": [
        "base.base_damage",
        "upgraded.base_damage",
        "upgrade",
        "base.extra_damage",
    ],
    "PRECISE_CUT": [
        "base.base_damage",
        "upgraded.base_damage",
        "upgrade",
        "base.extra_damage",
    ],
    "REAVE": [
        "base.base_damage",
        "upgraded.base_damage",
        "upgrade",
        "base.generated_souls",
    ],
    "ANGER": [
        "base.base_damage",
        "upgraded.base_damage",
        "upgrade",
        "base.generated_copies",
    ],
    "ECHO_FORM": ["upgrade", "keywords", "base.echo_form", "base.base_cost"],
    "MUMMIFIED_HAND": ["candidate_pools", "free_duration"],
    "BURNING_BLOOD": ["heal", "effect"],
    "ANCHOR": ["block", "effect"],
    "VAJRA": ["strength", "effect"],
    "BAG_OF_PREPARATION": ["extra_draw", "effect"],
    "FLEX_POTION": ["strength", "effect"],
    "FIRE_POTION": ["damage", "effect"],
    "DEXTERITY_POTION": ["dexterity", "effect"],
    "BLOCK_POTION": ["block", "effect"],
    "STRENGTH_POTION": ["strength", "effect"],
    "SHRINKER_BEETLE": ["hp", "move.CHOMP.damage_per_hit", "move.STOMP.damage_per_hit"],
    "NIBBIT": ["hp", "move.BUTT.damage_per_hit", "move.SLICE.damage_per_hit"],
    "FUZZY_WURM_CRAWLER": [
        "hp",
        "move.FIRST_ACID_GOOP.damage_per_hit",
        "move.ACID_GOOP.damage_per_hit",
    ],
    "LAGAVULIN_MATRIARCH": [
        "hp",
        "move.SLASH.damage_per_hit",
        "move.DISEMBOWEL.damage_per_hit",
    ],
    "AEONGLASS": [
        "hp",
        "move.EBB_MOVE.damage_per_hit",
        "move.EYE_LASERS_MOVE.damage_per_hit",
    ],
}
HIDDEN_KEYS = {
    "REAVE": "hidden/reave_random_depth",
    "MUMMIFIED_HAND": "hidden/mummified_priority",
    "FLEX_POTION": "hidden/flex_expiry",
}
RULE_GAPS = {
    "explanation/precise_signed_before_strength/exam": "precise_signed_before_strength",
    "explanation/block_ignores_dexterity_frail/exam": "block_ignores_dexterity_frail",
    "explanation/engine.damage.strength_before_multipliers/exam": "engine.damage.strength_before_multipliers",
    "explanation/engine.damage.single_floor/exam": "engine.damage.single_floor",
}
# 旧QA中的20−6、基础+力量−格挡应用例已从520训练集撤掉；20份实际实体
# 文本也没有伤害消耗格挡/生命及剩余格挡的计算实现。不能拿无格挡例子补齐。
BLOCK_DEPENDENCIES = {
    "exam/REAVE/application",
    "exam/ANGER/application",
    "exam/FIRE_POTION/application",
    *(
        f"exam/{entity}/application"
        for entity in (
            "SHRINKER_BEETLE",
            "NIBBIT",
            "FUZZY_WURM_CRAWLER",
            "LAGAVULIN_MATRIARCH",
            "AEONGLASS",
        )
    ),
    "explanation/fire_respects_block/exam",
    "explanation/engine.damage.block_after_modifiers/exam",
}
BLOCK_MISSING = "实际伤害先以1比1消耗格挡，生命损失=max(0,伤害−格挡)、剩余格挡=max(0,格挡−伤害)；新QA全部伤害应用都无格挡，实体text未含此实现/说明。"


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_of(row: dict[str, Any]) -> str:
    if row["sample_type"] == "qa":
        return "\n".join(
            message["content"] for message in row["prompt"] + row["completion"]
        )
    return row["text"]


def source_quote(
    row: dict[str, Any], line: int, quote: str | None = None
) -> dict[str, Any]:
    if quote is None:
        quote = row["prompt"][-1]["content"] + "\n" + row["completion"][-1]["content"]
    assert quote is not None
    if quote not in text_of(row):
        raise ValueError(f"证据不在实际训练正文：{row['id']}")
    return {
        "id": row["id"],
        "file": "qa.jsonl" if row["sample_type"] == "qa" else "entity_documents.jsonl",
        "jsonl_line": line,
        "entity_id": row["metadata"]["entity_id"],
        "quote": quote,
    }


def prefer(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank = {"natural": 0, "number": 1, "json": 2, "choice": 3, "boolean": 4}
    return sorted(rows, key=lambda row: rank[row["metadata"]["format"]])[:1]


class Corpus:
    """只保存当前这批实际训练正文及按已审语义字段建立的索引。"""

    def __init__(self, qa: list[dict[str, Any]], docs: list[dict[str, Any]]):
        self.qa = qa
        self.docs = docs
        self.qline = {row["id"]: index for index, row in enumerate(qa, 1)}
        self.dline = {row["id"]: index for index, row in enumerate(docs, 1)}
        self.by_entity = {row["metadata"]["entity_id"]: row for row in docs}

    def fact(self, entity: str, key: str) -> list[dict[str, Any]]:
        return prefer(
            [
                row
                for row in self.qa
                if row["metadata"]["entity_id"] == entity
                and row["metadata"].get("fact_key") == key
            ]
        )

    def rule(self, key: str) -> list[dict[str, Any]]:
        return [row for row in self.qa if row["metadata"].get("rule_id") == key]

    def old_reference(self, identifier: str) -> list[dict[str, Any]]:
        _, entity, suffix = identifier.split("/", 2)
        if suffix.startswith("intro/"):
            return self.fact(entity, "introduction")
        if suffix.startswith("point/"):
            return self.fact(entity, POINT_KEYS[entity][int(suffix.split("/")[1])])
        if suffix == "hidden":
            return self.fact(entity, HIDDEN_KEYS[entity])
        if suffix.startswith("application/"):
            apps = [
                row
                for row in self.qa
                if row["metadata"]["entity_id"] == entity
                and row["metadata"]["question_type"] == "application"
            ]
            return prefer(apps) or self.fact(entity, "introduction")
        if suffix.startswith("reverse/"):
            return self.fact(entity, "name")
        raise ValueError(identifier)

    def qa_evidence(self, selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique = {row["id"]: row for row in selected}
        return [source_quote(row, self.qline[row["id"]]) for row in unique.values()]

    def doc_evidence(self, previous: dict[str, Any]) -> list[dict[str, Any]]:
        result = []
        for ref in previous["evidence_docs"]:
            row = self.by_entity[ref["entity_id"]]
            result.append(source_quote(row, self.dline[row["id"]], ref["quote"]))
        return result


# 完整数值场景登记：旧99中20道application＋17道数值/计数讲解题，共37。
# 进阶值查表不算计算场景；行动时序的分类题另保留事实覆盖，不混入分母。
SCENARIOS: dict[str, dict[str, Any]] = {}


def scenario(identifier: str, family: str, **parameters: Any) -> None:
    SCENARIOS[identifier] = {"family": family, "parameters": parameters}


scenario("exam/MEMENTO_MORI/application", "memento", upgraded=True, discarded=1)
scenario(
    "exam/PRECISE_CUT/application",
    "precise",
    upgraded=True,
    other_hand_cards=3,
    strength=0,
)
scenario(
    "exam/REAVE/application",
    "attack",
    entity="REAVE",
    upgraded=True,
    strength=2,
    weak=False,
    vulnerable=False,
    block=4,
)
scenario(
    "exam/ANGER/application",
    "attack",
    entity="ANGER",
    upgraded=True,
    strength=1,
    weak=False,
    vulnerable=False,
    block=4,
)
scenario(
    "exam/ECHO_FORM/application",
    "echo_attack",
    echo_layers=1,
    series_index=1,
    attack="ANGER",
    upgraded=True,
)
scenario(
    "exam/MUMMIFIED_HAND/application",
    "hand_free",
    candidates=1,
    base_cost=2,
    global_surcharge=0,
)
scenario("exam/BURNING_BLOOD/application", "heal", current_hp=78, max_hp=80)
scenario("exam/ANCHOR/application", "block_add", initial_block=10, gained_block=8)
scenario(
    "exam/VAJRA/application",
    "power_add",
    initial_strength=1,
    potion="FLEX_POTION",
    count=1,
)
scenario(
    "exam/BAG_OF_PREPARATION/application", "draw", deck_size=6, initial_draw=5, turn=1
)
scenario(
    "exam/FLEX_POTION/application",
    "power_add",
    initial_strength=4,
    potion="FLEX_POTION",
    count=1,
)
scenario(
    "exam/FIRE_POTION/application", "potion_damage", damage=20, strength=0, block=13
)
scenario(
    "exam/DEXTERITY_POTION/application",
    "power_add",
    initial_dexterity=4,
    potion="DEXTERITY_POTION",
    count=1,
)
scenario("exam/BLOCK_POTION/application", "block_add", initial_block=9, gained_block=12)
scenario(
    "exam/STRENGTH_POTION/application",
    "power_add",
    initial_strength=4,
    potion="STRENGTH_POTION",
    count=1,
)
for entity in (
    "SHRINKER_BEETLE",
    "NIBBIT",
    "FUZZY_WURM_CRAWLER",
    "LAGAVULIN_MATRIARCH",
    "AEONGLASS",
):
    scenario(
        f"exam/{entity}/application",
        "monster_attack",
        entity=entity,
        ascension=9,
        strength=3,
        block=5,
    )
scenario(
    "explanation/memento_discard_events/exam",
    "memento_events",
    discarded=0,
    normal_plays=1,
    exhausted=1,
)
scenario(
    "explanation/memento_turn_reset/exam",
    "memento_reset",
    previous_discarded=3,
    discarded=0,
)
scenario(
    "explanation/precise_other_cards/exam",
    "precise",
    upgraded=False,
    other_hand_cards=2,
    strength=0,
)
scenario(
    "explanation/precise_signed_before_strength/exam",
    "precise",
    upgraded=False,
    other_hand_cards=8,
    strength=5,
)
scenario(
    "explanation/echo_stacks_widen_window/exam", "echo_window", echo_layers=2, plays=3
)
scenario(
    "explanation/echo_no_self_retroactive/exam",
    "echo_self",
    prior_layers=0,
    previous_replays=0,
)
scenario(
    "explanation/fire_respects_block/exam",
    "potion_damage",
    damage=20,
    strength=0,
    block=25,
)
scenario(
    "explanation/fire_ignores_strength/exam",
    "potion_damage",
    damage=20,
    strength=10,
    block=0,
)
scenario(
    "explanation/dexterity_adds_to_existing/exam",
    "power_add",
    initial_dexterity=4,
    potion="DEXTERITY_POTION",
    count=1,
)
scenario(
    "explanation/block_ignores_dexterity_frail/exam",
    "block_rule",
    dexterity=5,
    frail=True,
    unpowered=True,
)
scenario(
    "explanation/strength_adds_to_existing/exam",
    "power_add",
    initial_strength=4,
    potion="STRENGTH_POTION",
    count=1,
)
scenario(
    "explanation/mummified_hand_global_surcharge/exam",
    "hand_free",
    base_cost=1,
    local_free=True,
    global_surcharge=1,
)
scenario(
    "explanation/burning_blood_victory_heal/exam", "heal", current_hp=70, max_hp=80
)
scenario("explanation/bag_first_turn_only/exam", "draw", turn=2, initial_draw=5)
scenario(
    "explanation/fuzzy_acid_base_damage/exam",
    "monster_attack",
    entity="FUZZY_WURM_CRAWLER",
    ascension=9,
    strength=14,
    block=0,
)
scenario(
    "explanation/aeonglass_increasing_strength/exam",
    "ramp",
    entity="AEONGLASS",
    ascension=9,
    occurrence=2,
)
scenario(
    "explanation/aeonglass_laser_strength_per_hit/exam",
    "monster_attack",
    entity="AEONGLASS",
    ascension=9,
    strength=7,
    block=0,
    hits=2,
)
scenario(
    "explanation/engine.damage.strength_before_multipliers/exam",
    "attack",
    base_damage=6,
    strength=3,
    weak=False,
    vulnerable=True,
    block=0,
)
scenario(
    "explanation/engine.damage.single_floor/exam",
    "attack",
    after_add=9,
    weak=True,
    vulnerable=True,
    block=0,
)
scenario(
    "explanation/engine.damage.block_after_modifiers/exam",
    "damage_block",
    after_modifiers=10,
    block=12,
)
scenario(
    "explanation/engine.status.strength_addition/exam",
    "power_add",
    initial_strength=3,
    potion="FLEX_POTION",
    count=2,
)
scenario(
    "explanation/engine.status.flex_revert/exam",
    "power_revert",
    initial_strength=3,
    potion="FLEX_POTION",
    count=2,
    turn_ended=True,
)
scenario(
    "explanation/engine.play.echo_snapshot/exam",
    "echo_self",
    prior_layers=1,
    previous_replays=1,
)
scenario(
    "explanation/engine.play.echo_first_n/exam", "echo_window", echo_layers=2, plays=3
)
scenario(
    "explanation/engine.play.echo_turn_reset/exam",
    "echo_reset",
    echo_layers=1,
    previous_replays=1,
    plays=3,
)


def visible_scenario(row: dict[str, Any]) -> dict[str, Any] | None:
    meta = row["metadata"]
    p = meta.get("parameters")
    if not p:
        return None
    entity = meta["entity_id"] if "entity_id" in meta else row["entity_id"]
    if "discarded" in p:
        return {
            "family": "memento",
            "parameters": {"discarded": p["discarded"], "upgraded": p["upgraded"]},
        }
    if "other_hand_cards" in p:
        return {
            "family": "precise",
            "parameters": {
                key: p[key] for key in ("upgraded", "other_hand_cards", "strength")
            },
        }
    if "initial_energy" in p:
        return {
            "family": "energy",
            "parameters": {
                "initial_energy": p["initial_energy"],
                "upgraded": p["upgraded"],
            },
        }
    if "base_damage" in p:
        return {
            "family": "attack",
            "parameters": {
                "entity": entity,
                "upgraded": p["upgraded"],
                "base_damage": p["base_damage"],
                "strength": p["strength"],
                "after_add": p["base_damage"] + p["strength"],
                "weak": p["weak"],
                "vulnerable": p["vulnerable"],
                "block": 0,
            },
        }
    if "dexterity" in p:
        return {
            "family": "block_rule",
            "parameters": {key: p[key] for key in ("dexterity", "frail", "unpowered")},
        }
    raise ValueError(f"未复核的参数类型：{row['id']}")


def match_parameters(target: dict[str, Any] | None, corpus: Corpus) -> dict[str, Any]:
    if target is None:
        return {
            "seen_parameters": None,
            "parameter_match_kind": "fact_lookup_or_qualitative_rule",
            "parameters": None,
            "parameter_match_qa_ids": [],
            "parameter_value_uniquely_supervised": False,
            "parameter_match_supervision": [],
            "why": "该题不属于独立数值/计数场景；同事实有多种问法不等于训练出现一个新的参数组合。",
        }
    matches = []
    matched_rows = []
    for row in corpus.qa:
        candidate = visible_scenario(row)
        if (
            candidate
            and candidate["family"] == target["family"]
            and all(
                candidate["parameters"].get(key) == value
                for key, value in target["parameters"].items()
            )
        ):
            matches.append(row["id"])
            matched_rows.append(row)
    supervision = [
        {
            "qa_id": row["id"],
            "format": row["metadata"]["format"],
            "kind": (
                "boolean_true_candidate"
                if row["completion"][-1]["content"] == "对"
                else "boolean_false_alternative"
            )
            if row["metadata"]["format"] == "boolean"
            else "direct_value_or_choice",
            "question": row["prompt"][-1]["content"],
            "answer": row["completion"][-1]["content"],
        }
        for row in matched_rows
    ]
    return {
        "seen_parameters": bool(matches),
        "parameter_value_uniquely_supervised": any(
            row["kind"] != "boolean_false_alternative" for row in supervision
        ),
        "parameter_match_supervision": supervision,
        "parameter_match_kind": "same_visible_parameters"
        if matches
        else "held_out_full_visible_parameters",
        "parameters": target,
        "parameter_match_qa_ids": matches,
        "why": "同一机制、升级状态及全部可见计算输入在实际QA正文出现；问法/格式仍可能不同，判错候选也算见过条件。"
        if matches
        else "实际520QA中没有同机制、同升级与全部可见输入的组合；基础规则覆盖可独立为c。局部数值出现或相同答案不算条件已见。",
    }


def coverage_row(
    question: dict[str, Any],
    previous: dict[str, Any],
    set_name: str,
    corpus: Corpus,
    old_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    identifier = question["id"]
    selected = []
    for ref in previous["evidence_qa_ids"]:
        selected.extend(corpus.old_reference(ref))
    # 旧单点QA常把数值与系数/时间窗写在同一句；新单点可能仅输出数字。
    # 补引同实体真实介绍全文，避免仅引用数字却漏掉必要的适用条件。
    for entity in sorted({row["metadata"]["entity_id"] for row in selected}):
        selected.extend(corpus.fact(entity, "introduction"))
    docs = corpus.doc_evidence(previous)
    category = previous["coverage"]
    missing = None
    facts = list(previous["needed_facts"])
    rationale = "逐项复核旧必要事实并关联新QA的同实体同字段正文；保留规则适用条件，允许普通加减乘、范围/复制语义推导。"
    if identifier in RULE_GAPS:
        selected.extend(corpus.rule(RULE_GAPS[identifier]))
        category = "c"
        rationale = "旧a缺口已由实际common_rule QA的完整规则/计算说明补齐；不仅是相同答案数字出现。"
        supplement_entity = (
            "BLOCK_POTION" if "block_ignores" in identifier else "PRECISE_CUT"
        )
        document = corpus.by_entity[supplement_entity]
        supplement = (
            document["text"]
            .split("补充结算规则：", 1)[1]
            .split("\nthird_party/", 1)[0]
            .strip()
        )
        docs.append(source_quote(document, corpus.dline[document["id"]], supplement))
    if identifier in BLOCK_DEPENDENCIES:
        category = "a"
        missing = BLOCK_MISSING
        facts.append("伤害消耗格挡及剩余格挡/实际扣血的定量规则")
        rationale = "原coverage的c曾引用旧QA里的20−6或基础+力量−格挡示例。新520QA没有非零格挡的受伤场景；新entity text也只有gain_block/modify_block或伤害调用，没有格挡吸收实现，不能把格挡增加和伤害吸收混为一条规则。"
    if identifier == "explanation/engine.play.echo_snapshot/exam":
        category = "b"
        extra = old_by_id["explanation/echo_no_self_retroactive/exam"]
        docs.extend(corpus.doc_evidence(extra))
        rationale = "旧QA的已有一层且追加播放用过、再打回响得两层应用题未保留；新QA只给基础获得1层和单层首牌效果。实体代码仍提供出牌前快照与序号比较，可推出2层。"
    if (
        set_name == "paired107"
        and identifier == "explanation/memento_discard_events/exam"
    ):
        category = "a"
        missing = "正常出牌和消耗不增加cards_discarded_this_turn；新题没有直接给没有弃牌/弃牌数0，实际QA及实体text未解释此事件边界。"
        facts = [
            "基础铭记死亡9，每弃一张+4",
            "题干的坚毅选择消耗和正常出牌不计作弃牌，因此本回合计数0",
        ]
        rationale = "修订题由旧题直接声明没有弃牌改为真正检验消耗/出牌事件边界。只看到每弃牌加伤或计数变量名不足以证明这条机制。"
    if category == "b":
        rationale += " 所需细则仍仅在实际实体文档text中，不能把metadata.answer_sources当作QA训练正文。"
    params = SCENARIOS.get(identifier)
    if (
        set_name == "paired107"
        and identifier == "explanation/memento_discard_events/exam"
    ):
        params = {
            "family": "memento_event_damage",
            "parameters": {
                "upgraded": False,
                "true_grit_upgraded": True,
                "exhausted_defend": 1,
            },
        }
    if (
        set_name == "paired107"
        and identifier == "explanation/engine.damage.block_after_modifiers/exam"
    ):
        params = {
            "family": "attack",
            "parameters": {
                "base_damage": 6,
                "strength": 3,
                "weak": True,
                "vulnerable": True,
                "block": 12,
            },
        }
        facts = [
            "先加力量、虚弱0.75×易伤1.5，最后取整得10",
            "10伤害消耗12格挡后不掉血、余2格挡",
        ]
        selected.extend(corpus.rule("engine.damage.single_floor")[:1])
    if set_name == "paired107" and identifier == "explanation/anger_copy_upgrade/exam":
        facts = ["升级愤怒复制当前升级牌，并将复制品加入弃牌堆；升级状态与位置均需正确"]
    qa_evidence = corpus.qa_evidence(selected)
    return {
        "set_name": set_name,
        "id": identifier,
        "question_id": identifier,
        "entity_id": question["entity_id"],
        "scope": previous["scope"],
        "question": question["question"],
        "choices": question.get("choices"),
        "answer": question["answer"],
        "needed_facts": facts,
        "neededfact": facts,
        "coverage": category,
        "evidence_qa_ids": [row["id"] for row in qa_evidence],
        "evidence_doc_ids": list(dict.fromkeys(row["id"] for row in docs)),
        "evidence_qa": qa_evidence,
        "evidence_docs": docs,
        "missing_fact": missing,
        "qa_missing_fact": (
            previous.get("qa_missing_fact")
            or "已有回响用过追加后，再打回响的出牌前快照及多层窗口规则"
        )
        if category == "b"
        else missing,
        "previous_coverage": previous["coverage"],
        "previous_evidence_qa_ids": previous["evidence_qa_ids"],
        "previous_training_evidence_not_current_training": previous["evidence_qa"],
        "rationale": rationale,
        **match_parameters(params, corpus),
        "model_error_attribution": "pending_model_reply",
    }


def transfer_row(question: dict[str, Any], corpus: Corpus) -> dict[str, Any]:
    entity = question["entity_id"]
    selected = corpus.fact(entity, "introduction")
    if entity in {"REAVE", "ANGER"}:
        selected += corpus.rule("engine.damage.single_floor")
    if entity == "PRECISE_CUT":
        selected += corpus.rule("precise_signed_before_strength")
    selected += corpus.fact(
        entity,
        "upgraded.base_damage"
        if question["metadata"]["upgraded"]
        else "base.base_damage",
    )
    if entity == "ECHO_FORM":
        selected += corpus.fact(entity, "base.base_cost")
    evidence = corpus.qa_evidence(selected)
    doc = corpus.by_entity[entity]
    prose = doc["text"].split("实现（v0.111.0）：", 1)[0].strip()
    facts = {
        "MEMENTO_MORI": ["基础9/升级11；本回合每弃牌加4/升级5；按题干弃2张计算"],
        "PRECISE_CUT": ["基础13/升级16；每张其他手牌减2；按手中其他2张、力量0计算"],
        "REAVE": ["基础10/升级13；先加力量6，再乘虚弱0.75与易伤1.5，最后一次向下取整"],
        "ANGER": ["基础6/升级8；先加力量6，再乘虚弱0.75与易伤1.5，最后一次向下取整"],
        "ECHO_FORM": ["基础/升级费用均3；本题没有其他费修正，当前能量9或10减3"],
    }[entity]
    return {
        "set_name": "transfer10",
        "id": question["id"],
        "question_id": question["id"],
        "entity_id": entity,
        "scope": "trained_entity",
        "question": question["question"],
        "choices": question.get("choices"),
        "answer": question["answer"],
        "needed_facts": facts,
        "neededfact": facts,
        "coverage": "c",
        "evidence_qa_ids": [row["id"] for row in evidence],
        "evidence_doc_ids": [doc["id"]],
        "evidence_qa": evidence,
        "evidence_docs": [source_quote(doc, corpus.dline[doc["id"]], prose)],
        "missing_fact": None,
        "rationale": "基础数值及计算顺序已在实际训练QA出现，换参数应用归c；本题自身不作为训练原题证据。",
        **match_parameters(visible_scenario(question), corpus),
        "model_error_attribution": "pending_model_reply",
    }


def normalize_question(question: str, aliases: list[str]) -> str:
    stem = question.splitlines()[0]
    for alias in sorted(aliases, key=len, reverse=True):
        stem = stem.replace(alias, "<实体>")
    stem = stem.replace("未升级的", "<升级>").replace("升级后的", "<升级>")
    return re.sub(r"\d+", "<数值>", stem)


def app_answer(row: dict[str, Any]) -> int:
    p = row["metadata"]["parameters"]
    entity = row["metadata"]["entity_id"]
    upgraded = p["upgraded"]
    if entity == "MEMENTO_MORI":
        return BASE[entity][upgraded] + (5 if upgraded else 4) * p["discarded"]
    if entity == "PRECISE_CUT":
        return max(
            0, BASE[entity][upgraded] - 2 * p["other_hand_cards"] + p["strength"]
        )
    if entity in {"REAVE", "ANGER"}:
        value = Fraction(BASE[entity][upgraded] + p["strength"])
        if p["weak"]:
            value *= Fraction(3, 4)
        if p["vulnerable"]:
            value *= Fraction(3, 2)
        return value.numerator // value.denominator
    return p["initial_energy"] - 3


def rendered_application_correct(row: dict[str, Any], answer: int) -> bool:
    meta = row["metadata"]
    output = row["completion"][-1]["content"]
    fmt = meta["format"]
    if fmt == "boolean":
        return output == ("对" if meta["claim_value"] == answer else "错")
    value: Any = json.loads(output)["答案"] if fmt == "json" else output
    options = dict(
        re.findall(
            r"^([ABCD])\.\s*(-?\d+)\s*$", row["prompt"][-1]["content"], re.MULTILINE
        )
    )
    if isinstance(value, str) and value in options:
        return int(options[value]) == answer
    match = re.match(r"^(-?\d+)", str(value))
    return bool(match and int(match[1]) == answer)


def structure(corpus: Corpus) -> dict[str, Any]:
    qa = corpus.qa
    aliases = []
    for doc in corpus.docs:
        match = re.match(r"# (.+?)（(.+?)）", doc["text"])
        if match:
            aliases.extend(match.groups())
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    errors = []
    ledger = []
    for row in qa:
        meta = row["metadata"]
        if (
            row["sample_type"] != "qa"
            or row["loss_mode"] != "completion_only"
            or [m["role"] for m in row["prompt"]] != ["system", "user"]
            or [m["role"] for m in row["completion"]] != ["assistant"]
        ):
            raise ValueError(f"结构不符：{row['id']}")
        key = meta.get("fact_key") or meta.get("rule_id") or "application"
        groups[(meta["entity_id"], key)].append(row)
        fmt = meta["format"]
        value = row["completion"][-1]["content"]
        instruction = meta.get("format_instruction")
        if fmt != "natural":
            location = meta["constraint_location"]
            prompt = row["prompt"][0 if location == "system" else 1]["content"]
            if not instruction or instruction not in prompt:
                errors.append(
                    {
                        "id": row["id"],
                        "issue": "format_instruction_missing_at_declared_location",
                    }
                )
            if fmt == "number" and not re.fullmatch(r"-?\d+(?:\.\d+)?", value):
                errors.append({"id": row["id"], "issue": "number_format"})
            if fmt == "choice" and value not in "ABCD":
                errors.append({"id": row["id"], "issue": "choice_format"})
            if fmt == "boolean" and value not in {"对", "错"}:
                errors.append({"id": row["id"], "issue": "boolean_format"})
            if fmt == "json" and (
                set(json.loads(value)) != {"答案"}
                or json.loads(value)["答案"] != meta["format_answer_value"]
            ):
                errors.append({"id": row["id"], "issue": "json_format_or_value"})
        question = row["prompt"][-1]["content"]
        issues = []
        if key.endswith("block_gain") and "自身力量" in question.splitlines()[0]:
            issues.append("wrong_attribute_in_question")
        if "时时" in question:
            issues.append("duplicated_time_suffix")
        ledger.append(
            {
                "id": row["id"],
                "entity_id": meta["entity_id"],
                "fact_key": key,
                "format": fmt,
                "question": question,
                "answer": value,
                "normalized_stem": normalize_question(question, aliases),
                "issues": issues,
            }
        )
    fact_groups = []
    for (entity, fact), rows in sorted(groups.items()):
        stems = [row["prompt"][-1]["content"].splitlines()[0] for row in rows]
        fact_groups.append(
            {
                "entity_id": entity,
                "fact_key": fact,
                "n": len(rows),
                "distinct_question_stems": len(set(stems)),
                "distinct_normalized_stems": len(
                    {normalize_question(s, aliases) for s in stems}
                ),
                "qa_ids": [row["id"] for row in rows],
                "example_questions": stems[:3],
            }
        )
    applications = [
        row for row in qa if row["metadata"]["question_type"] == "application"
    ]
    application_checks = []
    for row in applications:
        expected = app_answer(row)
        application_checks.append(
            {
                "qa_id": row["id"],
                "calculated_answer": expected,
                "metadata_answer_matches": row["metadata"]["answer_value"] == expected,
                "actual_rendered_answer_matches": rendered_application_correct(
                    row, expected
                ),
            }
        )
    pairing = []
    for entity in sorted(CARDS):
        rows = [row for row in applications if row["metadata"]["entity_id"] == entity]
        conditions: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: {"base": [], "upgraded": []}
        )
        for row in rows:
            visible = visible_scenario(row)
            assert visible
            p = {
                key: value
                for key, value in visible["parameters"].items()
                if key not in {"upgraded", "base_damage", "after_add", "entity"}
            }
            conditions[json.dumps(p, sort_keys=True)][
                "upgraded" if row["metadata"]["upgraded"] else "base"
            ].append(row["id"])
        paired = sum(
            bool(group["base"] and group["upgraded"]) for group in conditions.values()
        )
        pairing.append(
            {
                "entity_id": entity,
                "n": len(rows),
                "base": sum(not row["metadata"]["upgraded"] for row in rows),
                "upgraded": sum(row["metadata"]["upgraded"] for row in rows),
                "visible_parameter_groups": len(conditions),
                "planned_pair_groups": min(
                    sum(not row["metadata"]["upgraded"] for row in rows),
                    sum(row["metadata"]["upgraded"] for row in rows),
                ),
                "matched_upgrade_groups": paired,
                "same_parameter_upgrade_pairing_satisfied": paired > 0
                and paired * 2 == len(rows),
                "groups": [
                    {"parameters": json.loads(key), **value}
                    for key, value in conditions.items()
                ],
            }
        )
    per_entity = []
    for entity in sorted(corpus.by_entity):
        rows = [row for row in qa if row["metadata"]["entity_id"] == entity]
        per_entity.append(
            {
                "entity_id": entity,
                "n": len(rows),
                "format_counts": dict(
                    Counter(row["metadata"]["format"] for row in rows)
                ),
                "type_counts": dict(
                    Counter(row["metadata"]["question_type"] for row in rows)
                ),
            }
        )
    counts = Counter(row["metadata"]["format"] for row in qa)
    return {
        "qa_count": len(qa),
        "entity_document_count": len(corpus.docs),
        "unique_ids": len({row["id"] for row in qa}),
        "per_entity": per_entity,
        "format_counts": dict(counts),
        "short_format_fraction": {
            "numerator": len(qa) - counts["natural"],
            "denominator": len(qa),
            "fraction": "3/10",
            "percent": 30,
        },
        "instruction_variants": {
            fmt: sorted(
                {
                    row["metadata"]["format_instruction"]
                    for row in qa
                    if row["metadata"]["format"] == fmt
                }
            )
            for fmt in ("number", "choice", "boolean", "json")
        },
        "instruction_locations": dict(
            Counter(
                row["metadata"]["constraint_location"]
                for row in qa
                if row["metadata"]["format"] != "natural"
            )
        ),
        "format_errors": errors,
        "fact_groups": fact_groups,
        "single_stem_fact_groups": [
            group for group in fact_groups if group["distinct_normalized_stems"] == 1
        ],
        "application_count_in_actual_qa": len(applications),
        "common_rule_count_in_actual_qa": sum(
            row["metadata"]["question_type"] == "common_rule" for row in qa
        ),
        "application_checks": application_checks,
        "five_card_upgrade_pairing": pairing,
        "pairing_totals": {
            "matched_planned_groups": sum(
                row["matched_upgrade_groups"] for row in pairing
            ),
            "planned_groups": sum(row["planned_pair_groups"] for row in pairing),
            "satisfied_cards": sum(
                row["same_parameter_upgrade_pairing_satisfied"] for row in pairing
            ),
            "cards": 5,
        },
        "pairing_key_policy": "拟定15组为每卡3组、各有u0/u1；实际配对要求全部可见条件相同。忽略derived signed_base/base_damage；回响只按可见initial_energy，Lantern/药水来源不当额外可见参数。",
        "mechanical_style_examples_not_fact_errors": [
            row
            for row in ledger
            if any(
                phrase in row["question"]
                for phrase in (
                    "这次的新获得的格挡",
                    "这次的新增加的力量",
                    "已通过准备丢弃0张",
                )
            )
        ],
        "attribute_question_errors": [
            row for row in ledger if "wrong_attribute_in_question" in row["issues"]
        ],
        "wording_errors": [
            row for row in ledger if "duplicated_time_suffix" in row["issues"]
        ],
        "all_520_row_ledger": ledger,
        "user_random30_review_performed_by_this_audit": False,
        "naturalness_note": "全体结构和模板变体已检查，不能把去实体名后唯一句式数等同语言自然度；有多问法但多数是固定模板置换。用户已独立保存main30_rows.json/main30_reader.md，本审计不把结构扫描冒称用户抽读。",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scenarios = [row for row in rows if row["seen_parameters"] is not None]
    return {
        "n": len(rows),
        "uncovered_fact_families": dict(
            Counter(
                row["missing_fact_family"] for row in rows if row["coverage"] == "a"
            )
        ),
        "coverage_counts": {
            label: sum(row["coverage"] == label for row in rows) for label in "abc"
        },
        "calculation_or_counting_cases": len(scenarios),
        "seen_full_parameters": sum(
            row["seen_parameters"] is True for row in scenarios
        ),
        "seen_parameters_with_unique_value_supervision": sum(
            row["parameter_value_uniquely_supervised"] for row in scenarios
        ),
    }


def save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run(data_dir: Path = DATA, output: Path = OUTPUT) -> dict[str, Any]:
    hashes = {name: sha(data_dir / name) for name in FROZEN}
    if hashes != FROZEN:
        raise ValueError("冻结数据已改变，必须重新检查520QA/实体正文及参数语义")
    qa = read_rows(data_dir / "qa.jsonl")
    documents = read_rows(data_dir / "entity_documents.jsonl")
    old_questions = read_rows(OLD / "exam.jsonl") + read_rows(
        OLD / "explanation_exam.jsonl"
    )
    paired = read_rows(data_dir / "paired_exam.jsonl")
    transfer = read_rows(data_dir / "transfer_exam.jsonl")
    old_coverage = json.loads(PREVIOUS.read_text())
    old_by_id = {row["question_id"]: row for row in old_coverage["questions"]}
    if [len(qa), len(documents), len(old_questions), len(paired), len(transfer)] != [
        520,
        20,
        107,
        107,
        10,
    ]:
        raise ValueError("题库范围不是指定的520/20/107/107/10")
    corpus = Corpus(qa, documents)
    if len(corpus.qline) != 520 or len(corpus.by_entity) != 20:
        raise ValueError("训练QA/实体ID必须唯一")
    old_rows = [
        coverage_row(question, old_by_id[question["id"]], "old107", corpus, old_by_id)
        for question in old_questions
    ]
    paired_rows = [
        coverage_row(
            question, old_by_id[question["id"]], "paired107", corpus, old_by_id
        )
        for question in paired
    ]
    transfer_rows = [transfer_row(question, corpus) for question in transfer]
    combined = old_rows + paired_rows + transfer_rows
    for row in combined:
        row["missing_fact_family"] = (
            (
                "damage_block_absorption"
                if row["id"] in BLOCK_DEPENDENCIES
                else "discard_event_boundary"
            )
            if row["coverage"] == "a"
            else None
        )
        row["parameter_why"] = row["why"]
        row["why"] = row["rationale"] + " 参数判定：" + row["parameter_why"]
    if len({(row["set_name"], row["id"]) for row in combined}) != 224:
        raise ValueError("跨set同ID不能覆盖")
    if any(row["seen_parameters"] is not False for row in transfer_rows):
        raise ValueError("transfer10参数条件已出现在实际520训练QA，不能称本轮参数留出")
    stats = structure(corpus)
    echo_train = [
        row
        for row in qa
        if row["metadata"]["entity_id"] == "ECHO_FORM"
        and row["metadata"]["question_type"] == "application"
    ]
    echo_test = [row for row in transfer if row["entity_id"] == "ECHO_FORM"]
    echo_condition_audit = {
        "training_base_energy": [
            row["metadata"]["parameters"]["initial_energy"]
            for row in echo_train
            if not row["metadata"]["upgraded"]
        ],
        "training_upgraded_energy": [
            row["metadata"]["parameters"]["initial_energy"]
            for row in echo_train
            if row["metadata"]["upgraded"]
        ],
        "transfer_base_energy": [
            row["metadata"]["parameters"]["initial_energy"]
            for row in echo_test
            if not row["metadata"]["upgraded"]
        ],
        "transfer_upgraded_energy": [
            row["metadata"]["parameters"]["initial_energy"]
            for row in echo_test
            if row["metadata"]["upgraded"]
        ],
        "transfer_held_out": all(
            row["seen_parameters"] is False
            for row in transfer_rows
            if row["entity_id"] == "ECHO_FORM"
        ),
        "transfer_same_energy_upgrade_pairs": len(
            {
                row["metadata"]["parameters"]["initial_energy"]
                for row in echo_test
                if row["metadata"]["upgraded"]
            }
            & {
                row["metadata"]["parameters"]["initial_energy"]
                for row in echo_test
                if not row["metadata"]["upgraded"]
            }
        ),
        "energy_upgrade_parity_correlation_retained": all(
            row["metadata"]["parameters"]["initial_energy"] % 2
            == (0 if row["metadata"]["upgraded"] else 1)
            for row in echo_train + echo_test
        ),
        "why": "训练u0能量3/5/7、u1为4/6/8；留出u0能量9、u1能量10。能量数值确实留出，但升级与能量奇偶/大小继续绑定，两题不是同能量的升级单因素配对。费用均3的规则已覆盖，不因此改成a/b。",
    }
    stats["echo_transfer_condition_audit"] = echo_condition_audit
    if any(
        not row["metadata_answer_matches"] or not row["actual_rendered_answer_matches"]
        for row in stats["application_checks"]
    ):
        raise ValueError("训练应用题的独立计算与实际监督答案不符")
    old99 = [row for row in old_rows if row["scope"] == "trained_entity"]
    original_apps = [
        row
        for row in old99
        if row["id"].startswith("exam/") and row["id"].endswith("/application")
    ]
    changes = [row for row in old_rows if row["coverage"] != row["previous_coverage"]]
    revisions = [
        {
            "id": question["id"],
            "old_question": old_by_id[question["id"]]["question"],
            "new_question": question["question"],
            "old_choices": old_by_id[question["id"]]["choices"],
            "new_choices": question.get("choices"),
        }
        for question in paired
        if (question["question"], question.get("choices"), question["answer"])
        != (
            old_by_id[question["id"]]["question"],
            old_by_id[question["id"]]["choices"],
            old_by_id[question["id"]]["answer"],
        )
    ]
    frozen_input = release_path('DIVERSE_COVERAGE_OUTPUTS_SFT_KNOWLEDGE_DIVERSE_VALIDATION_INPUT', 'outputs/sft/knowledge-diverse-validation/input')
    frozen_input_match = (
        {name: sha(frozen_input / name) == digest for name, digest in hashes.items()}
        if all((frozen_input / name).exists() for name in hashes)
        else None
    )
    metadata = {
        "input_directory": str(data_dir),
        "source_sha256": hashes,
        "running_experiment_frozen_input_match": frozen_input_match,
        "old_input_directory": str(OLD),
        "old_coverage_sha256": sha(PREVIOUS),
        "training_evidence": [
            "qa.jsonl的实际messages文本",
            "entity_documents.jsonl的实际text",
        ],
        "not_training_evidence": [
            "engine_documents.jsonl",
            "facts.jsonl",
            "application_cases或applications侧车",
            "transfer_exam.jsonl",
            "metadata.answer_sources/semantic_answer_text",
        ],
        "method": "逐题必要事实规则复核＋完整520QA结构/字段语义审查；参数以机制及全部可见输入匹配，不搜索答案数字",
        "a_definition": "QA加实体文档仍缺专有规则，允许引用部分事实但明确缺口",
        "b_definition": "QA没有所需完整规则，实际实体文档有；在qa_only与code配置中含义不同",
        "c_definition": "QA已有事实或足够应用推导的基础规则，与条件是否见过分别判断",
        "d_definition": "待模型回复；本次静态审计不判断内容/格式错误",
        "block_policy": "格挡增加与伤害被格挡吸收是不同规则；不以格挡一词或apply_damage名称替代缺失的定量吸收规则。max/有限资源上限、加减乘和范围语义仍作普通推导。",
        "calculation_scope": "旧99计算条件分母37=原exam20应用题+17个数值/计数讲解场景；纯字段查表、定性持续/行动选择不混入分母。",
        "reviewer": "审计助手；未冒称用户的人类随机30条抽读",
        "new_model_calls": False,
        "gpu_used": False,
    }
    summary: dict[str, Any] = {
        "old107": summarize(old_rows),
        "old99": summarize(old99),
        "paired107": summarize(paired_rows),
        "transfer10": summarize(transfer_rows),
        "old20_application_conditions": summarize(original_apps),
        "paired_revised_questions": len(revisions),
        "old_fact_coverage_changes": len(changes),
        "old_a_gaps_filled": [
            row["id"]
            for row in old_rows
            if row["id"] in RULE_GAPS and row["coverage"] == "c"
        ],
        "upgrade_pairing": stats["pairing_totals"],
        "echo_transfer_condition_audit": echo_condition_audit,
    }
    output.mkdir(parents=True, exist_ok=True)
    save(
        output / "coverage.json",
        {"metadata": metadata, "summary": summary, "questions": combined},
    )
    for name, rows in (
        ("covered107", old_rows),
        ("paired_coverage", paired_rows),
        ("transfer_coverage", transfer_rows),
    ):
        save(
            output / f"{name}.json",
            {"metadata": metadata, "summary": summarize(rows), "questions": rows},
        )
    save(output / "structure.json", stats)
    save(
        output / "coverage_changes.json",
        {
            "old_a_gaps": [row for row in old_rows if row["id"] in RULE_GAPS],
            "changed_old_questions": changes,
            "paired_revisions": revisions,
            "old99_computational_cases": [
                row for row in old99 if row["seen_parameters"] is not None
            ],
        },
    )
    lines = [
        "# 520QA静态审计里程碑",
        "",
        "包含旧冻结107（主曲线99另列）、新paired107和transfer10共224个set+id条目；训练证据只含实际520QA与20实体文档。排除engine文档及所有测试题作为训练证据。未代做用户独立30条抽读。",
        "",
        "## 覆盖与条件",
        "",
        "| 集合 | n | a | b | c | 完整计算条件已见/计算场景 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in (
        "old107",
        "old99",
        "paired107",
        "transfer10",
        "old20_application_conditions",
    ):
        value = summary[key]
        lines.append(
            f"| {key} | {value['n']} | {value['coverage_counts']['a']} | {value['coverage_counts']['b']} | {value['coverage_counts']['c']} | {value['seen_full_parameters']}/{value['calculation_or_counting_cases']} |"
        )
    lines += [
        "",
        "- 旧四个a缺口均有实际规则QA补齐；精确切击负中间值与引擎两道倍率题还复用了计算条件。",
        "- 新训练撤掉了旧的非零格挡受伤应用示例，导致格挡吸收规则缺口；见coverage_changes.json逐题证据。",
        "- paired中10题有修改；消耗/正常出牌不计弃牌的新问法需要训练未给的事件边界规则。",
        "- transfer10全部条件未见，基础规则全部已见，故10题均为c应用；不得称训练原题。",
        "- 旧精确切击升级后其他3手牌的条件已见，但训练是候选12判错，没有直接给出正确值10；见过条件与正确答案被直接监督分列。",
        "",
        "## 结构与明确不满足项",
        "",
        "- 每实体26条，共520；自然回答364/520，短格式156/520=30%。number/choice/boolean/json各39/520，每类4种格式指令，system77/156、user79/156。",
        "- 五卡各6条application：12/15拟定参数组真正配对，4/5卡满足；精确切击signed_base派生差异已忽略。回响形态未升级能量3/5/7、升级4/6/8，无同能量配对，不满足同条件配对。",
        "- ECHO transfer用未升级energy9与升级energy10：新能量确实留出，但升级与能量奇偶仍绑定，不构成同能量升级单因素对照。",
        "- 这次的新获得的格挡、这次的新增加的力量及已通过准备丢弃0张属于机械措辞，单列建议不计事实错；不修改原文。",
        "- 30条实际训练应用的独立算式与渲染监督答案一致；40条applications侧车不能算40条训练应用。",
        "- 多数问法是固定模板置换；每实体有3种介绍问法，但20个反向识别fact各仅1问，应用改变参数不增加句式多样。详见逐fact统计。",
        "",
    ]
    for row in stats["attribute_question_errors"]:
        lines += [
            f"- **题干对象错** `{row['id']}`：{row['question'].splitlines()[0]} → {row['answer']}。该fact实际为消退格挡33，题干却问力量。"
        ]
    for row in stats["wording_errors"]:
        lines += [f"- **重复时字** `{row['id']}`：{row['question'].splitlines()[0]}"]
    lines += [
        "",
        "## 证据口径",
        "",
        "覆盖变化按事实规则判断；seen_parameters只匹配全部可见条件。相同事实改写、相同答案、负例候选或某个数字偶然出现均不等同参数留出。所有训练引用附原始行ID、JSONL物理行号与实际问答短文。",
        "",
        "不修改数据或已有报告；本阶段d待模型原始回复。",
    ]
    (output / "audit.md").write_text("\n".join(lines) + "\n")
    if {name: sha(data_dir / name) for name in FROZEN} != hashes:
        raise ValueError("审计期间源文件发生变化，请重新审计")
    return {
        "output": str(output),
        "summary": summary,
        "attribute_errors": len(stats["attribute_question_errors"]),
        "wording_errors": len(stats["wording_errors"]),
    }


MODEL_AUDIT_SPECS = (
    ("lora_qa", "best", 2),
    ("lora_code", "best", 4),
    ("full_qa", "best", 4),
    ("lora_qa", "epoch10", 10),
    ("lora_code", "epoch10", 10),
    ("full_qa", "epoch10", 10),
)


def model_snapshot(root: Path, run_name: str, epoch: int) -> Path:
    steps = 68 if run_name == "lora_code" else 65
    phase = "baseline" if epoch == 0 else "final" if epoch == 10 else "periodic"
    return (
        root
        / run_name
        / "periodic-eval"
        / f"step-{steps * epoch:08d}-epoch-{epoch:04d}.0000-{phase}"
    )


def singleton_answer_semantics(content: str, gold: Any) -> dict[str, Any]:
    """只接受整条回复就是单键JSON标量；任何额外字段/正文/推导都需另审。"""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "非完整单键JSON，须逐条人工式语义复核，不得抽取局部字母/数字"
        ) from exc
    if (
        not isinstance(parsed, dict)
        or len(parsed) != 1
        or next(iter(parsed)) not in {"答案", "answer"}
    ):
        raise ValueError("包含额外正文/键或未知键，须另审完整语义")
    key, value = next(iter(parsed.items()))
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError("答案不是无附加解释的标量，须另审")
    if isinstance(gold, str):
        if not isinstance(value, str) or not re.fullmatch(r"[ABCDabcd]", value.strip()):
            raise ValueError("MC回复并非单一选项值，须另审全部内容")
        correct = value.strip().upper() == gold
    else:
        if isinstance(value, str):
            if not re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()):
                raise ValueError("数值回复不只是完整数值，须另审")
            correct = Fraction(value.strip()) == Fraction(str(gold))
        else:
            correct = value == gold
    canonical = (
        key == "答案"
        and (not isinstance(gold, (int, float)) or not isinstance(value, str))
        and correct
    )
    return {
        "semantic_correct": correct,
        "answer_key": key,
        "answer_value": value,
        "canonical_correct": canonical,
        "contains_derivation": False,
        "reason": "整条回复为单键JSON且只有一个完整答案标量，无额外解释/推导；按当前题答案核对，不抽取局部字符。",
    }


def error_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["attribution"] for row in rows)
    return {
        "total": len(rows),
        "strict_correct": sum(row["strict_correct"] for row in rows),
        "strict_failures": sum(not row["strict_correct"] for row in rows),
        "a": counts["a"],
        "b": counts["b"],
        "c": counts["c"],
        "d": counts["d"],
        "semantic_correct": sum(row["semantic_correct"] for row in rows),
        "strict_pass_semantic_conflicts": sum(
            row["strict_pass_semantic_conflict"] for row in rows
        ),
        "grader_false_negative": sum(row["grader_false_negative"] for row in rows),
        "grader_false_positive": sum(row["grader_false_positive"] for row in rows),
    }


def audit_removed_block_evidence(data_dir: Path, output: Path) -> dict[str, Any]:
    old_qa = read_rows(OLD / "qa.jsonl")
    new_qa = read_rows(data_dir / "qa.jsonl")
    old_docs = {
        row["metadata"]["entity_id"]: row
        for row in read_rows(OLD / "entity_documents.jsonl")
    }
    new_docs = read_rows(data_dir / "entity_documents.jsonl")
    old_noncard = [
        row
        for row in old_qa
        if row["metadata"]["question_type"] == "application"
        and row["metadata"]["entity_id"] not in CARDS
    ]
    # 每一类都是旧实际问答中的具体场景；新集合不保留非卡application，
    # 新增BLOCK_POTION common_rule只测试增加格挡，不执行受伤吸收过程。
    case_parameters = {
        "MUMMIFIED_HAND": {"only_hand_card": "DEFEND", "base_cost": 1},
        "BURNING_BLOOD": {"current_hp": 70, "max_hp": 80},
        "ANCHOR": {"initial_block": 10, "defend_gain": 5},
        "VAJRA": {"initial_strength": 1, "potion": "STRENGTH_POTION"},
        "BAG_OF_PREPARATION": {"deck_size": 10, "initial_draw": 5, "turn": 1},
        "FLEX_POTION": {"initial_strength": 2, "potion_gain": 5},
        "FIRE_POTION": {"damage": 20, "target_block": 6},
        "DEXTERITY_POTION": {"initial_dexterity": 2, "potion_gain": 2},
        "BLOCK_POTION": {"initial_block": 4, "potion_gain": 12},
        "STRENGTH_POTION": {"initial_strength": 2, "potion_gain": 2},
        **{
            entity: {"ascension": 0, "strength": 2, "player_block": 3}
            for entity in (
                "SHRINKER_BEETLE",
                "NIBBIT",
                "FUZZY_WURM_CRAWLER",
                "LAGAVULIN_MATRIARCH",
                "AEONGLASS",
            )
        },
    }
    absorption_entities = {
        "FIRE_POTION",
        "SHRINKER_BEETLE",
        "NIBBIT",
        "FUZZY_WURM_CRAWLER",
        "LAGAVULIN_MATRIARCH",
        "AEONGLASS",
    }
    removed = []
    for row in old_noncard:
        entity = row["metadata"]["entity_id"]
        removed.append(
            {
                "old_qa_id": row["id"],
                "entity_id": entity,
                "old_source_file": str(OLD / "qa.jsonl"),
                "question": row["prompt"][-1]["content"],
                "reference_answer": row["completion"][-1]["content"],
                "visible_case_parameters": case_parameters[entity],
                "explicit_damage_block_absorption_example": entity
                in absorption_entities,
                "same_fact_entity_still_in_new_qa": True,
                "same_visible_noncard_application_case_in_new_qa": False,
                "absence_basis": "逐条件对照实际520QA：新应用30条全部五卡；非卡新增8条common_rule为产格挡，不是非零格挡下的受伤/扣血流程。此处不依赖旧ID是否出现在新ID集合。",
            }
        )
    new_damage = []
    block_gain_cases = []
    for row in new_qa:
        case = visible_scenario(row)
        if case and case["family"] in {"memento", "precise", "attack"}:
            visible_question = row["prompt"][-1]["content"].splitlines()[0]
            if "无格挡" not in visible_question and "没有格挡" not in visible_question:
                raise ValueError(
                    "出现非零/未明确格挡条件的伤害样本，须重审格挡规则覆盖"
                )
            new_damage.append(
                {
                    "qa_id": row["id"],
                    "parameters": case,
                    "question": row["prompt"][-1]["content"],
                    "answer": row["completion"][-1]["content"],
                    "target_block_explicitly_zero": True,
                }
            )
        elif case and case["family"] == "block_rule":
            block_gain_cases.append(
                {
                    "qa_id": row["id"],
                    "question": row["prompt"][-1]["content"],
                    "answer": row["completion"][-1]["content"],
                }
            )
    changed_docs = [
        row["metadata"]["entity_id"]
        for row in new_docs
        if row["text"] != old_docs[row["metadata"]["entity_id"]]["text"]
    ]
    result = {
        "one_rule_affects_old99_questions": 9,
        "one_rule_affects_old107_questions": 10,
        "missing_rule": BLOCK_MISSING,
        "old_noncard_application_rows": len(removed),
        "old_explicit_absorption_rows": sum(
            row["explicit_damage_block_absorption_example"] for row in removed
        ),
        "removed_noncard_application_rows": removed,
        "new_damage_calculation_cases": new_damage,
        "new_block_gain_common_rules_not_absorption": block_gain_cases,
        "unchanged_entity_text_count": 20 - len(changed_docs),
        "changed_entity_text_ids": changed_docs,
        "changed_text_semantic_review": "精确切击补负牌面、力量/倍率及取整链；格挡药水补敏捷/脆弱对产格挡的作用。两处都没有伤害扣格挡/生命流程；其余18份text与旧版相同。",
        "decision_basis": "原训练存在12条明确基础伤害+力量−格挡/20−6扣血监督；新520中对应非卡应用场景全部撤除，34条可参数化伤害计算均明确无格挡，8条防御规则只增加格挡。结合20份实体正文逐段复查，判断为通用吸收规则缺口，未用同参数缺失或词语缺失作唯一依据。",
    }
    save(output / "removed_noncard_application_evidence.json", result)
    return result


def save_aeonglass_gold(data_dir: Path, output: Path) -> list[dict[str, Any]]:
    docs = {
        row["metadata"]["entity_id"]: row
        for row in read_rows(data_dir / "entity_documents.jsonl")
    }
    doc = docs["AEONGLASS"]
    quote = "fn aeonglass_ebb_effect(state: &mut CombatState, owner: CreatureUid) {\n    sts2_core::hooks::apply_effects(\n        state,\n        &[sts2_core::hooks::Effect::GainBlockCreature {\n            target: sts2_core::hooks::CreatureRef::Enemy(owner),\n            amount: 33,\n        }],\n    );\n}"
    if quote not in doc["text"]:
        raise ValueError("永世沙漏gold来源片段改变，需重新复查")
    result = []
    for row in read_rows(data_dir / "qa.jsonl"):
        if row["id"] not in {
            "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/0",
            "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/5",
        }:
            continue
        numeric = row["metadata"]["format"] == "number"
        result.append(
            {
                "qa_id": row["id"],
                "full_original_row": row,
                "literal_question_attribute": "自身力量净增加",
                "literal_question_gold": 0,
                "literal_choice_gold": None
                if numeric
                else "没有正确选项；36/32/30/33均不是0",
                "intended_fact_attribute": "新获得的格挡",
                "intended_fact_gold": 33,
                "gold_after_fixing_question_attribute": "33" if numeric else "D",
                "gold_evidence": {"id": doc["id"], "quote": quote},
                "engine_executed_by_this_audit": False,
                "why": "消退实现只GainBlockCreature33，不增加力量；原题对象和block_gain监督不一致。数据返工可修题干为格挡，保留33/D；若保留力量题干则需改gold和选项。",
            }
        )
    if len(result) != 2:
        raise ValueError("应保留两条完整AEONGLASS错误原文")
    save(output / "aeonglass_attribute_errors_full_gold.json", {"rows": result})
    return result


def audit_model_errors(
    root: Path = OUTPUT.parent, output: Path = OUTPUT, data_dir: Path = DATA
) -> dict[str, Any]:
    static_path = output / "coverage.json"
    static = json.loads(static_path.read_text())
    if static["metadata"]["source_sha256"] != {
        name: sha(data_dir / name) for name in FROZEN
    }:
        raise ValueError("静态底表不属于当前训练数据")
    cmap = {(row["set_name"], row["id"]): row for row in static["questions"]}
    set_map = {"exam": "old107", "paired": "paired107", "transfer": "transfer10"}
    reports = []
    all_old99 = []
    for run_name, phase, epoch in MODEL_AUDIT_SPECS:
        directory = model_snapshot(root, run_name, epoch)
        source_hashes = {
            name: sha(directory / name)
            for name in ("predictions.jsonl", "summary.graded.jsonl", "summary.json")
        }
        graded = read_rows(directory / "summary.graded.jsonl")
        predictions = {
            (row["set_name"], row["id"]): row
            for row in read_rows(directory / "predictions.jsonl")
        }
        if len(graded) != 224 or len(predictions) != 224:
            raise ValueError("每个快照应为原107+paired107+transfer10；不可按id单键覆盖")
        rows = []
        for source in graded:
            raw = predictions[(source["set_name"], source["id"])]
            if (
                source["content"] != raw["content"]
                or raw["raw_content"].removesuffix("<|im_end|>") != raw["content"]
            ):
                raise ValueError("原始回复含其他被清洗正文，需追加完整语义审查")
            set_name = set_map[source["set_name"]]
            fact = cmap[set_name, source["id"]]
            if (
                source["item"]["question"],
                source["item"].get("choices"),
                source["item"]["answer"],
            ) != (fact["question"], fact["choices"], fact["answer"]):
                raise ValueError("评分题面与静态set+id底表不符")
            semantics = singleton_answer_semantics(raw["content"], fact["answer"])
            strict = bool(source["strict"]["correct"])
            correct = semantics["semantic_correct"]
            conflict = strict and not correct
            label = "correct" if strict else "d" if correct else fact["coverage"]
            row = {
                "run": run_name,
                "checkpoint": phase,
                "epoch": epoch,
                "global_step": source["global_step"],
                "set_name": set_name,
                "id": fact["id"],
                "scope": fact["scope"],
                "question": fact["question"],
                "choices": fact["choices"],
                "gold": fact["answer"],
                "gold_option_text": fact["choices"][fact["answer"]]
                if fact["choices"]
                else None,
                "response": raw["content"],
                "raw_response": raw["raw_content"],
                "strict_correct": strict,
                "strict": source["strict"],
                "loose_correct": bool(source["loose"]["correct"]),
                "semantic_correct": correct,
                "semantic_review": semantics,
                "attribution": label,
                "strict_pass_semantic_conflict": conflict,
                "grader_false_negative": correct and not source["loose"]["correct"],
                "grader_false_positive": source["loose"]["correct"] and not correct,
                "coverage": fact["coverage"],
                "needed_facts": fact["needed_facts"],
                "missing_fact": fact["missing_fact"],
                "missing_fact_family": fact["missing_fact_family"],
                "evidence_qa_ids": fact["evidence_qa_ids"],
                "evidence_doc_ids": fact["evidence_doc_ids"],
                "coverage_record_key": [set_name, fact["id"]],
                "seen_parameters": fact["seen_parameters"],
                "review_status": "strict_pass_no_added_rationale"
                if strict
                else "whole_singleton_json_semantically_checked",
            }
            if not correct:
                row["why"] = (
                    f"完整答案值{semantics['answer_value']!r}与本题gold {fact['answer']!r}不同，保留模型原选项/数值；事实来源分类为{fact['coverage']}。"
                )
            elif not strict:
                row["why"] = "整条JSON仅有正确答案，没有其他断言或推导；" + (
                    "使用answer英文键，不符合要求的答案中文键。"
                    if semantics["answer_key"] == "answer"
                    else "数值被写成字符串，内容正确但数值类型不合格式。"
                )
            else:
                row["why"] = (
                    "严格通过；完整单键JSON无附带推导，没有可与答案冲突的解释。"
                )
            rows.append(row)
        old99 = [
            row
            for row in rows
            if row["set_name"] == "old107" and row["scope"] == "trained_entity"
        ]
        engine8 = [
            row
            for row in rows
            if row["set_name"] == "old107" and row["scope"] == "public_engine"
        ]
        if len(old99) != 99 or len(engine8) != 8:
            raise ValueError("主表必须原99；原107的另8题单列")
        all_old99.extend(old99)
        best_scores = []
        for ep in range(1, 11):
            score_path = model_snapshot(root, run_name, ep) / "summary.json"
            score = json.loads(score_path.read_text())["snapshots"][0]["sets"]["exam"][
                "entity"
            ]["strict"]["correct"]
            best_scores.append({"epoch": ep, "strict_correct": score})
        best_epoch = min(
            entry["epoch"]
            for entry in best_scores
            if entry["strict_correct"]
            == max(item["strict_correct"] for item in best_scores)
        )
        if phase == "best" and best_epoch != epoch:
            raise ValueError("best标签不是原99最高且最早的训练后快照")
        report = {
            "metadata": {
                "run": run_name,
                "checkpoint": phase,
                "epoch": epoch,
                "snapshot": str(directory),
                "source_sha256": source_hashes,
                "static_coverage_sha256": sha(static_path),
                "best_selection": "仅epoch1–10按原99 strict最高、平分取最早；epoch0不纳入best选择",
                "best_observed_epoch": best_epoch,
                "old99_curve": best_scores,
                "entity_documents_in_training": run_name == "lora_code",
                "engine_documents_in_training": False,
                "review": "所有严格失败回复均验证整条单键JSON及完整标量语义；无局部抽取。严格通过仅检查无额外断言/推导，不重做机制问答。",
                "class_b_note": "b为QA没有而实体文档有；code运行实际已入训这些文档，b不表示其训练缺事实。",
                "strict_conflict_policy": "严格正确但完整语义冲突另列，不放入严格失败a/b/c/d分母",
                "new_model_calls": False,
                "gpu_used": False,
            },
            "old99": {"summary": error_summary(old99), "questions": old99},
            "public_engine8": {"summary": error_summary(engine8), "questions": engine8},
            "paired107": {
                "summary": error_summary(
                    [row for row in rows if row["set_name"] == "paired107"]
                ),
                "questions": [row for row in rows if row["set_name"] == "paired107"],
            },
            "transfer10": {
                "summary": error_summary(
                    [row for row in rows if row["set_name"] == "transfer10"]
                ),
                "questions": [row for row in rows if row["set_name"] == "transfer10"],
            },
        }
        if source_hashes != {name: sha(directory / name) for name in source_hashes}:
            raise ValueError("审查期间源快照发生变化")
        save(output / f"errors_{run_name}_{phase}.json", report)
        reports.append(report)
    selected_examples: dict[str, Any] = {}
    preferred = {
        "a": [
            ("lora_qa", "best", "exam/REAVE/application"),
            ("lora_qa", "best", "exam/FIRE_POTION/application"),
        ],
        "b": [
            ("lora_qa", "best", "explanation/lagavulin_natural_sleep/exam"),
            ("lora_qa", "best", "explanation/aeonglass_increasing_strength/exam"),
        ],
        "c": [
            ("lora_qa", "best", "exam/MEMENTO_MORI/application"),
            ("lora_qa", "best", "explanation/block_ignores_dexterity_frail/exam"),
        ],
        "d": [
            ("lora_qa", "epoch10", "exam/ECHO_FORM/numeric/0"),
            ("full_qa", "epoch10", "explanation/reave_random_draw_position/exam"),
        ],
    }
    for label in "abcd":
        candidates = [row for row in all_old99 if row["attribution"] == label]
        chosen = []
        for run_name, phase, identifier in preferred[label]:
            chosen.extend(
                row
                for row in candidates
                if (row["run"], row["checkpoint"], row["id"])
                == (run_name, phase, identifier)
            )
        if len(chosen) != min(2, len(candidates)):
            raise ValueError("两例必须是真实严格失败且符合该类，不能按目标类别补凑")
        for row in chosen:
            row["static_fact_evidence"] = cmap[row["set_name"], row["id"]]
        selected_examples[label] = {
            "available_error_observations": len(candidates),
            "examples": chosen,
        }
    block_evidence = audit_removed_block_evidence(data_dir, output)
    aeon_gold = save_aeonglass_gold(data_dir, output)
    baseline_path = model_snapshot(root, "lora_qa", 0) / "summary.json"
    before = json.loads(baseline_path.read_text())["snapshots"][0]["sets"]["exam"][
        "entity"
    ]["strict"]["correct"]
    historical_path = (
        OLD.parent
        / "lora_qa_lr2e-4/periodic-eval/step-00000125-epoch-0005.0000-periodic/summary.json"
    )
    historical = json.loads(historical_path.read_text())["snapshots"][0]["sets"][
        "exam"
    ]["entity"]["strict"]["correct"]
    summary: dict[str, Any] = {
        "scope": "主表6×原99，原107另8单列；paired107与transfer10另附，不替换主表分母",
        "baseline_context": {
            "current_epoch0_original99": before,
            "historical_198qa_lora_epoch5_original99": historical,
            "historical_56_is_old_sft_best_not_untrained": True,
            "source_paths": [str(baseline_path), str(historical_path)],
        },
        "rows": [
            {
                "run": report["metadata"]["run"],
                "checkpoint": report["metadata"]["checkpoint"],
                "epoch": report["metadata"]["epoch"],
                "old99": report["old99"]["summary"],
                "public_engine8": report["public_engine8"]["summary"],
                "paired107": report["paired107"]["summary"],
                "transfer10": report["transfer10"]["summary"],
            }
            for report in reports
        ],
        "strict_pass_semantic_conflicts_total": sum(
            row["strict_pass_semantic_conflict"] for row in all_old99
        ),
        "one_missing_rule_affects_9_of_99": block_evidence[
            "one_rule_affects_old99_questions"
        ],
        "aeonglass_full_original_and_gold_records": len(aeon_gold),
        "examples_by_class": selected_examples,
    }
    save(output / "errors_best_epoch10_summary.json", summary)
    lines = [
        "# 三组best与epoch10原99错误归因",
        "",
        "主表6×99；原107另8题及paired/transfer只列附表。每类两例来自严格失败全集；严格正确的矛盾另列。",
        "",
        "| 运行 | 点 | strict正确/99 | 严格失败 | a | b | c | d |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in summary["rows"]:
        s = entry["old99"]
        lines.append(
            f"| {entry['run']} | {entry['checkpoint']}@{entry['epoch']} | {s['strict_correct']}/99 | {s['strict_failures']} | {s['a']} | {s['b']} | {s['c']} | {s['d']} |"
        )
    lines += [
        "",
        f"严格通过且语义/推导矛盾：{summary['strict_pass_semantic_conflicts_total']}；本批严格通过回复均为无附加解释的单键JSON。",
        "",
        "一条通用格挡吸收规则缺口影响9/99题，非九条独立缺口；旧30条非卡应用中12条明确教过受格挡扣血，现520中对应场景撤除。新34个伤害计算案例都无格挡，8个格挡common_rule只教产格挡。完整旧QA ID/原文及新案例见removed_noncard_application_evidence.json。",
        "",
        f"对照口径：当前训练前epoch0为{before}/99；历史{historical}/99来自旧198QA LoRA第5轮最佳，两个对照分开记录。",
        "",
    ]
    for label, group in selected_examples.items():
        lines += [f"## {label}类：两个真实模型错误", ""]
        if not group["examples"]:
            lines += ["0条，无例。", ""]
        for row in group["examples"]:
            lines += [
                f"### {row['run']} {row['checkpoint']} `{row['id']}`",
                "",
                row["question"],
                "",
            ]
            if row["choices"]:
                lines += [f"- {key}. {value}" for key, value in row["choices"].items()]
            lines += [
                "",
                f"gold：{row['gold']}；模型完整回复：`{row['response']}`。",
                "",
                row["why"],
                "",
                "QA证据：" + "、".join(row["evidence_qa_ids"]),
                "文档证据：" + "、".join(row["evidence_doc_ids"]),
                "",
            ]
    lines += [
        "## AEONGLASS数据返工",
        "",
        "两条完整原始messages/completion、原gold、修复题干后的gold及按字面力量题的gold保存于aeonglass_attribute_errors_full_gold.json。消退只获得33格挡，题干却问力量；数值题按字面应0，选择题四个选项均非0。",
        "",
    ]
    (output / "errors_best_epoch10.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument(
        "--errors",
        action="store_true",
        help="基于已生成静态底表，审查三组best及epoch10",
    )
    parser.add_argument("--experiment-root", type=Path, default=OUTPUT.parent)
    args = parser.parse_args()
    result = (
        audit_model_errors(args.experiment_root, args.output_dir, args.data_dir)
        if args.errors
        else run(args.data_dir, args.output_dir)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
