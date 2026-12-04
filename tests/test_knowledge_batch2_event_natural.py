"""以既有57事件和16预览实体验收自然问法；不重新执行游戏夹具。"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.batch2.answer_format import format_short, short_answer
from datagen.knowledge.batch2.event_natural import (
    OUTPUT_KEYS,
    Fact,
    _adds_card_enchantment,
    _direct_random_card_reward,
    _facts,
    _option_questions,
    _removes_cards,
    _requires_card_reward_choice,
    _transforms_cards,
    _upgrades_existing_cards,
    rewrite_entity,
)
from datagen.knowledge.batch2.qa_natural import (
    BAD_QUESTIONS,
    STYLES,
    rewrite_domain,
    training_variant_audit,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(directory: str) -> list[dict[str, Any]]:
    path = ROOT / "data/knowledge/v0" / directory / "events/entities.jsonl"
    entities = [json.loads(line) for line in path.read_text().splitlines()]
    for entity in entities:
        if "qa_basis" in entity:
            entity["qa"] = entity.pop("qa_basis")
    return entities


@pytest.fixture(scope="module")
def original():
    return _load("full_batch2")


@pytest.fixture(scope="module")
def revised(original):
    return rewrite_domain("events", {"entities": original})["entities"]


def _basis(entity):
    return entity.get("qa_basis", entity["qa"])


def test_all_57_have_exactly_six_self_contained_questions_per_fact(original, revised):
    assert len(original) == len(revised) == 57
    for old, new in zip(original, revised, strict=True):
        questions = [row["question"] for row in new["qa"]]
        assert len(questions) == len(set(questions))
        counts = Counter(row["fact_id"] for row in new["qa"])
        assert counts and set(counts.values()) == {6}
        assert not set(questions) & {row["question"] for row in old["exams"]}
        for row in new["qa"]:
            assert row["question_style"] in STYLES
            assert not any(word in row["question"] for word in BAD_QUESTIONS)
            assert not any(
                word in row["question"]
                for word in ("帮我核算", "规则片段", "第几个事实", "文中", "这条记录")
            )
            assert not re.search(r"[A-Za-z_{}]", row["question"])
            if row["question_style"] != "reverse":
                assert old["name"] in row["question"]
            if row["question_style"] == "reverse":
                assert row.get("derivation")
            assert "answer_value" not in row


def test_original_entity_and_all_protected_fields_are_unchanged(original):
    for old in original:
        snapshot = deepcopy(old)
        new = rewrite_entity(old)
        assert old == snapshot
        for key in ("document", "exams", "evidence", "audit"):
            assert new[key] == old[key]
        assert new is not old and new["evidence"] is not old["evidence"]


def test_every_old_qa_and_its_evidence_metadata_remain_traceable(original, revised):
    for old, new in zip(original, revised, strict=True):
        basis = _basis(old)
        covered = set()
        for row in new["qa"]:
            primary = set(row["primary_source_qa_indices"])
            assert primary and primary <= set(row["source_qa_indices"])
            covered |= primary
            assert row["fact_id"] in row["basis_fact_ids"]
            metadata = {m["qa_index"]: m for m in row["source_qa_metadata"]}
            assert set(metadata) == set(row["source_qa_indices"])
            for index, saved in metadata.items():
                assert 0 <= index < len(basis)
                expected = {
                    key: value
                    for key, value in basis[index].items()
                    if key not in OUTPUT_KEYS
                }
                assert {
                    key: value for key, value in saved.items() if key != "qa_index"
                } == expected
        assert covered == set(range(len(basis)))


def test_calculation_instances_do_not_merge_with_effects_or_other_parameters(
    original, revised
):
    expected_count = 0
    for old, new in zip(original, revised, strict=True):
        originals = _basis(old)
        expected = {
            (row["evidence_index"], row["seed"])
            for row in originals
            if "variation_group" in row
        }
        expected_count += len(expected)
        grouped = defaultdict(list)
        for row in new["qa"]:
            if row["fact_kind"] == "calculation":
                grouped[row["fact_id"]].append(row)
        assert len(grouped) == len(expected)
        seen = set()
        for rows in grouped.values():
            instances = {
                json.dumps(row["calculation_instance"], sort_keys=True) for row in rows
            }
            assert len(instances) == 1
            instance = rows[0]["calculation_instance"]
            seen.add((instance["evidence_index"], instance["seed"]))
            record = old["evidence"][instance["evidence_index"]]
            assert record["kind"] == "engine_execution"
            field = instance["metric"]
            actual = (
                len(record["after"][field])
                if field == "deck"
                else record["after"][field]
            )
            assert actual == instance["after"]
            for row in rows:
                assert row["source_fixture"] == record["fixture"]
                if row.get("answer_kind") == "number":
                    assert row["short_answer"] == actual
                if row["question_style"] == "reverse":
                    assert (
                        row.get("answer_kind") != "number"
                    )  # 不反推回复上限下不唯一的前态。
                if row.get("answer_kind") == "boolean":
                    assert row["short_answer"] == (
                        "是" if actual == instance["before"] else "否"
                    )
            original_question = next(
                r["question"]
                for r in originals
                if r.get("evidence_index") == instance["evidence_index"]
            )
            shown = re.search(r"可获得(\d+)金币", original_question)
            if shown:
                assert all(f"可获得{shown[1]}金币" in row["question"] for row in rows)
            if "不会额外改变生命上限" in original_question:
                assert all("不会额外改变生命上限" in row["question"] for row in rows)
        assert seen == expected
    assert expected_count == 87
    brain = next(e for e in revised if e["entity_id"] == "BRAIN_LEECH")
    mixed = [row for row in brain["qa"] if row.get("fact_group") == "BRAIN_LEECH:0"]
    assert len({r["fact_id"] for r in mixed}) == 4  # 选项效果＋3个不同的实际数值实例。


def test_short_answers_have_valid_dependencies_and_explanations_never_format(revised):
    rng = random.Random(2026)
    for entity in revised:
        for row in entity["qa"]:
            short = short_answer(row)
            if "answer_kind" not in row:
                assert short is None
                continue
            assert short is not None
            kind, value = short
            if kind == "number":
                assert type(value) in (int, float) and math.isfinite(value)
            elif kind == "name":
                assert value in row["answer"]
                assert not re.search(r"[。；，：\n]", value)
            elif kind == "names":
                assert 0 < len(value) <= 8 and sum(map(len, value)) <= 80
                assert all(name in row["answer"] for name in value)
            elif kind == "boolean":
                assert value in ("是", "否")
                assert (
                    row["answer"].startswith(("是",))
                    if value == "是"
                    else row["answer"].startswith(("否", "不会", "不能"))
                )
            elif kind == "choice":
                assert value in "ABCD" and len(set(row["options"])) == 4
                assert row["answer"].startswith(value)
                parents = [entity["qa_basis"][i] for i in row["source_qa_indices"]]
                assert any(
                    p.get("options") == row["options"]
                    and p.get("answer_value", p.get("short_answer")) == value
                    for p in parents
                )
            else:
                raise AssertionError(kind)
            question, answer, _ = format_short(row["question"], row, rng)
            assert question.startswith(row["question"]) and answer


def test_source_only_entities_keep_source_facts_without_new_computations(
    original, revised
):
    count = 0
    for old, new in zip(original, revised, strict=True):
        if old["audit"]["support_level"] == "engine_verified_fixture_paths":
            continue
        count += 1
        assert not any(row["fact_kind"] == "calculation" for row in new["qa"])
        assert all(row["support_level"] == "source" for row in new["qa"])
    assert count == 41


def test_preview_16_also_rewrite_without_new_engine_execution(monkeypatch):
    from sim.env import SpireEnv

    def forbidden(*_args, **_kwargs):
        raise AssertionError("自然化不得重新开局")

    monkeypatch.setattr(SpireEnv, "reset", forbidden)
    preview = _load("preview_batch2")
    assert len(preview) == 16
    result = rewrite_domain("events", {"entities": preview})
    assert len(result["entities"]) == 16


def test_readback_is_idempotent_and_other_fact_metadata_survives(original):
    base = deepcopy(original[0])
    base["qa"][4].update(
        {
            "fact_ids": ["原事实甲", "原事实乙"],
            "source_indices": [0, 1],
            "parameters": {"原目标张数": 2},
        }
    )
    first = rewrite_entity(base)
    assert rewrite_entity(first) == first
    wrapped = deepcopy(first)
    wrapped["qa_basis"] = deepcopy(base["qa"])
    again = rewrite_entity(wrapped)
    assert again["qa"] == first["qa"]
    assert any("原事实乙" in str(row["source_qa_metadata"]) for row in first["qa"])


def test_preview_holdout_leaves_four_to_six_real_training_questions(revised):
    rows = []
    for entity in revised:
        for i, question in enumerate(entity["qa"]):
            rows.append(
                {
                    "metadata": {
                        "entity_id": entity["entity_id"],
                        "fact_id": question["fact_id"],
                        "question_style": question["question_style"],
                        "training_eligible": i >= 2,
                    },
                    "prompt": [{"role": "user", "content": question["question"]}],
                }
            )
    stats = training_variant_audit(rows, require=True)
    assert stats["min_training_variants"] == 4
    assert stats["max_training_variants"] == 6


def test_location_operation_qualification_and_special_ancient_are_distinct(revised):
    seed = next(e for e in revised if e["entity_id"] == "SAPPHIRE_SEED")
    location = [r for r in seed["qa"] if r["fact_kind"] == "eligibility"]
    assert all("可升级" not in r["answer"] for r in location)
    target = [r for r in seed["qa"] if r["fact_kind"] == "availability"]
    assert len(target) == 6 and any(
        "吃掉只能升级可升级牌" in r["answer"] for r in target
    )
    for entity in revised:
        assert not any(
            "在出现于" in r["question"]
            or "哪个先古不会从随机事件池抽取" in r["question"]
            for r in entity["qa"]
        )


def test_compound_rule_answers_start_with_the_requested_subanswer(revised):
    darv = next(e for e in revised if e["entity_id"] == "DARV")
    only_act_two = next(
        r for r in darv["qa"] if "哪几件候选只在第二幕加入" in r["question"]
    )
    assert only_act_two["answer"] == "灵体外质、添水。"
    assert only_act_two["short_answer"] == ["灵体外质", "添水"]
    act_three = next(r for r in darv["qa"] if "我在第三幕见达弗" in r["question"])
    assert act_three["answer"].startswith("贤者之石、天鹅绒颈圈")
    meals = next(e for e in revised if e["entity_id"] == "ENDLESS_CONVEYOR")
    dish_facts = {
        r["fact_id"]
        for r in meals["qa"]
        if r.get("source_option_label") == "拿取当前菜品"
    }
    assert len(dish_facts) == 8


def test_existing_text_cleaner_drops_two_dangling_fragments_only():
    from datagen.knowledge.batch2.event_full import clean_prose

    assert (
        clean_prose("拿走地图没有随机性；寻找出口从角色与共享药水池随机产生1瓶药水。")
        == "寻找出口从角色与共享药水池随机产生1瓶药水。"
    )
    assert (
        clean_prose("遗物获取效果另行生效。休息没有随机数值。")
        == "遗物获取效果另行生效。"
    )


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_invalid_legacy_scalar_is_rejected(original, value):
    entity = deepcopy(next(e for e in original if e["entity_id"] == "BRAIN_LEECH"))
    row = next(r for r in entity["qa"] if "variation_group" in r)
    row["answer_value"] = value
    with pytest.raises(ValueError, match="原标量答案不合法"):
        rewrite_entity(entity)


def test_all_57_option_effect_objects_and_actual_reward_choices(original, revised):
    facts = {
        f.fact_id: f
        for entity in original
        for f in _facts(entity)
        if f.kind == "option"
    }
    assert len(facts) == 213
    expected_choices = {
        "BRAIN_LEECH/option/0",
        "BRAIN_LEECH/option/1",
        *(f"COLORFUL_PHILOSOPHERS/option/{i}" for i in range(5)),
        "ROOM_FULL_OF_CHEESE/option/0",
        *(f"THE_FUTURE_OF_POTIONS/option/{i}" for i in range(3)),
    }
    assert {
        key for key, f in facts.items() if _requires_card_reward_choice(f.answer)
    } == expected_choices
    assert {
        key for key, f in facts.items() if _direct_random_card_reward(f.answer)
    } == {
        "ENDLESS_CONVEYOR/option/4",
        "INFESTED_AUTOMATON/option/0",
        "INFESTED_AUTOMATON/option/1",
        "TRASH_HEAP/option/1",
    }
    # 将旧分支会命中的全部17项逐个与真实对象/选择方式对照，而非只特判垃圾堆。
    old_matches = {
        key
        for key, f in facts.items()
        if "选" in f.answer
        and any(
            word in f.answer for word in ("候选", "张随机", "张牌", "张角色", "张同一")
        )
    }
    assert len(old_matches) == 17
    assert old_matches - expected_choices == {
        "MORPHIC_GROVE/option/0",
        "SAPPHIRE_SEED/option/0",
        "SPIRIT_GRAFTER/option/1",
        "WHISPERING_HOLLOW/option/1",
        "TRASH_HEAP/option/0",
        "TRASH_HEAP/option/1",
    }
    assert sum(_adds_card_enchantment(f.answer) for f in facts.values()) == 6
    assert sum(_removes_cards(f.answer) for f in facts.values()) == 9
    assert sum(_upgrades_existing_cards(f.answer) for f in facts.values()) == 10
    assert sum(_transforms_cards(f.answer) for f in facts.values()) == 5
    for entity in revised:
        for row in entity["qa"]:
            if row["fact_kind"] != "option":
                continue
            effect = facts[row["fact_id"]].answer
            question = row["question"]
            if any(
                s in question
                for s in ("给多少候选牌", "到选牌这一步", "候选牌中作选择")
            ):
                assert _requires_card_reward_choice(effect), row["fact_id"]
            if any(s in question for s in ("会给牌加上什么", "会给牌附魔吗")):
                assert _adds_card_enchantment(effect), row["fact_id"]
            if (
                "会删几张牌" in question
                or "精简牌组" in question
                or "会从牌组中移除牌吗" in question
            ):
                assert _removes_cards(effect), row["fact_id"]
            if any(
                s in question
                for s in ("升级和资源变化", "什么升级或回复", "会升级牌吗")
            ):
                assert _upgrades_existing_cards(effect), row["fact_id"]


def test_trash_heap_sampling_does_not_imply_card_choice_ui(revised):
    trash = next(e for e in revised if e["entity_id"] == "TRASH_HEAP")
    for row in trash["qa"]:
        if row["fact_kind"] == "option":
            assert not any(
                s in row["question"] for s in ("候选牌", "选牌这一步", "需要选牌")
            )
    drill = next(
        r
        for r in trash["qa"]
        if r["fact_id"] == "TRASH_HEAP/option/0" and r["question_style"] == "direct"
    )
    grab = next(
        r
        for r in trash["qa"]
        if r["fact_id"] == "TRASH_HEAP/option/1" and r["question_style"] == "direct"
    )
    assert drill["answer"] == "失去8点生命，获得固定候选池中的1件随机遗物。"
    assert grab["answer"] == "获得100金币，并从固定候选池随机添加1张牌。"


def test_war_chests_ask_for_the_whole_cost_and_reward(revised):
    war = next(e for e in revised if e["entity_id"] == "WAR_HISTORIAN_REPY")
    for number in (1, 2):
        rows = [
            r
            for r in war["qa"]
            if r["fact_id"] == f"WAR_HISTORIAN_REPY/option/{number}"
        ]
        assert len(rows) == 6
        assert "需要付出什么" in rows[0]["question"]
        assert "成本和奖励" in rows[4]["question"]
        assert "2瓶随机药水和2件随机遗物" in rows[0]["answer"]
        assert not any("药水方面" in r["question"] for r in rows)
    copied = next(e for e in revised if e["entity_id"] == "REFLECTIONS")
    rows = [r for r in copied["qa"] if r["fact_id"] == "REFLECTIONS/option/1"]
    assert all(
        not any(
            s in r["question"] for s in ("升级和资源变化", "升级或回复", "会升级牌吗")
        )
        for r in rows
    )


@pytest.mark.parametrize(
    "effect",
    [
        "移除1张牌上的附魔。",
        "移除1瓶药水。",
        "移除2层虚弱状态。",
        "获得1张已升级角色牌。",
        "复制整副牌组，保留升级及实例属性，再添加1张霉运诅咒。",
        "获得1件随机遗物，并添加1张笨拙诅咒。",
    ],
)
def test_object_mentions_do_not_turn_into_unstated_card_actions(effect):
    # 仅为句式负例，不加入任何生成数据或游戏事实。
    assert not _adds_card_enchantment(effect)
    assert not _removes_cards(effect)
    assert not _upgrades_existing_cards(effect)
    assert not _requires_card_reward_choice(effect)
    assert not _direct_random_card_reward(effect)
    entity = {
        "entity_id": "SEMANTIC_TEST",
        "name": "语义回归事件",
        "qa": [{"question": "语义回归事件的“测试动作”会怎样？", "answer": effect}],
    }
    fact = Fact("SEMANTIC_TEST/option/0", "option", effect, "测试动作", rows=[0])
    rows = _option_questions(entity, fact, [fact])
    assert len(rows) == 6
    for row in rows:
        assert not any(
            s in row["question"]
            for s in (
                "给牌加上",
                "会给牌附魔",
                "会删几张牌",
                "精简牌组",
                "会升级牌",
                "到选牌这一步",
                "这次会面会继续",
            )
        )


def test_old_card_target_upgrade_is_distinct_from_upgraded_card_reward():
    effect = "从牌组中的角色牌中选择1张升级。"
    assert not _requires_card_reward_choice(effect)
    assert _upgrades_existing_cards(effect)
