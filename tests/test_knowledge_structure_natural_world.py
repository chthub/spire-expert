"""111篇世界记录的自然问法、事实覆盖、短答类型和来源索引回归。"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from typing import Any

import pytest

from datagen.knowledge.structure import natural, natural_world, world


@pytest.fixture(scope="module")
def corpus() -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    return [
        (record, natural_world.rewrite(record))
        for record in world.build_full_records()
        if record["category"] in {"enemy_locations", "map_contents"}
    ]


def test_supports_every_enemy_and_map(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    assert Counter(record["category"] for record, _ in corpus) == {
        "enemy_locations": 107,
        "map_contents": 4,
    }
    assert all(qas for _, qas in corpus)


def test_original_fact_groups_all_covered_with_ten_distinct_questions(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    for record, qas in corpus:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        old_fact_answers = {qa["answer"] for qa in record["qa"]}
        covered = set()
        for qa in qas:
            groups[qa["fact_id"]].append(qa)
            indices = qa["source_qa_indices"]
            assert indices and all(
                type(i) is int and 0 <= i < len(record["qa"]) for i in indices
            )
            answers = {record["qa"][i]["answer"] for i in indices}
            assert len(answers) == 1
            covered.update(answers)
        assert covered == old_fact_answers
        assert len(groups) == record["metadata"]["facts"]
        assert len({q["question"] for q in qas}) == len(qas)
        for fact_id, group in groups.items():
            assert len(group) >= 10, fact_id
            assert len({q["question"] for q in group}) == len(group)
            assert (
                sum(
                    q["question_kind"]
                    in {"boolean", "comparison", "scenario", "reverse"}
                    for q in group
                )
                * 10
                >= len(group) * 4
            )
            assert len({tuple(q["source_qa_indices"]) for q in group}) == 1


def test_formatted_answers_are_short_and_typed(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    types = Counter()
    for _, qas in corpus:
        for qa in qas:
            assert qa["question_kind"] in {
                "direct",
                "boolean",
                "comparison",
                "scenario",
                "reverse",
            }
            answer_type = qa.get("answer_type", "explanation")
            types[answer_type] += 1
            assert answer_type in {
                "number",
                "name",
                "names",
                "boolean",
                "choice",
                "explanation",
            }
            if answer_type == "explanation":
                assert "format_answer" not in qa
                continue
            value = qa["format_answer"]
            if answer_type == "number":
                assert type(value) in {int, float} and math.isfinite(value)
            elif answer_type == "boolean":
                assert value in {"是", "否"}
                assert qa["answer"].startswith(value)
            elif answer_type == "names":
                assert isinstance(value, list) and value
                assert all(
                    isinstance(name, str)
                    and name
                    and not re.search(r"[A-Za-z_。；]", name)
                    for name in value
                )
                assert "没有" not in value and "无" not in value
            elif answer_type == "name":
                assert (
                    isinstance(value, str)
                    and value
                    and not re.search(r"[A-Za-z_。；]", value)
                )
            else:
                assert value in "ABCD" and set(qa["choices"]) == set("ABCD")
    assert all(
        types[t] > 0 for t in ("number", "name", "names", "boolean", "explanation")
    )


def test_no_generic_scaffolding_internal_labels_or_exam_overlap(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    forbidden = (
        "谈到",
        "我有个问题",
        "我想弄清",
        "请围绕",
        "帮我核对",
        "完整信息",
        "具体规则是什么",
        "出现位置与分类",
        "附魔目标与叠加",
        "的内容：",
        "source_qa",
        "fact_id",
        "只输出",
        "JSON",
    )
    for record, qas in corpus:
        exam = {q["question"] for q in record["exam"]}
        for qa in qas:
            question = qa["question"]
            assert question not in exam
            assert record["title"] not in question
            assert not any(term in question for term in forbidden)
            assert not re.search(r"[A-Za-z_]", question + qa["answer"])
            assert qa["fact_id"] not in question and qa["fact_id"] not in qa["answer"]
            assert "预生成" not in qa["answer"] and "队列" not in qa["answer"]


def test_nibbit_reverse_correction_and_independent_numbers(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    record, qas = next(
        (r, q) for r, q in corpus if r["metadata"].get("enemy_id") == "Nibbit"
    )
    by_question = {q["question"]: q for q in qas}
    assert by_question["小啃兽会成群出现吗？"]["format_answer"] == "是"
    assert by_question["小啃兽只会单独出现吗？"]["format_answer"] == "否"
    assert by_question["弱小遭遇开战时有几只小啃兽？"]["format_answer"] == 1
    assert by_question["强大遭遇开战时有几只小啃兽？"]["format_answer"] == 2
    assert (
        by_question["看到两只小啃兽，这场一定是精英战斗吗？"]["format_answer"] == "否"
    )
    quantity = [q for q in qas if q["fact_id"].endswith("/quantity")]
    assert {1, 2, 4} <= {
        q["format_answer"] for q in quantity if q["answer_type"] == "number"
    }
    details = record["metadata"]["encounter_details"]
    for index, detail in enumerate(details, 1):
        group = [q for q in qas if index * 3 in q["source_qa_indices"]]
        assert len(group) >= 10
        assert any(
            q["format_answer"] == detail["category_name"]
            for q in group
            if q["answer_type"] == "name"
        )
        assert any("小啃兽×" in q["answer"] for q in group)


def test_summon_paths_and_absence_conditions(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    by_enemy = {
        r["metadata"]["enemy_id"]: qas
        for r, qas in corpus
        if r["category"] == "enemy_locations"
    }
    for enemy, expected in (
        ("Guardbot", "是"),
        ("TwoTailedRat", "否"),
        ("Aeonglass", "否"),
    ):
        name = natural_world._name(enemy)
        qas = {q["question"]: q for q in by_enemy[enemy]}
        assert (
            qas[f"开战时没有{name}，以后还有可能靠敌人的行为出现吗？"]["format_answer"]
            == expected
        )
    guard = by_enemy["Guardbot"]
    parent = natural_world._name("Fabricator")
    assert any(parent in q["question"] and "召唤" in q["question"] for q in guard)
    egg = by_enemy["ToughEgg"]
    assert any("随后" in q["question"] and "孵化" in q["question"] for q in egg)


def test_map_facts_split_names_full_rosters_and_counts(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    for record, qas in corpus:
        if record["category"] != "map_contents":
            continue
        assert len({q["fact_id"] for q in qas}) == 9
        assert any(
            q["answer_type"] == "names" and "随机事件" in q["question"] for q in qas
        )
        for kind in ("weak", "strong", "elite", "boss"):
            group = [q for q in qas if q["fact_id"].endswith("/pool/" + kind)]
            assert any(q["answer_type"] == "names" for q in group)
            assert any(
                "完整敌人组合" in q["question"] and "×" in q["answer"] for q in group
            )
            assert any(
                q.get("format_answer") == record["metadata"]["counts"][kind]
                for q in group
                if q["answer_type"] == "number"
            )
        count_group = [q for q in qas if q["fact_id"].endswith("/counts")]
        counts = record["metadata"]["counts"]
        numeric = {
            q["format_answer"] for q in count_group if q["answer_type"] == "number"
        }
        assert counts["weak"] + counts["strong"] in numeric
        assert counts["strong"] - counts["weak"] in numeric
        if record["metadata"]["map_id"] in {"hive", "glory"}:
            assert any(
                "第二幕已经分到达弗" in q["question"] and q["format_answer"] == "否"
                for q in qas
            )


def test_rewrite_is_pure_deterministic_and_rejects_other_categories(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    for record, expected in (corpus[0], corpus[-1]):
        snapshot = copy.deepcopy(record)
        actual = natural_world.rewrite(record)
        assert actual == expected
        assert record == snapshot
        assert actual is not expected
    for category in ("terms", "character_basics", "encounter_rules", "unknown"):
        with pytest.raises(ValueError, match="不支持"):
            natural_world.rewrite({"category": category})


def test_main_short_answer_validator_accepts_every_question(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    empty_answers = 0
    for record, qas in corpus:
        for qa in qas:
            natural.validate_short(qa)
            if qa["answer"] == "没有。":
                empty_answers += 1
                assert qa["answer_type"] == "explanation" and "format_answer" not in qa
        probe = {
            **record,
            "qa": qas,
            "metadata": {**record["metadata"], "source_qa": record["qa"]},
        }
        assert natural.validate_record(probe)["qa"] == len(qas)
    assert empty_answers > 0


def test_negative_locations_teach_correct_place(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    _, qas = next(
        (r, qs) for r, qs in corpus if r["metadata"].get("enemy_id") == "Aeonglass"
    )
    answer = next(q for q in qas if q["question"] == "第二幕能遇到永世沙漏吗？")
    assert answer["format_answer"] == "否"
    assert "第三幕荣耀" in answer["answer"] and "首领" in answer["answer"]


def test_initial_presence_asks_enemy_type_not_summoned_individual(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    for enemy in ("TorchHeadAmalgam", "TwoTailedRat"):
        record, qas = next(
            (r, qs) for r, qs in corpus if r["metadata"].get("enemy_id") == enemy
        )
        name = natural_world._name(enemy)
        presence = [q for q in qas if "开战编组里就有" in q["question"]]
        assert presence and all(name + "这种敌人" in q["question"] for q in presence)
        assert all(q["format_answer"] == "是" for q in presence)
        assert all(
            "它" not in q["question"] and "（" not in q["question"]
            for q in qas
            if "/encounter/" in q["fact_id"]
        )
        if enemy == "TwoTailedRat":
            generated = [
                d
                for d in record["metadata"]["encounter_details"]
                if d["generation_path"]
            ]
            assert generated and all(
                enemy in roster for d in generated for roster in d["rosters"]
            )
            assert any(
                name in q["question"]
                and "召唤" in q["question"]
                and ("哪场战斗" in q["question"] or "哪种级别" in q["question"])
                for q in qas
            )
        else:
            # 当前生产实现仅有女王与火炬头的初始编组，没有女王召唤火炬头这条边。
            assert not any(
                d["generation_path"] for d in record["metadata"]["encounter_details"]
            )
            assert not any(
                natural_world._name("Queen") + "召唤" in q["question"] for q in qas
            )


def test_same_name_path_does_not_repeat_encounter_name(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    record, qas = next(
        (r, qs) for r, qs in corpus if r["metadata"].get("enemy_id") == "TestSubject"
    )
    name = natural_world._name("TestSubject")
    path_questions = [
        q for q in qas if "/encounter/" in q["fact_id"] and "复活" in q["question"]
    ]
    assert len(path_questions) >= 10
    assert all("“" + name + "”遭遇" not in q["question"] for q in path_questions)
    assert any(
        q["question"].startswith(name + "复活时，") and "级别" in q["question"]
        for q in path_questions
    )
    detail = next(
        d for d in record["metadata"]["encounter_details"] if d["generation_path"]
    )
    other = {
        **detail,
        "map": "another_map",
        "map_name": "密林",
        "encounter": "ANOTHER_ENCOUNTER",
    }
    scoped = natural_world._detail(detail, "TestSubject", name, [detail, other])
    assert "“" + detail["encounter_name"] + "”遭遇" in scoped[0]["question"]


def test_pool_reverse_questions_never_copy_the_answer_name(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    changed, ordinary = 0, 0
    for record, qas in corpus:
        if record["category"] != "map_contents":
            continue
        for qa in qas:
            if (
                "/pool/" not in qa["fact_id"]
                or qa["question_kind"] != "reverse"
                or qa["answer_type"] not in {"name", "names"}
            ):
                continue
            answers = (
                qa["format_answer"]
                if qa["answer_type"] == "names"
                else [qa["format_answer"]]
            )
            assert all(answer not in qa["question"] for answer in answers)
            changed += "是什么级别" in qa["question"]
            ordinary += "可能是哪场遭遇" in qa["question"]
    assert changed > 1 and ordinary > 1
    _, qas = next(
        (r, qs) for r, qs in corpus if r["metadata"].get("map_id") == "overgrowth"
    )
    question = next(q for q in qas if "只有一只多尼斯异鸟" in q["question"])
    assert question["format_answer"] == "精英战斗"
    assert "精英" not in question["question"]


def test_shared_roster_level_question_lists_other_levels_without_ambiguity() -> None:
    weak = "弱小普通战斗共1种：小啃兽（小啃兽×1）。"
    strong = "强大普通战斗共1种：小啃兽（小啃兽×1）。"
    pools = {
        "weak": natural_world._entries(weak.split("：", 1)[1].removesuffix("。")),
        "strong": natural_world._entries(strong.split("：", 1)[1].removesuffix("。")),
    }
    for kind, answer, expected in (
        ("weak", weak, "强大普通战斗"),
        ("strong", strong, "弱小普通战斗"),
    ):
        qas = natural_world._pool("密林", kind, answer, pools)
        cross = next(q for q in qas if "其他哪些级别" in q["question"])
        assert cross["format_answer"] == [expected]
        assert expected not in cross["question"]


def test_same_roster_multiple_encounters_returns_all_possible_names() -> None:
    answer = "弱小普通战斗共2种：遭遇甲（小啃兽×1）；遭遇乙（小啃兽×1）。"
    entries = natural_world._entries(answer.split("：", 1)[1].removesuffix("。"))
    qas = natural_world._pool("密林", "weak", answer, {"weak": entries})
    reverse = [q for q in qas if "可能是哪些遭遇" in q["question"]]
    assert reverse and all(q["format_answer"] == ["遭遇甲", "遭遇乙"] for q in reverse)
    assert len({q["question"] for q in qas}) == len(qas)


def test_all_short_name_answers_omit_given_values_except_explicit_alternatives(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    for _, qas in corpus:
        for qa in qas:
            if qa["answer_type"] not in {"name", "names"} or "还是" in qa["question"]:
                continue
            values = (
                qa["format_answer"]
                if qa["answer_type"] == "names"
                else [qa["format_answer"]]
            )
            assert all(value not in qa["question"] for value in values)
    with pytest.raises(ValueError, match="已写在题面"):
        natural_world._one("第一幕想在暗港野生动物中遇到海洋混混，去哪图？", "暗港")
    with pytest.raises(ValueError, match="已写在题面"):
        natural_world._names("实验体复活应该留意谁？", ["实验体"])
    assert (
        natural_world._one("是弱小普通战斗还是强大普通战斗？", "弱小普通战斗")[
            "format_answer"
        ]
        == "弱小普通战斗"
    )


def test_map_name_embedded_in_encounter_is_removed_from_map_questions(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    record, qas = next(
        (r, qs) for r, qs in corpus if r["metadata"].get("enemy_id") == "Seapunk"
    )
    assert any(
        "暗港" in d["encounter_name"] for d in record["metadata"]["encounter_details"]
    )
    map_questions = [q for q in qas if q.get("format_answer") == "暗港"]
    assert map_questions and all("暗港" not in q["question"] for q in map_questions)
    assert any("开战编组为" in q["question"] for q in map_questions)
    for _, other_qas in corpus:
        for qa in other_qas:
            if qa["question_kind"] == "reverse" and qa["answer_type"] == "name":
                assert (
                    "还是" in qa["question"]
                    or qa["format_answer"] not in qa["question"]
                )


def test_count_named_single_species_encounters_also_ask_for_level(
    corpus: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    _, qas = next(
        (r, qs) for r, qs in corpus if r["metadata"].get("map_id") == "overgrowth"
    )
    question = next(q for q in qas if "只有2只小啃兽" in q["question"])
    assert question["format_answer"] == "强大普通战斗"
    assert "强大" not in question["question"]
