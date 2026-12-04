"""只消费事实缓存与注入金标，检查多样QA；不执行应用夹具或调用模型。"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.diversity as diverse
from datagen.knowledge.generate import templates
from datagen.knowledge.prose import single_points

Record = dict[str, Any]


@pytest.fixture(scope="module")
def entities() -> list[Record]:
    return diverse._read_jsonl(diverse.ROOT / "data/knowledge/v0/preview/facts.jsonl")


@pytest.fixture(scope="module")
def cases(entities: list[Record]) -> list[Record]:
    # 金标仅为格式测试夹具，不声称是游戏数值，不写入真实预览。
    return [
        {
            "id": f"fixture/{entity['id']}/{split}/{index}",
            "entity_id": entity["id"],
            "category": "cards",
            "question": f"格式单测：{entity['name_zh']}条件{index}、升级{upgraded}的结果是多少？",
            "answer": 5 + index,
            "answer_text": f"按测试条件计算5＋{index}＝{5 + index}，得到指定值。",
            "split": split,
            "source": {"kind": "schema_test_fixture", "path": "fixture"},
            "parameters": {"condition": index, "upgraded": upgraded},
            "upgraded": upgraded,
        }
        for entity in entities
        if entity["category"] == "cards"
        for split, indices in (("train", range(6)), ("exam", range(6, 8)))
        for index in indices
        for upgraded in (bool(index % 2),)
    ]


@pytest.fixture(scope="module")
def rules() -> list[Record]:
    owners = {
        "precise_signed_before_strength": "PRECISE_CUT",
        "block_ignores_dexterity_frail": "BLOCK_POTION",
        "engine.damage.strength_before_multipliers": "ANGER",
        "engine.damage.single_floor": "REAVE",
    }
    return [
        {
            "id": f"fixture/rule/{rule_id}/{index}",
            "rule_id": rule_id,
            "entity_id": identity,
            "category": "common_rules",
            "question": f"格式单测规则{rule_id}：输入条件{index}如何结算？",
            "answer_text": f"规则完整讲解：{rule_id}；按测试条件计算1＋{index}＝{index + 1}。",
            "answer_value": index + 1,
            "parameters": {"value": index},
            "source": {"kind": "schema_test_fixture", "path": "fixture"},
        }
        for rule_id, identity in owners.items()
        for index in range(3)
    ]


@pytest.fixture(scope="module")
def generated(
    entities: list[Record], cases: list[Record], rules: list[Record]
) -> tuple[list[Record], list[Record]]:
    return diverse.make_questions(entities, cases, rule_rows=rules)


def test_every_fact_has_eight_distinct_variants(entities: list[Record]) -> None:
    exam_templates = {value for pool in templates("exam").values() for value in pool}
    for pool in (
        diverse.INTRODUCTION_TEMPLATES,
        *diverse.SEMANTIC_TEMPLATES.values(),
    ):
        assert len(pool) >= 8
        assert set(pool).isdisjoint(exam_templates)
    for entity in entities:
        for point in [None, *single_points(entity), *diverse.hidden_points(entity)]:
            pool = diverse.question_variants(entity, point)
            assert len(set(pool)) >= 8
            assert any(entity["name_en"] in question for question in pool)
            if not point:
                continue
            key, context = point["key"], point.get("context", "")
            if key.startswith("base.") or key == "keywords":
                assert all(
                    "未升级" in question
                    or "原版" in question
                    or "基础版" in question
                    or "尚未锻造" in question
                    or "还没升级" in question
                    for question in pool
                )
            elif key.startswith("upgraded."):
                assert all("升级后的" in question for question in pool)
            if context == "饮用时":
                assert all("喝下" in question for question in pool)
            elif context == "战斗开始时":
                assert all("进入战斗" in question for question in pool)
            elif context == "战斗胜利后":
                assert all("赢下一场战斗" in question for question in pool)
            elif context == "第一回合开始时":
                assert all("第一回合" in question for question in pool)
            elif context == "打出能力牌后":
                assert all("能力牌" in question for question in pool)
            if key.endswith(".damage_per_hit"):
                assert all("每段" in question for question in pool)
            if key.endswith(".STRENGTH"):
                assert all(
                    "首次" in question and "回合" in question and "净" in question
                    for question in pool
                )


def test_monster_questions_never_treat_enemies_as_items(
    generated: tuple[list[Record], list[Record]],
    entities: list[Record],
) -> None:
    qa, exam = generated
    for entity in entities:
        if entity["category"] != "monsters":
            continue
        aliases = "|".join(re.escape(entity[key]) for key in ("name_zh", "name_en"))
        wrong_object = re.compile(
            rf"(?:拿到|获得|获取|抽到|打出|喝下|饮用|持有|佩戴|装备|玩到|锻造|升级)(?:了|的|未升级的|升级后的)?(?:{aliases})"
            r"|(?:拿到|获得|打出|喝下|饮用|持有)它"
        )
        pools = [diverse.question_variants(entity)]
        pools.extend(
            diverse.question_variants(entity, point) for point in single_points(entity)
        )
        # 同时守住当前单点尚未使用的通用rarity/effect分支。
        for key in ("rarity", "effect"):
            pools.append(
                diverse.question_variants(
                    entity, {"key": key, "answer": entity["type"], "label": key}
                )
            )
        questions = [question for pool in pools for question in pool]
        questions.extend(
            row["prompt"][1]["content"]
            for row in qa
            if row["metadata"]["entity_id"] == entity["id"]
        )
        questions.extend(
            row["question"] for row in exam if row["entity_id"] == entity["id"]
        )
        for question in questions:
            assert not wrong_object.search(question), question
        assert len(pools[0]) == 10
        assert all("稀有度" not in question for question in pools[-2])
        assert all(
            "行动" in question or "战斗" in question or "招式" in question
            for question in pools[-1]
        )
        with pytest.raises(ValueError, match="敌人不生成"):
            diverse.question_variants(entity, {"key": "character", "answer": "unused"})
    beetle = next(entity for entity in entities if entity["id"] == "SHRINKER_BEETLE")
    assert (
        diverse.question_variants(beetle)[4]
        == "第一次遇到缩小甲虫，怎样理解它的行为和行动条件？"
    )
    for category, action in (("relics", "持有"), ("potions", "喝下")):
        entity = next(entity for entity in entities if entity["category"] == category)
        point = next(
            point for point in single_points(entity) if point["key"] == "effect"
        )
        assert action + entity["name_zh"] in diverse.question_variants(entity, point)[1]


def test_natural_question_shapes_and_no_heading_splices(
    generated: tuple[list[Record], list[Record]],
    entities: list[Record],
) -> None:
    qa, _ = generated
    forbidden = re.compile(
        "谈到.+我有个问题|我想弄清.+规则[：:]|请围绕.+回答|"
        "机制笔记|资料里|这一栏|项目是|请具体说明|完整信息|在.+方面的准确规则"
    )
    questions = [row["prompt"][1]["content"] for row in qa]
    for question in questions:
        assert not forbidden.search(question), question
    assert sum(row["metadata"]["question_type"] == "reverse" for row in qa) == 20
    assert any("哪种" in question and "描述的是" in question for question in questions)
    assert any(
        any(word in question for word in ("相比", "前后", "区别", "不同"))
        for question in questions
    )
    assert any(
        row["metadata"]["format"] == "boolean"
        and any(
            word in row["prompt"][1]["content"] for word in ("是否", "对吗", "对不对")
        )
        for row in qa
    )
    assert any(
        any(
            word in question
            for word in ("如果", "喝下", "赢下一场战斗", "手里没有其他牌")
        )
        for question in questions
    )
    assert all(
        row["metadata"]["format"] == "natural"
        for row in qa
        if row["metadata"]["question_type"] == "introduction"
    )
    # 生成问句不读取内部小标题；篡改label不应污染玩家输入（敌人招式名除外）。
    entity = next(entity for entity in entities if entity["id"] == "MEMENTO_MORI")
    point = single_points(entity)[0]
    changed = {**point, "label": "内部小标题不许拼进题面"}
    assert diverse.question_variants(entity, point) == diverse.question_variants(
        entity, changed
    )


def test_json_only_short_values_even_with_long_answer_value(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, _ = generated
    json_rows = [row for row in qa if row["metadata"]["format"] == "json"]
    assert len(json_rows) == 39
    for row in json_rows:
        answer = json.loads(row["completion"][0]["content"])["答案"]
        assert diverse.short_answer_eligible(row)
        assert type(answer) in (int, float) or (
            isinstance(answer, str) and len(answer) <= 24
        )
    rows = copy.deepcopy(qa)
    long_row = copy.deepcopy(
        next(row for row in qa if row["metadata"].get("fact_key") == "rarity")
    )
    long_row["metadata"].update(
        answer_value="这是一段绝不允许缩写后凑入JSON的完整中文说明。" * 4,
        format="natural",
    )
    long_row["completion"][0]["content"] = long_row["metadata"]["answer_value"]
    original = long_row["completion"][0]["content"]
    assert not diverse.short_answer_eligible(long_row)
    rows.append(long_row)
    diverse._apply_formats(rows, diverse.SEED)
    assert long_row["metadata"]["format"] == "natural"
    assert long_row["completion"][0]["content"] == original


def test_approved_hidden_facts_keep_two_full_answers(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, _ = generated
    path = diverse.ROOT / "datagen/knowledge/hidden_seeds.json"
    seeds = json.loads(path.read_text())
    assert {seed["id"] for seed in seeds} == {
        "reave_random_depth",
        "mummified_priority",
        "flex_expiry",
    }
    hidden = [row for row in qa if row["metadata"]["question_type"] == "hidden"]
    assert len(hidden) == 6
    for seed in seeds:
        rows = [
            row for row in hidden if row["metadata"]["hidden_seed_id"] == seed["id"]
        ]
        assert len(rows) >= 2
        assert len({row["metadata"]["variant"] for row in rows}) >= 2
        assert len({row["prompt"][1]["content"] for row in rows}) >= 2
        for row in rows:
            assert row["metadata"]["entity_id"] == seed["entity_id"]
            assert row["metadata"]["answer_sources"] == [seed["source"]]
            assert row["metadata"]["answer_value"] == seed["answer_text"]
            assert row["metadata"]["format"] == "natural"
            assert row["completion"][0]["content"] == seed["answer_text"]
            assert row["prompt"][1]["content"] != seed["question"]
    by_seed = {
        row["metadata"]["hidden_seed_id"]: row["completion"][0]["content"]
        for row in hidden
    }
    assert all(
        word in by_seed["reave_random_depth"]
        for word in ("随机", "顶部", "中间", "底部")
    )
    assert all(
        word in by_seed["mummified_priority"]
        for word in ("非X费", "基础星费为正", "当前仍需支付", "逐级")
    )
    assert all(word in by_seed["flex_expiry"] for word in ("回合结束", "临时", "扣回"))


def test_budget_and_all_six_card_cases(
    generated: tuple[list[Record], list[Record]],
    entities: list[Record],
    cases: list[Record],
) -> None:
    qa, exam = generated
    counts = Counter(row["metadata"]["entity_id"] for row in qa)
    assert set(counts) == {entity["id"] for entity in entities}
    application_counts = Counter(
        case["entity_id"] for case in cases if case["split"] == "train"
    )
    assert all(
        count == 26 + application_counts[identity] for identity, count in counts.items()
    )
    for entity in entities:
        points = single_points(entity)
        represented = {
            row["metadata"].get("fact_key")
            for row in qa
            if row["metadata"]["entity_id"] == entity["id"]
        }
        assert {point["key"] for point in points} <= represented
        if entity["category"] != "cards":
            continue
        actual = [
            row
            for row in qa
            if row["metadata"]["entity_id"] == entity["id"]
            and row["metadata"]["question_type"] == "application"
        ]
        expected = [
            case
            for case in cases
            if case["entity_id"] == entity["id"] and case["split"] == "train"
        ]
        assert len(actual) == len(expected) == 6
        assert {row["metadata"]["case_id"] for row in actual} == {
            case["id"] for case in expected
        }
        for row in actual:
            case = next(
                case for case in expected if case["id"] == row["metadata"]["case_id"]
            )
            assert row["metadata"]["parameters"] == case["parameters"]
            assert row["metadata"]["upgraded"] == case["upgraded"]
            assert row["metadata"]["answer_value"] == case["answer"]
        assert (
            len(
                [
                    row
                    for row in exam
                    if row["entity_id"] == entity["id"]
                    and row["question_type"] == "application"
                ]
            )
            == 2
        )


def test_old_schema_and_nonoverlap(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, exam = generated
    expected_keys = {
        "id",
        "sample_type",
        "loss_mode",
        "prompt",
        "completion",
        "metadata",
    }
    for row in qa:
        assert set(row) == expected_keys
        assert row["sample_type"] == "qa"
        assert row["loss_mode"] == "completion_only"
        assert [message["role"] for message in row["prompt"] + row["completion"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert {
            "game_version",
            "category",
            "entity_id",
            "character",
            "question_type",
            "answer_sources",
            "answer_value",
            "template_split",
        } <= row["metadata"].keys()
        assert row["metadata"]["template_split"] == "train"
        assert row["metadata"]["answer_sources"]
    assert {row["prompt"][1]["content"] for row in qa}.isdisjoint(
        {row["question"] for row in exam}
    )
    for row in exam:
        assert "prompt" not in row
        assert "sample_type" not in row
        assert {
            "id",
            "category",
            "entity_id",
            "character",
            "question_type",
            "question",
            "answer",
            "metadata",
        } <= row.keys()
        assert row["metadata"]["template_split"] == "exam"
    assert len({row["id"] for row in qa + exam}) == len(qa + exam)


def test_four_formats_and_constraints(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, _ = generated
    counts = Counter(row["metadata"]["format"] for row in qa)
    assert set(counts) == {"natural", "choice", "number", "json", "boolean"}
    assert 0.28 <= (len(qa) - counts["natural"]) / len(qa) <= 0.32
    for form in diverse.FORMAT_INSTRUCTIONS:
        selected = [row for row in qa if row["metadata"]["format"] == form]
        assert {row["metadata"]["constraint_location"] for row in selected} == {
            "system",
            "user",
        }
        assert len({row["metadata"]["format_instruction"] for row in selected}) >= 3
    for row in qa:
        metadata = row["metadata"]
        form = metadata["format"]
        answer = row["completion"][0]["content"]
        if form == "natural":
            assert diverse.NATURAL_INSTRUCTION in row["prompt"][0]["content"]
            continue
        assert diverse.NATURAL_INSTRUCTION not in row["prompt"][0]["content"]
        message_index = 0 if metadata["constraint_location"] == "system" else 1
        assert metadata["format_instruction"] in row["prompt"][message_index]["content"]
        assert (
            metadata["format_instruction"]
            not in row["prompt"][1 - message_index]["content"]
        )
        if form == "number":
            assert json.loads(answer) == metadata["answer_value"]
            assert type(metadata["answer_value"]) in (int, float)
        elif form == "choice":
            assert answer in "ABCD" and len(answer) == 1
            assert metadata["choices"][answer] == metadata["answer_value"]
            assert all(
                type(value) in (int, float) for value in metadata["choices"].values()
            )
            assert len(set(metadata["choices"].values())) == 4
        elif form == "boolean":
            truth = metadata["claim_value"] == metadata["answer_value"]
            assert truth == metadata["claim_truth"]
            assert answer == ("对" if truth else "错")
        elif form == "json":
            parsed = json.loads(answer)
            assert set(parsed) == {"答案"}
            assert parsed["答案"] == metadata["format_answer_value"]
            if "choices" in metadata:
                assert "“答案”填选项字母" in row["prompt"][1]["content"]
                assert metadata["choices"][parsed["答案"]] == metadata["answer_value"]
            elif type(metadata["answer_value"]) in (int, float):
                assert type(parsed["答案"]) in (int, float)
                assert parsed["答案"] == metadata["answer_value"]
    truths = Counter(
        row["metadata"]["claim_truth"]
        for row in qa
        if row["metadata"]["format"] == "boolean"
    )
    assert set(truths) == {False, True}
    assert abs(truths[False] - truths[True]) <= 1
    assert any(
        row["metadata"]["format"] == "json"
        and type(json.loads(row["completion"][0]["content"])["答案"]) in (int, float)
        for row in qa
    )
    assert any(
        row["metadata"]["format"] == "json" and "choices" in row["metadata"]
        for row in qa
    )


def test_common_rules_in_qa_only_without_dropping_rows(
    generated: tuple[list[Record], list[Record]],
    rules: list[Record],
) -> None:
    qa, _ = generated
    selected = [row for row in qa if row["metadata"]["category"] == "common_rules"]
    assert len(selected) == len(rules)
    assert {row["metadata"]["rule_id"] for row in selected} == diverse.REQUIRED_RULES
    for rule in rules:
        row = next(row for row in selected if row["id"] == f"diverse/rule/{rule['id']}")
        assert row["completion"][0]["content"] == diverse._calculation_answer(rule)
        assert row["metadata"]["answer_sources"] == [rule["source"]]
    for rule_id in diverse.REQUIRED_RULES:
        assert (
            len(
                {
                    row["metadata"]["answer_value"]
                    for row in selected
                    if row["metadata"]["rule_id"] == rule_id
                }
            )
            >= 2
        )


def test_seed_reproducibility_and_different_seed(
    entities: list[Record],
    cases: list[Record],
    rules: list[Record],
    generated: tuple[list[Record], list[Record]],
) -> None:
    assert diverse.make_questions(entities, cases, rule_rows=rules) == generated
    other = diverse.make_questions(entities, cases, rule_rows=rules, seed=17)
    assert other[0] != generated[0]
    assert other[1] == generated[1]


def test_hash_seed_does_not_change_output(
    entities: list[Record],
    cases: list[Record],
    rules: list[Record],
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps({"entities": entities, "cases": cases, "rules": rules})
    )
    script = (
        "import hashlib,json,sys; from pathlib import Path; "
        "from datagen.knowledge.diversity import make_questions; "
        "p=json.loads(Path(sys.argv[1]).read_text()); "
        "r=make_questions(p['entities'],p['cases'],rule_rows=p['rules']); "
        "print(hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest())"
    )
    digests = [
        subprocess.check_output(
            ["python", "-c", script, str(payload)],
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).strip()
        for seed in ("1", "77")
    ]
    assert digests[0] == digests[1]


def test_injection_never_calls_application_engine(
    entities: list[Record],
    cases: list[Record],
    rules: list[Record],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str) -> None:
        raise AssertionError(f"不应执行任何应用引擎：{name}")

    monkeypatch.setattr(diverse, "_application_data", fail)
    diverse.make_questions(entities, cases, rule_rows=rules)


def test_explicit_case_count_is_not_fixed_and_duplicate_cases_fail(
    entities: list[Record],
    cases: list[Record],
) -> None:
    qa, _ = diverse.make_questions(entities, cases[1:])
    assert sum(row["metadata"]["question_type"] == "application" for row in qa) == 29
    duplicate = copy.deepcopy(cases)
    duplicate[1]["parameters"] = duplicate[0]["parameters"]
    duplicate[1]["question"] = duplicate[0]["question"]
    with pytest.raises(ValueError, match="应用条件重复"):
        diverse.make_questions(entities, duplicate)


def test_export_three_configs_and_supplement_only_existing_documents(
    entities: list[Record],
    cases: list[Record],
    rules: list[Record],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "diverse"
    monkeypatch.setattr(diverse, "DEFAULT_OUTPUT", output)
    supplement = {
        "text": "格式单测的补充规则。",
        "sources": [
            {
                "path": "fixture.rs",
                "text": "fn fixture() {}",
                "start_line": 1,
                "end_line": 1,
            }
        ],
    }
    payloads = {
        "application_cases": cases,
        "common_rule_rows": rules,
        "entity_supplements": {"PRECISE_CUT": supplement, "BLOCK_POTION": supplement},
    }
    monkeypatch.setattr(diverse, "_application_data", payloads.__getitem__)
    monkeypatch.setattr(
        diverse, "_entities", lambda: (entities, {"cache": "test_fixture"})
    )
    report = diverse.generate_diverse_preview(output=output)
    directory = output / "preview"
    qa = diverse._read_jsonl(directory / "qa.jsonl")
    documents = diverse._read_jsonl(directory / "entity_documents.jsonl")
    engines = diverse._read_jsonl(directory / "engine_documents.jsonl")
    assert len(documents) == 20 and len(engines) == 13
    assert (
        sum(bool(row["metadata"].get("diversity_supplement")) for row in documents) == 2
    )
    assert all(row["metadata"]["category"] != "common_rules" for row in documents)
    manifest = json.loads((directory / "config_manifests.json").read_text())
    assert manifest["qa_only"]["files"] == ["qa.jsonl"]
    assert manifest["qa_entity_code"]["files"] == ["qa.jsonl", "entity_documents.jsonl"]
    assert manifest["qa_entity_engine_code"]["files"] == [
        "qa.jsonl",
        "entity_documents.jsonl",
        "engine_documents.jsonl",
    ]
    assert {
        row["metadata"]["rule_id"] for row in qa if "rule_id" in row["metadata"]
    } == diverse.REQUIRED_RULES
    assert report["qa_rows"] == len(qa)
    assert all(config["trainer_ready"] for config in manifest.values())
    assert set(report["entity_counts"].values()) == {5}
    assert (directory / "LICENSE-engine.txt").exists()
    assert not list(directory.glob("*structure*"))
    from train.sft.knowledge_data import load_rows

    for config_name, expected in (
        ("qa_only", len(qa)),
        ("qa_entity_code", len(qa) + 20),
        ("qa_entity_engine_code", len(qa) + 33),
    ):
        loaded, provenance = load_rows(directory, config_name)
        assert len(loaded) == expected
        assert provenance["evaluation_files_loaded"] is False


def test_export_rejects_old_preview_path() -> None:
    with pytest.raises(ValueError, match="生成物只能"):
        diverse.generate_diverse_preview(output=diverse.ROOT / "data/knowledge/v0")
