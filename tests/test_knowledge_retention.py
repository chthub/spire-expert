"""记忆实验后处理：不加载模型、不联网、不使用 GPU。"""

from __future__ import annotations

import json

import pytest

from eval import knowledge_exam as exam
from train.sft.knowledge import retention


@pytest.mark.parametrize(
    "content,expected,correct",
    [
        ("答案是 A。", "A", True),
        ("A 或 B", "A", False),
        ("选B。A也正确。", "B", False),
        ('```json\n{"答案":6}\n```', 6, True),
        ("最终伤害是十三点。", 13, True),
        ("回响形态未升级时，能量费用为3点。", 3, True),
        ("这次扣血是11点。计算为13-2-5=6，6+3=9，9+2=11。", 11, True),
        ("实际伤害为10。计算13-3=10。", 10, True),
        ("实际伤害为13。计算10+3=13。", 10, False),
        ("实际伤害为10。计算13-2=11。", 10, False),
        ("答案是10，最终是11。", 10, False),
        ("先计算13-6=7，因此最终伤害为10。", 10, True),
        ("9或者10", 9, False),
        ('{"答案":5,"解释":"答案是6"}', 5, False),
    ],
)
def test_loose_extracts_asserted_result_without_answer_guided_selection(
    content, expected, correct
):
    assert exam.grade_answer_loose(content, expected)["correct"] is correct


def test_numeric_extraction_does_not_depend_on_expected_value():
    content = "伤害是13。计算10+3=13。"
    assert exam.grade_answer_loose(content, 10)["parsed_answer"] == 13
    assert exam.grade_answer_loose(content, 13)["parsed_answer"] == 13
    assert exam.grade_answer(content, 13)["error"]["type"] == "format_error"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


@pytest.fixture
def data_dir(tmp_path):
    question = {
        "id": "q1",
        "category": "cards",
        "question_type": "numeric",
        "character": None,
        "question": "伤害？",
        "answer": 6,
    }
    write_jsonl(tmp_path / "exam.jsonl", [question])
    write_jsonl(
        tmp_path / "explanation_exam.jsonl",
        [{**question, "id": "q2", "category": "engine"}],
    )
    write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {
                "id": "train1",
                "prompt": [{"role": "user", "content": "真实训练提问"}],
                "completion": [{"role": "assistant", "content": "秘密答案6"}],
                "metadata": {"answer_value": 6},
            }
        ],
    )
    return tmp_path


def test_spec_contains_only_prompts_and_fixed_budgets(data_dir):
    spec = retention.prepare_spec(data_dir)
    assert spec["schema_version"] == 1 and spec["eval_batch_size"] == 4
    assert len(spec["sets"]["exam"]) == 2
    assert all(item["max_new_tokens"] == 1024 for item in spec["sets"]["exam"])
    assert spec["sets"]["training_qa"][0] == {
        "id": "train1",
        "messages": [{"role": "user", "content": "真实训练提问"}],
        "max_new_tokens": 512,
    }
    assert "秘密答案" not in json.dumps(spec, ensure_ascii=False)
    assert "{input}" in spec["score_command"] and "{output}" in spec["score_command"]
    for item in spec["sets"]["exam"]:
        assert set(item) == {"id", "messages", "max_new_tokens"}
        assert set(json.loads(item["messages"][1]["content"])) == {"question"}


def record(identifier, **extra):
    return {
        "set_name": "exam",
        "id": identifier,
        "content": "伤害是6点。",
        "finish_reason": "stop",
        "epoch": 1,
        "global_step": 2,
        **extra,
    }


def test_scores_entity_engine_and_partial_snapshots(data_dir):
    rows, summary = retention.score_records(
        data_dir, [record("q1"), record("q2"), record("q1", epoch=2)]
    )
    one, two = summary["snapshots"]
    assert one["sets"]["exam"]["entity"]["strict"]["correct"] == 0
    assert one["sets"]["exam"]["entity"]["loose"]["correct"] == 1
    assert one["sets"]["exam"]["public_engine"]["loose"]["correct"] == 1
    assert two["sets"]["exam"]["all"]["complete"] is False
    assert two["sets"]["exam"]["all"]["expected"] == 2
    assert two["sets"]["exam"]["all"]["loose"]["accuracy_denominator"] == 1
    assert len(rows) == 3


def test_truncated_unambiguous_answer_counts_only_for_loose_content(data_dir):
    rows, _ = retention.score_records(
        data_dir, [record("q1", content='{"答案":6}', finish_reason="length")]
    )
    assert rows[0]["strict"]["correct"] is False
    assert rows[0]["loose"]["correct"] is True
    assert rows[0]["truncated"] is True
    assert rows[0]["attribution"] == "D"


def test_duplicate_and_mismatched_messages_rejected(data_dir):
    with pytest.raises(ValueError, match="重复"):
        retention.score_records(data_dir, [record("q1"), record("q1")])
    with pytest.raises(ValueError, match="messages"):
        retention.score_records(data_dir, [record("q1", messages=[])])


def test_periodic_and_final_at_same_step_remain_distinct_snapshots(data_dir):
    _, summary = retention.score_records(
        data_dir, [record("q1", phase="periodic"), record("q1", phase="final")]
    )
    assert [snapshot["phase"] for snapshot in summary["snapshots"]] == [
        "periodic",
        "final",
    ]


def test_score_cli_writes_summary_and_graded_for_repeated_cpu_rescoring(
    data_dir, tmp_path
):
    raw, target = tmp_path / "raw.jsonl", tmp_path / "summary.json"
    write_jsonl(raw, [record("q1"), record("q2")])
    for _ in range(2):
        assert (
            retention.main(
                [
                    "score",
                    "--data-dir",
                    str(data_dir),
                    "--input",
                    str(raw),
                    "--output",
                    str(target),
                ]
            )
            == 0
        )
    summary = json.loads(target.read_text())
    assert summary["records"] == 2
    assert target.with_suffix(".graded.jsonl").is_file()
    assert target.with_suffix(".md").is_file()


def test_choice_complete_text_is_uniquely_matched_without_gold_selection():
    choices = {"A": "获得两点力量。", "B": "获得五点格挡。", "C": "抽三张牌。"}
    assert exam.grade_answer_loose("获得五点格挡。", "B", choices)["correct"] is True
    assert (
        exam.grade_answer_loose("获得五点格挡。", "A", choices)["parsed_answer"] == "B"
    )
    assert (
        exam.grade_answer_loose("获得五点格挡。抽三张牌。", "B", choices)[
            "extraction_status"
        ]
        == "ambiguous"
    )
    assert (
        exam.grade_answer_loose("答案A：获得五点格挡。", "A", choices)["correct"]
        is False
    )


def test_D_includes_numeric_strings_and_truncated_content(data_dir):
    rows, summary = retention.score_records(
        data_dir,
        [
            record("q1", content='{"答案":"6"}'),
            record("q2", content="实际伤害为6。", finish_reason="length"),
        ],
    )
    assert all(row["attribution"] == "D" for row in rows)
    all_stats = summary["snapshots"][0]["sets"]["exam"]["all"]
    assert all_stats["strict_incorrect_loose_correct"] == 2
    assert all_stats["recovered_by_strict_error"] == {"wrong_answer": 1, "truncated": 1}
    assert all_stats["truncated"] == 1


def test_intermediate_snapshot_without_training_QA_is_not_scheduled(data_dir):
    _, summary = retention.score_records(data_dir, [record("q1"), record("q2")])
    training = summary["snapshots"][0]["sets"]["training_qa"]["all"]
    assert training["status"] == "not_scheduled"
    assert "strict" not in training and "loose" not in training
    assert "未安排" in retention.summary_markdown(summary)


def training_item(
    identifier,
    reference,
    question_type="single_point",
    value=None,
    entity="NIBBIT",
    category="monsters",
):
    return {
        "id": identifier,
        "prompt": [{"role": "user", "content": "测试训练原题"}],
        "completion": [{"role": "assistant", "content": reference}],
        "metadata": {
            "question_type": question_type,
            "answer_value": value,
            "entity_id": entity,
            "category": category,
        },
    }


@pytest.mark.parametrize(
    "content,correct",
    [
        (
            "初始生命在进阶零至七为四十二至四十六点，在进阶八起为四十四至四十八点。",
            True,
        ),
        ("初始生命在进阶0—7为44—48点，在进阶8起为42—46点。", False),
        ("初始生命在进阶0—7为42—46点，在进阶8以下为44—48点。", False),
        ("0 7 42 46 8 44 48", False),
        ("初始生命在进阶0—7为42—46点，在进阶8起为44—48点。最终为99。", False),
    ],
)
def test_monster_rubric_requires_ordered_values_and_ascension_conditions(
    content, correct
):
    reference = "初始生命在进阶0—7为42—46点，在进阶8起为44—48点。"
    row = training_item("train/NIBBIT/point/0", reference, value=reference)
    bundle = retention.build_rubrics([row])
    rubric = bundle["rubrics"][row["id"]]
    assert rubric["ordered_numeric_sequence"] == [0, 7, 42, 46, 8, 44, 48]
    assert (
        retention.judge_training(content, rubric, bundle["entity_names"])["correct"]
        is correct
    )


@pytest.mark.parametrize(
    "content,correct",
    [
        ("这次伤害为17点。计算9+4*2=17。", True),
        ("这次伤害为19点。计算17+2=19。", False),
        ("答案是17，但是最终伤害为19。", False),
        ("17或19", False),
    ],
)
def test_training_scalar_never_uses_intermediate_target_number(content, correct):
    row = training_item(
        "scalar",
        "这次伤害为17点。计算为9+4*2=17。",
        question_type="application",
        value=17,
    )
    bundle = retention.build_rubrics([row])
    assert (
        retention.judge_training(
            content, bundle["rubrics"]["scalar"], bundle["entity_names"]
        )["correct"]
        is correct
    )


@pytest.mark.parametrize(
    "identifier,reference,content,correct",
    [
        (
            "train/REAVE/hidden",
            "它会被随机插入抽牌堆，可以出现在顶部、中间或底部。",
            "随机插入抽牌堆。",
            True,
        ),
        (
            "train/REAVE/hidden",
            "它会被随机插入抽牌堆，可以出现在顶部、中间或底部。",
            "不是固定底部，而是随机插入抽牌堆。",
            True,
        ),
        (
            "train/REAVE/hidden",
            "它会被随机插入抽牌堆，可以出现在顶部、中间或底部。",
            "随机插入抽牌堆，但实际固定在底部。",
            False,
        ),
        (
            "train/FLEX_POTION/hidden",
            "回合结束时，这部分临时增加的力量会被扣回。",
            "回合结束扣回力量。",
            True,
        ),
        (
            "train/FLEX_POTION/hidden",
            "回合结束时，这部分临时增加的力量会被扣回。",
            "力量一直保留。",
            False,
        ),
        (
            "train/FLEX_POTION/hidden",
            "回合结束时，这部分临时增加的力量会被扣回。",
            "不会在回合结束扣回力量。",
            False,
        ),
        (
            "train/MUMMIFIED_HAND/hidden",
            "它优先选择基础能量费用为正的非X费牌、或基础星费为正的牌，并且要求当前仍需支付能量或星星；找不到时再逐级扩大候选范围。",
            "从所有手牌里等概率随机挑选。",
            False,
        ),
    ],
)
def test_hidden_mechanisms_require_semantics_not_empty_numeric_sequence(
    identifier, reference, content, correct
):
    row = training_item(identifier, reference, question_type="hidden")
    bundle = retention.build_rubrics([row])
    rubric = bundle["rubrics"][identifier]
    assert rubric["kind"] == "semantic"
    assert (
        retention.judge_training(content, rubric, bundle["entity_names"])["correct"]
        is correct
    )


def test_reverse_names_bilingual_upgrade_and_contradictory_final_name():
    qa = [
        training_item(
            "reverse0",
            "这是铭记死亡。",
            question_type="reverse",
            entity="MEMENTO_MORI",
            category="cards",
        ),
        training_item(
            "reverse1",
            "这是铭记死亡+（Memento Mori）。",
            question_type="reverse",
            entity="MEMENTO_MORI",
            category="cards",
        ),
        training_item(
            "other",
            "这是愤怒（Anger）。",
            question_type="reverse",
            entity="ANGER",
            category="cards",
        ),
    ]
    bundle = retention.build_rubrics(qa)
    base, upgraded = bundle["rubrics"]["reverse0"], bundle["rubrics"]["reverse1"]
    names = bundle["entity_names"]
    assert retention.judge_training("Memento Mori", base, names)["correct"] is True
    assert retention.judge_training("Memento Mori+", upgraded, names)["correct"] is True
    assert retention.judge_training("Memento Mori", upgraded, names)["correct"] is False
    assert retention.judge_training("Memento Mori+", base, names)["correct"] is False
    assert (
        retention.judge_training("这是铭记死亡。最终答案是愤怒。", base, names)[
            "correct"
        ]
        is False
    )
    assert (
        retention.judge_training("这是铭记死亡。实际是打击。", base, names)["correct"]
        is False
    )
    assert (
        retention.judge_training("Memento Mori，计算9+4=13", upgraded, names)["correct"]
        is False
    )


def test_final_training_QA_reports_exact_and_key_values_separately(data_dir):
    rows, summary = retention.score_records(
        data_dir, [record("train1", set_name="training_qa", content="答案是6。")]
    )
    stats = summary["snapshots"][0]["sets"]["training_qa"]["all"]
    assert stats["status"] == "complete"
    assert stats["reference_exact_match"]["correct"] == 0
    assert stats["key_values_and_names"]["correct"] == 1
    assert rows[0]["rubric"]["answer_value"] == 6
    assert rows[0]["training_judge"]["review_required"] is True


@pytest.mark.parametrize(
    "content,expected",
    [
        ("不是9。", 9),
        ("答案是9。这个答案错误。", 9),
        ('{"答案":"1/2"}', 1),
        ('{"答案":"1e999"}', 1),
        ("伤害为负三。", 3),
    ],
)
def test_denial_fraction_nonfinite_and_sign_are_not_target_hits(content, expected):
    assert exam.grade_answer_loose(content, expected)["correct"] is False


def test_full_option_matching_rejects_negation_and_ignores_english_articles():
    choices = {"A": "获得力量。", "B": "Gain a card.", "C": "获得格挡。"}
    assert exam.grade_answer_loose("Gain a card.", "B", choices)["correct"] is True
    assert exam.grade_answer_loose("不选择获得格挡。", "C", choices)["correct"] is False
    assert exam.grade_answer_loose("b", "B", choices)["correct"] is True


@pytest.mark.parametrize(
    "content,correct",
    [
        ("基础造成9点伤害，升级后造成11点伤害。", True),
        ("升级后造成9点伤害，未升级造成11点伤害。", False),
        ("造成9点伤害，升级后不会造成11点伤害。", False),
    ],
)
def test_text_rubric_binds_ordered_numbers_to_upgrade_condition(content, correct):
    reference = "造成9点伤害。升级后造成11点伤害。"
    row = training_item("upgrade_effect", reference, value=reference)
    bundle = retention.build_rubrics([row])
    rubric = bundle["rubrics"][row["id"]]
    assert retention.judge_training(content, rubric, {})["correct"] is correct


def test_text_rubric_rejects_positive_gain_at_expected_turn_end_loss():
    reference = "获得5点力量。在回合结束时，失去5点力量。"
    row = training_item("temporary_strength", reference, value=reference)
    rubric = retention.build_rubrics([row])["rubrics"][row["id"]]
    assert (
        retention.judge_training(
            "获得5点力量。在回合结束时，再获得5点力量。", rubric, {}
        )["correct"]
        is False
    )


@pytest.mark.parametrize(
    "identifier,content",
    [
        ("train/ANGER/application/0", "敌人失去的生命是8点。计算为6＋2－8。"),
        ("train/ANGER/application/1", "敌人失去的生命是8点。计算为6＋2－8＝8。"),
    ],
)
def test_training_key_rejects_known_inconsistent_calculations(identifier, content):
    reference = "敌人失去的生命是8点。计算为6＋2＝8。"
    row = training_item(identifier, reference, question_type="application", value=8)
    rubric = retention.build_rubrics([row])["rubrics"][identifier]
    result = retention.judge_training(content, rubric, {})
    assert result["correct"] is False
    assert result["arithmetic"]["contradictory"] is True
    assert result["reference_exact_match"] is False
    # 闭卷自动宽松只提取最终答案；全文/原题key的推导核验属于另一指标。
    assert exam.grade_answer_loose(content, 8)["correct"] is True


def test_training_key_rejects_base_cost_replaced_by_star_cost_only():
    identifier = "train/MUMMIFIED_HAND/point/0"
    reference = "依次检查基础费为正且当前仍收费、当前仍收费、基础费为正、全部手牌，从第一个非空候选池中随机选牌。"
    row = training_item(identifier, reference, value=reference)
    rubric = retention.build_rubrics([row])["rubrics"][identifier]
    result = retention.judge_training(
        reference.replace("基础费", "基础星费"), rubric, {}
    )
    assert result["correct"] is False
    assert result["missing_patterns"]
    assert retention.judge_training(reference, rubric, {})["correct"] is True


def test_repeated_explicit_target_field_conflicts_are_rejected():
    result = exam.grade_answer_loose(
        "敏捷药水饮用时的敏捷是2点。计算为敏捷药水饮用时的敏捷是4点。",
        2,
        question="敏捷药水饮用时的敏捷是多少？",
    )
    assert result["correct"] is False
    assert result["extraction_status"] == "ambiguous"


def test_numeric_sequence_preserves_negative_sign_but_not_range_dash():
    assert retention.numeric_sequence("进阶0-7为42-46点") == [0, 7, 42, 46]
    assert retention.numeric_sequence("力量为负二，伤害-3点") == [-2, -3]


def test_raw_records_cannot_be_overwritten_by_graded_output(data_dir, tmp_path):
    raw = tmp_path / "summary.graded.jsonl"
    write_jsonl(raw, [record("q1")])
    original = raw.read_text()
    with pytest.raises(SystemExit):
        retention.main(
            [
                "score",
                "--data-dir",
                str(data_dir),
                "--input",
                str(raw),
                "--output",
                str(tmp_path / "summary.json"),
            ]
        )
    assert raw.read_text() == original
