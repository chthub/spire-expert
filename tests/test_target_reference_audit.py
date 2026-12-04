"""真实v7目标引用审计：完整动作号、根牌面、升级delta及只读重渲染。"""
from __future__ import annotations

import copy
import json

import pytest
import yaml

from public_menu import displayed_actions, page_actions
from scripts.audit_target_references import (
    DEFAULT_SOURCE,
    export_documents,
    rerender_request,
    select_requests,
    summarize,
    validate_action_coverage,
    validate_plain_routes,
    validate_target_semantics,
)


def count(messages):
    return sum(len(message["content"]) for message in messages)


@pytest.fixture(scope="module")
def selected():
    return select_requests(DEFAULT_SOURCE)


@pytest.fixture(scope="module")
def records(selected):
    return [rerender_request(row, count) for row in selected]


def test_selection_is_real_five_shops_one_smith_and_excludes_repair(selected):
    assert [row["步"] for row in selected] == [81, 82, 83, 167, 191, 192]
    assert all(row["尝试"] == 1 for row in selected)
    assert sum(row["公开局面"]["当前阶段"] == "商店" for row in selected) == 5
    assert selected[3]["公开局面"]["当前决策"]["用途"] == "锻造升级目标"


def test_derived_requests_keep_original_messages_snapshots_and_numbers(selected, records):
    for original, derived in zip(selected, records, strict=True):
        assert derived["before_messages"] == original["messages"]
        assert derived["before_snapshot"] == original["公开局面"]
        assert derived["before_action_numbers"] == derived["after_action_numbers"]
        assert derived["before_tokens"] == count(original["messages"])
        assert derived["derived_rerender"] and not derived["actual_new_request"]
        assert all(amount == 1 for amount in derived["after_number_occurrences"].values())
        assert all(derived["validation"].values())
        assert derived["before_snapshot"]["牌组"] == derived["after_snapshot"]["牌组"]
        text = yaml.safe_load(derived["after_messages"][-1]["content"].split("\n", 1)[1])
        encoded = json.loads(derived["after_json_prompt"].split("\n", 1)[1])
        assert json.dumps(text, ensure_ascii=False) == json.dumps(encoded, ensure_ascii=False)


def test_page_actions_and_residual_list_form_full_original_menu(records):
    shop = records[0]
    payload = yaml.safe_load(shop["after_messages"][-1]["content"].split("\n", 1)[1])
    assert len(payload["合法动作"]) < len(displayed_actions(payload))
    assert [row["动作"] for row in displayed_actions(payload)] == shop["before_action_numbers"]
    assert not ({row["动作"] for row in page_actions(payload["公开局面"])} & {row["动作"] for row in payload["合法动作"]})
    smith = next(row for row in records if row["page_type"] == "锻造选牌")
    smith_payload = yaml.safe_load(smith["after_messages"][-1]["content"].split("\n", 1)[1])
    assert "合法动作" not in smith_payload
    assert len(displayed_actions(smith_payload)) == 8


def test_duplicate_or_missing_action_is_rejected_not_hidden_by_aggregation(records):
    payload = yaml.safe_load(records[0]["after_messages"][-1]["content"].split("\n", 1)[1])
    payload.setdefault("合法动作", []).append(copy.deepcopy(page_actions(payload["公开局面"])[0]))
    with pytest.raises(ValueError, match="动作N缺失或重复"):
        validate_action_coverage(payload, records[0]["before_action_numbers"])
    payload["合法动作"] = []
    with pytest.raises(ValueError, match="动作N缺失或重复"):
        validate_action_coverage(payload, records[0]["before_action_numbers"])


def test_smith_delta_rebuilds_all_complete_original_upgrade_faces(records):
    smith = next(row for row in records if row["page_type"] == "锻造选牌")
    old_by_number = {row["动作"]: row for row in smith["before_snapshot"]["当前决策"]["目标牌组"]}
    for binding in smith["target_bindings"]:
        assert binding["upgraded_face"] == old_by_number[binding["动作"]]["升级后"]
    for target in smith["after_snapshot"]["当前决策"]["目标牌组"]:
        assert "升级变化" in target and "升级后" not in target
        assert "费用" not in target and "效果说明" not in target
        if isinstance(target["牌组编号"], int):
            assert target["牌组编号"] >= 0


def test_upgrade_removed_fields_remain_explicit_and_reconstructable():
    base = {"名称": "测试牌", "已升级": False, "类型": "技能", "费用": 1, "关键词": ["虚无"], "效果说明": "获得5点格挡。"}
    upgraded = base | {"已升级": True, "效果说明": "获得8点格挡。"}
    upgraded.pop("关键词")
    target = base | {"用途": "锻造升级目标", "牌组编号": [0], "动作": 1, "升级后": upgraded}
    snapshot = {"当前阶段": "篝火", "牌组": [base | {"编号": 0}],
                "当前决策": {"用途": "锻造升级目标", "目标牌组": [target]}}
    payload = {"公开局面": snapshot, "合法动作": [{"动作": 1, "说明": "锻造牌：测试牌"}]}
    row = {"步": 167, "尝试": 1, "公开局面": snapshot,
           "messages": [{"role": "system", "content": "OLD"},
                        {"role": "user", "content": "本步输入：\n" + yaml.safe_dump(payload, allow_unicode=True)}]}
    derived = rerender_request(row, count)
    changes = derived["after_snapshot"]["当前决策"]["目标牌组"][0]["升级变化"]
    assert changes["移除字段"] == ["关键词"]
    assert derived["target_bindings"][0]["upgraded_face"] == upgraded


def test_shop_false_flags_and_prices_are_preserved(records):
    for row in records:
        if row["page_type"] != "商店":
            continue
        before, after = row["before_snapshot"]["当前决策"], row["after_snapshot"]["当前决策"]
        for field in ("卡牌", "遗物", "药水"):
            for old, new in zip(before[field], after[field], strict=True):
                for flag in ("未售罄", "可购买"):
                    if old.get(flag) is True:
                        assert flag not in new
                    elif old.get(flag) is False:
                        assert new[flag] is False
                assert old.get("价格") == new.get("价格")
                assert old.get("特价") == new.get("特价")


def test_route_scalar_styles_are_verified_structurally(records):
    for record in records:
        assert record["route_scalar_count"] > 0
        assert record["validation"]["route_scalars_plain_without_markers_or_quotes"]
    for body in ('表达式: "战→火"\n', '表达式: |-\n  战→火\n'):
        with pytest.raises(ValueError, match="路线表达式"):
            validate_plain_routes(body)
    assert validate_plain_routes('表达式: 战→引1 引1：火\n说明: "必要引号不影响路线检查"\n') == 1


def test_root_deck_mutation_is_rejected(records):
    row = records[0]
    mutated = copy.deepcopy(row["after_snapshot"])
    mutated["牌组"][0]["费用"] = 999
    with pytest.raises(ValueError, match="根牌组"):
        validate_target_semantics(row["before_snapshot"], mutated)


def test_source_rerender_never_constructs_environment(selected, monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("保存输入审计禁止构造游戏环境")
    monkeypatch.setattr("scripts.audit_input_pages.SpireEnv", denied)
    before = copy.deepcopy(selected[0])
    rerender_request(selected[0], count)
    assert selected[0] == before


def test_documents_use_real_step81_and_step167_not_old_mock(tmp_path, records):
    cleanup, smith = tmp_path / "cleanup.md", tmp_path / "smith.md"
    export_documents(records, DEFAULT_SOURCE, cleanup=cleanup, smith=smith)
    text = cleanup.read_text(encoding="utf-8")
    smith_text = smith.read_text(encoding="utf-8")
    assert "第81步" in text and "第167步" in text and "不含第81步修复尝试2" in text
    assert "当前离线重渲染的全部messages" in text
    assert "第87步" not in text + smith_text
    assert "第167步" in smith_text
    assert "卡牌奖励页面完整输入" not in text
    assert [group["samples"] for group in summarize(records)] == [5, 1]
