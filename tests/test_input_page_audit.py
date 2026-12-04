"""保存请求重渲染与真实引擎页面组件对照；测试不加载模型或tokenizer。"""

from __future__ import annotations

import copy
import json

import pytest
import yaml

from eval.conversation import reconstruct
from scripts.audit_input_pages import (
    DEFAULT_SOURCE,
    FIXTURE_PAGES,
    fixture_comparisons,
    fixture_env,
    legacy_messages,
    public_menu,
    read_log,
    rerender_source,
    restore_actions,
    summarise,
    write_source_products,
)
from sim.actions import prepare_actions


def count(messages):
    return sum(len(message["content"]) for message in messages)


def test_public_move_restoration_is_conservative_and_not_executed():
    snapshot = {"当前阶段": "地图选路"}
    public = [{"动作": 1, "说明": "前往 火(4,6)（消耗1次飞鞋）"},
              {"动作": 2, "说明": "看起来像地图但没有合法动作证据"}]
    before = copy.deepcopy(public)
    actions = restore_actions(snapshot, public)
    assert actions == ({"action": "move", "col": 4}, {"action": "unresolved_public_menu"})
    assert public == before


@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_saved_requests_keep_actual_old_messages_and_reconstruct_new_history(tmp_path, mode):
    menus = [prepare_actions(fixture_env("rest")), prepare_actions(fixture_env("smith"))]
    old_system = "OLD SYSTEM"
    old_header = "OLD USER RULES"
    reference = [{"role": "system", "content": old_system}, {"role": "user", "content": old_header + "\n{}"}]
    rows = [{"类型": "配置", "input_mode": mode}]
    for step, menu in enumerate(menus, 1):
        rows.append({"类型": "模型输出", "步": step, "尝试": 1, "input_mode": mode,
                     "公开局面": menu.snapshot,
                     "messages": legacy_messages(menu.snapshot, menu.public_actions(), reference),
                     "外部响应": {"content": '{"理由":"saved original reply","动作":1}'}})
    path = tmp_path / "saved.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    original = path.read_bytes()
    records = rerender_source(path, count)
    assert path.read_bytes() == original
    assert len(records) == 2
    for index, record in enumerate(records, 1):
        assert record["before_messages"] == rows[index]["messages"]
        assert record["before_snapshot"] == rows[index]["公开局面"]
        assert reconstruct(record["after_messages"]) == record["after_snapshot"]
        assert record["before_tokens"] == count(record["before_messages"])
        assert record["after_tokens"] == count(record["after_messages"])
        assert record["rerender_only"] and not record["actual_new_request"]
    if mode == "conversation":
        assert len(records[1]["after_messages"]) == 4
        assert records[1]["after_messages"][2] == {"role": "assistant", "content": '{"理由":"saved original reply","动作":1}'}
    else:
        assert len(records[1]["after_messages"]) == 2


def test_legacy_dumper_is_lossless_and_uses_quoted_multiline_and_flow_lists():
    reference = [{"role": "system", "content": "OLD"}, {"role": "user", "content": "RULES\n{}"}]
    snapshot = {"列表": ["包含空格的短句", "标点：中文"], "多行": "第一行\n第二行", "数值": [True, 1, 1.0, None]}
    messages = legacy_messages(snapshot, [], reference)
    payload = yaml.safe_load(messages[-1]["content"].split("\n", 1)[1])
    assert json.dumps(payload["公开局面"], ensure_ascii=False) == json.dumps(snapshot, ensure_ascii=False)
    assert '列表: [包含空格的短句, 标点：中文]' in messages[-1]["content"]
    assert '"第一行\\n第二行"' in messages[-1]["content"]


@pytest.mark.parametrize("page", FIXTURE_PAGES)
def test_all_native_page_fixtures_are_real_engine_and_have_public_actions(page):
    env = fixture_env(page)
    assert env.rm is not None
    menu = prepare_actions(env)
    assert menu.actions and menu.snapshot
    public = public_menu([{"role": "user", "content": menu.prompt()}])
    assert [row["动作"] for row in public] == [row["动作"] for row in menu.public_actions()]
    assert all(row["说明"] for row in public)
    if page == "relic_reward_parity":
        assert env.mode == "parity"
        assert {a["action"] for a in menu.actions} == {"pick_relic_reward", "skip_relic"}
    elif page == "potion_full":
        assert len(menu.actions) == 4
    elif page == "transform_confirm":
        assert menu.actions == ({"action": "confirm_deck_selection"},)
        assert menu.snapshot["当前决策"]["页面说明"] == ["最多6张；已选6张"]
    elif page == "optional_transform":
        assert {action["action"] for action in menu.actions} == {"transform_deck_card", "confirm_deck_selection"}
    else:
        assert env.mode == "agent"


def test_fixture_components_are_not_mixed_with_saved_requests():
    _, source = read_log(DEFAULT_SOURCE)
    records = fixture_comparisons(source[0]["messages"], count, characters=["Ironclad"], pages=["rest", "smith", "relic_reward_parity"])
    assert len(records) == 3
    for record in records:
        assert record["scope"] == "fixture_component_comparison"
        assert not record["actual_new_request"]
        assert reconstruct(record["after_messages"]) == record["after_snapshot"]
        assert record["before_messages"][0] == source[0]["messages"][0]
        assert "source" not in record
    assert records[2]["legacy_compatibility_fixture"]
    assert sum(row["samples"] for row in summarise(records)) == 3


def test_saved_main_source_is_27_public_requests_and_restoration_does_not_need_engine(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("保存请求重渲染不得构造或执行环境")
    monkeypatch.setattr("scripts.audit_input_pages.SpireEnv", denied)
    records = rerender_source(DEFAULT_SOURCE, count)
    assert len(records) == 27
    assert {row["page_type"] for row in records} == {"事件", "地图", "普通篝火", "锻造选牌", "卡牌奖励", "商店", "变化目标"}
    assert all(record["reconstruct_verified"] for record in records)
    assert sum(row["samples"] for row in summarise(records)) == 27


def test_derived_products_are_explicit_and_compatible_with_metrics(tmp_path, monkeypatch):
    records = rerender_source(DEFAULT_SOURCE, count)
    seen = []

    def fake_measure(path, tokenizer):
        config, derived = read_log(path)
        seen.append((config, derived))
        return {"log": str(path), "tokenizer": tokenizer, "requests": len(derived), "per_request": []}

    monkeypatch.setattr("scripts.audit_input_pages.measure_log", fake_measure)
    mappings = write_source_products(records, tmp_path, "local-tokenizer-only")
    assert len(mappings) == 1 and mappings[0]["requests"] == 27
    config, derived = seen[0]
    assert config["derived_rerender"] and not config["actual_new_request"]
    assert all(row["original_assistant_reused"] and row["外部响应"]["usage"] is None for row in derived)
    assert all(reconstruct(row["messages"]) == row["公开局面"] for row in derived)
    assert [row["外部响应"]["content"] for row in derived] == [row["original_assistant"] for row in records]
