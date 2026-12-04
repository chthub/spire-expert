"""分散显示的动作仍共享完整编号，模型输入不重复，训练／客户端／浏览一致。"""
from __future__ import annotations

import copy
import json

import pytest
import yaml

from eval.llm_client import mock_reply
from eval.viewer import decision_record
from public_menu import displayed_actions, page_actions
from scripts.audit_input_pages import fixture_env
from sim.actions import Decision, parse_decision, prepare_actions, resolve_decision


@pytest.mark.parametrize("page", ["shop", "smith", "upgrade", "remove", "transform", "enchant",
                                  "card_reward", "card_bundle", "boss_relic", "grant_cards"])
def test_each_visible_action_once_and_every_number_still_resolves(page):
    env = fixture_env(page)
    menu = prepare_actions(env)
    payload = menu.payload()
    before = copy.deepcopy(payload)
    choices = page_actions(menu.snapshot)
    extra = payload.get("合法动作", [])
    numbers = [row["动作"] for row in [*choices, *extra]]
    assert sorted(numbers) == list(range(1, len(menu.actions) + 1))
    assert len(numbers) == len(set(numbers))
    assert ("合法动作" in payload) is bool(extra)
    assert [row["动作"] for row in displayed_actions(payload)] == sorted(numbers)
    for number, action in enumerate(menu.actions, 1):
        decision = parse_decision(json.dumps({"动作": number}), menu)
        assert decision == Decision(number=number)
        assert resolve_decision(env, menu, decision) == action
    for fmt in ("text", "json"):
        body = menu.prompt(format=fmt).split("\n", 1)[1]
        restored = yaml.safe_load(body) if fmt == "text" else json.loads(body)
        assert restored == payload
    assert payload == before


def test_shop_only_leave_is_repeated_in_additional_list():
    menu = prepare_actions(fixture_env("shop"))
    extra = menu.payload()["合法动作"]
    assert len(extra) == 1 and extra[0]["说明"].startswith("离开当前")
    assert extra[0]["动作"] == len(menu.actions)


def test_only_page_options_can_be_selected_by_mock_and_read_only_viewer():
    env = fixture_env("smith")
    menu = prepare_actions(env)
    assert "合法动作" not in menu.payload()
    reply = json.loads(mock_reply(menu.prompt()).content)
    assert reply["动作"] == 1
    record = decision_record({"步": 1, "公开局面": menu.snapshot, "输入": menu.prompt()})
    assert len(record["actions"]) == len(menu.actions)
    assert [row["动作"] for row in record["actions"]] == list(range(1, len(menu.actions)+1))


def test_viewer_uses_latest_residual_actions_from_messages_without_input_copy():
    menu = prepare_actions(fixture_env("shop"))
    record = decision_record({"步": 1, "公开局面": menu.snapshot,
                              "messages": [{"role": "user", "content": menu.prompt()}]})
    assert len(record["actions"]) == len(menu.actions)
    assert record["actions"][-1]["说明"].startswith("离开当前")


def test_legacy_repeated_menu_and_false_number_types_are_handled_without_game_imports():
    payload = {"公开局面": {"当前决策": {"选项": [{"动作": 1, "名称": "卡牌"},
                                                {"动作": True, "名称": "不能当成1"},
                                                {"动作": 0, "名称": "零非法"}]}},
               "合法动作": [{"动作": 1, "说明": "旧完整说明"}, {"动作": 2, "说明": "跳过"}]}
    assert displayed_actions(payload) == [{"动作": 1, "说明": "旧完整说明"}, {"动作": 2, "说明": "跳过"}]
