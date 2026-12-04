"""通用system稳定、页面规则按需出现且位于动态尾部。"""
from __future__ import annotations

import yaml

from eval.conversation import CONVERSATION_RULES, Conversation
from eval.llm_client import request_messages
from sim.actions import ActionMenu
from strategic_prompt import SYSTEM_PROMPT, USER_INPUT_HEADER
from train.sft.data import SYSTEM_PROMPT as TRAIN_SYSTEM


def menu(phase, action):
    return ActionMenu(phase, (action,), {"地图": {"幕数": 1}, "当前阶段": phase}, ("合法选择",), stable_order=True)


def test_general_requirements_are_in_shared_system_only():
    assert TRAIN_SYSTEM == SYSTEM_PROMPT
    assert SYSTEM_PROMPT.count("例如") == 1
    assert "具体事实" in SYSTEM_PROMPT and "利弊" in SYSTEM_PROMPT
    assert not any(value in SYSTEM_PROMPT for value in ("防御", "打击", "路线组", "遗物奖励确认", "简短"))
    for phase, action in [("event", {"action": "event_choice", "idx": 0}),
                          ("rest_site", {"action": "rest_option", "idx": 0}),
                          ("map_choice", {"action": "move", "col": 0}),
                          ("card_reward", {"action": "pick_relic_reward"})]:
        current = menu(phase, action)
        messages = request_messages(current.prompt())
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert messages[1]["content"].startswith(USER_INPUT_HEADER + "\n公开局面:")
        assert "例如" not in messages[1]["content"]
        payload = current.payload()
        assert next(iter(payload)) == "公开局面" and list(payload)[-1] == "合法动作"
        assert ("本步规则" in payload) is (phase in ("map_choice", "card_reward"))


def test_conversation_delta_has_current_page_rules_and_stable_system():
    context = Conversation(token_count=lambda _: 1)
    event = menu("event", {"action": "event_choice", "idx": 0})
    first = context.prepare(event)
    assert first.messages[0]["content"] == SYSTEM_PROMPT + "\n" + CONVERSATION_RULES
    context.commit(event, first, '{"理由":"依据","动作":1}')
    routing = menu("map_choice", {"action": "move", "col": 0})
    request = context.prepare(routing)
    assert request.messages[0] == first.messages[0]
    assert "路线组" in yaml.safe_load(request.user.split("\n", 1)[1])["本步规则"]
    context.commit(routing, request, '{"动作":1}')
    rest = menu("rest_site", {"action": "rest_option", "idx": 0})
    latest = context.prepare(rest)
    assert latest.messages[0] == first.messages[0]
    payload = yaml.safe_load(latest.user.split("\n", 1)[1])
    assert "本步规则" not in payload and "当前任务" not in payload
