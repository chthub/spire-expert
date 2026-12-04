"""紧凑布局的房间内对话。只读取完整公开菜单，与页面类型无关。"""
from __future__ import annotations

import re
from collections.abc import Callable, Hashable
from typing import Any

from eval.conversation import ContextBudgetError
from eval.llm_client import Messages
from sim.compact_view import format_compact_text, parse_compact_text
from sim.reward_menu import COMPACT_REWARD_TITLES
from strategic_prompt import COMPACT_ROOM_SYSTEM_PROMPT, USER_INPUT_HEADER

ROOM_ROUND_LIMIT = 8
Payload = dict[str, Any]


def changed_fields(previous: Payload, current: Payload) -> Payload:
    return {key: value for key, value in current.items() if key not in previous or value != previous[key]}


def delta_payload(previous: Payload, current: Payload) -> Payload:
    old, new = previous["公开局面"], current["公开局面"]
    extras = {key: value for key, value in current.items() if key != "公开局面"}
    removed = [key for key in old if key not in new]
    removed_extras = [key for key in previous if key not in current]
    return {"局面更新": changed_fields(old, new),
            **({"移除公开字段": removed} if removed else {}),
            **({"移除页尾字段": removed_extras} if removed_extras else {}),
            **changed_fields(previous, extras)}


_CARD_COST = re.compile(r"（[^（）]*(?:费|星)）$")


def reward_option_key(label: str) -> str:
    """去掉牌面费用、效果和当前组号；保留名称、升级与影响领取的标记。"""
    head = label.partition("：")[0]
    head = re.sub(r"^第\d+组 ", "", head)
    return _CARD_COST.sub("", head) if head.startswith("选 ") else head


def _reward_faces(payload: Payload, known: dict[str, str], *, restore: bool = False) -> tuple[Payload, dict[str, str]]:
    field = "公开局面" if "公开局面" in payload else "局面更新"
    state = payload[field]
    page = state.get("当前决策")
    if not page or page["标题"] not in COMPACT_REWARD_TITLES:
        return payload, known
    options = []
    updates = {}
    for row in page["选项"]:
        label = row["说明"]
        key = reward_option_key(label)
        group = re.match(r"^第\d+组 ", label)
        prefix = group[0] if group else ""
        ungrouped = label[len(prefix):]
        if "动作" in row and key.startswith(("选 ", "领取 ", "跳过 ")):
            if "：" in ungrouped:
                updates[key] = ungrouped
                if not restore and known.get(key) == ungrouped:
                    label = prefix + key
            elif restore and key in known:
                label = prefix + known[key]
        options.append({**row, "说明": label})
    return {**payload, field: {**state, "当前决策": {**page, "选项": options}}}, {**known, **updates}


def reconstruct_compact(messages: Messages) -> dict[str, Any]:
    """按各轮 user 的完整锚点与整字段替换恢复当前菜单。"""
    result: dict[str, Any] = {}
    known: dict[str, str] = {}
    for message in messages:
        if message["role"] != "user":
            continue
        wire = message["content"].split(USER_INPUT_HEADER + "\n", 1)[1]
        update = parse_compact_text(wire)
        update, known = _reward_faces(update, {} if "公开局面" in update else known, restore=True)
        if "公开局面" in update:
            result = update
            continue
        for key in update.pop("移除公开字段", ()):
            del result["公开局面"][key]
        for key in update.pop("移除页尾字段", ()):
            del result[key]
        result["公开局面"].update(update.pop("局面更新"))
        result.update(update)
    return result


class CompactRoomConversation:
    """运行器在每次请求前提交完整菜单；真实回复（含非法回复）原样追加。"""

    def __init__(self, token_count: Callable[[Messages], int], limit: int, max_output: int,
                 round_limit: int = ROOM_ROUND_LIMIT, system_prompt: str = COMPACT_ROOM_SYSTEM_PROMPT) -> None:
        self.token_count, self.limit, self.max_output = token_count, limit, max_output
        self.round_limit = round_limit
        self.system_prompt = system_prompt
        self.room: Hashable = None
        self.segment = self.rounds = self.resets = 0
        self.messages: Messages = []
        self.payload: Payload = {}
        self.reward_faces: dict[str, str] = {}

    def prepare(self, room: Hashable, full: Payload, *, repair: str = "") -> tuple[Messages, Payload]:
        reason = None
        if not self.messages or self.room != room:
            reason = "room_changed" if self.messages else "room_start"
        elif not repair and self.rounds >= self.round_limit:
            reason = "room_round_limit"

        def compose(anchor: bool) -> tuple[Messages, dict[str, str]]:
            history = ([{"role": "system", "content": self.system_prompt}]
                       if anchor else self.messages)
            payload = full if anchor else delta_payload(self.payload, full)
            payload, known = _reward_faces(payload, {} if anchor else self.reward_faces)
            body = repair + USER_INPUT_HEADER + "\n" + format_compact_text(payload)
            return [*history, {"role": "user", "content": body}], known

        actual, known = compose(bool(reason))
        count = self.token_count(actual)
        if count + self.max_output > self.limit and not reason and not repair:
            reason = "room_context_budget"
            actual, known = compose(True)
            count = self.token_count(actual)
        if count + self.max_output > self.limit:
            raise ContextBudgetError(f"紧凑输入{count} tokens＋预留输出{self.max_output} tokens超过上下文上限{self.limit} tokens")
        if reason:
            self.segment += 1
            self.rounds = 0
            if reason in {"room_round_limit", "room_context_budget"}:
                self.resets += 1
        self.messages, self.room, self.payload = actual, room, full
        self.reward_faces = known
        self.rounds += 1
        return actual, {"input_mode": "room_conversation", "input_tokens": count, "conversation_segment": self.segment,
                        "context_reset": bool(reason), "context_reset_reason": reason, "room_round": self.rounds}

    def reply(self, content: str) -> None:
        self.messages = [*self.messages, {"role": "assistant", "content": content}]

    def tool_call(self, name: str, arguments: str, call_id: str) -> None:
        self.messages = [*self.messages, {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]}]

    def tool_result(self, content: str, call_id: str) -> None:
        self.messages = [*self.messages, {"role": "tool", "tool_call_id": call_id, "content": content}]
