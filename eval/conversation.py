"""独立输入与顺序对话的预算、完整锚点及顶层字段更新。"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import yaml

from eval.llm_client import Messages, request_messages
from sim.actions import ActionMenu
from sim.render import format_text
from strategic_prompt import USER_INPUT_HEADER

CONVERSATION_RULES = (
    "后续仅发送公开局面变化，未重发字段保持；移除字段列出不再存在的字段。"
    "合法动作与本步规则仅当步有效，动作编号每次重新编号。"
)


class ContextBudgetError(ValueError):
    """完整输入加预留输出仍超过上下文预算；不截断公开局面。"""

    counts: dict[str, int] | None = None


@dataclass
class PreparedRequest:
    messages: Messages
    retained_messages: Messages
    user: str
    context_reset: bool
    context_segment: int
    reset_reason: str
    input_tokens: int


def reconstruct(messages: Messages) -> dict[str, Any]:
    """从实际user消息依次应用整字段更新，还原最新完整snapshot。"""
    snapshot: dict[str, Any] = {}
    for message in messages:
        if message["role"] != "user":
            continue
        payload = yaml.safe_load(message["content"].split("\n", 1)[1])
        if "公开局面" in payload:
            snapshot = copy.deepcopy(payload["公开局面"])
        else:
            for key in payload.get("移除字段", []):
                snapshot.pop(key, None)
            snapshot.update(copy.deepcopy(payload.get("局面变化", {})))
    return snapshot


class Conversation:
    """只在一次决策结束后提交原user及最终合法assistant；修复消息临时构造。"""

    def __init__(
        self,
        *,
        input_mode: str = "conversation",
        token_count: Callable[[Messages], int],
        context_budget_tokens: int = 16384,
        server_max_model_len: int = 16384,
        max_output_tokens: int = 512,
    ) -> None:
        if input_mode not in {"independent", "conversation"}:
            raise ValueError("input_mode必须是independent或conversation")
        if min(context_budget_tokens, server_max_model_len, max_output_tokens) <= 0:
            raise ValueError("上下文、服务端长度及输出预算必须为正整数")
        self.input_mode = input_mode
        self.token_count = token_count
        self.limit = min(context_budget_tokens, server_max_model_len)
        self.max_output_tokens = max_output_tokens
        self.messages: Messages = []
        self.snapshot: dict[str, Any] | None = None
        self.act: Any = None
        self.segment = 1
        self.resets = 0

    def _user(self, menu: ActionMenu, *, full: bool) -> str:
        if self.input_mode == "independent":
            return menu.prompt()
        current = menu.payload()
        if full:
            payload = current
            header = USER_INPUT_HEADER
        else:
            header = "本次变化："
            previous = self.snapshot or {}
            changes = {
                key: copy.deepcopy(value)
                for key, value in menu.snapshot.items()
                if key not in previous
                or json.dumps(value, ensure_ascii=False, allow_nan=False)
                != json.dumps(previous[key], ensure_ascii=False, allow_nan=False)
                or key in {"当前阶段", "当前决策"}
            }
            payload = {
                "局面变化": changes,
                "移除字段": [key for key in previous if key not in menu.snapshot],
            }
            if "本步规则" in current:
                payload["本步规则"] = current["本步规则"]
            if "合法动作" in current:
                payload["合法动作"] = copy.deepcopy(current["合法动作"])
        return header + "\n" + format_text(payload)

    def _initial_messages(self, user: str) -> Messages:
        messages = request_messages(user)
        if self.input_mode == "conversation":
            messages[0]["content"] += "\n" + CONVERSATION_RULES
        return messages

    def _reset(self) -> None:
        self.messages = []
        self.snapshot = None
        self.segment += 1
        self.resets += 1

    def prepare(self, menu: ActionMenu, *, repair: str = "") -> PreparedRequest:
        act = menu.snapshot.get("地图", {}).get("幕数")
        reset_reason = ""
        if self.input_mode == "conversation" and self.messages and self.act != act:
            self._reset()
            reset_reason = "跨幕"
        self.act = act
        full = self.input_mode == "independent" or self.snapshot is None
        base = self.messages if self.input_mode == "conversation" else []
        original_user = self._user(menu, full=full)
        user = repair + original_user
        messages = (
            [*copy.deepcopy(base), {"role": "user", "content": user}]
            if base
            else self._initial_messages(user)
        )
        count = self.token_count(messages)
        if count + self.max_output_tokens > self.limit:
            if self.input_mode == "conversation" and self.messages:
                self._reset()
                reset_reason = "上下文预算"
                base = []
                original_user = self._user(menu, full=True)
                user = repair + original_user
                messages = self._initial_messages(user)
                count = self.token_count(messages)
            if count + self.max_output_tokens > self.limit:
                raise ContextBudgetError(
                    f"完整输入{count} tokens＋预留输出{self.max_output_tokens} tokens"
                    f"超过上下文上限{self.limit} tokens"
                )
        retained = (
            [*copy.deepcopy(base), {"role": "user", "content": original_user}]
            if base
            else self._initial_messages(original_user)
        )
        return PreparedRequest(
            messages,
            retained,
            user,
            bool(reset_reason),
            self.segment,
            reset_reason,
            count,
        )

    def commit(
        self, menu: ActionMenu, request: PreparedRequest, assistant: str | None
    ) -> None:
        if self.input_mode != "conversation":
            return
        self.messages = copy.deepcopy(request.retained_messages)
        if assistant is not None:
            self.messages.append({"role": "assistant", "content": assistant})
        self.snapshot = copy.deepcopy(menu.snapshot)
