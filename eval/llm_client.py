"""现成 OpenAI-compatible SDK 的同步请求；mock 不加载 SDK 或访问服务。"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import yaml

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

from public_menu import displayed_actions

type Messages = list[dict[str, Any]]
type ModelInput = str | Messages
from strategic_prompt import SYSTEM_PROMPT


def parse_base_urls(value: str | Sequence[str] | None) -> list[str]:
    """展开逗号分隔及重复参数，按输入顺序保留地址；不限制兼容API的主机。"""
    if value is None:
        return []
    values = [value] if isinstance(value, str) else value
    return [url.strip() for item in values for url in item.split(",") if url.strip()]


def request_messages(prompt: ModelInput) -> Messages:
    """字符串沿用独立请求；列表原样保留角色及正文，不给对话重复添加system。"""
    if isinstance(prompt, str):
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    return copy.deepcopy(prompt)


@dataclass(frozen=True)
class ModelReply:
    content: str
    usage: dict[str, Any] | None = None
    latency_seconds: float = 0.0
    refusal: str | None = None
    finish_reason: str | None = None


class ModelCallError(RuntimeError):
    """只携带错误类别与耗时，避免把密钥／URL／响应正文写进日志。"""

    def __init__(self, kind: str, latency_seconds: float):
        super().__init__(kind)
        self.kind = kind
        self.latency_seconds = latency_seconds


class OpenAIClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float = 300,
        max_tokens: int = 512,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
        )
        self.model, self.max_tokens = model, max_tokens

    def completion(self, messages: Messages, **options: Any) -> tuple[Any, Any, float]:
        """共享文本和工具请求的连接、异常处理与计时。"""
        from openai import OpenAIError

        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=cast("list[ChatCompletionMessageParam]", messages), **options,
            )
        except OpenAIError as exc:
            raise ModelCallError(
                type(exc).__name__, time.monotonic() - started
            ) from None
        elapsed = time.monotonic() - started
        if not response.choices:
            raise ModelCallError("EmptyChoices", elapsed)
        return response, response.choices[0], elapsed

    def __call__(self, prompt: ModelInput) -> ModelReply:
        response, choice, elapsed = self.completion(
            request_messages(prompt), max_tokens=self.max_tokens,
        )
        # 不读取 reasoning_content 等内部推理字段；usage 保留服务真实报告的计数。
        return ModelReply(
            content=choice.message.content or "",
            usage=response.usage.model_dump() if response.usage is not None else None,
            latency_seconds=elapsed,
            refusal=choice.message.refusal,
            finish_reason=choice.finish_reason,
        )

    def close(self) -> None:
        self.client.close()


def mock_reply(prompt: ModelInput) -> ModelReply:
    """只解析末条user中当步合法动作，不查询游戏或补造理由。"""
    started = time.monotonic()
    user = (
        prompt
        if isinstance(prompt, str)
        else next(
            message["content"]
            for message in reversed(prompt)
            if message["role"] == "user"
        )
    )
    payload = yaml.safe_load(user.split("\n", 1)[1])
    actions = displayed_actions(payload)
    # mock 明确选择一个移动动作，不依赖路线组多首步的自动代选。
    if any(a["说明"].startswith("前往 ") for a in actions):
        choice = {
            "动作": next(a["动作"] for a in actions if a["说明"].startswith("前往 "))
        }
    else:
        choice = {
            "动作": next(
                (
                    a["动作"]
                    for a in actions
                    if a["说明"].startswith(("跳过本次卡牌奖励", "离开当前"))
                ),
                actions[0]["动作"],
            )
        }
    return ModelReply(
        json.dumps(choice, ensure_ascii=False),
        latency_seconds=time.monotonic() - started,
    )
