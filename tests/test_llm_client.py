"""SDK适配仅用本地替身，不发网络请求。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from openai import OpenAIError

from eval.llm_client import ModelCallError, OpenAIClient, mock_reply, parse_base_urls


def test_sdk_config_messages_usage_and_external_output_only(monkeypatch):
    captured = {}

    class Usage:
        def model_dump(self):
            return {"prompt_tokens": 13, "completion_tokens": 2, "total_tokens": 15}

    class Message:
        content = '{"动作":1}'
        refusal = None

        @property
        def reasoning_content(self):
            pytest.fail("不得读取隐藏内部推理")

    def create(**kwargs):
        captured["request"] = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=Message(), finish_reason="stop")],
            usage=Usage(),
        )

    def sdk(**kwargs):
        assert "config" not in captured  # 两次请求复用同一个SDK连接池。
        captured["config"] = kwargs
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: captured.update(closed=True),
        )

    monkeypatch.setattr("openai.OpenAI", sdk)
    client = OpenAIClient(
        base_url="http://unused.invalid/v1",
        model="test",
        api_key="not-real",
        max_tokens=23,
    )
    for prompt in ("第一步公开局面", "第二步公开局面"):
        reply = client(prompt)
        assert reply.content == '{"动作":1}'
        assert reply.usage == {
            "prompt_tokens": 13,
            "completion_tokens": 2,
            "total_tokens": 15,
        }
        assert reply.latency_seconds >= 0
        assert captured["request"]["messages"][-1]["content"] == prompt
        assert len(captured["request"]["messages"]) == 2  # 不累积整局聊天。
    assert captured["config"]["max_retries"] == 0
    assert captured["config"]["timeout"] == 300
    assert captured["config"]["base_url"] == "http://unused.invalid/v1"
    assert captured["request"]["max_tokens"] == 23
    client.close()
    assert captured["closed"]


def test_sdk_accepts_complete_conversation_without_adding_or_mutating_messages(
    monkeypatch,
):
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"动作":1}', refusal=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    client = OpenAIClient(
        base_url="http://unused.invalid/v1", model="test", api_key="private"
    )
    messages = [
        {"role": "system", "content": "公开规则"},
        {"role": "user", "content": "首条完整局面"},
        {"role": "assistant", "content": '{"动作":1}'},
        {
            "role": "user",
            "content": "变化说明\n合法动作:\n- 动作: 2\n  说明: 前往 战(2,1)",
        },
    ]
    client(messages)
    assert captured["messages"] == messages
    assert captured["messages"] is not messages
    assert len(captured["messages"]) == 4
    assert captured["max_tokens"] == 512
    assert mock_reply(messages).content == '{"动作": 2}'


def test_sdk_failure_does_not_expose_credentials_or_response(monkeypatch):
    def create(**kwargs):
        raise OpenAIError("private-api-key-and-response")

    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    client = OpenAIClient(
        base_url="http://unused.invalid/v1", model="test", api_key="private"
    )
    with pytest.raises(ModelCallError) as caught:
        client("公开局面")
    assert str(caught.value) == "OpenAIError"
    assert caught.value.latency_seconds >= 0
    assert "private" not in str(caught.value)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, []),
        ([], []),
        ("", []),
        ("https://api.example/v1", ["https://api.example/v1"]),
        (" http://a/v1, http://b/v1, ", ["http://a/v1", "http://b/v1"]),
        (["http://a/v1,http://b/v1", " http://c/v1 "],
         ["http://a/v1", "http://b/v1", "http://c/v1"]),
    ],
)
def test_parse_base_urls_preserves_parameter_order_and_remote_apis(value, expected):
    assert parse_base_urls(value) == expected


def test_explicit_sdk_timeout_is_preserved(monkeypatch):
    captured = {}
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: captured.update(kwargs))
    OpenAIClient(base_url="https://api.example/v1", model="test", api_key="x", timeout=17)
    assert captured["timeout"] == 17
