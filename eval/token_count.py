"""本地聊天模板计数：只读取 tokenizer，不加载模型权重。"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

DEFAULT_TOKENIZER = "models/Qwen3-4B-Instruct-2507"


@cache
def load_local_tokenizer(path: str = DEFAULT_TOKENIZER) -> Any:
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parents[1]
    location = Path(path)
    if not location.is_absolute():
        location = root / location
    return AutoTokenizer.from_pretrained(location, local_files_only=True)


def message_token_ids(
    messages: list[dict[str, str]],
    path: str = DEFAULT_TOKENIZER,
    *,
    add_generation_prompt: bool = True,
) -> list[int]:
    tokenizer = load_local_tokenizer(path)
    return list(
        tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt
        )
    )


def load_token_counter(
    path: str = DEFAULT_TOKENIZER,
) -> Callable[[list[dict[str, str]]], int]:
    # 提前加载，使启动时即可检查本地 tokenizer 路径。
    load_local_tokenizer(path)

    def count(messages: list[dict[str, str]]) -> int:
        return len(message_token_ids(messages, path))

    return count
