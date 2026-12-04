"""异常栈仅保留文件名、行号与函数名，不落异常正文、源码行或局部变量。"""
from __future__ import annotations

import traceback
from pathlib import Path


def error_trace(exc: BaseException) -> list[dict[str, str | int | None]]:
    return [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
            for frame in traceback.extract_tb(exc.__traceback__)]
