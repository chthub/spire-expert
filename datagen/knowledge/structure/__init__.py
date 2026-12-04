"""独立六类结构知识生成器；按需兼容同目录原有 structure.py 接口。"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any


@lru_cache(maxsize=1)
def _legacy() -> ModuleType:
    """旧文件保持原位，旧测试及调用者继续读取原常量和函数。"""
    name = "datagen.knowledge._structure_legacy"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent.parent / "structure.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("无法读取原结构知识模块")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def __getattr__(name: str) -> Any:
    return getattr(_legacy(), name)
