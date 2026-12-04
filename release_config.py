"""发布版路径配置：所有路径相对于 STS2_RELEASE_ROOT。"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("STS2_RELEASE_ROOT", Path(__file__).resolve().parent))


def path(name: str, default: str) -> Path:
    """通过 STS2_<NAME> 覆盖默认相对路径。"""
    value = Path(os.environ.get("STS2_" + name.upper(), default)).expanduser()
    return value if value.is_absolute() else ROOT / value
