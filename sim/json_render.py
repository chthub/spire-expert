"""同一玩家可见状态的 JSON 展示；与层级纯文本只差序列化方式。"""
from __future__ import annotations

import json

from sim.render import Renderer


def format_json(state: dict) -> str:
    """只序列化同一 snapshot，不增加或删减任何游戏信息。"""
    return json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)


class JsonRenderer(Renderer):
    """共享 `observe`、可见性、字段和数值，只替换序列化器。"""

    def _serialize(self, state: dict) -> str:
        return format_json(state)
