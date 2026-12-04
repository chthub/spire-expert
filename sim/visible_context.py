"""当前幕公开身份与地图已展示的首领；适用于所有 phase。

只读 RunManager.act_index / act1 / full_map。游戏库的 acts.bosses 仅作 ID
校验，绝不当作本局首领或未来遭遇顺序；缺失身份不会靠随机种子或固定默认补齐。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sim.render_audit import note_fallback

if TYPE_CHECKING:
    from sim.descriptions import Descriptions
    from sim.env import SpireEnv

_DB = Path(__file__).resolve().parents[1] / "gamedb" / "v0.111.0"


@lru_cache(maxsize=1)
def _database() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    acts = {row["id"]: row for row in json.loads((_DB / "misc.json").read_text())["acts"]}
    encounters: dict[str, str] = {}
    for row in json.loads((_DB / "encounters.json").read_text()):
        # full_map.id 通常为正式 ID；旧的非完整初始化路径也可能给展示名称。
        for alias in (row["id"], row["zhs"]["name"], row["eng"]["name"]):
            encounters[alias.casefold()] = row["id"]
    return acts, encounters


def _key(value: str) -> str:
    value = value.rsplit(".", 1)[-1]
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value).upper()


def visible_context(env: SpireEnv, descriptions: Descriptions) -> dict[str, Any]:
    """返回可 JSON 序列化的当前幕身份，不推进游戏，也不读取其他幕。

    结构：{act_number, act_id, act_name, bosses}。
    bosses 中每项为 {id, name, position:{col,row}|None, slot, verified}；
    slot 为 boss / second_boss。ID 仅用于调用方内部核对，展示层应只输出名称。
    地图缺失时 bosses=[]；已有节点但身份缺失时保留未知节点。
    缺失来源仅通过 note_fallback 留在开发侧，不进入返回值。
    """
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法读取当前幕身份")
    lang = descriptions.lang

    def tr(zh: str, en: str) -> str:
        return zh if lang == "zhs" else en

    acts, encounters = _database()
    act_number = rm.act_index  # 模拟器公开接口为 1-based。
    act_id: str | None = None
    if act_number == 1:
        candidate = _key(rm.act1)
        if candidate in acts and acts[candidate][lang]["index"] == 0:
            act_id = candidate
    else:
        candidates = [key for key, row in acts.items() if row[lang]["index"] == act_number - 1]
        if len(candidates) == 1:
            act_id = candidates[0]

    if act_id is None:
        act_name = tr("地图名称未知", "Unknown act name")
        note_fallback("act_name", detail="current act identity unavailable")
    else:
        try:
            act_name = descriptions.name("acts", act_id)
        except ValueError:
            # 兼容尚未加入 acts 的旧描述器；文字仍来自同一份游戏库。
            act_name = descriptions.prose(acts[act_id][lang]["name"])

    context: dict[str, Any] = {"act_number": act_number, "act_id": act_id, "act_name": act_name,
                               "bosses": []}
    current_map = rm.full_map()
    if current_map is None:
        note_fallback("act_map", detail="current public map unavailable")
        return context

    if current_map.get("boss") is None:
        note_fallback("boss_node", detail="current public map omits final boss")
    for slot in ("boss", "second_boss"):
        node = current_map.get(slot)
        if node is None:
            continue  # second_boss=None 在无双首领的地图上是正常情况。
        raw_id = node.get("id")
        boss_id = None
        if isinstance(raw_id, str):
            boss_id = encounters.get(raw_id.casefold()) or encounters.get(_key(raw_id).casefold())
        verified = boss_id is not None
        if verified and act_id is not None:
            # 仅校验公开身份是否属于本幕，不从图鉴池中选择或推断本局首领。
            verified = boss_id in acts[act_id][lang]["bosses"]
        if verified:
            assert boss_id is not None
            name = descriptions.name("encounters", boss_id)
        else:
            name = tr("首领身份未知", "Unknown boss")
            note_fallback("boss_identity", entity=raw_id if isinstance(raw_id, str) else "", detail="public identity missing or not in current act")
        position = {key: node[key] for key in ("col", "row")} if all(isinstance(node.get(key), int) for key in ("col", "row")) else None
        context["bosses"].append({"id": boss_id if verified else None, "name": name,
                                   "position": position, "slot": slot, "verified": verified})
    return context
