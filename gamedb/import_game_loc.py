"""把用户提供的游戏本体导出（third_party/windows_game/loc/，v0.111.1）整理进 gamedb/raw/game_loc/v0.111.1/。

入库内容只有本地化文本与由招式对应表派生的名称／可见性元数据：
- 本地化全量.jsonl、版本与导出校验.json、玩家可见性说明.txt、联机专属清单.txt：原样复制。
- 敌人招式可见性.json：从 敌人招式对应表.json 只保留编号、本地化键、图鉴可见性、中英名称、说明与
  “文件:行”出处；去掉动画触发条件等含反编译代码片段的字段。
反编译源码（third_party/windows_game/src/）不进入仓库。

用法：uv run python gamedb/import_game_loc.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "windows_game" / "loc"
OUT = ROOT / "gamedb" / "raw" / "game_loc" / "v0.111.1"
COPY = (
    "本地化全量.jsonl",
    "版本与导出校验.json",
    "玩家可见性说明.txt",
    "联机专属清单.txt",
)
MOVE_FIELDS = (
    "kind",
    "state_id",
    "perform_method",
    "localization_key",
    "bestiary_display_key",
    "bestiary_visible",
    "bestiary_display_fallback",
    "bestiary_note",
    "intent_classes",
    "combat_name_display",
    "intent_hover_uses_move_name",
    "name_en",
    "name_zh_cn",
    "evidence",
)
MONSTER_FIELDS = (
    "monster_class",
    "monster_id",
    "abstract",
    "test_mock",
    "should_show_in_compendium",
    "name_en",
    "name_zh_cn",
)


def _evidence(rows: list[dict[str, Any]]) -> list[str]:
    return [f"{r['file']}:{r['line']}" for r in rows or []]


def sanitize_moves(table: dict[str, Any]) -> dict[str, Any]:
    monsters = []
    for m in table["monsters"]:
        row = {k: m.get(k) for k in MONSTER_FIELDS}
        moves = []
        for mv in m["moves"]:
            if mv["kind"] == "bestiary_generic_animation":
                continue  # 通用受击／死亡／复活动画按钮，没有招式含义
            item = {k: mv.get(k) for k in MOVE_FIELDS}
            item["evidence"] = _evidence(mv.get("evidence"))
            if "=>" in (item["perform_method"] or ""):
                item["perform_method"] = "（内联空操作）"
            moves.append(item)
        row["moves"] = moves
        monsters.append(row)
    layouts = [
        {
            "layout_class": lay["layout_class"],
            "encounter_id": lay["encounter_id"],
            "monster_classes": lay["monster_classes"],
            "moves": [
                {
                    "bestiary_display_key": mv["bestiary_display_key"],
                    "evidence": _evidence(mv.get("evidence")),
                }
                for mv in lay["moves"]
            ],
        }
        for lay in table["special_bestiary_layouts"]
    ]
    generic = [
        {
            "state_id": s["state_id"],
            "bestiary_display_key": s["bestiary_display_key"],
            "note": s["note"],
            "evidence": _evidence(s.get("evidence")),
        }
        for s in table["runtime_generic_states"]
    ]
    return {
        "version": table["version"],
        "steam_build_id": table["steam_build_id"],
        "derived_from": "third_party/windows_game/loc/敌人招式对应表.json（去掉动画与条件表达式字段）",
        "monsters": monsters,
        "special_bestiary_layouts": layouts,
        "runtime_generic_states": generic,
        "localized_move_title_inventory": table["localized_move_title_inventory"],
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        shutil.copyfile(SRC / name, OUT / name)
    table = json.loads((SRC / "敌人招式对应表.json").read_text(encoding="utf-8"))
    (OUT / "敌人招式可见性.json").write_text(
        json.dumps(sanitize_moves(table), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    for p in sorted(OUT.iterdir()):
        if p.name != "README.md":
            print(f"{sha256(p)}  {p.name}")


if __name__ == "__main__":
    main()
