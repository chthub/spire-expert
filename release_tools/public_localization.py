"""从本机原始本地化资源投影公开的界面与效果键。"""

import argparse
import json
from pathlib import Path

# 剧情表仅保留名称与可操作选项；不发布页面正文与对白。
ENTITY_TABLES = {"cards", "relics", "potions", "powers", "monsters", "monster_moves", "enchantments", "afflictions", "orbs", "keywords", "card_keywords", "intents"}
UI_TABLES = {"rest_site_ui", "card_reward_ui", "treasure_room_ui", "shop_room_ui", "map", "card_library_ui", "relic_library_ui", "potion_library_ui", "card_selection_ui", "ancient_choice_ui"}


def permitted(table: str, key: str) -> bool:
    lowered = key.lower()
    if any(part in lowered for part in ("flavor", "dialogue", "epithet", "bark", "banter", "story")):
        return False
    if table in {"events", "ancients"}:
        return ".options." in lowered and lowered.endswith((".title", ".description")) or lowered.endswith(".title") and ".pages." not in lowered
    if table == "monsters":
        return lowered.endswith(".name") or ".moves." in lowered and lowered.endswith(".title")
    if table in {"acts", "characters", "encounters"}:
        return lowered.endswith(".title")
    if table in ENTITY_TABLES:
        return lowered.endswith((".title", ".description", ".smartdescription", ".extracardtext"))
    if table == "rest_site_ui":
        return lowered.startswith("option_") and lowered.endswith((".name", ".description", ".descriptiondisabled"))
    if table == "card_reward_ui":
        return lowered.startswith("option_") and lowered.endswith(".name")
    return table in UI_TABLES


def export(source: Path, output: Path):
    counts = {}
    for lang in ("eng", "zhs"):
        target = output / lang
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted((source / lang).glob("*.json")):
            raw = json.loads(path.read_text())
            selected = {key: value for key, value in raw.items() if permitted(path.stem, key)}
            if selected:
                (target / path.name).write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
                counts[f"{lang}/{path.stem}"] = len(selected)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.localization, args.out)))


if __name__ == "__main__":
    main()
