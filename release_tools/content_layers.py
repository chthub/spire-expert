"""按字段白名单拆分功能性公开内容与使用者本地内容。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

LANG = {"eng": None, "zhs": None}
CARD = dict.fromkeys(
    "id character type rarity type_zhs rarity_zhs target cost upgraded_cost x_cost star_cost keywords keywords_zhs tags vars vars_upgraded upgrade text_status".split()
) | {
    "name": LANG,
    "desc": {k: {"base": None, "upgraded": None} for k in LANG},
    "template": LANG,
}
SIMPLE = dict.fromkeys("id rarity rarity_zhs pool text_status".split()) | {
    "name": LANG,
    "desc": LANG,
    "template": LANG,
}
POWER = dict.fromkeys("id type stack_type text_status".split()) | {
    "name": LANG,
    "desc": LANG,
    "smart_template": LANG,
}
POWER_AMOUNT = dict.fromkeys("power_id amount amount_ascension target".split())
MOVE = dict.fromkeys("id intent block bestiary_visible loc_key title_kind".split()) | {
    "name": LANG,
    "damage": dict.fromkeys("normal ascension hit_count hit_count_ascension".split()),
    "powers": [POWER_AMOUNT],
}
MONSTER = dict.fromkeys("id loc_id type".split()) | {
    "name": LANG,
    "name_template": LANG,
    "hp": dict.fromkeys("min max min_ascension max_ascension".split()),
    "moves": [MOVE],
    "innate_powers": [POWER_AMOUNT],
    "attack_pattern": {
        "type": None,
        "initial_move": None,
        "description": None,
        "states": [
            dict.fromkeys("id type move_id must_perform_once next branches".split())
        ],
    },
}
OPTION = dict.fromkeys("id title description".split())
EVENT = dict.fromkeys("id name type act preconditions relics".split()) | {
    "options": [OPTION],
    "pages": [{"id": None, "options": None}],
}
ENCOUNTER = dict.fromkeys("id name room_type is_weak act tags".split()) | {
    "monsters": [dict.fromkeys("id name".split())]
}
FUNCTIONAL_MISC = dict.fromkeys(
    "id name description description_raw extra_card_text type rarity is_stackable vars keywords target cost applicable_to card_type channeled_by_cards channeled_by_relics".split()
)
CHARACTER = dict.fromkeys(
    "id name color starting_deck starting_relics starting_gold starting_hp max_energy orb_slots arrow_slots unlocks_after".split()
)
ACT = dict.fromkeys("id name index num_rooms ancients bosses encounters events".split())
SCHEMAS = {
    "cards": [CARD],
    "relics": [SIMPLE],
    "potions": [SIMPLE],
    "powers": [POWER],
    "monsters": [MONSTER],
    "events": [{"id": None, **{k: EVENT for k in LANG}}],
    "encounters": [{"id": None, "loc_id": None, **{k: ENCOUNTER for k in LANG}}],
    "misc": {
        **{
            k: [{"id": None, **{lang: FUNCTIONAL_MISC for lang in LANG}}]
            for k in ("keywords", "intents", "enchantments", "orbs", "afflictions")
        },
        "characters": [{"id": None, **{k: CHARACTER for k in LANG}}],
        "acts": [{"id": None, **{k: ACT for k in LANG}}],
    },
    "terms": {
        "version": None,
        "terms": [dict.fromkeys("category id zhs eng".split())],
        "no_official_zhs": [dict.fromkeys("category id zhs eng".split())],
    },
}
TABLES = tuple(SCHEMAS)


def project(value: Any, schema: Any) -> Any:
    """未列入的字段不进入公开层；不按关键词猜测文本性质。"""
    if schema is None:
        return copy.deepcopy(value)
    if value is None:
        return None
    if isinstance(schema, list):
        if not isinstance(value, list):
            raise TypeError("列表字段的类型改变")
        return [project(row, schema[0]) for row in value]
    if not isinstance(value, dict):
        raise TypeError("对象字段的类型改变")
    return {
        key: project(item, schema[key]) for key, item in value.items() if key in schema
    }


def split_database(source: Path, public: Path, private: Path):
    """私有目录保留完整本地库，公开目录仅包含白名单投影。"""
    if public.resolve() == private.resolve():
        raise ValueError("公开与私有目录必须不同")
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    counts = {}
    for table, schema in SCHEMAS.items():
        raw = json.loads((source / f"{table}.json").read_text())
        clean = project(raw, schema)
        if table == "terms":
            for key in ("terms", "no_official_zhs"):
                if key in clean:
                    clean[key] = [row for row in clean[key] if row["category"] != "ancient_epithet"]
        for folder, data in ((public, clean), (private, raw)):
            (folder / f"{table}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n"
            )
        counts[table] = len(clean)
    return counts


def field_inventory(value, schema, path="$", inherited=False):
    """只返回字段路径与归类，不把字段正文写入审计报告。"""
    rows = {}
    if isinstance(value, list):
        for item in value:
            rows.update(
                field_inventory(
                    item,
                    schema[0] if isinstance(schema, list) else None,
                    path + "[]",
                    inherited,
                )
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            known = not inherited and (
                schema is None or isinstance(schema, dict) and key in schema
            )
            # 数值变量和任意键映射按整体归类，避免把动态键当文档正文。
            here = path + "." + key
            rows[here] = "公开" if known else "本地"
            child = schema.get(key) if isinstance(schema, dict) else None
            if child is not None or not known:
                rows.update(field_inventory(item, child, here, not known))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--public-out", type=Path, required=True)
    parser.add_argument("--private-out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(split_database(args.database, args.public_out, args.private_out)))


if __name__ == "__main__":
    main()
