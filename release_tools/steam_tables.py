"""将本机游戏实体及本地化投影为页面数据库；不读取历史数据库。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gamedb.build_terms import GAMEPLAY_ENUMS, GAMEPLAY_STRINGS, SIMPLE
from gamedb.numeric_audit import calculated_vars, card_ctx
from sim.textfmt import render_smart, strip_markup

LANGS = ("eng", "zhs")
TABLES = {"CARD": "cards", "RELIC": "relics", "POTION": "potions", "POWER": "powers", "MONSTER": "monsters", "EVENT": "events", "ENCOUNTER": "encounters"}
MISC = {"ACT": "acts", "CHARACTER": "characters", "AFFLICTION": "afflictions", "ENCHANTMENT": "enchantments", "ORB": "orbs"}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def build(entities: dict[str, Any], localization: Path, output: Path) -> dict[str, int]:
    loc = {lang: {p.stem: json.loads(p.read_text()) for p in (localization / lang).glob("*.json")} for lang in LANGS}
    tables: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLES.values()}
    misc: dict[str, list[dict[str, Any]]] = {t: [] for t in (*MISC.values(), "intents", "keywords")}
    terms = []
    classes = {e["id"]: e.get("model_type", e["id"]).rsplit(".", 1)[-1] for e in entities["entities"]}
    encounter_acts = {encounter: e["id"] for e in entities["entities"] if e["category"] == "ACT" for encounter in e.get("properties", {}).get("AllEncounters", [])}
    for entity in entities["entities"]:
        category, key = entity["category"], entity["id"]
        if category == "POWER":
            key = key.removesuffix("_POWER")
        table = TABLES.get(category) or MISC.get(category)
        if table is None:
            continue
        loc_key = key + "_POWER" if category == "POWER" else key
        if category == "MONSTER" and key.startswith("DECIMILLIPEDE_SEGMENT_"):
            loc_key = "DECIMILLIPEDE_SEGMENT"
        title = "name" if category == "MONSTER" else "title"
        localization_table = "ancients" if category == "EVENT" and not any(f"{loc_key}.{title}" in loc[lang].get(table, {}) for lang in LANGS) else table
        props = entity.get("properties", {})
        title_ref = props.get("Title")
        if not isinstance(title_ref, dict):
            title_ref = {"table": localization_table, "key": f"{loc_key}.{title}"}
        desc_ref = props.get("Description")
        if not isinstance(desc_ref, dict):
            desc_ref = {"table": table, "key": f"{loc_key}.description"}
        name = {lang: loc[lang].get(title_ref["table"], {}).get(title_ref["key"], key) for lang in LANGS}
        template = {lang: loc[lang].get(desc_ref["table"], {}).get(desc_ref["key"], "") for lang in LANGS}
        variables = calculated_vars(entity.get("vars", {}), template["eng"])
        if category == "CARD" and entity.get("star_cost", -1) >= 0:
            variables["StarCost"] = entity["star_cost"]
        for variable, value in tuple(variables.items()):
            if variable.endswith("Power") and variable != "Power":
                variables[variable[:-5]] = value
        if "OstyDamage" in variables:
            variables["Damage"] = variables["OstyDamage"]
        desc = {lang: strip_markup(render_smart(template[lang], card_ctx(variables, False)), lang) for lang in LANGS}
        row: dict[str, Any] = {"id": key, "name": name, "desc": desc, "template": template}
        terms.append({"category": category.lower(), "id": key, **name, "source": f"{table}:{loc_key}.{title}"})
        if category == "CARD":
            upgrade = entity.get("upgrade")
            upgraded = calculated_vars((upgrade or {}).get("vars", {}), template["eng"]) if upgrade else None
            if upgraded is not None and (upgrade or {}).get("star_cost", -1) >= 0:
                upgraded["StarCost"] = upgrade["star_cost"]
            if upgraded:
                for variable, value in tuple(upgraded.items()):
                    if variable.endswith("Power") and variable != "Power":
                        upgraded[variable[:-5]] = value
                if "OstyDamage" in upgraded:
                    upgraded["Damage"] = upgraded["OstyDamage"]
            keywords = sorted(set(entity.get("keywords", [])))
            delta_upgrade: dict[str, Any] | None = None
            if upgrade is not None:
                delta_upgrade = {}
                before_vars = entity.get("vars", {})
                for variable, value in upgrade.get("vars", {}).items():
                    if variable in before_vars and isinstance(value, (int, float)) and value != before_vars[variable]:
                        delta_upgrade[variable.lower()] = f"{value - before_vars[variable]:+g}"
                if upgrade.get("cost") != entity.get("cost"):
                    delta_upgrade["cost"] = upgrade.get("cost")
                if upgrade.get("star_cost") != entity.get("star_cost"):
                    delta_upgrade["star_cost"] = upgrade.get("star_cost")
                after_keywords = set(upgrade.get("keywords", keywords))
                for keyword in after_keywords - set(keywords):
                    delta_upgrade["add_" + keyword.lower()] = True
                for keyword in set(keywords) - after_keywords:
                    delta_upgrade["remove_" + keyword.lower()] = True
            row.update(character=entity.get("pool", "").removesuffix("_CARD_POOL").lower(), type=entity.get("type"), rarity=entity.get("rarity"), target=entity.get("target"), cost=entity.get("cost"), upgraded_cost=(upgrade or {}).get("cost") if (upgrade or {}).get("cost") != entity.get("cost") else None, x_cost=entity.get("cost_x", False), star_cost=entity.get("star_cost") if entity.get("star_cost", -1) >= 0 else None, keywords=keywords, tags=entity.get("tags", []), vars=variables, vars_upgraded=upgraded, upgrade=delta_upgrade, text_status="steam")
            row["desc"] = {lang: {"base": desc[lang], "upgraded": strip_markup(render_smart(template[lang], card_ctx(upgraded or variables, True)), lang) if upgrade else None} for lang in LANGS}
            ui = loc["zhs"].get("gameplay_ui", {})
            row["type_zhs"] = ui.get("CARD_TYPE." + str(entity.get("type", "")).upper())
            row["rarity_zhs"] = ui.get("CARD_RARITY." + str(entity.get("rarity", "")).upper())
            row["keywords_zhs"] = [loc["zhs"].get("card_keywords", {}).get(k.upper() + ".title", k) for k in row["keywords"]]
        elif category in ("RELIC", "POTION"):
            rarity_key = category + "_RARITY." + str(entity.get("rarity", "")).upper()
            row.update(rarity=entity.get("rarity"), rarity_zhs=loc["zhs"].get("gameplay_ui", {}).get(rarity_key), pool=entity.get("pool", entity.get("pools")), text_status="steam")
        elif category == "POWER":
            smart_ref = props.get("SmartDescription") or {"table": table, "key": f"{loc_key}.smartDescription"}
            row.update(type=entity.get("type"), stack_type=entity.get("stack"), smart_template={lang: loc[lang].get(smart_ref["table"], {}).get(smart_ref["key"], "") for lang in LANGS}, text_status="steam")
        elif category == "MONSTER":
            moves = []
            for move in entity.get("moves", []):
                move_id = move["id"].removesuffix("_MOVE")
                moves.append({"id": move_id, "state_id": move["id"], "intents": move["intents"], "name": {lang: loc[lang].get("monsters", {}).get(f"{loc_key}.moves.{move_id}.title", "") for lang in LANGS}, "follow_up": move["follow_up"]})
            high = entity.get("ascension10", {})
            row.update(hp={"min": entity.get("min_hp"), "max": entity.get("max_hp") if entity.get("max_hp") != entity.get("min_hp") else None, "min_ascension": high.get("min_hp"), "max_ascension": high.get("max_hp") if high.get("max_hp") != high.get("min_hp") else None}, moves=moves, innate_powers=None, in_compendium=props.get("ShouldShowInCompendium"))
        elif category in ("EVENT", "ENCOUNTER") or category in MISC:
            row = {"id": key, **{lang: {"id": key, "name": name[lang], "description": desc[lang]} for lang in LANGS}}
            mapping = {"StartingHp": "starting_hp", "StartingGold": "starting_gold", "MaxEnergy": "max_energy", "BaseOrbSlotCount": "orb_slots", "StartingDeck": "starting_deck", "StartingRelics": "starting_relics", "UnlocksAfterRunAs": "unlocks_after", "Index": "index", "BaseNumberOfRooms": "num_rooms", "AllEncounters": "encounters", "AllBossEncounters": "bosses", "AllAncients": "ancients", "AllEvents": "events", "AllPossibleMonsters": "monsters", "RoomType": "room_type", "IsWeak": "is_weak", "IsStackable": "is_stackable", "Tags": "tags"}
            for lang in LANGS:
                row[lang].update({field: props[prop] for prop, field in mapping.items() if prop in props})
                if category == "CHARACTER":
                    for field in ("starting_deck", "starting_relics"):
                        row[lang][field] = [classes.get(value, value) for value in row[lang].get(field, [])]
                if category == "ENCOUNTER":
                    row[lang]["act"] = encounter_acts.get(key)
                    row[lang]["monsters"] = [{"id": monster, "name": loc[lang].get("monsters", {}).get(monster + ".name", monster)} for monster in props.get("AllPossibleMonsters", [])]
                row[lang]["description_raw"] = template[lang]
                extra = loc[lang].get(table, {}).get(f"{loc_key}.extraCardText")
                if extra is not None:
                    row[lang]["extra_card_text"] = extra
                if category == "EVENT":
                    flat = loc[lang].get(localization_table, {})
                    pages: dict[str, Any] = {}
                    for field, value in flat.items():
                        if not field.startswith(key + ".pages."):
                            continue
                        parts = field[len(key + ".pages."):].split(".")
                        page = pages.setdefault(parts[0], {"id": parts[0], "options": {}})
                        if len(parts) == 2:
                            page[parts[1]] = value
                        elif len(parts) == 4 and parts[1] == "options":
                            page["options"].setdefault(parts[2], {"id": parts[2]})[parts[3]] = value
                    row[lang]["pages"] = [{**page, "options": list(page["options"].values())} for page in pages.values()]
                    row[lang]["options"] = [option for page in row[lang]["pages"] for option in page["options"]]
        (tables[table] if table in tables else misc[table]).append(row)
    for table in ("keywords", "intents"):
        localization_table = "card_keywords" if table == "keywords" else table
        keys = sorted({key.rsplit(".", 1)[0] for lang in LANGS for key in loc[lang].get(localization_table, {}) if key.endswith(".title")})
        for key in keys:
            row = {"id": key, **{lang: {"id": key, "name": loc[lang].get(localization_table, {}).get(f"{key}.title", key), "description": loc[lang].get(localization_table, {}).get(f"{key}.description", "")} for lang in LANGS}}
            misc[table].append(row)
    # 术语以本地化键集合为准，包含未注册为可用实体的本地化名称。
    term_tables = {table: pair[0] for table, pair in SIMPLE.items()} | {"monsters": "monster"}
    terms = []
    for table, category in term_tables.items():
        for field in sorted(set(loc["eng"].get(table, {})) | set(loc["zhs"].get(table, {}))):
            suffix = ".name" if table == "monsters" and ".moves." not in field or table in {"rest_site_ui", "card_reward_ui"} else ".title"
            if not field.endswith(suffix):
                continue
            identifier = field.removesuffix(suffix)
            term_category = category
            if ".options." in identifier:
                term_category = "event_option"
                identifier = identifier.replace(".pages.", ".").replace(".options.", ".")
            elif table == "monsters" and ".moves." in identifier:
                term_category = "monster_move"
                identifier = identifier.replace(".moves.", ".")
            if table == "powers":
                identifier = identifier.removesuffix("_POWER")
            terms.append({"category": term_category, "id": identifier, **{lang: loc[lang].get(table, {}).get(field, "") for lang in LANGS}, "source": f"{table}:{field}"})
    for field in sorted(set(loc["zhs"].get("gameplay_ui", {}))):
        category = field.split(".", 1)[0]
        if category in GAMEPLAY_ENUMS or field in GAMEPLAY_STRINGS:
            terms.append({"category": category.lower() if category in GAMEPLAY_ENUMS else "ui", "id": field.split(".")[-1], **{lang: loc[lang].get("gameplay_ui", {}).get(field, "") for lang in LANGS}, "source": f"gameplay_ui:{field}"})
    for field in sorted(loc["zhs"].get("ancients", {})):
        if field.endswith(".epithet"):
            terms.append({"category": "ancient_epithet", "id": field.removesuffix(".epithet"), **{lang: loc[lang].get("ancients", {}).get(field, "") for lang in LANGS}, "source": f"ancients:{field}"})
    merchant_title = "MERCHANT.cardRemovalService.title"
    if merchant_title in loc["zhs"].get("merchant_room", {}):
        terms.append({"category": "ui", "id": "CARD_REMOVAL_SERVICE", **{lang: loc[lang].get("merchant_room", {}).get(merchant_title, "") for lang in LANGS}, "source": f"merchant_room:{merchant_title}"})
    no_official_zhs = [term for term in terms if term["zhs"].isascii()]
    terms = [term for term in terms if term["zhs"] and not term["zhs"].isascii()]
    for table, rows in tables.items():
        write_json(output / f"{table}.json", rows)
    write_json(output / "misc.json", misc)
    write_json(output / "terms.json", {"version": "Steam v0.111.0", "terms": terms, "no_official_zhs": no_official_zhs})
    return {**{table: len(rows) for table, rows in tables.items()}, **{f"misc.{table}": len(rows) for table, rows in misc.items()}, "terms": len(terms)}
