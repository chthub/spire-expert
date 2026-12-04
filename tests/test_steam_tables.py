"""Steam 重建使用合成实体，不依赖游戏文件。"""

import json
from pathlib import Path

from release_tools.compare_tables import differences
from release_tools.public_localization import permitted
from release_tools.steam_tables import build, write_json


def test_native_tables(tmp_path: Path):
    loc = tmp_path / "loc"
    for lang in ("eng", "zhs"):
        write_json(loc / lang / "cards.json", {"SAMPLE.title": "合成牌", "SAMPLE.description": "{Damage}"})
        write_json(loc / lang / "card_keywords.json", {"EXHAUST.title": "合成关键词", "EXHAUST.description": "效果"})
        write_json(loc / lang / "monsters.json", {"SAMPLE.name": "合成敌人", "SAMPLE.moves.ATTACK.title": "合成招式"})
    entities = {"entities": [{"id": "SAMPLE", "category": "CARD", "pool": "IRONCLAD_CARD_POOL", "vars": {"Damage": 6}, "keywords": ["Innate", "Ethereal"], "upgrade": {"cost": 0, "vars": {"Damage": 9}, "keywords": ["Innate"]}}]}
    entities["entities"].append({"id": "SAMPLE_POWER", "category": "POWER", "vars": {"Power": 1}})
    entities["entities"].append({"id": "SAMPLE", "category": "CHARACTER", "properties": {"StartingHp": 75, "StartingDeck": ["SAMPLE"], "Title": {"table": "characters", "key": "SAMPLE.title"}}})
    write_json(loc / "zhs" / "characters.json", {"SAMPLE.title": "合成角色"})
    write_json(loc / "zhs" / "powers.json", {"SAMPLE_POWER.title": "合成能力"})
    entities["entities"].extend([{"id": "SAMPLE_RELIC", "category": "RELIC", "rarity": "Uncommon"}, {"id": "SAMPLE_POTION", "category": "POTION", "rarity": "Rare"}])
    write_json(loc / "zhs" / "gameplay_ui.json", {"RELIC_RARITY.UNCOMMON": "罕见", "POTION_RARITY.RARE": "稀有"})
    output = tmp_path / "db"
    counts = build(entities, loc, output)
    assert json.loads((output / "relics.json").read_text())[0]["rarity_zhs"] == "罕见"
    assert json.loads((output / "potions.json").read_text())[0]["rarity_zhs"] == "稀有"
    row = json.loads((output / "cards.json").read_text())[0]
    assert row["desc"]["zhs"] == {"base": "6", "upgraded": "9"}
    assert row["character"] == "ironclad"
    assert row["keywords"] == ["Ethereal", "Innate"]
    assert row["upgrade"]["remove_ethereal"] is True
    assert row["upgrade"]["damage"] == "+3"
    assert counts["misc.keywords"] == 1
    power = json.loads((output / "powers.json").read_text())[0]
    assert power["id"] == "SAMPLE"
    assert power["name"]["zhs"] == "合成能力"
    terms = json.loads((output / "terms.json").read_text())["terms"]
    assert any(r["category"] == "monster_move" and r["id"] == "SAMPLE.ATTACK" for r in terms)
    assert len(list(output.glob("*.json"))) == 9
    misc = json.loads((output / "misc.json").read_text())
    assert misc["characters"][0]["zhs"]["starting_hp"] == 75
    assert misc["characters"][0]["zhs"]["starting_deck"] == ["SAMPLE"]


def test_public_functional_keys():
    for table, key in [("monsters", "SAMPLE.name"), ("monsters", "SAMPLE.moves.X.title"), ("card_keywords", "X.description"), ("events", "SAMPLE.pages.X.options.Y.description"), ("characters", "SAMPLE.title"), ("rest_site_ui", "OPTION_HEAL.description")]:
        assert permitted(table, key)
    for table, key in [("events", "SAMPLE.pages.X.description"), ("characters", "SAMPLE.description"), ("ancients", "SAMPLE.epithet"), ("relics", "SAMPLE.flavor"), ("monsters", "SAMPLE.dialogue.title"), ("rest_site_ui", "PROMPT") ]:
        assert not permitted(table, key)


def test_compare_does_not_emit_values():
    result = differences({"name": "合成旧值", "removed": 1}, {"name": "合成新值", "added": 2})
    assert result == {"$.name": 1, "$.removed [missing]": 1, "$.added [added]": 1}
    assert "合成旧值" not in json.dumps(result)
