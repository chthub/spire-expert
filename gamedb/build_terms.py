"""从游戏本体本地化生成官方中英文术语表（单点来源）。

来源：gamedb/raw/game_loc/v0.111.1/（用户提供的游戏本体导出，Steam public BuildID 26655341，见同目录 README.md）。
- 本地化全量.jsonl：46 张表 7028 条原始文本。英文与模拟器 v0.111.0 自带英文本地化逐键逐字相同；
  旧来源 spire-codex 原表（gamedb/raw/codex/stable）与它只差格式（ICU 转写），比对见 gamedb/compare_game_loc.py。
- 敌人招式可见性.json：每个敌人的状态机招式、图鉴是否显示、显示名、图鉴追加动作（由游戏招式对应表派生）。

输出：gamedb/v0.111.0/terms.json（文件名沿用项目基准版本目录）
  terms        每条 {category, id, zhs, eng, source}；source 为 “表名:键路径”。招式另带 bestiary_visible。
  no_official_zhs  游戏本身没有中文名的条目（本地化缺键、zhs 仍是英文，或无标题的引擎招式）。
  shared_zhs   同一中文名对应多个实体（一名多物）。
  aliases／synonyms  玩家确认的合法别名与同义词组。
  move_map     每个敌人：引擎招式 id → 图鉴可见名／有标题但不可见／无标题，及图鉴追加动作。
另写 log/术语一致性审计/图鉴行动名与引擎招式对照.tsv。

用法：uv run python gamedb/build_terms.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from gamedb import game_loc as GL

OUT = ROOT / "v0.111.0" / "terms.json"
DB = ROOT / "v0.111.0"
MOVE_TSV = ROOT.parent / "log" / "术语一致性审计" / "图鉴行动名与引擎招式对照.tsv"

# 表名 → 类别；值为 (类别, 取名字段)。
SIMPLE = {
    "characters": ("character", "title"),
    "cards": ("card", "title"),
    "relics": ("relic", "title"),
    "potions": ("potion", "title"),
    "powers": ("power", "title"),
    "card_keywords": ("keyword", "title"),
    "enchantments": ("enchantment", "title"),
    "afflictions": ("affliction", "title"),
    "orbs": ("orb", "title"),
    "intents": ("intent", "title"),
    "acts": ("act", "title"),
    "encounters": ("encounter", "title"),
    "events": ("event", "title"),
    "ascension": ("ascension", "title"),
    "modifiers": ("modifier", "title"),
    "static_hover_tips": ("ui", "title"),
    "map": ("map", "title"),
    "rest_site_ui": ("rest_site", "name"),
    "card_reward_ui": ("card_reward", "name"),
    "ancients": ("ancient", "title"),
}
GAMEPLAY_ENUMS = ("CARD_RARITY", "CARD_TYPE", "POTION_RARITY", "RELIC_RARITY")
GAMEPLAY_STRINGS = (
    "DRAW_PILE",
    "DISCARD_PILE",
    "PLAYER_TURN",
    "ENEMY_TURN",
    "PLAYER_TURN_EXTRA",
    "BATTLE_START",
    "ACT_NUMBER",
    "ASCENSION_LEVEL",
    "TURN_COUNT",
)
# 残杀千足虫三段是同一怪物的位置包装，名字与招式标题沿用 DECIMILLIPEDE_SEGMENT。
SEGMENT_BASE = {
    "DECIMILLIPEDE_SEGMENT_FRONT": "DECIMILLIPEDE_SEGMENT",
    "DECIMILLIPEDE_SEGMENT_MIDDLE": "DECIMILLIPEDE_SEGMENT",
    "DECIMILLIPEDE_SEGMENT_BACK": "DECIMILLIPEDE_SEGMENT",
}
# 测试夹具与废弃类不进招式对照。
NON_PRODUCTION = {
    "BIG_DUMMY",
    "DEPRECATED_MONSTER",
    "MULTI_ATTACK_MOVE_MONSTER",
    "ONE_HP_MONSTER",
    "SINGLE_ATTACK_MOVE_MONSTER",
    "TEN_HP_MONSTER",
}
MOVE_VISIBILITY = (
    "招式名只在怪物图鉴“查看行动”的动作按钮中出现；战斗中悬停意图显示的是意图名（intents 表），"
    "不显示招式名（唯一例外：啃咬机的“尖锐鸣叫”会出现在战斗气泡里）"
)
# 玩家确认（游戏内所见）的合法别名：别名 → (首选写法, 实体, 说明)。
ALIASES = [
    {"alias": "实验体 #C<编号>", "pattern": r"实验体\s*#C\d+", "preferred": "实验体", "entity": "monster:TEST_SUBJECT",
     "note": "怪物名模板“实验体 #C{Count}”，Count＝本机存档累计击倒实验体次数＋8（如 #C575），常简称“实验体”"},
    {"alias": "Test Subject #C<编号>", "pattern": r"Test Subject\s*#C\d+", "preferred": "Test Subject", "entity": "monster:TEST_SUBJECT",
     "note": "英文同上"},
    {"alias": "残杀千足虫（左）／（中）／（右）", "pattern": r"残杀千足虫（[左中右]）", "preferred": "残杀千足虫", "entity": "monster:DECIMILLIPEDE_SEGMENT",
     "note": "三段在游戏中都叫“残杀千足虫”，按屏幕位置加括号区分；左＝引擎前段（segment1）、中＝中段、右＝后段（segment3）",
     "positions": {"FRONT": "左", "MIDDLE": "中", "BACK": "右"},
     "evidence": "用户游戏内确认：第一回合从左到右意图为紧缠、扭动、胀大，第二回合为胀大、紧缠、扭动，与前段起点随机、中段＋1、后段＋2且前段在左吻合"},
]
# 玩家确认的通用同义词组：组内写法都合法，首个为游戏界面写法。
SYNONYMS = [
    {"terms": ["阶段", "幕", "层"], "meaning": "Act", "note": "游戏界面写“阶段”；社区常说“层”（也可指楼层，需看上下文）"},
    {"terms": ["Boss", "首领"], "meaning": "Boss", "note": "中文版界面保留英文 Boss"},
    {"terms": ["辉星", "星星", "★"], "meaning": "Stars", "note": "界面写“辉星”，牌面用★图标"},
]
HOTKEY = re.compile(r"\{Hotkey[^{}]*\{[^{}]*\}[^{}]*\}|\{Hotkey:choose\(None\):\|[^{}]*\{\}[^{}]*\}")
ASCII = re.compile(r"^[\x00-\x7f]*$")


def _load(lang: str, table: str) -> dict[str, Any]:
    return GL.nested(table, lang)


def _clean(s: str) -> str:
    # 本地化串按 SmartFormat 规则把撇号写成两个时，玩家看到的是一个；去掉热键后缀。
    return HOTKEY.sub("", s).replace("''", "'").strip()


def collect() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(cat: str, eid: str, z: str | None, e: str | None, src: str) -> None:
        if z is None and e is None:
            return
        rows.append({"category": cat, "id": eid, "zhs": _clean(z or ""), "eng": _clean(e or ""), "source": src})

    for table, (cat, field) in SIMPLE.items():
        z, e = _load("zhs", table), _load("eng", table)
        for key in sorted(set(z) | set(e)):
            zv, ev = z.get(key), e.get(key)
            if not isinstance(zv, dict) and not isinstance(ev, dict):
                continue
            zv, ev = zv or {}, ev or {}
            eid = key[: -len("_POWER")] if table == "powers" and key.endswith("_POWER") else key
            add(cat, eid, zv.get(field), ev.get(field), f"{table}:{key}.{field}")
            if table == "ancients":
                add("ancient_epithet", key, zv.get("epithet"), ev.get("epithet"), f"{table}:{key}.epithet")
            if table == "events":
                for page, pz in (zv.get("pages") or {}).items():
                    pe = (ev.get("pages") or {}).get(page) or {}
                    for opt, oz in (pz.get("options") or {}).items():
                        oe = (pe.get("options") or {}).get(opt) or {}
                        add(
                            "event_option",
                            f"{key}.{page}.{opt}",
                            oz.get("title"),
                            oe.get("title"),
                            f"{table}:{key}.pages.{page}.options.{opt}.title",
                        )
    z, e = _load("zhs", "monsters"), _load("eng", "monsters")
    for key in sorted(set(z) | set(e)):
        zv, ev = z.get(key) or {}, e.get(key) or {}
        add("monster", key, zv.get("name"), ev.get("name"), f"monsters:{key}.name")
        for mv in sorted(set(zv.get("moves") or {}) | set(ev.get("moves") or {})):
            add(
                "monster_move",
                f"{key}.{mv}",
                ((zv.get("moves") or {}).get(mv) or {}).get("title"),
                ((ev.get("moves") or {}).get(mv) or {}).get("title"),
                f"monsters:{key}.moves.{mv}.title",
            )
    z, e = _load("zhs", "gameplay_ui"), _load("eng", "gameplay_ui")
    for key in GAMEPLAY_ENUMS:
        for sub in sorted(z[key]):
            add(key.lower(), sub, z[key][sub], e[key].get(sub), f"gameplay_ui:{key}.{sub}")
    for key in GAMEPLAY_STRINGS:
        add("ui", key, z[key], e[key], f"gameplay_ui:{key}")
    z, e = _load("zhs", "merchant_room"), _load("eng", "merchant_room")
    add(
        "ui",
        "CARD_REMOVAL_SERVICE",
        z["MERCHANT"]["cardRemovalService"]["title"],
        e["MERCHANT"]["cardRemovalService"]["title"],
        "merchant_room:MERCHANT.cardRemovalService.title",
    )
    return rows


def _engine_aliases() -> dict[tuple[str, str], list[str]]:
    """本地化招式键 → sts2-rs 引擎里不同写法的招式 id（terminology.ENGINE_MOVE_KEYS 的反向）。"""
    from datagen.knowledge.terminology import ENGINE_MOVE_KEYS

    out: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (mon, eng_id), key in ENGINE_MOVE_KEYS.items():
        out[(mon, key)].append(eng_id)
    return out


def _title(key: str | None) -> dict[str, str]:
    if not key:
        return {"zhs": "", "eng": ""}
    return {lang: GL.text("monsters", key, lang) or "" for lang in ("zhs", "eng")}


def move_map() -> list[dict[str, Any]]:
    """每个生产敌人的招式：游戏状态机招式 id、图鉴可见性与显示名、追加的图鉴动作。"""
    table = GL.moves()
    layout_keys = {k["bestiary_display_key"] for lay in table["special_bestiary_layouts"] for k in lay["moves"]}
    aliases = _engine_aliases()
    out = []
    for m in table["monsters"]:
        mid = m["monster_id"]
        if m["abstract"] or m["test_mock"] or mid in NON_PRODUCTION:
            continue
        loc: str = SEGMENT_BASE.get(mid) or mid
        moves, extra = [], []
        for mv in m["moves"]:
            if mv["kind"] == "state_machine_move":
                sid = mv["state_id"]
                move_id = sid.removesuffix("_MOVE")
                key = mv["localization_key"] or (
                    f"{loc}.moves.{move_id}.title" if GL.text("monsters", f"{loc}.moves.{move_id}.title", "eng") else None
                )
                title = _title(key)
                visible = bool(mv["bestiary_visible"]) or (key in layout_keys)
                fallback = mv["bestiary_display_fallback"]
                if visible and key:
                    kind = "图鉴可见"
                elif visible and fallback:
                    kind = "无标题（图鉴显示内部名）"
                elif key:
                    kind = "有标题但图鉴不显示"
                else:
                    kind = "无标题"
                moves.append(
                    {
                        "engine_move": move_id,
                        "state_id": sid,
                        "engine_aliases": sorted(aliases.get((loc, key.split(".")[-2] if key else move_id), [])),
                        "kind": kind,
                        "loc_key": key or "",
                        "bestiary_zhs": title["zhs"] if visible and key else (fallback or "") if visible else "",
                        "bestiary_eng": title["eng"] if visible and key else (fallback or "") if visible else "",
                        "title_zhs": title["zhs"],
                        "title_eng": title["eng"],
                        "intents": mv["intent_classes"] or [],
                        "note": mv["bestiary_note"],
                        "evidence": mv["evidence"],
                    }
                )
            elif mv["kind"] in ("bestiary_extra", "bestiary_layout_extra"):
                t = {"zhs": mv["name_zh_cn"] or "", "eng": mv["name_en"] or ""}
                extra.append(
                    {"loc_key": mv["bestiary_display_key"], "bestiary_zhs": t["zhs"], "bestiary_eng": t["eng"],
                     "note": mv["bestiary_note"], "evidence": mv["evidence"]}
                )
        out.append(
            {
                "monster": mid,
                "zhs": re.sub(r"\s*#C\{Count\}", "", GL.text("monsters", f"{loc}.name", "zhs") or m["name_zh_cn"]),
                "eng": re.sub(r"\s*#C\{Count\}", "", GL.text("monsters", f"{loc}.name", "eng") or m["name_en"]),
                "in_compendium": m["should_show_in_compendium"],
                "moves": moves,
                "bestiary_only": extra,
            }
        )
    return out


def write_move_tsv(mm: list[dict[str, Any]]) -> None:
    MOVE_TSV.parent.mkdir(parents=True, exist_ok=True)
    with MOVE_TSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["怪物id", "怪物", "引擎招式id", "sts2-rs 别名", "情况", "图鉴显示名", "本地化标题（中）", "本地化标题（英）",
                    "本地化键", "意图", "说明", "出处"])
        for m in mm:
            for mv in m["moves"]:
                w.writerow([m["monster"], m["zhs"], mv["engine_move"], "／".join(mv["engine_aliases"]), mv["kind"],
                            mv["bestiary_zhs"] or mv["bestiary_eng"], mv["title_zhs"], mv["title_eng"], mv["loc_key"],
                            "＋".join(mv["intents"]), mv["note"], "；".join(mv["evidence"])])
            for x in m["bestiary_only"]:
                w.writerow([m["monster"], m["zhs"], "", "", "图鉴追加动作", x["bestiary_zhs"], x["bestiary_zhs"], x["bestiary_eng"],
                            x["loc_key"], "", x["note"], "；".join(x["evidence"])])


def main() -> None:
    rows = collect()
    mm = move_map()
    visible_keys = {f"monsters:{mv['loc_key']}" for m in mm for mv in m["moves"] if mv["kind"] == "图鉴可见"}
    visible_keys |= {f"monsters:{x['loc_key']}" for m in mm for x in m["bestiary_only"]}
    terms = [r for r in rows if r["zhs"] and not ASCII.match(r["zhs"])]
    for r in terms:
        if r["category"] == "monster_move":
            r["visibility"] = MOVE_VISIBILITY
            r["bestiary_visible"] = r["source"] in visible_keys
    no_zh = [r for r in rows if r["zhs"] and ASCII.match(r["zhs"]) and r["category"] not in ("ui", "map")]
    for m in mm:
        for mv in m["moves"]:
            if not mv["loc_key"]:
                no_zh.append(
                    {
                        "category": "monster_move",
                        "id": f"{m['monster']}.{mv['engine_move']}",
                        "zhs": "",
                        "eng": "",
                        "source": f"游戏招式表（{mv['note']}；{'；'.join(mv['evidence'])}）",
                    }
                )
    by_zh: dict[str, list[str]] = defaultdict(list)
    for r in terms:
        by_zh[r["zhs"]].append(f"{r['category']}:{r['id']}")
    shared = {
        k: sorted(set(v))
        for k, v in sorted(by_zh.items())
        if len({x.split(":")[0] + x.split(":")[1].split(".")[-1] for x in v}) > 1
    }
    doc = {
        "version": "v0.111.1 本地化（英文与模拟器 v0.111.0 逐字相同）",
        "source": "gamedb/raw/game_loc/v0.111.1（游戏本体导出，BuildID 26655341，见 gamedb/build_terms.py）",
        "counts": {
            "terms": len(terms),
            "no_official_zhs": len(no_zh),
            "shared_zhs": len(shared),
        },
        "terms": terms,
        "no_official_zhs": no_zh,
        "shared_zhs": shared,
        "aliases": ALIASES,
        "synonyms": SYNONYMS,
        "move_visibility": MOVE_VISIBILITY,
        "move_map": mm,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_move_tsv(mm)
    print(json.dumps(doc["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
