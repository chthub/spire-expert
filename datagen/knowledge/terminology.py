"""术语一致性检查：官方中英文名对照、文本扫描与生成器源码扫描。

官方术语表：gamedb/v0.111.0/terms.json（由 gamedb/build_terms.py 从游戏本地化原表生成）。

三类检查：
1. ``scan_text``：一段文本里的已知非官方名（``KNOWN_ALIASES``）、引号／书名号内不在术语表的名称、
   “中文（English）”对照中英文不属于同一实体的情况。
2. ``scan_source``：生成器源码里“实体 id → 中文名”的手写映射，与该 id 的官方中文名不一致的条目。
3. ``scan_jsonl``：对一批 jsonl 样本逐条跑 ``scan_text``，按问题汇总条数与示例。

命令行：
  uv run python -m datagen.knowledge.terminology source datagen/knowledge
  uv run python -m datagen.knowledge.terminology data data/knowledge/v0/merged_v5/qa.jsonl ...
  加 --json 输出机器可读结果；``data`` 子命令发现非官方名时返回码为 1，可直接作为构建门禁。

接入数据生成：在写出 jsonl 前调用 ``assert_clean(records)``（或 ``scan_records``），
有 ``KNOWN_ALIASES`` 命中或中英对照错配即报错；``unknown_quoted`` 只报告不拦截。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TERMS = ROOT / "gamedb" / "v0.111.0" / "terms.json"

# 已核实的非官方写法 → (官方写法, 实体, 说明)。只收录在本仓库数据、生成器或文档中实际出现过的写法。
# 判定依据均为 terms.json 的官方条目；“说明”写明该写法从何而来。
# official 为空表示游戏本身没有该条目的标题（见 terms.json 的 no_official_zhs），写法属于自拟名。
# 残杀千足虫三段在游戏里同名“残杀千足虫”，按屏幕位置称“残杀千足虫（左）／（中）／（右）”。
# 位置对应登记在术语表别名（gamedb/build_terms.py，依据为用户游戏内确认）：左＝引擎前段、中＝中段、右＝后段。


@lru_cache(maxsize=1)
def segment_positions() -> dict[str, str]:
    for a in terms().get("aliases", []):
        if a.get("entity") == "monster:DECIMILLIPEDE_SEGMENT" and a.get("positions"):
            return dict(a["positions"])
    raise KeyError("术语表缺少残杀千足虫三段的位置别名")


def segment_label(pos: str) -> str:
    """残杀千足虫某一段的称呼，如“残杀千足虫（左）”；pos 为引擎的 FRONT／MIDDLE／BACK。"""
    base = _official("monster", "DECIMILLIPEDE_SEGMENT")
    return f"{base}（{segment_positions()[pos.upper()]}）"


def _official(category: str, eid: str) -> str:
    for r in by_id().get(eid.upper(), []):
        if r["category"] == category:
            return r["zhs"]
    raise KeyError(f"术语表没有 {category}:{eid}")


KNOWN_ALIASES: dict[str, tuple[str, str, str]] = {
    # 角色、事件、卡牌、遗物、关键词
    "摄政王": ("储君", "character:REGENT", "文档与汇报自译"),
    "君王": ("储君", "character:REGENT", "combo/full_pairs.py CHARACTER_NAMES"),
    "怒火": ("愤怒", "card:ANGER", "boss_hand.py 手写映射；RAGE 官方名为“狂怒”"),
    "雷霆一击": ("闪电霹雳", "card:THUNDERCLAP", "boss_hand.py 手写映射"),
    "剑刃之舞": ("刀刃之舞", "card:BLADE_DANCE", "boss_hand.py 手写映射"),
    "通过准备丢弃": ("通过早有准备丢弃", "card:PREPARED", "diverse_applications.py 题面把“早有准备”写成“准备”"),
    "修补匠时间": ("打造时间", "event:TINKER_TIME", "报告自译"),
    "心智腐烂": ("心灵腐化", "card:MIND_ROT", "报告自译"),
    "日渐消瘦": ("衰朽", "card:WASTE_AWAY", "报告自译"),
    "狡猾": ("奇巧", "keyword:SLY", "prose.py KEYWORDS"),
    "创造性智能": ("创造性AI", "power:CREATIVE_AI", "batch2/power_catalog_a.json"),
    "钻石冠冕": ("钻石头冠", "relic:DIAMOND_DIADEM", "structure/terms.py _INTERNAL_NAMES"),
    "撕裂状态": ("凌虐", "card:MANGLE", "structure/terms.py _INTERNAL_NAMES"),
    # 怪物招式：官方有名而写错
    "受伤唤醒": ("醒来", "monster_move:LAGAVULIN_MATRIARCH.WAKE_UP", "prose.py MOVE_TRANSLATIONS"),
    "恶毒撕咬": ("污秽啃咬", "monster_move:WRIGGLER.NASTY_BITE", "batch2/monster_names.json"),
    "颚击": ("啃食", "monster_move:EXOSKELETON.MANDIBLES", "batch2/monster_names.json"),
    "初始力量护盾": ("强力护盾", "monster_move:MAGI_KNIGHT.POWER_SHIELD", "batch2/monster_names.json"),
    "爆弹": ("魔法炸弹", "monster_move:MAGI_KNIGHT.MAGIC_BOMB", "batch2/monster_names.json"),
    "你属于我": ("你是我的了", "monster_move:QUEEN.YOURE_MINE", "batch2/monster_names.json"),
    "竖起棘刺": ("伸出尖刺", "monster_move:SPINY_TOAD.PROTRUDING_SPIKES", "batch2/monster_names.json"),
    "甩击": ("吐舌", "monster_move:SPINY_TOAD.TONGUE_LASH", "batch2/monster_names.json"),
    "第一次抽打": ("撕扯", "monster_move:THE_INSATIABLE.THRASH", "batch2/monster_names.json"),
    "地下潜伏": ("下方攻击", "monster_move:TUNNELER.BELOW", "batch2/monster_names.json"),
    "第一次倾泻火力": ("弹雨！", "monster_move:TURRET_OPERATOR.UNLOAD", "batch2/monster_names.json"),
    # 怪物招式：游戏无标题，生成器自拟
    "首次酸液黏球": ("", "monster_move:FUZZY_WURM_CRAWLER.FIRST_ACID_GOOP", "prose.py／batch2 自拟"),
    "带格挡的斩击": ("", "monster_move:LAGAVULIN_MATRIARCH.SLASH2", "batch2 自拟"),
    "斩击（附带格挡）": ("", "monster_move:LAGAVULIN_MATRIARCH.SLASH2", "prose.py 自拟"),
    "傀儡丝线": ("", "monster_move:QUEEN.PUPPET_STRINGS", "batch2/monster_names.json 自拟"),
    "第二次抽打": ("", "monster_move:THE_INSATIABLE.THRASH_MOVE_2", "batch2/monster_names.json 自拟"),
    "第二次倾泻火力": ("", "monster_move:TURRET_OPERATOR.UNLOAD_MOVE_2", "batch2/monster_names.json 自拟"),
    "第一轮挥砍": ("", "monster_move:AXE_RUBY_RAIDER.SWING_1", "batch2/monster_names.json 自拟"),
    "第二轮挥砍": ("", "monster_move:AXE_RUBY_RAIDER.SWING_2", "batch2/monster_names.json 自拟"),
    "第二种抽打": ("", "monster_move:BOWLBUG_NECTAR.THRASH2", "batch2/monster_names.json 自拟"),
    "随机横扫": ("", "monster_move:FOGMOG.SWIPE_RANDOM", "batch2/monster_names.json 自拟"),
    "电流爆发": ("", "monster_move:GLOBE_HEAD.GALVANIC_BURST", "batch2/monster_names.json 自拟"),
    "第二次突进": ("", "monster_move:SKULKING_COLONY.ZOOM_MOVE_2", "batch2/monster_names.json 自拟"),
    "第二次冲撞": ("", "monster_move:TORCH_HEAD_AMALGAM.TACKLE_2", "batch2/monster_names.json 自拟"),
    "第三次冲撞": ("", "monster_move:TORCH_HEAD_AMALGAM.TACKLE_3", "batch2/monster_names.json 自拟"),
    "第四次冲撞": ("", "monster_move:TORCH_HEAD_AMALGAM.TACKLE_4", "batch2/monster_names.json 自拟"),
    "残杀千足虫前节": ("残杀千足虫（左）", "monster:DECIMILLIPEDE_SEGMENT", "batch2/monster_text.py 自拟分段名；游戏内三段同名，前＝左、中＝中、后＝右（用户游戏内确认）"),
    "残杀千足虫中节": ("残杀千足虫（中）", "monster:DECIMILLIPEDE_SEGMENT", "batch2/monster_text.py 自拟分段名；游戏内三段同名，前＝左、中＝中、后＝右（用户游戏内确认）"),
    "残杀千足虫后节": ("残杀千足虫（右）", "monster:DECIMILLIPEDE_SEGMENT", "batch2/monster_text.py 自拟分段名；游戏内三段同名，前＝左、中＝中、后＝右（用户游戏内确认）"),
    "残杀千足虫（前段）": ("残杀千足虫（左）", "monster:DECIMILLIPEDE_SEGMENT", "boss_text.py SEGMENT 自拟分段名"),
    "残杀千足虫（中段）": ("残杀千足虫（中）", "monster:DECIMILLIPEDE_SEGMENT", "boss_text.py SEGMENT 自拟分段名"),
    "残杀千足虫（后段）": ("残杀千足虫（右）", "monster:DECIMILLIPEDE_SEGMENT", "boss_text.py SEGMENT 自拟分段名"),
    "Decimillipede Segment": ("残杀千足虫", "monster:DECIMILLIPEDE_SEGMENT", "修正前数据库（codex 导出）的英文占位名"),
    "实验体 #C14": ("实验体", "monster:TEST_SUBJECT", "修正前数据库固定写的编号；游戏编号因存档而异"),
    "Temporary Strength": ("（来源牌／遗物／药水名）", "power:临时力量类", "修正前数据库（codex 导出）的英文类名"),
    "Temporary Dexterity": ("（来源牌／遗物／药水名）", "power:临时敏捷类", "修正前数据库（codex 导出）的英文类名"),
    "Temporary Focus": ("（来源牌／遗物／药水名）", "power:临时集中类", "修正前数据库（codex 导出）的英文类名"),
    "（游戏无中文名）": ("", "monster_move", "boss_text.py NO_ZH 把说明文字写进了名称"),
    "Swing 1": ("", "monster_move:AXE_RUBY_RAIDER.SWING_1", "修正前数据库按 id 生成的英文占位招式名"),
    "Swing 2": ("", "monster_move:AXE_RUBY_RAIDER.SWING_2", "修正前数据库按 id 生成的英文占位招式名"),
    "First Acid Goop": ("", "monster_move:FUZZY_WURM_CRAWLER.FIRST_ACID_GOOP", "修正前数据库按 id 生成的英文占位招式名"),
    "Puppet Strings": ("", "monster_move:QUEEN.PUPPET_STRINGS", "修正前数据库按 id 生成的英文占位招式名"),
    "Slash2": ("", "monster_move:LAGAVULIN_MATRIARCH.SLASH2", "修正前数据库按 id 生成的英文占位招式名"),
    "游戏无中文名": ("", "monster_move", "boss_text.py NO_ZH 把说明文字写进了名称"),
    # robust_v1_manual.py 手写题面
    "重劈": ("重斩", "monster_move:MECHA_KNIGHT.HEAVY_CLEAVE", "robust_v1_manual.py；同批题另有“重斩”"),
    "战吼": ("战争吟唱", "monster_move:FLAIL_KNIGHT.WAR_CHANT", "robust_v1_manual.py"),
    "力量舞": ("力量之舞", "monster_move:KIN_FOLLOWER.POWER_DANCE", "robust_v1_manual.py"),
    "要扑击": ("要猛扑", "monster_move:LOUSE_PROGENITOR.POUNCE", "robust_v1_manual.py"),
    "doom_stacks": ("disintegration_stacks", "power:DISINTEGRATION", "robust_v1_manual.py 作答键名把瓦解写成 Doom（灾厄）"),
}
# 通用界面／计量用语：游戏内统一用右侧写法。只统计、不拦截，是否统一由负责人决定。
STYLE_TERMS: dict[str, tuple[str, str]] = {
    "消耗堆": ("消耗牌堆", "static_hover_tips:EXHAUST_PILE.title"),
    "层力量": ("点力量", "牌面一律“X点力量”"),
    "层敏捷": ("点敏捷", "牌面一律“X点敏捷”"),
    "层活力": ("点活力", "牌面一律“X点活力”"),
    "层集中": ("点集中", "牌面一律“X点集中”"),
    "眩晕": ("击晕／晕眩", "intents:STUN.title=击晕；cards:DAZED.title=晕眩"),
    "不能打出": ("不能被打出", "card_keywords:UNPLAYABLE.title"),
    "远古": ("先古", "card/relic rarity ANCIENT"),
}
# 阶段／幕／层、Boss／首领、辉星／星星 为玩家确认的合法同义词（terms.json 的 synonyms），不报告。
# 引擎（sts2-rs）怪物 id 与本地化键不同的条目。
ENGINE_MONSTER_KEYS: dict[str, str] = {
    "DENSE_VEGETATION_WRIGGLER": "WRIGGLER",
    "DECIMILLIPEDE_SEGMENT_FRONT": "DECIMILLIPEDE_SEGMENT",
    "DECIMILLIPEDE_SEGMENT_MIDDLE": "DECIMILLIPEDE_SEGMENT",
    "DECIMILLIPEDE_SEGMENT_BACK": "DECIMILLIPEDE_SEGMENT",
}
# 引擎招式 id → 本地化招式键（按怪物）。未列出且本地化缺键的，游戏里没有该招式标题。
ENGINE_MOVE_KEYS: dict[tuple[str, str], str] = {
    ("SPINY_TOAD", "SPINES"): "PROTRUDING_SPIKES",
    ("SPINY_TOAD", "EXPLOSION"): "SPIKE_EXPLOSION",
    ("SPINY_TOAD", "LASH"): "TONGUE_LASH",
    ("EXOSKELETON", "MANDIBLE"): "MANDIBLES",
    ("TUNNELER", "BELOW_MOVE_1"): "BELOW",
    ("MAGI_KNIGHT", "FIRST_POWER_SHIELD"): "POWER_SHIELD",
    ("MAGI_KNIGHT", "BOMB"): "MAGIC_BOMB",
    ("THE_INSATIABLE", "THRASH_1"): "THRASH",
    ("THE_INSATIABLE", "THRASH_2"): "THRASH_MOVE_2",
    ("TERROR_EEL", "ThrashMove"): "THRASH",
    ("TERROR_EEL", "STUN_MOVE"): "STUN",
    ("TURRET_OPERATOR", "UNLOAD_MOVE_1"): "UNLOAD",
    ("TORCH_HEAD_AMALGAM", "TACKLE_1"): "STRONG_TACKLE",
    ("TWIG_SLIME_S", "BUTT"): "TACKLE",
    ("THIEVING_HOPPER", "STUNNED_MOVE"): "STUNNED",
    ("QUEEN", "YOURE_MINE_MOVE"): "YOU_ARE_MINE",  # 游戏状态 YOU_ARE_MINE_MOVE；YOURE_MINE 键无显示入口
    ("SKULKING_COLONY", "ZOOM_MOVE"): "ZOOM",
    # 游戏本体招式对应表核对补入（sts2-rs 状态 id 与游戏状态 id 不同）
    ("CUBEX_CONSTRUCT", "REPEATER"): "REPEATER_BLAST",
    ("CUBEX_CONSTRUCT", "REPEATER_2"): "REPEATER_BLAST_MOVE_2",
    ("CUBEX_CONSTRUCT", "EXPEL_BLAST"): "EXPEL",
    ("LEAF_SLIME_S", "BUTT"): "TACKLE",
    ("SLITHERING_STRANGLER", "TWACK"): "THWACK",
    ("TWIG_SLIME_M", "CLUMP_SHOT"): "POKEY_POUNCE",
}

BLOCKING = {"known_alias", "known_alias_en", "pair_mismatch"}

# 英文侧已核实的非官方写法。
KNOWN_ALIASES_EN: dict[str, tuple[str, str, str]] = {}

CJK = re.compile(r"[一-鿿]")
QUOTED = re.compile(r"[「“《『]([^「」“”《》『』\n]{1,16})[」”》』]")
PAIR = re.compile(r"([一-鿿][一-鿿·・]{0,15})\s*[（(]\s*([A-Z][A-Za-z0-9'’\- ,.!?&]{1,40}?)\s*[）)]")
ID_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:[/|.][A-Z][A-Z0-9_]*)?$")
# 引号里常见的非名称内容（题面格式说明、作答字段名等）。
QUOTED_IGNORE = {"杀戮尖塔2", "杀戮尖塔", "答案", "理由", "动作", "是", "否", "对", "错"}


@lru_cache(maxsize=1)
def terms() -> dict[str, Any]:
    return json.loads(TERMS.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def official_zhs() -> frozenset[str]:
    return frozenset(r["zhs"] for r in terms()["terms"])


@lru_cache(maxsize=1)
def official_eng() -> frozenset[str]:
    out = set()
    for r in terms()["terms"]:
        if r["eng"]:
            out.add(r["eng"])
            if r["eng"].startswith("The "):
                out.add(r["eng"][4:])
    return frozenset(out)


@lru_cache(maxsize=1)
def by_id() -> dict[str, list[dict[str, Any]]]:
    """实体 id（大写，不含类别）→ 官方条目；招式另以 ``MONSTER.MOVE`` 与裸招式 id 两种键登记。"""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in terms()["terms"]:
        eid = r["id"].upper()
        out[eid].append(r)
        if r["category"] in ("monster_move", "event_option"):
            out[eid.rsplit(".", 1)[1]].append(r)
        if r["category"] == "ancient_epithet":
            out[eid].append(r)
    return out


@lru_cache(maxsize=1)
def eng_to_zhs() -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in terms()["terms"]:
        if r["eng"]:
            out[r["eng"].lower()].add(r["zhs"])
            if r["eng"].startswith("The "):
                out[r["eng"][4:].lower()].add(r["zhs"])
    return out


@lru_cache(maxsize=1)
def no_official() -> dict[str, dict[str, Any]]:
    out = {}
    for r in terms()["no_official_zhs"]:
        out[r["id"].upper()] = r
        if r["category"] == "monster_move":
            out.setdefault(r["id"].split(".", 1)[1].upper(), r)
    return out


def _strip_note(value: str) -> str:
    return re.split(r"[（(]", value, maxsplit=1)[0].strip()


# ---------------------------------------------------------------- 文本扫描


def scan_text(text: str) -> list[dict[str, str]]:
    """返回文本中的术语问题；kind ∈ known_alias／pair_mismatch／unknown_quoted。"""
    found: list[dict[str, str]] = []
    for wrong, (right, ent, _note) in KNOWN_ALIASES.items():
        if wrong in text and _outside_official(text, wrong):
            found.append({"kind": "known_alias", "term": wrong, "official": right, "entity": ent})
    for wrong, (right, _src) in STYLE_TERMS.items():
        if wrong in text and _outside_official(text, wrong):
            found.append({"kind": "style_term", "term": wrong, "official": right, "entity": ""})
    for wrong, (right, ent, _note) in KNOWN_ALIASES_EN.items():
        if re.search(rf"\b{re.escape(wrong)}\b", text):
            found.append({"kind": "known_alias_en", "term": wrong, "official": right, "entity": ent})
    zhs = official_zhs()
    for m in PAIR.finditer(text):
        zh, en = m.group(1), m.group(2).strip()
        cands = eng_to_zhs().get(en.lower())
        if not cands:
            continue
        before = text[max(0, m.end(1) - 20) : m.end(1)]
        if not any(zh.endswith(c) or before.endswith(c) for c in cands):
            found.append(
                {"kind": "pair_mismatch", "term": f"{zh}（{en}）", "official": "／".join(sorted(cands)), "entity": en}
            )
    for m in QUOTED.finditer(text):
        q = m.group(1).strip()
        if not CJK.search(q) or q in zhs or q in QUOTED_IGNORE or _strip_note(q) in zhs:
            continue
        if len(q) > 10 or re.search(r"[，。；：、！？\d]", q):
            continue
        found.append({"kind": "unknown_quoted", "term": q, "official": "", "entity": ""})
    return found


@cache
def _containers(word: str) -> tuple[str, ...]:
    return tuple(n for n in official_zhs() if word in n and n != word)


def _outside_official(text: str, word: str) -> bool:
    """word 至少有一处出现不属于某个包含它的官方名（如“君王之剑”里的“君王”）。"""
    names = _containers(word)
    if not names:
        return True
    for i in _find_all(text, word):
        if not any(
            text[j : j + len(n)] == n
            for n in names
            for j in range(max(0, i - len(n) + len(word)), i + 1)
        ):
            return True
    return False


def _find_all(text: str, sub: str) -> Iterator[int]:
    i = text.find(sub)
    while i >= 0:
        yield i
        i = text.find(sub, i + 1)


def record_text(rec: Mapping[str, Any]) -> str:
    """样本中面向模型的文本（提示、回答、题面、选项、答案），不含 metadata。"""
    parts: list[str] = []
    for key in ("prompt", "completion", "messages"):
        for msg in rec.get(key) or []:
            if isinstance(msg, Mapping):
                parts.append(str(msg.get("content", "")))
    for key in ("question", "answer", "text", "content", "system_prompt", "reference"):
        v = rec.get(key)
        if isinstance(v, str):
            parts.append(v)
        elif v is not None and key == "answer":
            parts.append(json.dumps(v, ensure_ascii=False))
    ch = rec.get("choices")
    if isinstance(ch, Mapping):
        parts.extend(str(v) for v in ch.values())
    elif isinstance(ch, list):
        parts.extend(str(v) for v in ch)
    return "\n".join(parts)


def scan_records(records: Iterable[Mapping[str, Any]], examples: int = 5) -> dict[str, Any]:
    """逐条扫描，按 (kind, term) 汇总涉及条数与示例 id。"""
    per: dict[tuple[str, str], dict[str, Any]] = {}
    n = bad = 0
    for rec in records:
        n += 1
        hits = scan_text(record_text(rec))
        if any(h["kind"] in BLOCKING for h in hits):
            bad += 1
        seen = set()
        for h in hits:
            key = (h["kind"], h["term"])
            if key in seen:
                continue
            seen.add(key)
            slot = per.setdefault(key, {**h, "records": 0, "examples": []})
            slot["records"] += 1
            if len(slot["examples"]) < examples:
                slot["examples"].append(str(rec.get("id", "")))
    rows = sorted(per.values(), key=lambda r: (r["kind"], -r["records"]))
    return {"records": n, "records_with_errors": bad, "findings": rows}


def scan_jsonl(path: Path, examples: int = 5) -> dict[str, Any]:
    def it() -> Iterator[Mapping[str, Any]]:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    out = scan_records(it(), examples)
    out["path"] = str(path)
    return out


def assert_clean(records: Iterable[Mapping[str, Any]]) -> None:
    """数据构建门禁：有已知非官方名或中英对照错配即抛错。"""
    res = scan_records(records)
    errs = [r for r in res["findings"] if r["kind"] in BLOCKING]
    if errs:
        lines = [f"{r['kind']} {r['term']} → {r['official']}（{r['records']}条，例 {r['examples'][:2]}）" for r in errs]
        raise ValueError("术语检查未通过：\n" + "\n".join(lines))


# ---------------------------------------------------------------- 源码扫描


@lru_cache(maxsize=1)
def _move_ids() -> frozenset[str]:
    return frozenset(r["id"] for r in terms()["terms"] if r["category"] == "monster_move")


def move_key(monster: str, move: str) -> str:
    """引擎招式 id → 本地化键 ``MONSTER.MOVE``（仍可能缺键，缺键即游戏无标题）。"""
    monster = ENGINE_MONSTER_KEYS.get(monster, monster)
    move = ENGINE_MOVE_KEYS.get((monster, move), move)
    have = _move_ids()
    for cand in (move, move.upper(), move.upper().removesuffix("_MOVE")):
        if f"{monster}.{cand}" in have:
            return f"{monster}.{cand}"
    return f"{monster}.{move.upper().removesuffix('_MOVE')}"


def synonyms() -> list[dict[str, Any]]:
    return terms().get("synonyms", [])


def legal_aliases() -> list[dict[str, Any]]:
    return terms().get("aliases", [])


def official_name(eid: str, category: str | None = None) -> str | None:
    """按实体 id 取官方中文名；招式 id 写作 ``MONSTER.MOVE``（接受引擎 id）。无官方中文名返回 None。"""
    k = eid.upper()
    if "." in k and (category in (None, "monster_move")):
        mon, mv = eid.split(".", 1)
        k = move_key(mon.upper(), mv)
    for r in by_id().get(k, []):
        if category is None or r["category"] == category:
            return r["zhs"]
    return None


def card_name(cid: str) -> str:
    """卡牌官方中文名（接受引擎的 _CARD／_STATUS 后缀与“+”升级标记，名称不带标记）。"""
    c = cid.rstrip("+").upper()
    for suf in ("_CARD", "_STATUS"):
        c = c.removesuffix(suf)
    return _official("card", c)


def character_name(cid: str) -> str:
    """角色官方中文名；接受 ironclad／IRONCLAD／Regent 等写法。"""
    return _official("character", cid.upper())


def monster_name(mid: str) -> str:
    """敌人官方中文名：残杀千足虫各段按 ``segment_label``，实验体用简称（游戏显示“实验体 #C<编号>”）。"""
    k = re.sub(r"(?<!^)(?<!_)(?=[A-Z][a-z])", "_", mid).upper() if not mid.isupper() else mid
    if k.startswith("DECIMILLIPEDE_SEGMENT_"):
        return segment_label(k.rsplit("_", 1)[1])
    if k == "TEST_SUBJECT":
        return re.sub(r"\s*#C\{Count\}$", "", _official("monster", k))
    return _official("monster", ENGINE_MONSTER_KEYS.get(k, k))


@lru_cache(maxsize=1)
def _monster_moves() -> dict[tuple[str, str], dict[str, Any]]:
    rows = json.loads((ROOT / "gamedb" / "v0.111.0" / "monsters.json").read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for m in rows:
        for mv in m.get("moves") or []:
            out[(m["id"], mv["id"])] = mv
    return out


@lru_cache(maxsize=1)
def _move_kinds() -> dict[tuple[str, str], dict[str, Any]]:
    """(怪物, 状态机招式或别名) → move_map 条目（图鉴可见／有标题但图鉴不显示／无标题）。"""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for e in terms().get("move_map", []):
        mon = str(ENGINE_MONSTER_KEYS.get(e["monster"], e["monster"]))
        for mv in e["moves"]:
            for k in (mv["engine_move"], mv["state_id"], *mv.get("engine_aliases", [])):
                out[(mon, k)] = mv
                out[(e["monster"], k)] = mv
    return out


def move_info(monster: str, move: str) -> dict[str, Any]:
    """招式的命名信息：``kind``（图鉴可见／有标题但图鉴不显示／无标题）与 ``title``（无标题为 None）。"""
    mon = monster.upper()
    mv = _move_kinds().get((mon, move)) or _move_kinds().get((ENGINE_MONSTER_KEYS.get(mon, mon), move))
    title = official_name(f"{mon}.{move}", "monster_move")
    if mv is None:
        return {"kind": "图鉴可见" if title else "无标题", "title": title}
    kind = "无标题" if mv["kind"].startswith("无标题") else mv["kind"]
    return {"kind": kind, "title": None if kind == "无标题" else (mv.get("title_zhs") or title)}


def move_effect(monster: str, move: str, asc: int = 0, *, numbers: bool = True) -> str | None:
    """招式的意图与效果（来自数据库数值），如“攻击5点并获得5点格挡”；数据库没有该招式时返回 None。"""
    mon = monster.upper()
    rows = _monster_moves()
    cands = [move, move.removesuffix("_MOVE"), ENGINE_MOVE_KEYS.get((mon, move), move)]
    entry = _move_kinds().get((mon, move))
    if entry:
        cands += [entry["engine_move"], entry["state_id"], entry["state_id"].removesuffix("_MOVE")]
    mv = next((rows[(mon, c)] for c in cands if (mon, c) in rows), None)
    if mv is None:
        return None
    parts: list[str] = []
    dmg = mv.get("damage")
    if dmg:
        v = dmg["ascension"] if asc >= DEADLY_ENEMIES_ASCENSION and dmg.get("ascension") is not None else dmg["normal"]
        hits = dmg.get("hit_count")
        times = f"×{hits}次" if hits and hits > 1 else ""
        parts.append(f"攻击{v}点{times}" if numbers else f"攻击{times}")
    if mv.get("block"):
        parts.append(f"获得{mv['block']}点格挡" if numbers else "获得格挡")
    for p in mv.get("powers") or []:
        try:
            pname = _official("power", p["power_id"])
        except KeyError:
            continue
        unit = "点" if p["power_id"] in ("STRENGTH", "DEXTERITY", "FOCUS") else "层"
        who = "自己" if p.get("target") == "self" else "你"
        parts.append(f"给{who}{p['amount']}{unit}{pname}" if numbers else f"给{who}{pname}")
    if not parts:
        intent = str(mv.get("intent") or "").split(" + ")[0]
        if intent in ("Sleep", "Stun"):
            return f"不行动，意图为{intent_title(intent.upper())}"
        return None
    return "并".join(parts) if len(parts) == 2 else "，".join(parts)


# 进阶9“所有的敌人变得更加致命”：招式伤害自进阶9起取进阶数值（进阶8起敌人生命取进阶数值）。
DEADLY_ENEMIES_ASCENSION = 9


def move_ref(monster: str, move: str, asc: int = 0) -> str:
    """按命名规则称呼一个招式：有标题（图鉴可见优先，有标题但图鉴不显示次之）用「标题」；
    游戏没有标题的不起名，写“意图与效果”的描述。"""
    info = move_info(monster, move)
    if info["title"]:
        return f"「{info['title']}」"
    eff = move_effect(monster, move, asc)
    return f"（无名称的行动：{eff}）" if eff else "（无名称的行动）"


def move_label(monster: str, move: str, asc: int = 0, *, numbers: bool = True) -> str:
    """嵌在句子里的招式称呼：有标题直接写标题；无标题写“无名称的行动（意图与效果）”。
    numbers=False 时效果描述不带数值（用于不知道进阶档位的场合）。"""
    info = move_info(monster, move)
    if info["title"]:
        return str(info["title"])
    eff = move_effect(monster, move, asc, numbers=numbers)
    return f"无名称的行动（{eff}）" if eff else "无名称的行动"


@lru_cache(maxsize=1)
def _db_powers() -> dict[str, dict[str, Any]]:
    rows = json.loads((ROOT / "gamedb" / "v0.111.0" / "powers.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in rows}


def power_name(pid: str, lang: str = "zhs") -> str:
    """能力的游戏显示名（修正后的数据库；临时力量／敏捷／集中类显示为来源牌、遗物或药水名）。"""
    k = pid.upper().removesuffix("_POWER")
    row = _db_powers().get(k) or _db_powers().get(pid.upper())
    if row is None:
        name = official_name(k, "power")
        if name is None:
            raise KeyError(f"没有能力 {pid}")
        return name
    return row["name"][lang]


# 模拟器意图类别（sim 的 intent kind）→ 游戏意图键（intents 表）。名称与说明一律从术语表／本地化读取。
SIM_INTENT_TO_GAME: dict[str, str] = {
    "Attack": "ATTACK",
    "DeathBlow": "DEATH_BLOW",
    "Defend": "DEFEND",
    "Buff": "BUFF",
    "Debuff": "DEBUFF",
    "DebuffStrong": "DEBUFF_STRONG",
    "StatusCard": "STATUS",
    "Sleep": "SLEEP",
    "Stun": "STUN",
    "Summon": "SUMMON",
    "Heal": "HEAL",
    "Escape": "ESCAPE",
    "Unknown": "UNKNOWN",
}


def intent_title(game_key: str, lang: str = "zhs") -> str:
    for r in by_id().get(game_key, []):
        if r["category"] == "intent":
            return r["zhs" if lang == "zhs" else "eng"]
    raise KeyError(game_key)


def intent_description(game_key: str, lang: str = "zhs") -> str:
    """游戏悬停意图的说明文字（去掉富文本标记与占位分支）。"""
    from gamedb import game_loc

    raw = game_loc.text("intents", f"{game_key}.description", lang) or ""
    raw = re.sub(r"\{IsMultiplayer:[^{}]*\}", "", raw)
    raw = re.sub(r"\{Repeat:[^{}]*\{\}[^{}]*\}", "", raw)
    raw = re.sub(r"\{(\w+)(?::[^{}]*)?\}", "X", raw)
    return re.sub(r"\[/?[a-z_]+(?:=[^\]]*)?\]", "", raw)


def project_intent_label(sim_kind: str) -> str:
    """模型战斗观察里该意图的中文标签（取自 sim 的展示层，本模块不改它）。"""
    from sim.display_context import DisplayContext

    return DisplayContext("zhs")._intent({"kind": sim_kind}, False)[0].split("（")[0]  # pyright: ignore[reportPrivateUsage]


# 通用用语（rule 6）：首选写法 ← 其他写法。答案统一改为首选写法，问法里少量保留同义说法。
STYLE_REWRITES: tuple[tuple[str, str], ...] = (
    (r"消耗堆", "消耗牌堆"),
    (r"(\d+)\s*层(力量|敏捷|集中|活力)", r"\1点\2"),
    (r"(?<!被)不能打出(?!这张)", "不能被打出"),
)


def normalize_style(text: str) -> str:
    for pat, rep in STYLE_REWRITES:
        text = re.sub(pat, rep, text)
    return text


# 小写或首字母大写的键只按这些类别解析（其他小写键多为普通字段名）。
_LOWER_CATS = {"keyword", "character", "intent", "card_type", "orb", "act"}


def _resolve(key: str) -> tuple[list[dict[str, Any]], bool]:
    """返回 (官方条目, 是否为无官方中文名的招式)。"""
    raw = key.replace("/", ".").replace("|", ".")
    if "." in raw:
        mon, mv = raw.split(".", 1)
        k = move_key(mon.upper(), mv)
        rows = by_id().get(k, [])
        if rows:
            return rows, False
        return [], k in no_official() or mon.upper() in {r["id"].split(".")[0] for r in terms()["no_official_zhs"]}
    k = raw.upper()
    rows = by_id().get(k) or []
    if not rows:
        for suffix in ("_POWER", "_ORB"):
            if k.endswith(suffix):
                rows = by_id().get(k.removesuffix(suffix)) or []
    if raw != k:
        rows = [r for r in rows if r["category"] in _LOWER_CATS]
    # 裸招式 id 不跨怪物比对（同 id 在不同怪物上名称不同）。
    rows = [r for r in rows if r["category"] != "monster_move"] or (
        rows if len({r["zhs"] for r in rows}) == 1 else []
    )
    return rows, False


# 源码行尾写这个注释，表示该行的“键→中文”是说明文字或配置，不是实体名映射（scan_source 跳过）。
NOT_A_NAME = "术语扫描：非名称"
NAME_LIKE = re.compile(r"^[^，。；：、！？,.;:\d]{1,10}$")


def _string_pairs(tree: ast.AST) -> Iterator[tuple[int, str, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Constant) and isinstance(v.value, str):
                    yield k.lineno, k.value, v.value
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            a, b = node.elts
            if isinstance(a, ast.Constant) and isinstance(b, ast.Constant) and isinstance(a.value, str) and isinstance(b.value, str):
                yield a.lineno, a.value, b.value


def _json_pairs(obj: Any) -> Iterator[tuple[int, str, str]]:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(v, str):
                yield 0, str(k), v
            else:
                yield from _json_pairs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_pairs(v)


def scan_source(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """手写的 id→中文 映射里，与官方名不一致或给无官方名条目自拟中文的条目。"""
    out: list[dict[str, Any]] = []
    files: list[Path] = []
    for p in paths:
        files.extend(sorted(p.rglob("*.py")) + sorted(p.rglob("*.json")) if p.is_dir() else [p])
    for f in files:
        try:
            if f.suffix == ".py":
                pairs = list(_string_pairs(ast.parse(f.read_text(encoding="utf-8"))))
            else:
                if f.stat().st_size > 2_000_000:
                    continue
                pairs = list(_json_pairs(json.loads(f.read_text(encoding="utf-8"))))
        except (SyntaxError, ValueError, UnicodeDecodeError):
            continue
        rel = str(f.relative_to(ROOT)) if f.is_absolute() and ROOT in f.parents else str(f)
        src_lines = f.read_text(encoding="utf-8").splitlines() if f.suffix == ".py" else []
        for line, key, value in pairs:
            if src_lines and 0 < line <= len(src_lines) and NOT_A_NAME in src_lines[line - 1]:
                continue
            if not ID_KEY.match(key) or not CJK.search(value) or len(value) > 40:
                continue
            base = _strip_note(value)
            if not NAME_LIKE.match(base):
                continue
            rows, missing = _resolve(key)
            if rows:
                names = {r["zhs"] for r in rows}
                if base in names or value in names or any(n in value for n in names):
                    continue
                out.append(
                    {
                        "file": rel,
                        "line": line,
                        "id": key,
                        "written": value,
                        "official": "／".join(sorted(names)),
                        "categories": "／".join(sorted({r["category"] for r in rows})),
                        "kind": "mismatch",
                    }
                )
            else:
                k = key.upper().replace("/", ".").replace("|", ".")
                miss = missing or no_official().get(k) or (
                    "." not in k and k in {r["id"].split(".", 1)[-1] for r in terms()["no_official_zhs"]}
                )
                if miss and not re.match(r"^[\x00-\x7f]", value):
                    out.append(
                        {
                            "file": rel,
                            "line": line,
                            "id": key,
                            "written": value,
                            "official": "",
                            "categories": "monster_move",
                            "kind": "coined_for_no_official",
                        }
                    )
    return out


# ---------------------------------------------------------------- 命令行


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("source")
    s1.add_argument("paths", nargs="+", type=Path)
    s2 = sub.add_parser("data")
    s2.add_argument("paths", nargs="+", type=Path)
    s2.add_argument("--top", type=int, default=30)
    for s in (s1, s2):
        s.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "source":
        rows = scan_source(args.paths)
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1))
        else:
            for r in rows:
                print(f"{r['kind']}\t{r['file']}:{r['line']}\t{r['id']}\t{r['written']}\t→ {r['official'] or '（无官方中文名）'}")
        return 1 if rows else 0
    status = 0
    results = []
    for p in args.paths:
        res = scan_jsonl(p)
        results.append(res)
        if res["records_with_errors"]:
            status = 1
        if not args.json:
            print(f"== {p}：{res['records']}条，含非官方名{res['records_with_errors']}条")
            c = Counter()
            for r in res["findings"]:
                c[r["kind"]] += 1
                if c[r["kind"]] <= args.top:
                    print(f"  {r['kind']}\t{r['term']}\t→ {r['official']}\t{r['records']}条\t{r['examples'][:2]}")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(main())
