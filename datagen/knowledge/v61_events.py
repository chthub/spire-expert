"""第二批事件知识（merged_v6_1）：选项文字一律按选项 id 从游戏本地化取，结果以引擎实测为准。

做法：对每个事件（统一排除名单之外，``batch2.event_support.event_catalog``）按选项 id 逐层展开
（``event_option_infos`` 给出本地化键与变量），用游戏本地化的标题与说明代入变量得到玩家看到的选项文字；
再用夹具（铁甲战士，生命40/80、金币300）在两个种子下实际选择，比对前后的生命、最大生命、金币、牌组、遗物、药水。
两个种子结果相同的量写成确定结果，不同的写成“随机”。没有本地化键的选项（先古之民的随机赐福）不出题。
"""

from __future__ import annotations

import json
import re
import traceback
from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import Any

from datagen.knowledge import terminology as T
from gamedb import game_loc

Record = dict[str, Any]
SEEDS = (6101, 6202)
FIX = {"hp": 40, "max_hp": 80, "gold": 300}
START_DECK = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"]
ACT_OF = {"第一幕": 1, "第二幕": 2, "第三幕": 3}


@cache
def _eng_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for r in T.terms()["terms"]:
        if r.get("eng") and r.get("zhs") and r["category"] not in ("event_option", "monster_move"):
            out.setdefault(r["eng"], r["zhs"])
            out.setdefault(r["eng"].replace(" ", ""), r["zhs"])
            out.setdefault(str(r["id"]), r["zhs"])
    return out


UNRESOLVED: list[str] = []


def _val(v: Any) -> str:
    if isinstance(v, str):
        m = re.fullmatch(r"([A-Z0-9_]+)\.title", v)
        key = m[1] if m else v
        lead = re.match(r"([A-Za-z][A-Za-z ]*?)(\d*)$", key)
        if key in _eng_names():
            return _eng_names()[key]
        if lead and lead[1] in _eng_names():
            return _eng_names()[lead[1]] + lead[2]
        if re.search(r"[A-Za-z]", key):
            UNRESOLVED.append(key)
        return key
    return str(v)


def render(tpl: str, vars_: dict[str, Any]) -> str:
    """SmartFormat 模板代入变量：{X}、{X:diff()}、{X:energyIcons()}、{X:plural:a|b}、{X:甲|乙}。"""

    def sub(m: re.Match[str]) -> str:
        name, _, fmt = m[1].partition(":")
        if name not in vars_:
            return m[0]
        v = vars_[name]
        if not fmt or fmt.startswith(("diff", "starIcons")):
            return _val(v)
        if fmt.startswith("energyIcons"):
            return f"{v}点能量"
        if fmt.startswith("plural:"):
            a, _, b = fmt[7:].partition("|")
            return a if v == 1 else b
        if "|" in fmt:
            a, _, b = fmt.partition("|")
            return a if v else b
        return _val(v)

    out = re.sub(r"\{([A-Za-z0-9_]+(?::[^{}]*)?)\}", sub, tpl or "")
    out = re.sub(r"\{[^{}]*\}", "", out)  # 引擎没给出的变量（如嵌套的遗物说明）去掉，不自拟
    out = game_loc.strip_markup(out)
    return re.sub(r"\s+", "", out.replace("\n", ""))


def option_text(loc_key: str, vars_: dict[str, Any], title_vars: dict[str, Any]) -> tuple[str, str, str, str]:
    """返回（标题、说明、英文标题、英文说明）；说明里有引擎没给出的变量或没对上中文名的英文，说明记为空串（不拿残缺文字出题）。"""
    UNRESOLVED.clear()
    raw = game_loc.text("events", loc_key + ".description", "zhs") or ""
    title = render(game_loc.text("events", loc_key + ".title", "zhs") or "", title_vars | vars_)
    desc = render(raw, vars_)
    missing = [m for m in re.findall(r"\{([A-Za-z0-9_]+)", raw) if m not in vars_]
    if missing or UNRESOLVED or re.search(r"[A-Za-z]{3,}", desc):
        desc = ""
    etitle = game_loc.strip_markup(game_loc.text("events", loc_key + ".title", "eng") or "")
    edesc = game_loc.strip_markup(game_loc.text("events", loc_key + ".description", "eng") or "")
    return title, desc, etitle, edesc


def _names(ids: Counter[str], cat: str) -> str:
    parts = []
    for k, n in sorted(ids.items()):
        try:
            name = T.official_name(k, cat) or k
        except KeyError:
            name = k
        parts.append(f"{name}×{n}" if n > 1 else str(name))
    return "、".join(parts)


def _norm_id(x: Any) -> str:
    from datagen.knowledge.gold_v1_names import snake

    s = str(x).removeprefix("RELIC.").removeprefix("CARD.").removeprefix("POTION.")
    if not s.isupper():
        s = snake(s)
    return s.removesuffix("_CARD").removesuffix("_STATUS")


def _deck_ids(snap: Record) -> Counter[str]:
    out: Counter[str] = Counter()
    for c in snap["deck"]:
        cid = c[0] if isinstance(c, (list, tuple)) else c.get("id")
        out[_norm_id(cid)] += 1
    return out


def _relic_ids(snap: Record) -> Counter[str]:
    return Counter(_norm_id(r if isinstance(r, str) else r.get("id")) for r in snap["relics"])


def _pot_ids(snap: Record) -> Counter[str]:
    return Counter(_norm_id(p if isinstance(p, str) else p.get("id")) for p in snap["potions"] if p)


def outcome(rec: Record) -> Record:
    b, a = rec["before"], rec["after"]
    return {
        "hp": a["hp"] - b["hp"],
        "max_hp": a["max_hp"] - b["max_hp"],
        "gold": a["gold"] - b["gold"],
        "cards_added": dict(_deck_ids(a) - _deck_ids(b)),
        "cards_removed": dict(_deck_ids(b) - _deck_ids(a)),
        "relics_added": dict(_relic_ids(a) - _relic_ids(b)),
        "potions_added": sum((_pot_ids(a) - _pot_ids(b)).values()),
        "relics_removed": dict(_relic_ids(b) - _relic_ids(a)),
        "enchanted": sum(1 for e in (a.get("enchants") or []) if e) - sum(1 for e in (b.get("enchants") or []) if e),
        "upgraded": sum(1 for c in a["deck"] if (c[1] if isinstance(c, (list, tuple)) else c.get("upgraded"))) - sum(1 for c in b["deck"] if (c[1] if isinstance(c, (list, tuple)) else c.get("upgraded"))),
        "followups": [f["action"].get("action") for f in rec.get("followups", [])],
    }


# 出现条件需要额外局面的事件：药水的未来要求药水栏至少2瓶药水（events/mod.rs future_of_potions_allowed）
EVENT_POTIONS = {"THE_FUTURE_OF_POTIONS": ["FIRE_POTION", "BLOCK_POTION"]}


def fixture_note(ident: str) -> str:
    pots = EVENT_POTIONS.get(ident)
    if not pots:
        return ""
    return "、药水栏有" + "、".join(str(T.official_name(p, "potion")) for p in pots)


def _fixture(seed: int, act: int, ident: str = "") -> Any:
    from datagen.knowledge.batch2.event_support import fixture

    env = fixture(seed, act=act, hp=FIX["hp"], max_hp=FIX["max_hp"], gold=FIX["gold"])
    rm: Any = env.rm
    rm.debug_set_master_deck(START_DECK)
    if ident in EVENT_POTIONS:
        rm.debug_set_potion_state(EVENT_POTIONS[ident], [])
    return env


def _execute(ident: str, path: tuple[str, ...], seed: int, act: int) -> Record:
    """同 batch2.event_support.execute，牌组换成铁甲战士初始牌组（5打击、4防御、1痛击）。"""
    from datagen.knowledge.batch2.event_support import settle, snapshot

    env = _fixture(seed, act, ident)
    rm: Any = env.rm
    before = snapshot(rm)
    rm.debug_enter_event(ident)
    for opt in path:
        infos = rm.event_option_infos() or []
        idx = next(i for i, x in enumerate(infos) if x["option_id"] == opt)
        env.step({"action": "event_choice", "idx": idx})
    followups = settle(env)
    after = snapshot(rm)
    if after["phase"] in {"event", "combat", "game_over"}:
        raise ValueError(after["phase"])
    return {"before": before, "after": after, "followups": followups}


def explore(ident: str, act: int, depth: int = 3) -> list[Record]:
    """逐层展开选项：每个选项路径在新夹具里实际执行，记录本地化键、变量与结果。"""

    out: list[Record] = []
    frontier: list[tuple[str, ...]] = [()]
    seen: set[str] = set()
    for _ in range(depth):
        nxt: list[tuple[str, ...]] = []
        for path in frontier:
            env = _fixture(SEEDS[0], act, ident)
            rm: Any = env.rm
            rm.debug_enter_event(ident)
            ok = True
            for opt in path:
                infos = rm.event_option_infos() or []
                idx = next((i for i, x in enumerate(infos) if x["option_id"] == opt), None)
                if idx is None:
                    ok = False
                    break
                env.step({"action": "event_choice", "idx": idx})
                if rm.phase() != "event":
                    ok = False
                    break
            if not ok:
                continue
            for info in rm.event_option_infos() or []:
                key = info.get("loc_key") or ""
                if not key or key in seen or not info.get("enabled", True):
                    continue
                seen.add(key)
                p = (*path, info["option_id"])
                results = []
                for s in SEEDS:
                    try:
                        results.append(outcome(_execute(ident, p, s, act)))
                    except (AssertionError, StopIteration, ValueError, KeyError):
                        results.append(None)
                out.append({"ident": ident, "path": list(p), "loc_key": key, "vars": info.get("vars") or {}, "title_vars": info.get("title_vars") or {}, "results": results, "act": act})
                nxt.append(p)
        frontier = nxt
        if not frontier:
            break
    return out


def explore_one(ident: str) -> Record:
    from datagen.knowledge.batch2.event_support import event_catalog, pool_locations

    try:
        cat = event_catalog()
        locs = pool_locations(cat[ident]["python_name"])
        act = ACT_OF.get(locs[0][:3], 1) if locs else 1
        return {"ident": ident, "act": act, "options": explore(ident, act)}
    except Exception as e:  # noqa: BLE001 - 记录失败的事件
        return {"ident": ident, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1200:]}


def measure_all(workers: int = 32) -> list[Record]:
    from multiprocessing import Pool

    from datagen.knowledge.batch2.event_support import event_catalog

    ids = sorted(event_catalog())
    with Pool(min(workers, 32)) as pool:
        return pool.map(explore_one, ids, chunksize=1)


# ---------------------------------------------------------------- 文字


def stable(results: Sequence[Record | None], key: str) -> Any:
    vals = [json.dumps(r[key], sort_keys=True) for r in results if r is not None]
    if not vals or len(set(vals)) != 1:
        return None
    return json.loads(vals[0])


def summary(results: list[Record | None]) -> tuple[str, Record]:
    """两个种子下的实测结果：相同的写成确定值，不同的写成随机。"""
    ok = [r for r in results if r is not None]
    if len(ok) < 2:
        return "", {}
    facts: Record = {}
    parts: list[str] = []
    for key, name in (("hp", "生命"), ("max_hp", "最大生命"), ("gold", "金币")):
        v = stable(ok, key)
        if v is None:
            parts.append(f"{name}变化随机")
        elif v:
            facts[key] = v
            parts.append(f"{name}{'+' if v > 0 else '−'}{abs(v)}")
    ca = stable(ok, "cards_added")
    if ca:
        facts["cards_added"] = ca
        parts.append("牌组加入" + _names(Counter(ca), "card"))
    elif ca is None:
        n = {sum(r["cards_added"].values()) for r in ok}
        parts.append(f"牌组随机加入{n.pop()}张牌" if len(n) == 1 else "牌组加入的牌随机")
    cr = stable(ok, "cards_removed")
    if cr:
        facts["cards_removed"] = cr
        parts.append("牌组移除" + _names(Counter(cr), "card"))
    elif cr is None:
        n = {sum(r["cards_removed"].values()) for r in ok}
        parts.append(f"牌组移除{n.pop()}张牌" if len(n) == 1 else "牌组移除的牌随机")
    ra = stable(ok, "relics_added")
    if ra:
        facts["relics_added"] = ra
        parts.append("获得遗物" + _names(Counter(ra), "relic"))
    elif ra is None:
        n = {sum(r["relics_added"].values()) for r in ok}
        parts.append(f"随机获得{n.pop()}件遗物" if len(n) == 1 else "随机获得遗物")
    rr = stable(ok, "relics_removed")
    if rr:
        facts["relics_removed"] = rr
        parts.append("失去遗物" + _names(Counter(rr), "relic"))
    elif rr is None:
        parts.append("失去的遗物随机")
    en = stable(ok, "enchanted")
    if en:
        facts["enchanted"] = en
        parts.append(f"{en}张牌获得附魔")
    pa = stable(ok, "potions_added")
    if pa:
        facts["potions_added"] = pa
        parts.append(f"获得{pa}瓶药水")
    up = stable(ok, "upgraded")
    if up:
        facts["upgraded"] = up
        parts.append(f"升级{up}张牌")
    return ("；".join(parts) or "资源没有变化"), facts


def event_rows(measured: list[Record]) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge.merged_v5 import (  # pyright: ignore[reportPrivateUsage]
        _h,
        choices_for,
        exam_record,
        natural_row,
        protocol_row,
    )

    rows: list[Record] = []
    items: list[Record] = []
    rep: Counter[str] = Counter()
    all_titles: list[str] = []
    per_event: dict[str, list[Record]] = {}
    for ev in measured:
        if "error" in ev:
            rep["event_error"] += 1
            continue
        ident = ev["ident"]
        ename = str(T.official_name(ident, "event"))
        opts = []
        for o in ev["options"]:
            title, desc, etitle, edesc = option_text(o["loc_key"], o["vars"], o["title_vars"])
            if not title:
                rep["no_title"] += 1
                continue
            summ, facts = summary(o["results"])
            if not summ:
                rep["not_executable"] += 1
                continue
            opts.append({**o, "title": title, "desc": desc, "etitle": etitle, "edesc": edesc, "summary": summ, "facts": facts, "event_name": ename})
            all_titles.append(title)
        per_event[ident] = opts
    for ident, opts in per_event.items():
        if not opts:
            continue
        ename = opts[0]["event_name"]
        base = {"source_class": "batch2", "origin": "merged_v6_1/events", "category": "events", "entity_id": ident, "source": "engine_execution+game_localization"}
        first = [o for o in opts if len(o["path"]) == 1]
        if len(first) >= 2:
            names = [o["title"] for o in first]
            fact = f"event_v61/{ident}/options"
            rows.append(
                natural_row(
                    f"merged_v6_1/events/{ident}/options",
                    f"事件「{ename}」一开始有哪些选项？",
                    "选项（游戏原文）：" + "；".join(f"「{o['title']}」——{o['desc'].rstrip('。') or '说明里有随局面变化的内容'}" for o in first) + "。",
                    base | {"question_type": "event_options", "fact_key": fact, "answer_value": names},
                )
            )
            rep["train"] += 1
        for o in opts:
            okey = o["loc_key"].replace(".pages.", "/").replace(".options.", "/")
            fact = f"event_v61/{okey}"
            ctx = "" if len(o["path"]) == 1 else "（在前一步之后出现的选项）"
            m = base | {"question_type": "event_option_effect", "fact_key": fact, "loc_key": o["loc_key"], "option_path": o["path"]}
            rule = f"规则：游戏里这个选项写着“{o['desc']}”。\n" if o["desc"] else "规则：这个选项的说明里有随局面变化的内容（或没有说明文字），以实测结果为准。\n"
            ans = rule + (
                f"应用：引擎实测（{T.character_name('IRONCLAD')}，初始牌组，生命{FIX['hp']}/{FIX['max_hp']}、金币{FIX['gold']}{fixture_note(ident)}时选择，两个种子）：{o['summary']}。\n"
                f"结论：选「{o['title']}」——{o['summary']}。"
            )
            qs = [f"事件「{ename}」里的选项「{o['title']}」{ctx}是什么效果？", f"在「{ename}」事件中选择「{o['title']}」{ctx}，会发生什么？"]
            for j, q in enumerate(qs):
                rows.append(natural_row(f"merged_v6_1/events/{okey}/natural/{j}", q, ans, m | {"answer_value": o["summary"]}))
                rep["train"] += 1
            for key, name in (("hp", "生命"), ("max_hp", "最大生命"), ("gold", "金币")):
                v = o["facts"].get(key)
                if not v:
                    continue
                f2 = f"{fact}/{key}"
                m2 = base | {"question_type": "event_option_number", "fact_key": f2, "loc_key": o["loc_key"]}
                rows.append(
                    protocol_row(
                        f"merged_v6_1/events/{okey}/{key}",
                        f"事件「{ename}」里选「{o['title']}」{ctx}，你的{name}变化多少？（减少写负数）",
                        v,
                        "number",
                        m2,
                    )
                )
                rep["train"] += 1
                if _h("evx", f2) % 3 == 0:
                    em = {k: x for k, x in m2.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "recall", "situation_in_train_by_design": True}
                    items.append(
                        exam_record(
                            f"merged_v6_1/exam/events/{okey}/{key}",
                            f"进入事件「{ename}」后选择「{o['title']}」{ctx}。{name}会增加还是减少、变化多少？答案写变化量（减少为负数）。",
                            v,
                            "number",
                            em,
                            category="events",
                            entity=ident,
                            qtype="batch2_events",
                        )
                    )
                    rep["exam"] += 1
            # 反向：哪个选项是这个效果（选择题）
            sib = [x["title"] for x in opts if x["title"] != o["title"] and len(x["path"]) == len(o["path"])]
            if o["desc"] and len(set(sib)) >= 1:
                others = sorted({t for t in all_titles if t != o["title"] and t not in sib}, key=lambda t: _h("evd", fact, t))
                wrong = list(dict.fromkeys(sib + others))[:3]
                if len(wrong) >= 2:
                    ch, letter = choices_for(o["title"], wrong, fact)
                    q = f"事件「{ename}」中，哪个选项的说明是“{o['desc']}”？"
                    if _h("evc", fact) % 2 == 0:
                        rows.append(protocol_row(f"merged_v6_1/events/{okey}/choice", q, letter, "choice", m | {"question_type": "event_option_reverse"}, choices=ch))
                        rep["train"] += 1
                    else:
                        em = {k: x for k, x in m.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "recall", "situation_in_train_by_design": True}
                        items.append(exam_record(f"merged_v6_1/exam/events/{okey}/choice", q, letter, "choice", em, category="events", entity=ident, qtype="batch2_events", choices=ch))
                        rep["exam"] += 1
    rep["events"] = sum(1 for v in per_event.values() if v)
    rep["options"] = sum(len(v) for v in per_event.values())
    return rows, items, dict(rep)
